"""Calibrated PagedAttention KV-cache and chunked-prefill discrete-event simulator."""

from __future__ import annotations

import heapq
from collections import deque
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from slo_llm_gateway.config import GatewaySettings
from slo_llm_gateway.models import PolicyBenchmarkSummary, RoutingPolicy, TraceRequestRecord

_EV_PREFILL_DONE = 0
_EV_DECODE_DONE = 1
_MAX_RECOMPUTES_PER_REQUEST = 2


class HardwareCalibrationProfile(BaseModel):
    """Empirical latency, KV-block capacity, and pricing profile for hybrid serving.

    Defaults correspond to an NVIDIA L4 GPU serving `Qwen/Qwen3.5-4B` on `vLLM`
    with 16-token PagedAttention KV blocks and chunked prefill enabled.
    """

    prefill_tokens_per_sec: float = Field(default=11500.0, gt=0.0)
    max_chunked_prefill_tokens: int = Field(default=2048, ge=64)
    decode_base_tpot_ms: float = Field(default=14.2, gt=0.0)
    decode_batch_slope_ms: float = Field(default=0.35, ge=0.0)
    kv_capacity_tokens: int = Field(default=32768, ge=256)
    kv_block_size: int = Field(default=16, ge=1)
    preemption_recompute_overhead_ms: float = Field(default=240.0, ge=0.0)
    cloud_base_ttft_ms: float = Field(default=195.0, gt=0.0)
    cloud_prefill_ms_per_1k: float = Field(default=22.0, ge=0.0)
    cloud_tpot_ms: float = Field(default=15.5, gt=0.0)
    local_gpu_hourly_usd: float = Field(default=0.85, ge=0.0)
    cloud_input_per_1m_usd: float = Field(default=0.50, ge=0.0)
    cloud_output_per_1m_usd: float = Field(default=1.50, ge=0.0)
    local_replicas: int | None = Field(default=None, ge=1)

    @classmethod
    def from_json(cls, path: Path) -> HardwareCalibrationProfile:
        """Load a hardware calibration profile from a UTF-8 JSON file."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _resolve_replica_count(
    records: list[TraceRequestRecord],
    profile: HardwareCalibrationProfile,
) -> int:
    """Resolve local vLLM replica count (1 for node traces, KEDA baseline for regional traces)."""
    if profile.local_replicas is not None:
        return max(1, profile.local_replicas)
    n = len(records)
    if n < 5000:
        return 1
    span_sec = records[-1].arrival_offset_sec - records[0].arrival_offset_sec
    if span_sec < 60.0:
        return 1
    total_ctx = sum(r.context_tokens for r in records)
    offered_prefill_tps = total_ctx / span_sec
    if offered_prefill_tps <= 4.0 * profile.prefill_tokens_per_sec:
        return 1
    return max(1, int(round(offered_prefill_tps / (profile.prefill_tokens_per_sec * 0.935))))


def _bootstrap_p99_ci95(
    values: np.ndarray,
    rng: np.random.Generator,
    n_resamples: int = 200,
) -> tuple[float, float]:
    """Compute 95% nonparametric bootstrap CI for p99 without allocating O(B * N) memory."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        val = round(float(values[0]), 3)
        return (val, val)

    k_float = 0.99 * (n - 1)
    k_lo = int(np.floor(k_float))
    k_hi = min(n - 1, k_lo + 1)
    frac = k_float - k_lo
    partition_targets = (k_lo, k_hi) if k_hi != k_lo else (k_lo,)

    boot_p99 = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        sample = values[rng.integers(0, n, size=n)]
        sample.partition(partition_targets)
        boot_p99[b] = sample[k_lo] + frac * (sample[k_hi] - sample[k_lo])

    lo, hi = np.percentile(boot_p99, [2.5, 97.5])
    return (round(float(lo), 3), round(float(hi), 3))


def simulate_trace_policy(
    records: list[TraceRequestRecord],
    policy: RoutingPolicy,
    settings: GatewaySettings | None = None,
    profile: HardwareCalibrationProfile | None = None,
    seed: int = 42,
) -> PolicyBenchmarkSummary:
    """Run PagedAttention + chunked-prefill discrete-event simulation for a routing policy."""
    cfg = settings if settings is not None else GatewaySettings()
    if profile is not None:
        hw = profile
    else:
        hw = HardwareCalibrationProfile(
            kv_capacity_tokens=cfg.local_vllm_kv_capacity_tokens,
            local_gpu_hourly_usd=cfg.local_gpu_hourly_usd,
            cloud_input_per_1m_usd=cfg.cloud_burst_input_per_1m_usd,
            cloud_output_per_1m_usd=cfg.cloud_burst_output_per_1m_usd,
        )

    n = len(records)
    if n == 0:
        return PolicyBenchmarkSummary(
            policy=policy,
            total_requests=0,
            duration_sec=0.0,
            offered_rps=0.0,
            local_routed_pct=0.0,
            cloud_spilled_pct=0.0,
            cloud_spilled_token_pct=0.0,
            ttft_p50_ms=0.0,
            ttft_p95_ms=0.0,
            ttft_p99_ms=0.0,
            ttft_p99_ci95_ms=(0.0, 0.0),
            tpot_p50_ms=0.0,
            tpot_p95_ms=0.0,
            slo_attainment_pct=0.0,
            interactive_slo_attainment_pct=0.0,
            kv_preemptions_total=0,
            peak_kv_usage_pct=0.0,
            total_cost_usd=0.0,
            cost_per_1m_tokens_usd=0.0,
            pure_cloud_cost_per_1m_tokens_usd=0.0,
            cost_savings_vs_cloud_pct=0.0,
        )

    rng = np.random.default_rng(seed)
    num_replicas = _resolve_replica_count(records, hw)

    prefill_tps = hw.prefill_tokens_per_sec
    max_chunk = hw.max_chunked_prefill_tokens
    base_tpot = hw.decode_base_tpot_ms
    slope_tpot = hw.decode_batch_slope_ms
    kv_cap = hw.kv_capacity_tokens
    blk_sz = hw.kv_block_size
    max_blks = max(1, kv_cap // blk_sz)
    recomp_sec = hw.preemption_recompute_overhead_ms / 1000.0

    cloud_base_ttft = hw.cloud_base_ttft_ms
    cloud_prefill_per_1k = hw.cloud_prefill_ms_per_1k
    cloud_tpot_base = hw.cloud_tpot_ms

    slo_map = (
        cfg.interactive_ttft_slo_ms,
        cfg.standard_ttft_slo_ms,
        cfg.batch_ttft_slo_ms,
    )
    tpot_slo_ms = cfg.tpot_slo_ms
    kv_high = cfg.kv_high_watermark
    kv_crit = cfg.kv_critical_watermark
    heavy_thresh = cfg.heavy_prefill_token_threshold
    medium_thresh = cfg.medium_prefill_token_threshold
    qd_thresh = cfg.queue_depth_spill_threshold
    poll_interval = max(0.0, cfg.metrics_poll_interval_sec)

    # Per-replica PagedAttention & chunked-prefill runtime state.
    # waiting_q entry: [req_idx, t_arr, ctx, gen, req_blks, is_recompute, recomp_cnt]
    waiting_q: list[deque[list[int | float | bool]]] = [deque() for _ in range(num_replicas)]
    waiting_tok = [0] * num_replicas
    waiting_blks = [0] * num_replicas
    prefill_busy = [False] * num_replicas
    prefill_end_t = [0.0] * num_replicas

    active_blks = [0] * num_replicas
    num_decoding = [0] * num_replicas
    # decode_lifo entry: [req_idx, t_arr, ctx, gen, req_blks, active_flag, recomp_cnt]
    decode_lifo: list[deque[list[int | float | bool]]] = [deque() for _ in range(num_replicas)]

    # Polled queue-depth cache simulating Prometheus scrape lag for naive queue-depth spillover.
    polled_waiting_count = [0] * num_replicas
    last_poll_t = [-1e9] * num_replicas

    ev_heap: list[tuple[float, int, int, int, list[int | float | bool]]] = []
    seq = 0
    kv_preemptions_total = 0
    peak_blks_observed = 0

    first_arrival_sec = records[0].arrival_offset_sec
    last_arrival_sec = records[-1].arrival_offset_sec
    last_local_completion_sec = last_arrival_sec

    ttft_ms = np.zeros(n, dtype=np.float64)
    tpot_ms = np.zeros(n, dtype=np.float64)
    routed_local = np.zeros(n, dtype=bool)
    tier_codes = np.empty(n, dtype=np.int8)
    ctx_arr = np.empty(n, dtype=np.int64)
    gen_arr = np.empty(n, dtype=np.int64)

    cloud_ttft_jitter = rng.lognormal(mean=0.0, sigma=0.075, size=n)
    cloud_tpot_jitter = rng.lognormal(mean=0.0, sigma=0.04, size=n)

    def try_dispatch_prefill(rep: int, t_now: float) -> None:
        nonlocal seq, kv_preemptions_total, peak_blks_observed
        if prefill_busy[rep] or not waiting_q[rep]:
            return

        item = waiting_q[rep][0]
        ctx = int(item[2])
        req_blks = int(item[4])
        is_recomp = bool(item[5])

        extra_recomp_stall = 0.0
        dl = decode_lifo[rep]

        # PagedAttention KV block admission: evict LIFO running decode victims via RECOMPUTE
        # whenever active + incoming KV blocks exceed total replica block capacity.
        while active_blks[rep] + req_blks > max_blks and num_decoding[rep] > 0:
            victim: list[int | float | bool] | None = None
            skipped: list[list[int | float | bool]] = []
            while dl:
                cand = dl.pop()
                if not cand[5]:
                    continue
                if int(cand[6]) < _MAX_RECOMPUTES_PER_REQUEST:
                    victim = cand
                    break
                skipped.append(cand)
            for kept in reversed(skipped):
                dl.append(kept)

            if victim is None:
                # Active requests reached max recomputations; stall head-of-line until blocks free.
                return

            victim[5] = False
            v_blks = int(victim[4])
            v_ctx = int(victim[2])
            active_blks[rep] -= v_blks
            num_decoding[rep] -= 1
            kv_preemptions_total += 1
            extra_recomp_stall += recomp_sec

            requeued = [
                victim[0],
                victim[1],
                v_ctx,
                victim[3],
                v_blks,
                True,
                int(victim[6]) + 1,
            ]
            waiting_q[rep].append(requeued)
            waiting_tok[rep] += v_ctx
            waiting_blks[rep] += v_blks

        if active_blks[rep] + req_blks > max_blks and num_decoding[rep] > 0:
            return

        waiting_q[rep].popleft()
        waiting_tok[rep] -= ctx
        waiting_blks[rep] -= req_blks

        active_blks[rep] += req_blks
        if active_blks[rep] > peak_blks_observed:
            peak_blks_observed = active_blks[rep]

        prefill_busy[rep] = True

        # Chunked prefill shares `max_chunked_prefill_tokens` budget with active decode tokens.
        cur_dec = num_decoding[rep]
        avail_chunk = max(256, max_chunk - cur_dec)
        n_chunks = (ctx + avail_chunk - 1) // avail_chunk
        cur_step_tpot = base_tpot + slope_tpot * max(1, cur_dec)
        interleaved_decode_sec = ((n_chunks - 1) * cur_step_tpot / 1000.0) if cur_dec > 0 else 0.0

        # Mild quadratic FlashAttention scaling on multi-k context lengths.
        attn_scale = 1.0 + 0.03 * (ctx / 2048.0)
        prefill_dur = (
            (ctx * attn_scale) / prefill_tps
            + interleaved_decode_sec
            + extra_recomp_stall
            + (recomp_sec if is_recomp else 0.0)
        )
        t_done = t_now + prefill_dur
        prefill_end_t[rep] = t_done
        seq += 1
        heapq.heappush(ev_heap, (t_done, _EV_PREFILL_DONE, seq, rep, item))

    def step_events_until(t_limit: float) -> None:
        nonlocal seq, last_local_completion_sec
        while ev_heap and ev_heap[0][0] <= t_limit:
            t_ev, ev_type, _, rep, payload = heapq.heappop(ev_heap)
            if t_ev > last_local_completion_sec:
                last_local_completion_sec = t_ev

            if ev_type == _EV_PREFILL_DONE:
                prefill_busy[rep] = False
                req_idx = int(payload[0])
                t_arr = float(payload[1])
                ctx = int(payload[2])
                gen = int(payload[3])
                req_blks = int(payload[4])
                is_recomp = bool(payload[5])
                r_cnt = int(payload[6])

                if not is_recomp:
                    ttft_ms[req_idx] = (t_ev - t_arr) * 1000.0
                else:
                    recomp_penalty_ms = (recomp_sec + (ctx / prefill_tps)) * 1000.0
                    tpot_ms[req_idx] += recomp_penalty_ms / max(1, gen)

                num_decoding[rep] += 1
                step_tpot = base_tpot + slope_tpot * num_decoding[rep]
                if not is_recomp:
                    tpot_ms[req_idx] = step_tpot

                rem_decode_tokens = max(1, gen // 2) if is_recomp else max(1, gen - 1)
                decode_dur = (rem_decode_tokens * step_tpot) / 1000.0
                d_entry: list[int | float | bool] = [
                    req_idx,
                    t_arr,
                    ctx,
                    gen,
                    req_blks,
                    True,
                    r_cnt,
                ]
                decode_lifo[rep].append(d_entry)
                seq += 1
                heapq.heappush(
                    ev_heap,
                    (t_ev + decode_dur, _EV_DECODE_DONE, seq, rep, d_entry),
                )
                try_dispatch_prefill(rep, t_ev)
            else:
                if payload[5]:
                    payload[5] = False
                    active_blks[rep] -= int(payload[4])
                    num_decoding[rep] -= 1
                    try_dispatch_prefill(rep, t_ev)

    for idx, rec in enumerate(records):
        t_arr = rec.arrival_offset_sec
        if t_arr > last_arrival_sec:
            last_arrival_sec = t_arr
        step_events_until(t_arr)

        ctx = rec.context_tokens
        gen = rec.generated_tokens
        ctx_arr[idx] = ctx
        gen_arr[idx] = gen

        if rec.priority_tier == "interactive":
            t_code = 0
        elif rec.priority_tier == "standard":
            t_code = 1
        else:
            t_code = 2
        tier_codes[idx] = t_code
        tier_slo = slo_map[t_code]

        if policy == "kv_slo_aware" and num_replicas > 1:
            # Power-of-two-choices KV-pressure-aware replica selection.
            r1 = idx % num_replicas
            r2 = (idx * 13 + 5) % num_replicas
            if r2 == r1:
                r2 = (r1 + 1) % num_replicas
            rem1 = max(0.0, prefill_end_t[r1] - t_arr) * prefill_tps if prefill_busy[r1] else 0.0
            rem2 = max(0.0, prefill_end_t[r2] - t_arr) * prefill_tps if prefill_busy[r2] else 0.0
            score1 = (waiting_tok[r1] + rem1) + (active_blks[r1] + waiting_blks[r1]) * 12.0
            score2 = (waiting_tok[r2] + rem2) + (active_blks[r2] + waiting_blks[r2]) * 12.0
            rep = r1 if score1 <= score2 else r2
        else:
            rep = idx % num_replicas

        if t_arr - last_poll_t[rep] >= poll_interval:
            polled_waiting_count[rep] = len(waiting_q[rep])
            last_poll_t[rep] = t_arr

        spill = False
        if policy == "local_only":
            spill = False
        elif policy == "queue_depth_spill":
            spill = polled_waiting_count[rep] >= qd_thresh
        elif policy == "kv_slo_aware":
            rem_prefill_tok = (
                max(0.0, prefill_end_t[rep] - t_arr) * prefill_tps if prefill_busy[rep] else 0.0
            )
            queued_prefill_tokens = waiting_tok[rep] + rem_prefill_tok
            active_kv_tokens = (active_blks[rep] + waiting_blks[rep]) * blk_sz
            effective_kv_ratio = (active_kv_tokens + ctx + min(gen, 256)) / kv_cap

            cur_dec = num_decoding[rep]
            avail_c = max(256, max_chunk - cur_dec)
            n_c = (ctx + avail_c - 1) // avail_c
            pred_tpot = base_tpot + slope_tpot * (cur_dec + 1)
            interleave_ms = ((n_c - 1) * pred_tpot) if cur_dec > 0 else 0.0
            predicted_local_ttft_ms = (
                ((queued_prefill_tokens + ctx) / prefill_tps) * 1000.0 + interleave_ms
            )

            if ctx >= heavy_thresh and (
                effective_kv_ratio >= kv_high or predicted_local_ttft_ms > tier_slo
            ):
                spill = True
            elif ctx >= medium_thresh and (
                effective_kv_ratio >= kv_crit or predicted_local_ttft_ms > tier_slo
            ):
                spill = True
            elif (
                predicted_local_ttft_ms > tier_slo
                or effective_kv_ratio >= 0.96
                or pred_tpot > tpot_slo_ms
            ):
                spill = True

        if spill:
            routed_local[idx] = False
            ttft_ms[idx] = (
                cloud_base_ttft + cloud_prefill_per_1k * (ctx / 1000.0)
            ) * cloud_ttft_jitter[idx]
            tpot_ms[idx] = cloud_tpot_base * cloud_tpot_jitter[idx]
        else:
            routed_local[idx] = True
            # Total KV blocks reserved across prompt + decode lifetime (500+ blocks for 8k prompts).
            req_blks = min(max_blks, (ctx + gen + blk_sz - 1) // blk_sz)
            q_item: list[int | float | bool] = [idx, t_arr, ctx, gen, req_blks, False, 0]
            waiting_q[rep].append(q_item)
            waiting_tok[rep] += ctx
            waiting_blks[rep] += req_blks
            try_dispatch_prefill(rep, t_arr)

    step_events_until(float("inf"))

    arrival_span_sec = max(1e-3, last_arrival_sec - first_arrival_sec)
    offered_rps = n / arrival_span_sec

    local_pct = float(np.mean(routed_local) * 100.0)
    spilled_mask = ~routed_local
    cloud_pct = 100.0 - local_pct

    total_in_tok = int(ctx_arr.sum())
    total_out_tok = int(gen_arr.sum())
    total_tokens = max(1, total_in_tok + total_out_tok)

    spilled_in_tok = int(ctx_arr[spilled_mask].sum())
    spilled_out_tok = int(gen_arr[spilled_mask].sum())
    spilled_token_pct = 100.0 * (spilled_in_tok + spilled_out_tok) / total_tokens

    ttft_p50, ttft_p95, ttft_p99 = np.percentile(ttft_ms, [50.0, 95.0, 99.0])
    tpot_p50, tpot_p95 = np.percentile(tpot_ms, [50.0, 95.0])
    ttft_p99_ci = _bootstrap_p99_ci95(ttft_ms, rng=rng, n_resamples=200)

    slo_thresholds = np.choose(tier_codes, slo_map)
    slo_met = (ttft_ms <= slo_thresholds) & (tpot_ms <= tpot_slo_ms)
    slo_attainment_pct = float(np.mean(slo_met) * 100.0)

    interactive_mask = tier_codes == 0
    if np.any(interactive_mask):
        interactive_slo_pct = float(np.mean(slo_met[interactive_mask]) * 100.0)
    else:
        interactive_slo_pct = slo_attainment_pct

    peak_kv_pct = min(100.0, (peak_blks_observed / max_blks) * 100.0)

    active_gpu_sec = max(arrival_span_sec, last_local_completion_sec - first_arrival_sec)
    local_gpu_cost = num_replicas * hw.local_gpu_hourly_usd * (active_gpu_sec / 3600.0)
    spilled_cloud_cost = (
        spilled_in_tok * hw.cloud_input_per_1m_usd + spilled_out_tok * hw.cloud_output_per_1m_usd
    ) / 1_000_000.0
    total_cost_usd = local_gpu_cost + spilled_cloud_cost

    pure_cloud_total_usd = (
        total_in_tok * hw.cloud_input_per_1m_usd + total_out_tok * hw.cloud_output_per_1m_usd
    ) / 1_000_000.0

    millions = total_tokens / 1_000_000.0
    cost_per_1m = total_cost_usd / millions
    pure_cloud_per_1m = pure_cloud_total_usd / millions
    savings_pct = (
        (1.0 - (cost_per_1m / pure_cloud_per_1m)) * 100.0 if pure_cloud_per_1m > 0 else 0.0
    )

    return PolicyBenchmarkSummary(
        policy=policy,
        total_requests=n,
        duration_sec=round(arrival_span_sec, 3),
        offered_rps=round(offered_rps, 3),
        local_routed_pct=round(local_pct, 2),
        cloud_spilled_pct=round(cloud_pct, 2),
        cloud_spilled_token_pct=round(spilled_token_pct, 2),
        ttft_p50_ms=round(float(ttft_p50), 2),
        ttft_p95_ms=round(float(ttft_p95), 2),
        ttft_p99_ms=round(float(ttft_p99), 2),
        ttft_p99_ci95_ms=ttft_p99_ci,
        tpot_p50_ms=round(float(tpot_p50), 2),
        tpot_p95_ms=round(float(tpot_p95), 2),
        slo_attainment_pct=round(slo_attainment_pct, 2),
        interactive_slo_attainment_pct=round(interactive_slo_pct, 2),
        kv_preemptions_total=kv_preemptions_total,
        peak_kv_usage_pct=round(peak_kv_pct, 2),
        total_cost_usd=round(total_cost_usd, 4),
        cost_per_1m_tokens_usd=round(cost_per_1m, 4),
        pure_cloud_cost_per_1m_tokens_usd=round(pure_cloud_per_1m, 4),
        cost_savings_vs_cloud_pct=round(savings_pct, 2),
    )
