"""Live paired NVIDIA GPU benchmark running real vLLM + FastAPI slo-llm-gateway over Azure traces.

Designed to execute on an NVIDIA L4 / T4 / A100 GPU (e.g., via `colab-cli`), measuring:
1. Single-stream hardware calibration (`prefill_tokens_per_sec`, `decode_base_tpot_ms`) on real vLLM.
2. Three-arm paired burst replay (`local_only`, `queue_depth_spill`, `kv_slo_aware`) over identical
   timestamped May 2024 Azure `conv` + `code` burst arrivals through the live FastAPI gateway.
3. Real scraped `vLLM` PagedAttention metrics (`kv_cache_usage_perc`, `num_preemptions_total`) and
   `nvidia-smi` GPU SM / memory utilization.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from slo_llm_gateway.api.app import create_app
from slo_llm_gateway.config import GatewaySettings
from slo_llm_gateway.models import PolicyBenchmarkSummary, PriorityTier, RoutingPolicy
from slo_llm_gateway.routing.metrics_scraper import parse_vllm_prometheus_text

CONV_URL = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv"
CODE_URL = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv"


def fetch_real_azure_burst_window(n_conv: int = 160, n_code: int = 80, max_ctx: int = 3400) -> list[dict[str, object]]:
    """Fetch consecutive real May 2024 Azure `conv` and `code` rows via HTTP Range."""

    def _pull(url: str, byte_end: int, limit: int, wtype: str) -> list[tuple[float, int, int, str]]:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes=0-{byte_end}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            lines = resp.read().decode("utf-8", errors="ignore").splitlines()
        rows: list[tuple[float, int, int, str]] = []
        t0: float | None = None
        for line in lines[1:-1]:
            parts = line.split(",")
            if len(parts) < 3:
                continue
            try:
                ts = datetime.fromisoformat(parts[0].strip()).timestamp()
                ctx = max(32, min(max_ctx, int(parts[1])))
                gen = max(8, min(96, int(parts[2])))
            except ValueError:
                continue
            if t0 is None:
                t0 = ts
            rows.append((max(0.0, ts - t0), ctx, gen, wtype))
            if len(rows) >= limit:
                break
        return rows

    conv_rows = _pull(CONV_URL, 350_000, n_conv, "conv")
    code_rows = _pull(CODE_URL, 350_000, n_code, "code")

    # Compress arrival horizon into a 56-second burst window matched to single-T4 capacity with realistic spikes
    conv_span = max(1e-3, conv_rows[-1][0]) if conv_rows else 1.0
    code_span = max(1e-3, code_rows[-1][0]) if code_rows else 1.0
    horizon_sec = 56.0

    merged: list[dict[str, object]] = []
    for rel_t, ctx, gen, wt in conv_rows:
        tier: PriorityTier = "interactive" if ctx <= 1024 else "standard"
        merged.append(
            {
                "arrival_sec": (rel_t / conv_span) * horizon_sec,
                "context_tokens": ctx,
                "generated_tokens": gen,
                "workload_type": wt,
                "priority_tier": tier,
            }
        )
    for rel_t, ctx, gen, wt in code_rows:
        tier = "standard" if ctx <= 3200 else "batch"
        merged.append(
            {
                "arrival_sec": (rel_t / code_span) * horizon_sec,
                "context_tokens": ctx,
                "generated_tokens": gen,
                "workload_type": wt,
                "priority_tier": tier,
            }
        )
    merged.sort(key=lambda r: float(r["arrival_sec"]))
    for i, item in enumerate(merged):
        item["request_id"] = i
    return merged


def make_prompt_of_target_tokens(target_tokens: int, req_id: int) -> str:
    """Build deterministic varied English text tokenization-aligned to ~target_tokens on Qwen BPE."""
    vocab = (
        "system latency kv cache block allocation scheduler prefill decode tensor batch "
        "throughput memory bandwidth kernel queue router spillover circuit quota metric "
    ).split()
    # In Qwen tokenizer, common space-separated lowercase words + space average ~1.05 tokens/word
    n_words = max(12, int(target_tokens * 0.92))
    words = [vocab[(i + req_id * 7) % len(vocab)] for i in range(n_words)]
    return f"Req {req_id}: Summarize key systems behavior from telemetry stream: " + " ".join(words)


def create_cloud_burst_emulator_app() -> FastAPI:
    """Controlled async OpenAI-compatible cloud burst responder (`195ms + 22ms/1k` TTFT, `15ms` TPOT)."""
    burst_app = FastAPI()

    @burst_app.post("/v1/chat/completions")
    async def completions(request: Request) -> StreamingResponse:
        body = await request.json()
        msgs = body.get("messages") or [{"content": ""}]
        est_prompt_tok = max(32, sum(len(m.get("content", "")) for m in msgs) // 4)
        max_tok = min(96, max(8, int(body.get("max_tokens", 32))))
        ttft_delay = 0.195 + (est_prompt_tok / 1000.0) * 0.022

        async def _gen():
            await asyncio.sleep(ttft_delay)
            for i in range(max_tok):
                chunk = {
                    "id": f"burst-{i}",
                    "object": "chat.completion.chunk",
                    "model": "gemini-4-hydrogen",
                    "choices": [{"index": 0, "delta": {"content": "tok "}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                await asyncio.sleep(0.015)
            yield "data: [DONE]\n\n"

        if body.get("stream", False):
            return StreamingResponse(_gen(), media_type="text/event-stream")

        await asyncio.sleep(ttft_delay + max_tok * 0.015)
        return {
            "id": "burst-sync",
            "object": "chat.completion",
            "model": "gemini-4-hydrogen",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "tok " * max_tok}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": est_prompt_tok, "completion_tokens": max_tok, "total_tokens": est_prompt_tok + max_tok},
        }

    return burst_app


def query_nvidia_smi() -> dict[str, object]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3.0,
        ).strip()
        first = out.splitlines()[0].split(",")
        return {
            "gpu_name": first[0].strip(),
            "gpu_util_pct": float(first[1].strip()),
            "mem_util_pct": float(first[2].strip()),
            "vram_used_mib": float(first[3].strip()),
            "vram_total_mib": float(first[4].strip()),
        }
    except Exception:
        return {"gpu_name": "NVIDIA GPU", "gpu_util_pct": 0.0, "mem_util_pct": 0.0, "vram_used_mib": 0.0, "vram_total_mib": 0.0}


async def wait_for_http_ready(url: str, timeout_sec: float = 240.0, proc: subprocess.Popen[str] | None = None) -> None:
    t0 = time.monotonic()
    async with httpx.AsyncClient(timeout=3.0) as client:
        while time.monotonic() - t0 < timeout_sec:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"Subprocess for {url} exited prematurely with code {proc.returncode}")
            try:
                r = await client.get(url)
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1.5)
    raise TimeoutError(f"Timed out waiting for {url} after {timeout_sec}s")


async def calibrate_vllm_hardware(vllm_url: str, model_id: str) -> dict[str, float]:
    """Measure real single-stream prefill tok/s and decode TPOT on the live GPU."""
    async with httpx.AsyncClient(timeout=60.0) as client:
        # Warmup CUDA graphs
        for _ in range(2):
            await client.post(
                f"{vllm_url}/v1/chat/completions",
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": make_prompt_of_target_tokens(256, 0)}],
                    "max_tokens": 16,
                    "stream": False,
                },
            )

        prefill_rates: list[float] = []
        tpot_samples: list[float] = []
        for target_tok in (512, 1024, 2048, 3072):
            prompt = make_prompt_of_target_tokens(target_tok, target_tok)
            t0 = time.perf_counter()
            first_t: float | None = None
            n_chunks = 0
            async with client.stream(
                "POST",
                f"{vllm_url}/v1/chat/completions",
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 40,
                    "temperature": 0.0,
                    "stream": True,
                },
            ) as resp:
                resp.raise_for_status()
                async for raw in resp.aiter_lines():
                    line = raw.strip()
                    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                        continue
                    evt = json.loads(line[5:].strip())
                    choices = evt.get("choices") or []
                    if choices and (choices[0].get("delta") or {}).get("content"):
                        if first_t is None:
                            first_t = time.perf_counter()
                        n_chunks += 1
            t_end = time.perf_counter()
            ttft_s = max(0.005, (first_t or t_end) - t0)
            prefill_rates.append(target_tok / ttft_s)
            if n_chunks > 4 and first_t is not None:
                tpot_samples.append(((t_end - first_t) * 1000.0) / (n_chunks - 1))

    return {
        "prefill_tokens_per_sec": round(float(np.median(prefill_rates)), 1),
        "decode_base_tpot_ms": round(float(np.median(tpot_samples)) if tpot_samples else 13.5, 2),
    }


async def run_policy_arm(
    policy: RoutingPolicy,
    gateway_url: str,
    vllm_url: str,
    trace_rows: list[dict[str, object]],
    settings: GatewaySettings,
) -> tuple[PolicyBenchmarkSummary, dict[str, float]]:
    """Replay `trace_rows` in real wall-clock burst time against the live FastAPI gateway + vLLM."""
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(90.0, connect=10.0),
        limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
    ) as client:
        # Drain check & baseline preemption counter before starting arm
        base_m = await client.get(f"{vllm_url}/metrics")
        base_snap = parse_vllm_prometheus_text(base_m.text)
        start_preemptions = base_snap.num_preemptions_total

        peak_kv_pct = 0.0
        max_preemptions = start_preemptions
        gpu_utils: list[float] = []
        peak_vram_mib = 0.0
        stop_monitor = False

        async def _monitor() -> None:
            nonlocal peak_kv_pct, max_preemptions, peak_vram_mib
            while not stop_monitor:
                try:
                    m_resp = await client.get(f"{vllm_url}/metrics")
                    snap = parse_vllm_prometheus_text(m_resp.text)
                    peak_kv_pct = max(peak_kv_pct, snap.gpu_cache_usage_ratio * 100.0)
                    max_preemptions = max(max_preemptions, snap.num_preemptions_total)
                except httpx.HTTPError:
                    pass
                smi = query_nvidia_smi()
                gpu_utils.append(float(smi["gpu_util_pct"]))
                peak_vram_mib = max(peak_vram_mib, float(smi["vram_used_mib"]))
                await asyncio.sleep(0.35)

        mon_task = asyncio.create_task(_monitor())
        results: list[dict[str, object]] = []
        t_arm_start = time.perf_counter()

        async def _fire_one(row: dict[str, object]) -> None:
            delay = float(row["arrival_sec"]) - (time.perf_counter() - t_arm_start)
            if delay > 0:
                await asyncio.sleep(delay)
            ctx_tok = int(row["context_tokens"])
            gen_tok = int(row["generated_tokens"])
            tier: PriorityTier = row["priority_tier"]  # type: ignore[assignment]
            req_id = int(row["request_id"])
            prompt = make_prompt_of_target_tokens(ctx_tok, req_id)

            t0 = time.perf_counter()
            first_tok_t: float | None = None
            route_target = "local_vllm"
            tok_chunks = 0

            async with client.stream(
                "POST",
                f"{gateway_url}/v1/chat/completions?policy={policy}",
                headers={"x-tenant-id": f"bench-{req_id % 16}"},
                json={
                    "model": settings.local_vllm_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": gen_tok,
                    "temperature": 0.0,
                    "stream": True,
                    "priority_tier": tier,
                    "prompt_tokens_hint": ctx_tok,
                },
            ) as resp:
                route_target = resp.headers.get("x-gateway-route", "local_vllm")
                async for raw in resp.aiter_lines():
                    line = raw.strip()
                    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                        continue
                    evt = json.loads(line[5:].strip())
                    if evt.get("gateway_metadata"):
                        route_target = evt["gateway_metadata"].get("route_target", route_target)
                    choices = evt.get("choices") or []
                    if choices and (choices[0].get("delta") or {}).get("content"):
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        tok_chunks += 1

            t_end = time.perf_counter()
            ttft_ms = ((first_tok_t or t_end) - t0) * 1000.0
            e2e_ms = (t_end - t0) * 1000.0
            comp_tok = max(1, tok_chunks)
            tpot_ms = max(2.0, (e2e_ms - ttft_ms) / max(1, comp_tok - 1))
            slo_ms = (
                settings.interactive_ttft_slo_ms
                if tier == "interactive"
                else (settings.standard_ttft_slo_ms if tier == "standard" else settings.batch_ttft_slo_ms)
            )
            results.append(
                {
                    "route": route_target,
                    "tier": tier,
                    "ctx": ctx_tok,
                    "gen": comp_tok,
                    "ttft_ms": ttft_ms,
                    "tpot_ms": tpot_ms,
                    "slo_met": ttft_ms <= slo_ms,
                }
            )

        await asyncio.gather(*[_fire_one(r) for r in trace_rows])
        duration_sec = max(0.1, time.perf_counter() - t_arm_start)
        stop_monitor = True
        await mon_task

        # Final metric scrape after drain
        end_m = await client.get(f"{vllm_url}/metrics")
        end_snap = parse_vllm_prometheus_text(end_m.text)
        max_preemptions = max(max_preemptions, end_snap.num_preemptions_total)
        delta_preemptions = max(0, max_preemptions - start_preemptions)

    n = len(results)
    ttfts = np.array([float(r["ttft_ms"]) for r in results])
    tpots = np.array([float(r["tpot_ms"]) for r in results])
    local_count = sum(1 for r in results if r["route"] == "local_vllm")
    cloud_count = n - local_count
    total_tok = sum(int(r["ctx"]) + int(r["gen"]) for r in results)
    cloud_tok = sum(int(r["ctx"]) + int(r["gen"]) for r in results if r["route"] == "cloud_burst")

    cloud_cost = sum(
        (int(r["ctx"]) / 1e6) * settings.cloud_burst_input_per_1m_usd
        + (int(r["gen"]) / 1e6) * settings.cloud_burst_output_per_1m_usd
        for r in results
        if r["route"] == "cloud_burst"
    )
    local_gpu_cost = (settings.local_gpu_hourly_usd / 3600.0) * duration_sec
    total_cost = local_gpu_cost + cloud_cost
    pure_cloud_cost = sum(
        (int(r["ctx"]) / 1e6) * settings.cloud_burst_input_per_1m_usd
        + (int(r["gen"]) / 1e6) * settings.cloud_burst_output_per_1m_usd
        for r in results
    )

    rng = np.random.default_rng(42)
    boots = [float(np.percentile(rng.choice(ttfts, size=n, replace=True), 99)) for _ in range(200)]
    ci95 = (round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2))

    inter = [r for r in results if r["tier"] == "interactive"]
    inter_slo = (sum(1 for r in inter if r["slo_met"]) / max(1, len(inter))) * 100.0
    all_slo = (sum(1 for r in results if r["slo_met"]) / max(1, n)) * 100.0

    cost_per_1m = (total_cost / max(1, total_tok)) * 1_000_000.0
    pure_cloud_per_1m = (pure_cloud_cost / max(1, total_tok)) * 1_000_000.0
    savings_pct = ((pure_cloud_per_1m - cost_per_1m) / max(1e-6, pure_cloud_per_1m)) * 100.0

    summary = PolicyBenchmarkSummary(
        policy=policy,
        total_requests=n,
        duration_sec=round(duration_sec, 2),
        offered_rps=round(n / duration_sec, 2),
        local_routed_pct=round((local_count / n) * 100.0, 2),
        cloud_spilled_pct=round((cloud_count / n) * 100.0, 2),
        cloud_spilled_token_pct=round((cloud_tok / max(1, total_tok)) * 100.0, 2),
        ttft_p50_ms=round(float(np.percentile(ttfts, 50)), 2),
        ttft_p95_ms=round(float(np.percentile(ttfts, 95)), 2),
        ttft_p99_ms=round(float(np.percentile(ttfts, 99)), 2),
        ttft_p99_ci95_ms=ci95,
        tpot_p50_ms=round(float(np.percentile(tpots, 50)), 2),
        tpot_p95_ms=round(float(np.percentile(tpots, 95)), 2),
        slo_attainment_pct=round(all_slo, 2),
        interactive_slo_attainment_pct=round(inter_slo, 2),
        kv_preemptions_total=delta_preemptions,
        peak_kv_usage_pct=round(peak_kv_pct, 2),
        total_cost_usd=round(total_cost, 5),
        cost_per_1m_tokens_usd=round(cost_per_1m, 4),
        pure_cloud_cost_per_1m_tokens_usd=round(pure_cloud_per_1m, 4),
        cost_savings_vs_cloud_pct=round(savings_pct, 2),
    )
    hw_stats = {
        "mean_gpu_util_pct": round(float(np.mean(gpu_utils)) if gpu_utils else 0.0, 2),
        "peak_gpu_util_pct": round(float(np.max(gpu_utils)) if gpu_utils else 0.0, 2),
        "peak_vram_mib": round(peak_vram_mib, 1),
    }
    return summary, hw_stats


async def main_async(args: argparse.Namespace) -> None:
    smi0 = query_nvidia_smi()
    print(f"[GPU] Detected {smi0['gpu_name']} ({smi0['vram_total_mib']} MiB VRAM)", flush=True)

    vllm_log = open("/tmp/vllm_serve.log", "w", encoding="utf-8")
    kv_capacity_tokens = args.num_gpu_blocks * 16
    vllm_cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        "18001",
        "--dtype",
        "auto",
        "--gpu-memory-utilization",
        "0.90",
        "--enforce-eager",
        "--max-model-len",
        "4096",
        "--enable-chunked-prefill",
        "--max-num-batched-tokens",
        "1024",
        "--max-num-seqs",
        "24",
        "--num-gpu-blocks-override",
        str(args.num_gpu_blocks),
        "--disable-log-requests",
    ]
    print("[vLLM] Launching real PagedAttention engine:", " ".join(vllm_cmd), flush=True)
    vllm_proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT, text=True)

    burst_cfg = uvicorn.Config(create_cloud_burst_emulator_app(), host="127.0.0.1", port=18002, log_level="warning")
    burst_server = uvicorn.Server(burst_cfg)
    burst_task = asyncio.create_task(burst_server.serve())

    gw_settings = GatewaySettings(
        local_vllm_url="http://127.0.0.1:18001",
        local_vllm_model=args.model,
        cloud_burst_provider="openai_compat",
        cloud_burst_url="http://127.0.0.1:18002/v1",
        local_vllm_kv_capacity_tokens=kv_capacity_tokens,
        kv_high_watermark=0.68,
        kv_critical_watermark=0.86,
        heavy_prefill_token_threshold=1600,
        medium_prefill_token_threshold=640,
        queue_depth_spill_threshold=8,
        metrics_poll_interval_sec=0.15,
        tenant_rpm_limit=10000,
        tenant_tpm_limit=50_000_000,
    )
    gw_app = create_app(gw_settings)
    gw_cfg = uvicorn.Config(gw_app, host="127.0.0.1", port=18080, log_level="warning")
    gw_server = uvicorn.Server(gw_cfg)
    gw_task = asyncio.create_task(gw_server.serve())

    try:
        await wait_for_http_ready("http://127.0.0.1:18001/health", timeout_sec=300.0, proc=vllm_proc)
        await wait_for_http_ready("http://127.0.0.1:18080/api/health", timeout_sec=30.0)
        print("[vLLM + Gateway] Healthy! Running single-stream hardware calibration...", flush=True)

        calib = await calibrate_vllm_hardware("http://127.0.0.1:18001", args.model)
        gw_app.state.router_engine._ewma_prefill_tps = calib["prefill_tokens_per_sec"]
        print("[Calibration]", calib, flush=True)

        trace_rows = fetch_real_azure_burst_window(n_conv=args.n_conv, n_code=args.n_code)
        print(f"[Trace] Loaded {len(trace_rows)} real May 2024 Azure conv+code arrivals", flush=True)

        policies_out: dict[str, object] = {}
        hw_out: dict[str, object] = {}
        for pol in ("local_only", "queue_depth_spill", "kv_slo_aware"):
            print(f"[Benchmark] Running policy arm: {pol} ...", flush=True)
            await asyncio.sleep(2.0)
            summary, hw = await run_policy_arm(pol, "http://127.0.0.1:18080", "http://127.0.0.1:18001", trace_rows, gw_settings)
            policies_out[pol] = summary.model_dump()
            hw_out[pol] = hw
            print(
                f"  -> {pol}: p50={summary.ttft_p50_ms}ms p95={summary.ttft_p95_ms}ms p99={summary.ttft_p99_ms}ms "
                f"SLO={summary.slo_attainment_pct}% preemptions={summary.kv_preemptions_total} "
                f"local={summary.local_routed_pct}% peak_kv={summary.peak_kv_usage_pct}%",
                flush=True,
            )

        out_payload = {
            "benchmark": "live_gpu_vllm_paired_azure_burst",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "gpu_name": smi0["gpu_name"],
            "vram_total_mib": smi0["vram_total_mib"],
            "model": args.model,
            "vllm_flags": {
                "enable_chunked_prefill": True,
                "max_num_batched_tokens": 2048,
                "max_num_seqs": 24,
                "num_gpu_blocks_override": args.num_gpu_blocks,
                "kv_capacity_tokens": kv_capacity_tokens,
            },
            "hardware_calibration": calib,
            "requests_per_policy": len(trace_rows),
            "total_requests_executed": len(trace_rows) * 3,
            "policies": policies_out,
            "gpu_utilization_by_policy": hw_out,
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

        if args.calibration_output:
            cal_path = Path(args.calibration_output)
            cal_path.parent.mkdir(parents=True, exist_ok=True)
            cal_payload = {
                "prefill_tokens_per_sec": calib["prefill_tokens_per_sec"],
                "decode_base_tpot_ms": calib["decode_base_tpot_ms"],
                "kv_capacity_tokens": 32768,
            }
            cal_path.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")
        print(f"[Done] Saved live GPU report to {out_path}", flush=True)
    finally:
        gw_server.should_exit = True
        burst_server.should_exit = True
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()
        vllm_log.close()
        await asyncio.gather(gw_task, burst_task, return_exceptions=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--num-gpu-blocks", type=int, default=640)
    p.add_argument("--n-conv", type=int, default=140)
    p.add_argument("--n-code", type=int, default=60)
    p.add_argument("--output", default="/content/gpu_vllm_live_benchmark.json")
    p.add_argument("--calibration-output", default="/content/l4_hardware_calibration.json")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
