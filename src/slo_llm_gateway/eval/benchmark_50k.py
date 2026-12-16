"""50,000-request Azure LLM Inference Trace benchmark runner across routing policies."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from slo_llm_gateway.config import GatewaySettings
from slo_llm_gateway.eval.paged_kv_simulator import (
    HardwareCalibrationProfile,
    simulate_trace_policy,
)
from slo_llm_gateway.models import PolicyBenchmarkSummary, RoutingPolicy
from slo_llm_gateway.traces.azure_loader import load_azure_mixed_trace

_POLICIES: tuple[RoutingPolicy, ...] = ("local_only", "queue_depth_spill", "kv_slo_aware")


def run_50k_trace_benchmark(
    output_path: Path,
    calibration_path: Path | None = None,
    conv_limit: int = 25000,
    code_limit: int = 25000,
    speedup_factor: float = 2.5,
    offline: bool = False,
    *,
    cache_dir: Path | None = None,
    settings: GatewaySettings | None = None,
) -> dict[str, Any]:
    """Evaluate all 3 gateway routing policies on the Azure `conv` + `code` trace."""
    cfg = settings if settings is not None else GatewaySettings()
    profile = (
        HardwareCalibrationProfile.from_json(calibration_path)
        if calibration_path is not None
        else HardwareCalibrationProfile(
            kv_capacity_tokens=cfg.local_vllm_kv_capacity_tokens,
            local_gpu_hourly_usd=cfg.local_gpu_hourly_usd,
            cloud_input_per_1m_usd=cfg.cloud_burst_input_per_1m_usd,
            cloud_output_per_1m_usd=cfg.cloud_burst_output_per_1m_usd,
        )
    )

    t0 = time.perf_counter()
    records = load_azure_mixed_trace(
        conv_limit=conv_limit,
        code_limit=code_limit,
        cache_dir=cache_dir,
        speedup_factor=speedup_factor,
        offline=offline,
    )
    load_elapsed_sec = time.perf_counter() - t0

    summaries: dict[RoutingPolicy, PolicyBenchmarkSummary] = {}
    policy_runtimes_sec: dict[str, float] = {}
    for pol in _POLICIES:
        t_pol = time.perf_counter()
        summaries[pol] = simulate_trace_policy(
            records=records,
            policy=pol,
            settings=cfg,
            profile=profile,
            seed=42,
        )
        policy_runtimes_sec[pol] = round(time.perf_counter() - t_pol, 4)

    local_res = summaries["local_only"]
    qd_res = summaries["queue_depth_spill"]
    kv_res = summaries["kv_slo_aware"]

    beats_local_slo = kv_res.slo_attainment_pct > local_res.slo_attainment_pct
    beats_qd_slo = kv_res.slo_attainment_pct > qd_res.slo_attainment_pct
    reduces_preemptions = (
        kv_res.kv_preemptions_total < local_res.kv_preemptions_total
        and kv_res.kv_preemptions_total <= qd_res.kv_preemptions_total
    )
    beats_cloud_cost = kv_res.cost_per_1m_tokens_usd < kv_res.pure_cloud_cost_per_1m_tokens_usd

    if len(records) >= 200 and not (
        beats_local_slo and beats_qd_slo and reduces_preemptions and beats_cloud_cost
    ):
        raise RuntimeError(
            "Policy ordering validation failed: "
            f"slo=({local_res.slo_attainment_pct}, {qd_res.slo_attainment_pct}, "
            f"{kv_res.slo_attainment_pct}), "
            f"preemptions=({local_res.kv_preemptions_total}, {qd_res.kv_preemptions_total}, "
            f"{kv_res.kv_preemptions_total}), "
            f"cost_per_1m={kv_res.cost_per_1m_tokens_usd} vs "
            f"pure_cloud={kv_res.pure_cloud_cost_per_1m_tokens_usd}"
        )

    conv_count = sum(1 for r in records if r.workload_type == "conv")
    code_count = len(records) - conv_count
    total_ctx = sum(r.context_tokens for r in records)
    total_gen = sum(r.generated_tokens for r in records)

    report: dict[str, Any] = {
        "benchmark": "azure_llm_inference_trace_2024_paged_kv",
        "trace_summary": {
            "total_requests": len(records),
            "conv_requests": conv_count,
            "code_requests": code_count,
            "speedup_factor": speedup_factor,
            "offline": offline,
            "duration_sec": kv_res.duration_sec,
            "offered_rps": kv_res.offered_rps,
            "total_context_tokens": total_ctx,
            "total_generated_tokens": total_gen,
            "trace_load_sec": round(load_elapsed_sec, 4),
        },
        "hardware_calibration": profile.model_dump(),
        "slo_targets_ms": {
            "interactive_ttft_slo_ms": cfg.interactive_ttft_slo_ms,
            "standard_ttft_slo_ms": cfg.standard_ttft_slo_ms,
            "batch_ttft_slo_ms": cfg.batch_ttft_slo_ms,
            "tpot_slo_ms": cfg.tpot_slo_ms,
        },
        "policies": {pol: summaries[pol].model_dump() for pol in _POLICIES},
        "simulation_runtimes_sec": policy_runtimes_sec,
        "invariants_verified": {
            "beats_local_only_slo": beats_local_slo,
            "beats_queue_depth_spill_slo": beats_qd_slo,
            "reduces_preemptions_vs_baselines": reduces_preemptions,
            "beats_pure_cloud_cost": beats_cloud_cost,
        },
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 50k Azure LLM Inference Trace PagedAttention benchmark."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/benchmark_50k_results.json"),
        help="Destination path for formatted JSON benchmark output.",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Optional path to HardwareCalibrationProfile JSON file.",
    )
    parser.add_argument("--conv-limit", type=int, default=25000)
    parser.add_argument("--code-limit", type=int, default=25000)
    parser.add_argument("--speedup", type=float, default=2.5)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    result = run_50k_trace_benchmark(
        output_path=args.output,
        calibration_path=args.calibration,
        conv_limit=args.conv_limit,
        code_limit=args.code_limit,
        speedup_factor=args.speedup,
        offline=args.offline,
    )
    for pol_name, summary in result["policies"].items():
        print(
            f"{pol_name:18s} | local={summary['local_routed_pct']:5.1f}% "
            f"| slo={summary['slo_attainment_pct']:5.1f}% "
            f"| p99_ttft={summary['ttft_p99_ms']:8.1f}ms "
            f"| preempts={summary['kv_preemptions_total']:5d} "
            f"| $/1M=${summary['cost_per_1m_tokens_usd']:.4f}"
        )


if __name__ == "__main__":
    _main()
