"""PagedAttention KV-cache discrete-event simulator and 50k Azure trace benchmark."""

from slo_llm_gateway.eval.benchmark_50k import run_50k_trace_benchmark
from slo_llm_gateway.eval.paged_kv_simulator import (
    HardwareCalibrationProfile,
    simulate_trace_policy,
)

__all__ = [
    "HardwareCalibrationProfile",
    "run_50k_trace_benchmark",
    "simulate_trace_policy",
]
