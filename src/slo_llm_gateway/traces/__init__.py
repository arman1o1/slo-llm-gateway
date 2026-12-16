"""Azure LLM Inference Trace loader and deterministic synthetic burst trace generator."""

from slo_llm_gateway.traces.azure_loader import (
    CODE_1WEEK_URL,
    CONV_1WEEK_URL,
    generate_synthetic_burst_trace,
    load_azure_mixed_trace,
)

__all__ = [
    "CODE_1WEEK_URL",
    "CONV_1WEEK_URL",
    "generate_synthetic_burst_trace",
    "load_azure_mixed_trace",
]
