"""Typed configuration for the SLO-aware hybrid LLM gateway."""

from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

RoutingPolicy = Literal["local_only", "queue_depth_spill", "kv_slo_aware"]
CloudProvider = Literal["gemini", "openai_compat", "synthetic_burst"]


class GatewaySettings(BaseSettings):
    """Runtime settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="SLO_GATEWAY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "SLO-Aware Hybrid LLM Inference Gateway"
    environment: str = "production"
    routing_policy: RoutingPolicy = "kv_slo_aware"

    # Self-hosted vLLM backend (production multi-GPU default: Qwen4 MoE; single-L4: Qwen3.5-4B)
    local_vllm_url: str = "http://127.0.0.1:8001"
    local_vllm_model: str = "Qwen/Qwen4-35B-A3B-FP8"
    local_speculative_draft_model: str = "Qwen/Qwen3.5-0.8B"
    local_vllm_enabled: bool = True
    emulate_local_vllm_on_gemini: bool = False

    # Cloud burst backend (latest official model IDs)
    cloud_burst_provider: CloudProvider = "gemini"
    cloud_burst_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("SLO_GATEWAY_GEMINI_API_KEY", "GEMINI_API_KEY"),
    )
    gemini_fast_model: str = "gemini-4-hydrogen"
    gemini_frontier_model: str = "gemini-4-neon"
    openai_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("SLO_GATEWAY_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    openai_burst_model: str = "gpt-6.2-sol"
    anthropic_burst_model: str = "claude-haiku-5-5"

    # Per-tier TTFT / TPOT SLO targets (milliseconds)
    interactive_ttft_slo_ms: float = 550.0
    standard_ttft_slo_ms: float = 1200.0
    batch_ttft_slo_ms: float = 3500.0
    tpot_slo_ms: float = 45.0

    # KV-cache occupancy & spillover control thresholds
    kv_high_watermark: float = 0.78
    kv_critical_watermark: float = 0.90
    heavy_prefill_token_threshold: int = 2048
    medium_prefill_token_threshold: int = 768
    queue_depth_spill_threshold: int = 8
    local_vllm_kv_capacity_tokens: int = 32768
    metrics_poll_interval_sec: float = 0.25

    # Blended serving cost economics (USD)
    local_gpu_hourly_usd: float = 0.85
    cloud_burst_input_per_1m_usd: float = 0.50
    cloud_burst_output_per_1m_usd: float = 1.50

    # Multi-tenant Redis token-bucket quotas
    redis_url: str = Field(
        default="",
        validation_alias=AliasChoices("SLO_GATEWAY_REDIS_URL", "REDIS_URL"),
    )
    tenant_rpm_limit: int = 240
    tenant_tpm_limit: int = 400000

    # Decorrelated-jitter half-open circuit breaker
    cb_failure_threshold: int = 4
    cb_recovery_base_sec: float = 2.0
    cb_recovery_max_sec: float = 30.0
    upstream_timeout_sec: float = 45.0
