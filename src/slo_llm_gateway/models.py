"""Shared Pydantic schemas for OpenAI-compatible gateway API, routing, and benchmarks."""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field

RoutingPolicy = Literal["local_only", "queue_depth_spill", "kv_slo_aware"]
PriorityTier = Literal["interactive", "standard", "batch"]
BackendTarget = Literal["local_vllm", "cloud_burst"]
WorkloadType = Literal["conv", "code"]


class ChatMessage(BaseModel):
    """Single OpenAI-compatible chat message."""

    role: Literal["system", "user", "assistant", "tool"] = "user"
    content: str


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible `/v1/chat/completions` request extended with SLO tier hints."""

    model: str = "Qwen/Qwen4-35B-A3B-FP8"
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int = Field(default=256, ge=1, le=16384)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    stream: bool = False
    priority_tier: PriorityTier = "interactive"
    tenant_id: str = "default"
    prompt_tokens_hint: int | None = Field(default=None, ge=1, le=262144)

    def estimate_prompt_tokens(self) -> int:
        """Return exact hint when replaying traces, or conservative ~3.8 chars/token estimate."""
        if self.prompt_tokens_hint is not None:
            return self.prompt_tokens_hint
        total_chars = sum(len(m.content) + 12 for m in self.messages)
        return max(8, int(round(total_chars / 3.8)))


class CompletionUsage(BaseModel):
    """Token accounting returned on completion responses."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionChoice(BaseModel):
    """Single choice in a chat completion response."""

    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class GatewayRoutingMetadata(BaseModel):
    """Gateway routing and latency telemetry attached to responses."""

    route_target: BackendTarget
    policy: RoutingPolicy
    route_reason: str
    served_model: str
    priority_tier: PriorityTier
    ttft_ms: float
    tpot_ms: float
    e2e_latency_ms: float
    ttft_slo_ms: float
    slo_met: bool
    predicted_local_ttft_ms: float
    effective_kv_ratio: float
    estimated_cost_usd: float


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible non-streaming chat completion payload with gateway metadata."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChoice]
    usage: CompletionUsage
    gateway_metadata: GatewayRoutingMetadata


class VLLMRuntimeSnapshot(BaseModel):
    """Live scraped vLLM Prometheus & NVIDIA DCGM runtime metrics."""

    gpu_cache_usage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    num_requests_running: int = Field(default=0, ge=0)
    num_requests_waiting: int = Field(default=0, ge=0)
    num_preemptions_total: int = Field(default=0, ge=0)
    dcgm_sm_active_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    dcgm_dram_active_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    dcgm_fb_used_mib: float = Field(default=0.0, ge=0.0)
    scraped_at_monotonic: float = Field(default_factory=time.monotonic)
    healthy: bool = True


class RouteDecision(BaseModel):
    """Admission and spillover routing decision produced prior to dispatch."""

    target: BackendTarget
    policy: RoutingPolicy
    reason: str
    prompt_tokens: int
    max_output_tokens: int
    priority_tier: PriorityTier
    ttft_slo_ms: float
    predicted_local_ttft_ms: float
    effective_kv_ratio: float
    inflight_prefill_tokens: int


class QuotaDecision(BaseModel):
    """Result of per-tenant RPM + TPM token-bucket evaluation."""

    allowed: bool
    remaining_requests: int
    remaining_tokens: int
    retry_after_sec: float = 0.0
    reason: str = "ok"


class TraceRequestRecord(BaseModel):
    """Normalized arrival from Azure LLM Inference Trace (`conv` + `code`)."""

    request_id: int
    arrival_offset_sec: float
    workload_type: WorkloadType
    priority_tier: PriorityTier
    context_tokens: int
    generated_tokens: int


class PolicyBenchmarkSummary(BaseModel):
    """Aggregated SLO, KV-cache preemption, latency, and cost metrics for a policy run."""

    policy: RoutingPolicy
    total_requests: int
    duration_sec: float
    offered_rps: float
    local_routed_pct: float
    cloud_spilled_pct: float
    cloud_spilled_token_pct: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    ttft_p99_ci95_ms: tuple[float, float]
    tpot_p50_ms: float
    tpot_p95_ms: float
    slo_attainment_pct: float
    interactive_slo_attainment_pct: float
    kv_preemptions_total: int
    peak_kv_usage_pct: float
    total_cost_usd: float
    cost_per_1m_tokens_usd: float
    pure_cloud_cost_per_1m_tokens_usd: float
    cost_savings_vs_cloud_pct: float
