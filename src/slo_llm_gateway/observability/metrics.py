"""Prometheus metrics and OpenTelemetry span setup matched to KEDA and Grafana."""

from __future__ import annotations

from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from slo_llm_gateway.models import GatewayRoutingMetadata, VLLMRuntimeSnapshot

_OTEL_INITIALIZED = False


class GatewayMetricsRegistry:
    """Isolated Prometheus CollectorRegistry so multiple test apps never collide."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()

        self.ttft_seconds = Histogram(
            "gateway_ttft_seconds",
            "Time to first token in seconds across local vLLM and cloud burst routes.",
            labelnames=("route", "tier", "policy"),
            buckets=(0.05, 0.1, 0.2, 0.35, 0.55, 0.8, 1.2, 2.0, 3.5, 6.0, 12.0),
            registry=self.registry,
        )
        self.tpot_seconds = Histogram(
            "gateway_tpot_seconds",
            "Time per output token in seconds.",
            labelnames=("route", "tier"),
            buckets=(0.005, 0.01, 0.015, 0.025, 0.04, 0.06, 0.1, 0.2),
            registry=self.registry,
        )
        self.route_decisions_total = Counter(
            "gateway_route_decisions_total",
            "Admission and burst spillover decisions emitted by the gateway router.",
            labelnames=("route", "reason", "tier", "policy"),
            registry=self.registry,
        )
        self.slo_violations_total = Counter(
            "gateway_slo_violations_total",
            "Requests whose TTFT exceeded their priority tier SLO.",
            labelnames=("tier", "policy"),
            registry=self.registry,
        )
        self.quota_rejections_total = Counter(
            "gateway_quota_rejections_total",
            "Requests rejected by per-tenant RPM/TPM token buckets.",
            labelnames=("reason",),
            registry=self.registry,
        )
        self.inflight_prefill_tokens = Gauge(
            "gateway_inflight_prefill_tokens",
            "Currently in-flight prefill tokens dispatched to local vLLM.",
            registry=self.registry,
        )
        self.vllm_kv_cache_usage_ratio = Gauge(
            "gateway_vllm_kv_cache_usage_ratio",
            "Effective local vLLM KV-cache occupancy ratio (0.0 to 1.0).",
            registry=self.registry,
        )
        self.vllm_waiting_requests = Gauge(
            "gateway_vllm_waiting_requests",
            "Number of requests waiting in local vLLM scheduler queue.",
            registry=self.registry,
        )
        self.vllm_preemptions_total = Gauge(
            "gateway_vllm_preemptions_total",
            "Cumulative KV-block preemptions scraped from local vLLM.",
            registry=self.registry,
        )
        self.hybrid_cost_usd_total = Counter(
            "gateway_hybrid_cost_usd_total",
            "Cumulative estimated inference cost in USD partitioned by route.",
            labelnames=("route",),
            registry=self.registry,
        )

        # Forwarded / scraped NVIDIA DCGM telemetry gauges for unified Grafana view
        self.dcgm_sm_active = Gauge(
            "DCGM_FI_DEV_SM_ACTIVE",
            "Fraction of time at least one warp was active on an SM (0.0 to 1.0).",
            registry=self.registry,
        )
        self.dcgm_dram_active = Gauge(
            "DCGM_FI_DEV_DRAM_ACTIVE",
            "Fraction of cycles GPU memory interface was active sending/receiving data.",
            registry=self.registry,
        )
        self.dcgm_fb_used = Gauge(
            "DCGM_FI_DEV_FB_USED",
            "GPU framebuffer memory used in MiB.",
            registry=self.registry,
        )

    def record_completion(self, meta: GatewayRoutingMetadata) -> None:
        self.route_decisions_total.labels(
            route=meta.route_target,
            reason=meta.route_reason,
            tier=meta.priority_tier,
            policy=meta.policy,
        ).inc()
        self.ttft_seconds.labels(
            route=meta.route_target,
            tier=meta.priority_tier,
            policy=meta.policy,
        ).observe(max(0.0, meta.ttft_ms / 1000.0))
        self.tpot_seconds.labels(
            route=meta.route_target,
            tier=meta.priority_tier,
        ).observe(max(0.0, meta.tpot_ms / 1000.0))
        if not meta.slo_met:
            self.slo_violations_total.labels(
                tier=meta.priority_tier,
                policy=meta.policy,
            ).inc()
        if meta.estimated_cost_usd > 0.0:
            self.hybrid_cost_usd_total.labels(route=meta.route_target).inc(meta.estimated_cost_usd)
        self.vllm_kv_cache_usage_ratio.set(meta.effective_kv_ratio)

    def sync_vllm_snapshot(self, snap: VLLMRuntimeSnapshot, inflight_prefill: int, effective_kv: float) -> None:
        self.inflight_prefill_tokens.set(max(0, inflight_prefill))
        self.vllm_kv_cache_usage_ratio.set(min(1.0, max(0.0, effective_kv)))
        self.vllm_waiting_requests.set(snap.num_requests_waiting)
        self.vllm_preemptions_total.set(snap.num_preemptions_total)
        self.dcgm_sm_active.set(snap.dcgm_sm_active_ratio)
        self.dcgm_dram_active.set(snap.dcgm_dram_active_ratio)
        self.dcgm_fb_used.set(snap.dcgm_fb_used_mib)

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST


def configure_otel(app: FastAPI, service_name: str = "slo-llm-gateway") -> trace.Tracer:
    """Attach OpenTelemetry FastAPI ASGI instrumentation idempotently."""
    global _OTEL_INITIALIZED
    if not _OTEL_INITIALIZED:
        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        trace.set_tracer_provider(provider)
        _OTEL_INITIALIZED = True
    if not getattr(app.state, "_otel_instrumented", False):
        FastAPIInstrumentor.instrument_app(app)
        app.state._otel_instrumented = True
    return trace.get_tracer(service_name)
