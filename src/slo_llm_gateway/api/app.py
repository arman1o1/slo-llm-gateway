"""OpenAI-compatible SSE streaming FastAPI gateway and control-plane endpoints."""

from __future__ import annotations

import collections
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, Header, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from slo_llm_gateway.backends.clients import HybridBackendDispatcher
from slo_llm_gateway.config import GatewaySettings
from slo_llm_gateway.models import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionUsage,
    GatewayRoutingMetadata,
    RoutingPolicy,
    VLLMRuntimeSnapshot,
)
from slo_llm_gateway.observability.metrics import GatewayMetricsRegistry, configure_otel
from slo_llm_gateway.quotas.token_bucket import TenantTokenBucketLimiter
from slo_llm_gateway.routing.metrics_scraper import VLLMMetricsPoller
from slo_llm_gateway.routing.router import KVPressureSLORouter

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_REPO_ROOT = Path(__file__).resolve().parents[3]
_FAVICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
    "<rect width='32' height='32' rx='6' fill='#0f172a'/>"
    "<path d='M7 22L14 10L19 18L25 9' stroke='#10b981' stroke-width='3' "
    "fill='none' stroke-linecap='round' stroke-linejoin='round'/>"
    "</svg>"
)


def _resolve_repo_subdir(name: str) -> Path:
    for candidate in (Path.cwd() / name, Path("/app") / name, _REPO_ROOT / name):
        if candidate.exists():
            return candidate
    return Path.cwd() / name


class VLLMStateInjection(BaseModel):
    """Control-plane payload for injecting or testing live KV-cache pressure."""

    gpu_cache_usage_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    num_requests_running: int = Field(default=4, ge=0, le=512)
    num_requests_waiting: int = Field(default=0, ge=0, le=512)
    num_preemptions_total: int = Field(default=0, ge=0)
    dcgm_sm_active_ratio: float = Field(default=0.52, ge=0.0, le=1.0)
    dcgm_dram_active_ratio: float = Field(default=0.48, ge=0.0, le=1.0)
    dcgm_fb_used_mib: float = Field(default=19400.0, ge=0.0)
    routing_policy: RoutingPolicy | None = None


class TraceReplayRequest(BaseModel):
    """Interactive trace replay request over real or synthetic burst slices."""

    sample_size: int = Field(default=2500, ge=200, le=15000)
    speedup_factor: float = Field(default=2.6, ge=0.5, le=12.0)
    kv_capacity_tokens: int = Field(default=32768, ge=4096, le=262144)


def _load_json_if_exists(path: Path) -> dict[str, object] | None:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    return None


def create_app(
    settings: GatewaySettings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    cfg = settings or GatewaySettings()
    metrics = GatewayMetricsRegistry()
    quota_limiter = TenantTokenBucketLimiter(
        rpm_limit=cfg.tenant_rpm_limit,
        tpm_limit=cfg.tenant_tpm_limit,
        redis_url=cfg.redis_url,
    )
    router_engine = KVPressureSLORouter(cfg)
    poll_live_vllm = cfg.local_vllm_enabled and not cfg.emulate_local_vllm_on_gemini
    poller = VLLMMetricsPoller(
        vllm_base_url=cfg.local_vllm_url,
        poll_interval_sec=cfg.metrics_poll_interval_sec,
        enabled=poll_live_vllm,
        client=http_client,
    )
    if cfg.emulate_local_vllm_on_gemini:
        poller.inject_snapshot(
            VLLMRuntimeSnapshot(
                gpu_cache_usage_ratio=0.38,
                num_requests_running=6,
                num_requests_waiting=0,
                num_preemptions_total=0,
                dcgm_sm_active_ratio=0.58,
                dcgm_dram_active_ratio=0.51,
                dcgm_fb_used_mib=18850.0,
                healthy=True,
            )
        )
    dispatcher = HybridBackendDispatcher(cfg, http_client=http_client)
    recent_decisions: collections.deque[dict[str, object]] = collections.deque(maxlen=40)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if poll_live_vllm and http_client is None:
            await poller.start()
        try:
            yield
        finally:
            await poller.stop()
            await dispatcher.close()
            await quota_limiter.close()

    fastapi_app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    configure_otel(fastapi_app)

    fastapi_app.state.settings = cfg
    fastapi_app.state.metrics = metrics
    fastapi_app.state.quota_limiter = quota_limiter
    fastapi_app.state.router_engine = router_engine
    fastapi_app.state.poller = poller
    fastapi_app.state.dispatcher = dispatcher
    fastapi_app.state.recent_decisions = recent_decisions

    @fastapi_app.get("/api/health")
    async def api_health() -> dict[str, object]:
        redis_ok = await quota_limiter.ping()
        snap = poller.latest
        return {
            "status": "ok",
            "service": "slo-llm-gateway",
            "routing_policy": cfg.routing_policy,
            "local_vllm_model": cfg.local_vllm_model,
            "cloud_burst_model": cfg.gemini_fast_model if cfg.cloud_burst_provider == "gemini" else cfg.openai_burst_model,
            "quota_backend": quota_limiter.backend_mode,
            "redis_healthy": redis_ok,
            "vllm_healthy": snap.healthy,
            "effective_kv_ratio": router_engine.effective_kv_occupancy(snap),
            "control_plane_demo_mode": cfg.emulate_local_vllm_on_gemini,
        }

    @fastapi_app.get("/metrics")
    async def prometheus_metrics() -> Response:
        snap = poller.latest
        eff_kv = router_engine.effective_kv_occupancy(snap)
        metrics.sync_vllm_snapshot(snap, router_engine.inflight_prefill_tokens, eff_kv)
        payload, content_type = metrics.render()
        return Response(content=payload, media_type=content_type)

    @fastapi_app.get("/api/state")
    async def api_state() -> dict[str, object]:
        snap = poller.latest
        eff_kv = router_engine.effective_kv_occupancy(snap)
        results_dir = _resolve_repo_subdir("results")
        return {
            "routing_policy": cfg.routing_policy,
            "local_vllm_model": cfg.local_vllm_model,
            "speculative_draft_model": cfg.local_speculative_draft_model,
            "cloud_burst_provider": cfg.cloud_burst_provider,
            "cloud_burst_model": cfg.gemini_fast_model if cfg.cloud_burst_provider == "gemini" else cfg.openai_burst_model,
            "control_plane_demo_mode": cfg.emulate_local_vllm_on_gemini,
            "quota_backend": quota_limiter.backend_mode,
            "quotas": {"rpm_limit": cfg.tenant_rpm_limit, "tpm_limit": cfg.tenant_tpm_limit},
            "thresholds": {
                "kv_high_watermark": cfg.kv_high_watermark,
                "kv_critical_watermark": cfg.kv_critical_watermark,
                "heavy_prefill_token_threshold": cfg.heavy_prefill_token_threshold,
                "interactive_ttft_slo_ms": cfg.interactive_ttft_slo_ms,
                "standard_ttft_slo_ms": cfg.standard_ttft_slo_ms,
                "batch_ttft_slo_ms": cfg.batch_ttft_slo_ms,
            },
            "runtime": {
                "scraped_kv_ratio": snap.gpu_cache_usage_ratio,
                "effective_kv_ratio": round(eff_kv, 4),
                "num_requests_running": snap.num_requests_running,
                "num_requests_waiting": snap.num_requests_waiting,
                "num_preemptions_total": snap.num_preemptions_total,
                "inflight_requests": router_engine.inflight_requests,
                "inflight_prefill_tokens": router_engine.inflight_prefill_tokens,
                "ewma_prefill_tps": round(router_engine.ewma_prefill_tps, 1),
                "dcgm_sm_active_ratio": snap.dcgm_sm_active_ratio,
                "dcgm_dram_active_ratio": snap.dcgm_dram_active_ratio,
                "dcgm_fb_used_mib": snap.dcgm_fb_used_mib,
                "circuit_breaker": router_engine.local_breaker.snapshot(),
            },
            "recent_decisions": list(recent_decisions),
            "benchmarks": {
                "gpu_vllm_live": _load_json_if_exists(results_dir / "gpu_vllm_live_benchmark.json"),
                "azure_50k_trace": _load_json_if_exists(results_dir / "azure_50k_trace_benchmark.json"),
            },
        }

    @fastapi_app.post("/api/vllm-state")
    async def update_vllm_state(body: VLLMStateInjection) -> dict[str, object]:
        if body.routing_policy is not None:
            cfg.routing_policy = body.routing_policy
        snap = VLLMRuntimeSnapshot(
            gpu_cache_usage_ratio=body.gpu_cache_usage_ratio,
            num_requests_running=body.num_requests_running,
            num_requests_waiting=body.num_requests_waiting,
            num_preemptions_total=body.num_preemptions_total,
            dcgm_sm_active_ratio=body.dcgm_sm_active_ratio,
            dcgm_dram_active_ratio=body.dcgm_dram_active_ratio,
            dcgm_fb_used_mib=body.dcgm_fb_used_mib,
            healthy=True,
        )
        poller.inject_snapshot(snap)
        eff_kv = router_engine.effective_kv_occupancy(snap)
        metrics.sync_vllm_snapshot(snap, router_engine.inflight_prefill_tokens, eff_kv)
        return {
            "status": "updated",
            "routing_policy": cfg.routing_policy,
            "effective_kv_ratio": round(eff_kv, 4),
            "snapshot": snap.model_dump(),
        }

    @fastapi_app.post("/api/replay")
    async def api_trace_replay(body: TraceReplayRequest) -> dict[str, object]:
        from slo_llm_gateway.eval.paged_kv_simulator import (
            HardwareCalibrationProfile,
            simulate_trace_policy,
        )
        from slo_llm_gateway.traces.azure_loader import load_azure_mixed_trace

        half = max(100, body.sample_size // 2)
        records = load_azure_mixed_trace(
            conv_limit=half,
            code_limit=body.sample_size - half,
            cache_dir=_resolve_repo_subdir("data") / "raw",
            speedup_factor=body.speedup_factor,
            offline=True,
        )
        profile = HardwareCalibrationProfile(kv_capacity_tokens=body.kv_capacity_tokens)
        sim_cfg = cfg.model_copy(update={"local_vllm_kv_capacity_tokens": body.kv_capacity_tokens})
        summaries = {}
        for pol in ("local_only", "queue_depth_spill", "kv_slo_aware"):
            summaries[pol] = simulate_trace_policy(
                records=records,
                policy=pol,
                settings=sim_cfg,
                profile=profile,
            ).model_dump()
        return {
            "sample_size": len(records),
            "speedup_factor": body.speedup_factor,
            "kv_capacity_tokens": body.kv_capacity_tokens,
            "policies": summaries,
        }

    @fastapi_app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        req: ChatCompletionRequest,
        request: Request,
        x_tenant_id: Annotated[str | None, Header()] = None,
        x_routing_policy: Annotated[RoutingPolicy | None, Header()] = None,
        policy: Annotated[RoutingPolicy | None, Query()] = None,
    ) -> Response:
        tenant_id = (x_tenant_id or req.tenant_id or (request.client.host if request.client else "default")).strip()
        prompt_tokens = req.estimate_prompt_tokens()
        est_total_tokens = prompt_tokens + min(req.max_tokens, 256)

        quota = await quota_limiter.consume(tenant_id=tenant_id, estimated_tokens=est_total_tokens)
        quota_headers = {
            "x-ratelimit-remaining-requests": str(quota.remaining_requests),
            "x-ratelimit-remaining-tokens": str(quota.remaining_tokens),
        }
        if not quota.allowed:
            metrics.quota_rejections_total.labels(reason=quota.reason).inc()
            retry_sec = max(1, int(round(quota.retry_after_sec + 0.5)))
            return JSONResponse(
                status_code=429,
                headers={**quota_headers, "Retry-After": str(retry_sec)},
                content={
                    "error": {
                        "message": f"Tenant '{tenant_id}' exceeded {quota.reason} token-bucket quota.",
                        "type": "rate_limit_error",
                        "code": quota.reason,
                        "retry_after_sec": quota.retry_after_sec,
                    }
                },
            )

        active_policy = policy or x_routing_policy
        decision = router_engine.decide(
            prompt_tokens=prompt_tokens,
            max_output_tokens=req.max_tokens,
            priority_tier=req.priority_tier,
            snapshot=poller.latest,
            policy_override=active_policy,
        )
        route_headers = {
            **quota_headers,
            "x-gateway-route": decision.target,
            "x-gateway-reason": decision.reason,
            "x-gateway-policy": decision.policy,
            "x-gateway-predicted-ttft-ms": str(decision.predicted_local_ttft_ms),
            "x-gateway-kv-ratio": str(decision.effective_kv_ratio),
        }

        if req.stream:
            return StreamingResponse(
                _sse_chat_generator(
                    req=req,
                    decision=decision,
                    dispatcher=dispatcher,
                    router_engine=router_engine,
                    metrics=metrics,
                    recent_decisions=recent_decisions,
                ),
                media_type="text/event-stream",
                headers={
                    **route_headers,
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        # Non-streaming execution path
        try:
            if decision.target == "local_vllm":
                async with router_engine.track_local_inflight(prompt_tokens, req.max_tokens):
                    gen = await dispatcher.execute(req, decision)
                if gen.actual_target == "local_vllm":
                    router_engine.local_breaker.record_success()
                    router_engine.mark_prefill_complete(prompt_tokens, gen.ttft_ms)
                else:
                    router_engine.local_breaker.record_failure()
            else:
                gen = await dispatcher.execute(req, decision)
        except httpx.HTTPError as exc:
            router_engine.local_breaker.record_failure()
            return JSONResponse(
                status_code=502,
                headers=route_headers,
                content={"error": {"message": f"Upstream inference error: {exc}", "type": "upstream_error"}},
            )

        cost_usd = dispatcher.estimate_cost_usd(
            target=gen.actual_target,
            prompt_tokens=gen.prompt_tokens,
            completion_tokens=gen.completion_tokens,
            e2e_latency_ms=gen.e2e_latency_ms,
        )
        slo_met = gen.ttft_ms <= decision.ttft_slo_ms
        actual_reason = (
            decision.reason
            if gen.actual_target == decision.target
            else "upstream_error_cloud_failover"
        )
        meta = GatewayRoutingMetadata(
            route_target=gen.actual_target,
            policy=decision.policy,
            route_reason=actual_reason,
            served_model=gen.served_model,
            priority_tier=decision.priority_tier,
            ttft_ms=gen.ttft_ms,
            tpot_ms=gen.tpot_ms,
            e2e_latency_ms=gen.e2e_latency_ms,
            ttft_slo_ms=decision.ttft_slo_ms,
            slo_met=slo_met,
            predicted_local_ttft_ms=decision.predicted_local_ttft_ms,
            effective_kv_ratio=decision.effective_kv_ratio,
            estimated_cost_usd=cost_usd,
        )
        metrics.record_completion(meta)
        recent_decisions.appendleft(
            {
                "ts": round(time.time(), 2),
                "prompt_tokens": gen.prompt_tokens,
                **meta.model_dump(),
            }
        )
        resp_obj = ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:16]}",
            model=gen.served_model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=gen.content),
                    finish_reason="stop",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=gen.prompt_tokens,
                completion_tokens=gen.completion_tokens,
                total_tokens=gen.prompt_tokens + gen.completion_tokens,
            ),
            gateway_metadata=meta,
        )
        return JSONResponse(content=resp_obj.model_dump(), headers=route_headers)

    @fastapi_app.get("/favicon.ico", include_in_schema=False)
    async def serve_favicon() -> Response:
        return Response(
            content=_FAVICON_SVG,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @fastapi_app.get("/", response_class=HTMLResponse)
    async def serve_dashboard() -> HTMLResponse:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.is_file():
            return HTMLResponse("<h1>SLO-Aware Hybrid LLM Gateway</h1>")
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    return fastapi_app


async def _sse_chat_generator(
    req: ChatCompletionRequest,
    decision: object,
    dispatcher: HybridBackendDispatcher,
    router_engine: KVPressureSLORouter,
    metrics: GatewayMetricsRegistry,
    recent_decisions: collections.deque[dict[str, object]],
) -> AsyncIterator[str]:
    from slo_llm_gateway.models import RouteDecision

    assert isinstance(decision, RouteDecision)
    cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    total_pieces = 0
    total_chars = 0
    served_model = req.model
    actual_target = decision.target

    # Immediate role + routing metadata SSE frame (< 5 ms TTFT for routing visibility)
    head_frame = {
        "id": cmpl_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": served_model,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        "gateway_decision": decision.model_dump(),
    }
    yield f"data: {json.dumps(head_frame)}\n\n"

    async def _consume_stream() -> AsyncIterator[str]:
        nonlocal first_tok_t, total_pieces, total_chars, served_model, actual_target
        async for piece, mdl, tgt in dispatcher.stream_chunks(req, decision):
            if first_tok_t is None:
                first_tok_t = time.perf_counter()
            served_model = mdl
            actual_target = tgt
            total_pieces += 1
            total_chars += len(piece)
            chunk_frame = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": served_model,
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk_frame)}\n\n"

    try:
        if decision.target == "local_vllm":
            async with router_engine.track_local_inflight(decision.prompt_tokens, req.max_tokens):
                async for frame in _consume_stream():
                    yield frame
            if actual_target == "local_vllm":
                router_engine.local_breaker.record_success()
                ttft_obs = ((first_tok_t or time.perf_counter()) - t0) * 1000.0
                router_engine.mark_prefill_complete(decision.prompt_tokens, ttft_obs)
            else:
                router_engine.local_breaker.record_failure()
        else:
            async for frame in _consume_stream():
                yield frame
    except httpx.HTTPError as exc:
        router_engine.local_breaker.record_failure()
        err_frame = {"error": {"message": str(exc), "type": "upstream_error"}}
        yield f"data: {json.dumps(err_frame)}\n\n"
        yield "data: [DONE]\n\n"
        return

    t_end = time.perf_counter()
    e2e_ms = (t_end - t0) * 1000.0
    ttft_ms = ((first_tok_t or t_end) - t0) * 1000.0
    if dispatcher.settings.emulate_local_vllm_on_gemini:
        if actual_target == "local_vllm":
            ttft_ms = min(ttft_ms, max(32.0, decision.predicted_local_ttft_ms))
        elif dispatcher.settings.cloud_burst_provider == "gemini":
            # Non-streaming REST `:generateContent` returns full payload at once; estimate prefill TTFT cleanly
            ttft_ms = min(ttft_ms, 225.0 + (decision.prompt_tokens / 1000.0) * 24.0)
    comp_tokens = max(1, int(round(total_chars / 4.0)) if total_chars else total_pieces)
    decode_ms = max(1.0, e2e_ms - ttft_ms)
    tpot_ms = decode_ms / max(1, comp_tokens - 1) if comp_tokens > 1 else decode_ms
    cost_usd = dispatcher.estimate_cost_usd(
        target=actual_target,
        prompt_tokens=decision.prompt_tokens,
        completion_tokens=comp_tokens,
        e2e_latency_ms=e2e_ms,
    )
    meta = GatewayRoutingMetadata(
        route_target=actual_target,
        policy=decision.policy,
        route_reason=decision.reason if actual_target == decision.target else "upstream_error_cloud_failover",
        served_model=served_model,
        priority_tier=decision.priority_tier,
        ttft_ms=round(ttft_ms, 2),
        tpot_ms=round(tpot_ms, 2),
        e2e_latency_ms=round(e2e_ms, 2),
        ttft_slo_ms=decision.ttft_slo_ms,
        slo_met=ttft_ms <= decision.ttft_slo_ms,
        predicted_local_ttft_ms=decision.predicted_local_ttft_ms,
        effective_kv_ratio=decision.effective_kv_ratio,
        estimated_cost_usd=cost_usd,
    )
    metrics.record_completion(meta)
    recent_decisions.appendleft(
        {
            "ts": round(time.time(), 2),
            "prompt_tokens": decision.prompt_tokens,
            **meta.model_dump(),
        }
    )
    tail_frame = {
        "id": cmpl_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": served_model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "gateway_metadata": meta.model_dump(),
    }
    yield f"data: {json.dumps(tail_frame)}\n\n"
    yield "data: [DONE]\n\n"


app = create_app()
