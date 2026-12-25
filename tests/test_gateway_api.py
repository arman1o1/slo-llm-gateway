"""Integration tests for FastAPI SSE streaming, Prometheus metrics, and rate limiting."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from slo_llm_gateway.api.app import create_app
from slo_llm_gateway.config import GatewaySettings


@pytest.mark.asyncio
async def test_gateway_sse_streaming_non_streaming_and_prometheus_metrics() -> None:
    cfg = GatewaySettings(
        local_vllm_url="http://vllm.local:8001",
        local_vllm_model="Qwen/Qwen4-35B-A3B-FP8",
        cloud_burst_provider="synthetic_burst",
        tenant_rpm_limit=20,
        tenant_tpm_limit=100000,
    )

    sse_body = (
        'data: {"id":"1","model":"Qwen/Qwen4-35B-A3B-FP8","choices":[{"delta":{"content":"PagedAttention "}}]}\n\n'
        'data: {"id":"1","model":"Qwen/Qwen4-35B-A3B-FP8","choices":[{"delta":{"content":"isolates blocks."}}]}\n\n'
        "data: [DONE]\n\n"
    )

    with respx.mock(assert_all_called=False) as router_mock:
        router_mock.post("http://vllm.local:8001/v1/chat/completions").mock(
            return_value=httpx.Response(200, text=sse_body, headers={"content-type": "text/event-stream"})
        )
        router_mock.get("http://vllm.local:8001/metrics").mock(
            return_value=httpx.Response(200, text="vllm:kv_cache_usage_perc 0.35\nvllm:num_requests_waiting 0\n")
        )

        mock_upstream_client = httpx.AsyncClient()
        gateway_app = create_app(settings=cfg, http_client=mock_upstream_client)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway_app),
            base_url="http://testgateway",
        ) as client:
            health = await client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            favicon = await client.get("/favicon.ico")
            assert favicon.status_code == 200
            assert favicon.headers["content-type"].startswith("image/svg+xml")
            assert "<svg" in favicon.text

            dashboard = await client.get("/")
            assert dashboard.status_code == 200
            assert "data:image/svg+xml,%3Csvg" in dashboard.text

            # 1. Short interactive non-streaming request -> local_vllm
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "Hello vLLM"}],
                    "max_tokens": 64,
                    "stream": False,
                    "priority_tier": "interactive",
                    "prompt_tokens_hint": 180,
                },
            )
            assert r1.status_code == 200
            assert r1.headers["x-gateway-route"] == "local_vllm"
            body1 = r1.json()
            assert "PagedAttention isolates blocks." in body1["choices"][0]["message"]["content"]
            assert body1["gateway_metadata"]["route_target"] == "local_vllm"

            # 2. Inject high KV pressure (86%) and send heavy 5,000-token prefill via SSE stream -> cloud_burst
            inj = await client.post(
                "/api/vllm-state",
                json={"gpu_cache_usage_ratio": 0.86, "num_requests_running": 16, "num_requests_waiting": 3},
            )
            assert inj.status_code == 200

            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "Analyze large repository diff"}],
                    "max_tokens": 128,
                    "stream": True,
                    "priority_tier": "standard",
                    "prompt_tokens_hint": 5000,
                },
            )
            assert r2.status_code == 200
            assert r2.headers["x-gateway-route"] == "cloud_burst"
            assert r2.headers["x-gateway-reason"] == "kv_pressure_heavy_prefill_spill"
            frames = [
                line[5:].strip()
                for line in r2.text.splitlines()
                if line.strip().startswith("data:") and line[5:].strip() != "[DONE]"
            ]
            parsed_frames = [json.loads(f) for f in frames]
            assert parsed_frames[0]["gateway_decision"]["target"] == "cloud_burst"
            assert parsed_frames[-1]["gateway_metadata"]["route_target"] == "cloud_burst"

            # 3. Verify Prometheus /metrics exports exact KEDA and Grafana metrics
            prom = await client.get("/metrics")
            assert prom.status_code == 200
            assert "gateway_ttft_seconds_bucket" in prom.text
            assert "gateway_route_decisions_total" in prom.text
            assert "gateway_vllm_kv_cache_usage_ratio" in prom.text
            assert "DCGM_FI_DEV_SM_ACTIVE" in prom.text

        await mock_upstream_client.aclose()


@pytest.mark.asyncio
async def test_gateway_returns_429_with_retry_after_when_rpm_exhausted() -> None:
    cfg = GatewaySettings(
        local_vllm_enabled=False,
        cloud_burst_provider="synthetic_burst",
        tenant_rpm_limit=1,
        tenant_tpm_limit=50000,
    )
    gateway_app = create_app(settings=cfg)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=gateway_app),
        base_url="http://testgateway",
    ) as client:
        ok_resp = await client.post(
            "/v1/chat/completions",
            headers={"x-tenant-id": "strict-tenant"},
            json={"messages": [{"role": "user", "content": "First turn"}], "max_tokens": 16},
        )
        assert ok_resp.status_code == 200

        blocked = await client.post(
            "/v1/chat/completions",
            headers={"x-tenant-id": "strict-tenant"},
            json={"messages": [{"role": "user", "content": "Immediate second turn"}], "max_tokens": 16},
        )
        assert blocked.status_code == 429
        assert int(blocked.headers["Retry-After"]) >= 1
        assert blocked.json()["error"]["code"] == "rpm_exceeded"
