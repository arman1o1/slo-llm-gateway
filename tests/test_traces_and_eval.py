"""Tests for trace generation, PagedAttention KV simulator, and `/api/replay` endpoint."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from slo_llm_gateway.api.app import create_app
from slo_llm_gateway.config import GatewaySettings
from slo_llm_gateway.eval.benchmark_50k import run_50k_trace_benchmark
from slo_llm_gateway.eval.paged_kv_simulator import simulate_trace_policy
from slo_llm_gateway.traces.azure_loader import generate_synthetic_burst_trace


def test_paged_kv_simulator_policy_ordering() -> None:
    trace = generate_synthetic_burst_trace(n=1200, seed=42)
    s_local = simulate_trace_policy(trace, "local_only")
    s_queue = simulate_trace_policy(trace, "queue_depth_spill")
    s_kv = simulate_trace_policy(trace, "kv_slo_aware")

    assert s_kv.slo_attainment_pct > s_queue.slo_attainment_pct
    assert s_kv.slo_attainment_pct > s_local.slo_attainment_pct
    assert s_kv.ttft_p99_ms < s_queue.ttft_p99_ms
    assert s_kv.kv_preemptions_total <= s_queue.kv_preemptions_total
    assert s_kv.cost_per_1m_tokens_usd < s_kv.pure_cloud_cost_per_1m_tokens_usd


def test_offline_benchmark_50k_runner_writes_valid_report(tmp_path: Path) -> None:
    out_file = tmp_path / "bench_report.json"
    report = run_50k_trace_benchmark(
        output_path=out_file,
        conv_limit=600,
        code_limit=600,
        offline=True,
    )
    assert out_file.is_file()
    assert set(report["policies"].keys()) == {"local_only", "queue_depth_spill", "kv_slo_aware"}


@pytest.mark.asyncio
async def test_api_replay_and_dashboard_routes() -> None:
    app = create_app(GatewaySettings(local_vllm_enabled=False, cloud_burst_provider="synthetic_burst"))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testgw") as client:
        home = await client.get("/")
        assert home.status_code == 200
        assert "SLO-Aware Hybrid LLM Inference Gateway" in home.text

        rep = await client.post(
            "/api/replay",
            json={"sample_size": 400, "speedup_factor": 2.5, "kv_capacity_tokens": 32768},
        )
        assert rep.status_code == 200
        payload = rep.json()
        assert payload["sample_size"] == 400
        assert payload["policies"]["kv_slo_aware"]["slo_attainment_pct"] >= payload["policies"]["local_only"]["slo_attainment_pct"]
