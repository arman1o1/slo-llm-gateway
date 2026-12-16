"""Unit tests for vLLM V0/V1 Prometheus scraping and KV-pressure SLO routing."""

from __future__ import annotations

import pytest

from slo_llm_gateway.config import GatewaySettings
from slo_llm_gateway.models import VLLMRuntimeSnapshot
from slo_llm_gateway.routing.metrics_scraper import parse_vllm_prometheus_text
from slo_llm_gateway.routing.router import KVPressureSLORouter


def test_parse_vllm_v0_and_v1_metrics_with_dcgm() -> None:
    raw = """
    # HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
    # TYPE vllm:kv_cache_usage_perc gauge
    vllm:kv_cache_usage_perc{model_name="Qwen/Qwen4-35B-A3B-FP8"} 0.845
    vllm:num_requests_running{model_name="Qwen/Qwen4-35B-A3B-FP8"} 14
    vllm:num_requests_waiting{model_name="Qwen/Qwen4-35B-A3B-FP8"} 3
    vllm:num_preemptions_total{model_name="Qwen/Qwen4-35B-A3B-FP8"} 9
    DCGM_FI_DEV_SM_ACTIVE{gpu="0"} 0.77
    DCGM_FI_DEV_DRAM_ACTIVE{gpu="0"} 0.64
    DCGM_FI_DEV_FB_USED{gpu="0"} 21450.5
    """
    snap = parse_vllm_prometheus_text(raw)
    assert snap.gpu_cache_usage_ratio == pytest.approx(0.845)
    assert snap.num_requests_running == 14
    assert snap.num_requests_waiting == 3
    assert snap.num_preemptions_total == 9
    assert snap.dcgm_sm_active_ratio == pytest.approx(0.77)
    assert snap.dcgm_dram_active_ratio == pytest.approx(0.64)
    assert snap.dcgm_fb_used_mib == pytest.approx(21450.5)


def test_kv_slo_router_spills_heavy_prefill_while_keeping_short_interactive_local() -> None:
    cfg = GatewaySettings(
        routing_policy="kv_slo_aware",
        kv_high_watermark=0.78,
        kv_critical_watermark=0.90,
        heavy_prefill_token_threshold=2048,
        local_vllm_kv_capacity_tokens=32768,
    )
    router = KVPressureSLORouter(cfg)
    high_kv_snap = VLLMRuntimeSnapshot(
        gpu_cache_usage_ratio=0.82,
        num_requests_running=12,
        num_requests_waiting=1,
    )

    heavy_decision = router.decide(
        prompt_tokens=6144,
        max_output_tokens=256,
        priority_tier="standard",
        snapshot=high_kv_snap,
    )
    assert heavy_decision.target == "cloud_burst"
    assert heavy_decision.reason == "kv_pressure_heavy_prefill_spill"

    short_decision = router.decide(
        prompt_tokens=220,
        max_output_tokens=128,
        priority_tier="interactive",
        snapshot=high_kv_snap,
    )
    assert short_decision.target == "local_vllm"
    assert short_decision.reason == "local_slo_ok"


@pytest.mark.asyncio
async def test_unscraped_inflight_prefill_prevents_stale_scrape_herd() -> None:
    cfg = GatewaySettings(
        routing_policy="kv_slo_aware",
        heavy_prefill_token_threshold=2048,
        local_vllm_kv_capacity_tokens=16384,
    )
    router = KVPressureSLORouter(cfg)
    # Stale scrape shows idle GPU (20% KV, 0 waiting)
    idle_snap = VLLMRuntimeSnapshot(
        gpu_cache_usage_ratio=0.20,
        num_requests_running=1,
        num_requests_waiting=0,
    )

    # First heavy prefill enters local vLLM cleanly
    first = router.decide(2400, 128, "standard", idle_snap)
    assert first.target == "local_vllm"

    async with router.track_local_inflight(2400, 128):
        # Second heavy arrival inside the same 250ms scrape tick sees inflight_prefill_tokens == 2400
        second = router.decide(3200, 128, "standard", idle_snap)
        assert second.target == "cloud_burst"
        assert second.reason == "kv_pressure_heavy_prefill_spill"

    # Once context exits, inflight prefill resets cleanly to zero
    assert router.inflight_prefill_tokens == 0
    assert router.inflight_requests == 0


def test_queue_depth_vs_local_only_and_breaker_failover() -> None:
    cfg = GatewaySettings(queue_depth_spill_threshold=4)
    router = KVPressureSLORouter(cfg)
    congested = VLLMRuntimeSnapshot(gpu_cache_usage_ratio=0.60, num_requests_running=8, num_requests_waiting=5)

    qd = router.decide(120, 64, "interactive", congested, policy_override="queue_depth_spill")
    assert qd.target == "cloud_burst"
    assert qd.reason == "queue_depth_threshold_spill"

    lo = router.decide(6000, 256, "standard", congested, policy_override="local_only")
    assert lo.target == "local_vllm"
    assert lo.reason == "local_only_pinned"

    for _ in range(cfg.cb_failure_threshold):
        router.local_breaker.record_failure()
    failover = router.decide(120, 64, "interactive", congested, policy_override="kv_slo_aware")
    assert failover.target == "cloud_burst"
    assert failover.reason == "local_circuit_open_failover"
