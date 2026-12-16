"""KV-pressure and TTFT-SLO-aware admission and hybrid cloud burst spillover router."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from slo_llm_gateway.config import GatewaySettings
from slo_llm_gateway.models import (
    PriorityTier,
    RouteDecision,
    RoutingPolicy,
    VLLMRuntimeSnapshot,
)
from slo_llm_gateway.resilience.circuit_breaker import DecorrelatedJitterCircuitBreaker


class KVPressureSLORouter:
    """Routes requests across local vLLM and cloud burst APIs using real-time KV & prefill pressure.

    Combines scraped vLLM Prometheus metrics (`gpu_cache_usage_ratio`, `num_requests_waiting`)
    with atomic local accounting of `inflight_prefill_tokens` and `inflight_kv_tokens` so micro-bursts
    arriving between 250 ms scrape ticks cannot stampede the GPU into PagedAttention preemption.
    """

    def __init__(
        self,
        settings: GatewaySettings,
        local_breaker: DecorrelatedJitterCircuitBreaker | None = None,
    ) -> None:
        self.settings = settings
        self.local_breaker = local_breaker or DecorrelatedJitterCircuitBreaker(
            failure_threshold=settings.cb_failure_threshold,
            base_recovery_sec=settings.cb_recovery_base_sec,
            max_recovery_sec=settings.cb_recovery_max_sec,
        )
        self._inflight_requests: int = 0
        self._inflight_prefill_tokens: int = 0
        self._inflight_kv_tokens: int = 0
        # Online EWMA estimate of local vLLM prefill throughput (tokens/sec), initialized conservatively
        self._ewma_prefill_tps: float = 11500.0
        self._ewma_net_overhead_ms: float = 18.0

    @property
    def inflight_requests(self) -> int:
        return self._inflight_requests

    @property
    def inflight_prefill_tokens(self) -> int:
        return self._inflight_prefill_tokens

    @property
    def inflight_kv_tokens(self) -> int:
        return self._inflight_kv_tokens

    @property
    def ewma_prefill_tps(self) -> float:
        return self._ewma_prefill_tps

    def tier_ttft_slo_ms(self, tier: PriorityTier) -> float:
        if tier == "interactive":
            return self.settings.interactive_ttft_slo_ms
        if tier == "standard":
            return self.settings.standard_ttft_slo_ms
        return self.settings.batch_ttft_slo_ms

    @asynccontextmanager
    async def track_local_inflight(
        self,
        prompt_tokens: int,
        max_output_tokens: int,
    ) -> AsyncIterator[None]:
        """Track unscraped in-flight prefill & KV block reservation on local vLLM."""
        kv_reserve = prompt_tokens + min(max_output_tokens, 256)
        self._inflight_requests += 1
        self._inflight_prefill_tokens += prompt_tokens
        self._inflight_kv_tokens += kv_reserve
        try:
            yield
        finally:
            self._inflight_requests = max(0, self._inflight_requests - 1)
            self._inflight_prefill_tokens = max(0, self._inflight_prefill_tokens - prompt_tokens)
            self._inflight_kv_tokens = max(0, self._inflight_kv_tokens - kv_reserve)

    def mark_prefill_complete(self, prompt_tokens: int, observed_ttft_ms: float) -> None:
        """Release prefill-stage queue weight once first token arrives and update EWMA throughput."""
        if prompt_tokens >= 256 and observed_ttft_ms > self._ewma_net_overhead_ms + 5.0:
            measured_tps = prompt_tokens / ((observed_ttft_ms - self._ewma_net_overhead_ms) / 1000.0)
            clamped_tps = min(65000.0, max(1500.0, measured_tps))
            self._ewma_prefill_tps = 0.85 * self._ewma_prefill_tps + 0.15 * clamped_tps

    def effective_kv_occupancy(self, snapshot: VLLMRuntimeSnapshot, incoming_kv_tokens: int = 0) -> float:
        """Combine scraped vLLM KV usage with unscraped local delta bounded to [0, 1]."""
        cap = max(1024, self.settings.local_vllm_kv_capacity_tokens)
        # Estimate unscraped delta above what vLLM's running count likely already reflects
        unscraped_reqs = max(0, self._inflight_requests - (snapshot.num_requests_running + snapshot.num_requests_waiting))
        avg_inflight_kv = (self._inflight_kv_tokens / self._inflight_requests) if self._inflight_requests > 0 else 0.0
        unscraped_kv_ratio = (unscraped_reqs * avg_inflight_kv + incoming_kv_tokens) / cap
        return min(1.0, max(0.0, snapshot.gpu_cache_usage_ratio + unscraped_kv_ratio))

    def predict_local_ttft_ms(
        self,
        prompt_tokens: int,
        snapshot: VLLMRuntimeSnapshot,
    ) -> tuple[float, float]:
        """Predict local vLLM TTFT (ms) and effective KV ratio if admitted locally."""
        incoming_kv = prompt_tokens + 128
        eff_kv = self.effective_kv_occupancy(snapshot, incoming_kv_tokens=incoming_kv)

        # Queued prefill work = unscraped inflight prefill + waiting scheduler queue estimate
        queued_tokens = self._inflight_prefill_tokens + snapshot.num_requests_waiting * 640
        prefill_ms = ((queued_tokens + prompt_tokens) / max(self._ewma_prefill_tps, 1000.0)) * 1000.0

        # Non-linear PagedAttention preemption penalty above the KV knee
        knee = self.settings.kv_high_watermark
        kv_penalty_ms = 0.0
        if eff_kv > knee:
            excess = (eff_kv - knee) / max(1.0 - knee, 0.05)
            kv_penalty_ms = 260.0 * (excess * excess) + (650.0 if eff_kv >= 0.96 else 0.0)

        predicted_ms = self._ewma_net_overhead_ms + prefill_ms + kv_penalty_ms
        return round(predicted_ms, 2), round(eff_kv, 4)

    def decide(
        self,
        prompt_tokens: int,
        max_output_tokens: int,
        priority_tier: PriorityTier,
        snapshot: VLLMRuntimeSnapshot,
        policy_override: RoutingPolicy | None = None,
    ) -> RouteDecision:
        """Select `local_vllm` vs `cloud_burst` according to the active routing policy."""
        policy: RoutingPolicy = policy_override or self.settings.routing_policy
        slo_ms = self.tier_ttft_slo_ms(priority_tier)
        predicted_ttft_ms, eff_kv = self.predict_local_ttft_ms(prompt_tokens, snapshot)

        # 0. Hard failover when local vLLM is disabled, unhealthy, or circuit breaker is open
        if not self.settings.local_vllm_enabled or not snapshot.healthy or not self.local_breaker.allow_request():
            if policy == "local_only" and self.settings.local_vllm_enabled:
                # `local_only` benchmark arm stays pinned when enabled unless local backend is completely disabled
                pass
            else:
                return RouteDecision(
                    target="cloud_burst",
                    policy=policy,
                    reason="local_circuit_open_failover",
                    prompt_tokens=prompt_tokens,
                    max_output_tokens=max_output_tokens,
                    priority_tier=priority_tier,
                    ttft_slo_ms=slo_ms,
                    predicted_local_ttft_ms=predicted_ttft_ms,
                    effective_kv_ratio=eff_kv,
                    inflight_prefill_tokens=self._inflight_prefill_tokens,
                )

        # 1. Arm A: `local_only` (no cloud spillover)
        if policy == "local_only":
            return RouteDecision(
                target="local_vllm",
                policy=policy,
                reason="local_only_pinned",
                prompt_tokens=prompt_tokens,
                max_output_tokens=max_output_tokens,
                priority_tier=priority_tier,
                ttft_slo_ms=slo_ms,
                predicted_local_ttft_ms=predicted_ttft_ms,
                effective_kv_ratio=eff_kv,
                inflight_prefill_tokens=self._inflight_prefill_tokens,
            )

        # 2. Arm B: `queue_depth_spill` (token-blind KEDA / queue-count threshold)
        if policy == "queue_depth_spill":
            eff_waiting = snapshot.num_requests_waiting + max(
                0, self._inflight_requests - max(1, snapshot.num_requests_running)
            )
            if eff_waiting >= self.settings.queue_depth_spill_threshold:
                return RouteDecision(
                    target="cloud_burst",
                    policy=policy,
                    reason="queue_depth_threshold_spill",
                    prompt_tokens=prompt_tokens,
                    max_output_tokens=max_output_tokens,
                    priority_tier=priority_tier,
                    ttft_slo_ms=slo_ms,
                    predicted_local_ttft_ms=predicted_ttft_ms,
                    effective_kv_ratio=eff_kv,
                    inflight_prefill_tokens=self._inflight_prefill_tokens,
                )
            return RouteDecision(
                target="local_vllm",
                policy=policy,
                reason="queue_depth_below_threshold",
                prompt_tokens=prompt_tokens,
                max_output_tokens=max_output_tokens,
                priority_tier=priority_tier,
                ttft_slo_ms=slo_ms,
                predicted_local_ttft_ms=predicted_ttft_ms,
                effective_kv_ratio=eff_kv,
                inflight_prefill_tokens=self._inflight_prefill_tokens,
            )

        # 3. Arm C: `kv_slo_aware` (selective heavy-prefill spillover & interactive SLO protection)
        is_heavy_prefill = prompt_tokens >= self.settings.heavy_prefill_token_threshold
        is_medium_plus = prompt_tokens >= self.settings.medium_prefill_token_threshold

        # Rule 3a: High KV pressure OR active queueing -> spill heavy-prefill outliers (>= 2,048 tokens)
        # so short/medium interactive turns keep low TTFT on the sunk-cost local GPU
        if is_heavy_prefill and (
            eff_kv >= self.settings.kv_high_watermark
            or self._inflight_prefill_tokens >= self.settings.heavy_prefill_token_threshold
            or snapshot.num_requests_waiting >= 2
        ):
            return RouteDecision(
                target="cloud_burst",
                policy=policy,
                reason="kv_pressure_heavy_prefill_spill",
                prompt_tokens=prompt_tokens,
                max_output_tokens=max_output_tokens,
                priority_tier=priority_tier,
                ttft_slo_ms=slo_ms,
                predicted_local_ttft_ms=predicted_ttft_ms,
                effective_kv_ratio=eff_kv,
                inflight_prefill_tokens=self._inflight_prefill_tokens,
            )

        # Rule 3b: Critical KV watermark -> protect active decode batch from preemption thrashing
        if eff_kv >= self.settings.kv_critical_watermark and (is_medium_plus or priority_tier != "interactive"):
            return RouteDecision(
                target="cloud_burst",
                policy=policy,
                reason="critical_kv_protection_spill",
                prompt_tokens=prompt_tokens,
                max_output_tokens=max_output_tokens,
                priority_tier=priority_tier,
                ttft_slo_ms=slo_ms,
                predicted_local_ttft_ms=predicted_ttft_ms,
                effective_kv_ratio=eff_kv,
                inflight_prefill_tokens=self._inflight_prefill_tokens,
            )

        # Rule 3c: Interactive / Standard TTFT SLO breach projection -> spill before violating SLO
        if predicted_ttft_ms > slo_ms and (is_medium_plus or eff_kv >= self.settings.kv_high_watermark):
            return RouteDecision(
                target="cloud_burst",
                policy=policy,
                reason="predicted_ttft_breach_spill",
                prompt_tokens=prompt_tokens,
                max_output_tokens=max_output_tokens,
                priority_tier=priority_tier,
                ttft_slo_ms=slo_ms,
                predicted_local_ttft_ms=predicted_ttft_ms,
                effective_kv_ratio=eff_kv,
                inflight_prefill_tokens=self._inflight_prefill_tokens,
            )

        return RouteDecision(
            target="local_vllm",
            policy=policy,
            reason="local_slo_ok",
            prompt_tokens=prompt_tokens,
            max_output_tokens=max_output_tokens,
            priority_tier=priority_tier,
            ttft_slo_ms=slo_ms,
            predicted_local_ttft_ms=predicted_ttft_ms,
            effective_kv_ratio=eff_kv,
            inflight_prefill_tokens=self._inflight_prefill_tokens,
        )
