"""Unit tests for dual RPM/TPM token-bucket quotas and decorrelated-jitter circuit breaker."""

from __future__ import annotations

import time

import pytest

from slo_llm_gateway.quotas.token_bucket import TenantTokenBucketLimiter
from slo_llm_gateway.resilience.circuit_breaker import DecorrelatedJitterCircuitBreaker


def test_circuit_breaker_open_half_open_and_recovery() -> None:
    cb = DecorrelatedJitterCircuitBreaker(
        failure_threshold=2,
        base_recovery_sec=0.05,
        max_recovery_sec=0.12,
        seed=7,
    )
    assert cb.state == "closed"
    assert cb.allow_request() is True

    cb.record_failure()
    assert cb.state == "closed"
    cb.record_failure()
    assert cb.state == "open"
    assert cb.allow_request() is False

    time.sleep(0.15)
    assert cb.state == "half_open"
    # Only a single probe is permitted while half-open
    assert cb.allow_request() is True
    assert cb.allow_request() is False

    cb.record_success()
    assert cb.state == "closed"
    assert cb.consecutive_failures == 0
    assert cb.allow_request() is True


@pytest.mark.asyncio
async def test_token_bucket_rpm_tpm_and_unreachable_redis_fallback() -> None:
    # Point at an unused localhost port to verify graceful RedisError degradation to in-memory bucket
    limiter = TenantTokenBucketLimiter(
        rpm_limit=3,
        tpm_limit=1000,
        redis_url="redis://127.0.0.1:6399/0",
    )
    try:
        q1 = await limiter.consume("tenant-alpha", 400)
        assert q1.allowed is True
        q2 = await limiter.consume("tenant-alpha", 400)
        assert q2.allowed is True

        # Third request exceeds remaining 200 TPM even though 1 RPM token remains
        q3 = await limiter.consume("tenant-alpha", 500)
        assert q3.allowed is False
        assert q3.reason == "tpm_exceeded"
        assert q3.retry_after_sec > 0.0

        # Separate tenant has an isolated full quota bucket
        other = await limiter.consume("tenant-beta", 800)
        assert other.allowed is True
    finally:
        await limiter.close()
