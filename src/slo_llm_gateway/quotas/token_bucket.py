"""Atomic Redis Lua + graceful in-memory fallback dual token-bucket limiter (RPM + TPM)."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from redis.asyncio import Redis
from redis.exceptions import RedisError

from slo_llm_gateway.models import QuotaDecision

# Single atomic Lua script updating both request and token buckets in one Redis round-trip.
_DUAL_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local rpm_cap = tonumber(ARGV[1])
local tpm_cap = tonumber(ARGV[2])
local req_cost = tonumber(ARGV[3])
local tok_cost = tonumber(ARGV[4])
local now = tonumber(ARGV[5])

local rpm_rate = rpm_cap / 60.0
local tpm_rate = tpm_cap / 60.0

local data = redis.call('HMGET', key, 'req_tokens', 'tok_tokens', 'last_ts')
local req_tokens = tonumber(data[1])
local tok_tokens = tonumber(data[2])
local last_ts = tonumber(data[3])

if req_tokens == nil or tok_tokens == nil or last_ts == nil then
    req_tokens = rpm_cap
    tok_tokens = tpm_cap
    last_ts = now
else
    local elapsed = math.max(0.0, now - last_ts)
    req_tokens = math.min(rpm_cap, req_tokens + elapsed * rpm_rate)
    tok_tokens = math.min(tpm_cap, tok_tokens + elapsed * tpm_rate)
    last_ts = now
end

if req_tokens < req_cost then
    local wait_req = (req_cost - req_tokens) / math.max(rpm_rate, 0.001)
    redis.call('HMSET', key, 'req_tokens', req_tokens, 'tok_tokens', tok_tokens, 'last_ts', last_ts)
    redis.call('EXPIRE', key, 120)
    return {0, math.floor(req_tokens), math.floor(tok_tokens), tostring(wait_req), 'rpm_exceeded'}
end

if tok_tokens < tok_cost then
    local wait_tok = (tok_cost - tok_tokens) / math.max(tpm_rate, 0.001)
    redis.call('HMSET', key, 'req_tokens', req_tokens, 'tok_tokens', tok_tokens, 'last_ts', last_ts)
    redis.call('EXPIRE', key, 120)
    return {0, math.floor(req_tokens), math.floor(tok_tokens), tostring(wait_tok), 'tpm_exceeded'}
end

req_tokens = req_tokens - req_cost
tok_tokens = tok_tokens - tok_cost
redis.call('HMSET', key, 'req_tokens', req_tokens, 'tok_tokens', tok_tokens, 'last_ts', last_ts)
redis.call('EXPIRE', key, 120)
return {1, math.floor(req_tokens), math.floor(tok_tokens), '0.0', 'ok'}
"""


@dataclass
class _LocalBucket:
    req_tokens: float
    tok_tokens: float
    last_ts: float


class TenantTokenBucketLimiter:
    """Enforces per-tenant request-per-minute (RPM) and token-per-minute (TPM) quotas."""

    def __init__(
        self,
        rpm_limit: int = 240,
        tpm_limit: int = 400000,
        redis_url: str = "",
        key_prefix: str = "slo_gw:quota",
    ) -> None:
        self.rpm_limit = max(1, rpm_limit)
        self.tpm_limit = max(64, tpm_limit)
        self.key_prefix = key_prefix
        self._redis: Redis | None = None
        self._redis_down_until_monotonic: float = 0.0
        if redis_url.strip():
            self._redis = Redis.from_url(
                redis_url.strip(),
                decode_responses=True,
                socket_connect_timeout=2.5,
                socket_timeout=2.0,
                health_check_interval=30,
                retry_on_timeout=False,
            )
        self._local_buckets: dict[str, _LocalBucket] = {}
        self._lock = asyncio.Lock()

    @property
    def backend_mode(self) -> str:
        return "redis" if self._redis is not None else "memory"

    async def ping(self) -> bool:
        if self._redis is None:
            return True
        try:
            return bool(await self._redis.ping())
        except RedisError:
            return False

    async def close(self) -> None:
        if self._redis is not None:
            try:
                await self._redis.aclose()
            except RedisError:
                pass

    async def consume(self, tenant_id: str, estimated_tokens: int) -> QuotaDecision:
        """Consume 1 request and `estimated_tokens` from `tenant_id`'s dual bucket."""
        tok_cost = min(max(1, estimated_tokens), self.tpm_limit)
        if self._redis is not None and time.monotonic() >= self._redis_down_until_monotonic:
            try:
                key = f"{self.key_prefix}:{tenant_id}"
                res = await self._redis.eval(  # type: ignore[misc]
                    _DUAL_TOKEN_BUCKET_LUA,
                    1,
                    key,
                    self.rpm_limit,
                    self.tpm_limit,
                    1,
                    tok_cost,
                    time.time(),
                )
                return QuotaDecision(
                    allowed=bool(int(res[0])),
                    remaining_requests=max(0, int(res[1])),
                    remaining_tokens=max(0, int(res[2])),
                    retry_after_sec=round(max(0.0, float(res[3])), 3),
                    reason=str(res[4]),
                )
            except RedisError:
                # Cooldown unreachable Redis for 15s so hot-path requests never block on dead TCP SYNs
                self._redis_down_until_monotonic = time.monotonic() + 15.0

        return await self._consume_local(tenant_id, tok_cost)

    async def _consume_local(self, tenant_id: str, tok_cost: int) -> QuotaDecision:
        rpm_rate = self.rpm_limit / 60.0
        tpm_rate = self.tpm_limit / 60.0
        async with self._lock:
            now = time.monotonic()
            bucket = self._local_buckets.get(tenant_id)
            if bucket is None:
                bucket = _LocalBucket(
                    req_tokens=float(self.rpm_limit),
                    tok_tokens=float(self.tpm_limit),
                    last_ts=now,
                )
                self._local_buckets[tenant_id] = bucket
            else:
                elapsed = max(0.0, now - bucket.last_ts)
                bucket.req_tokens = min(float(self.rpm_limit), bucket.req_tokens + elapsed * rpm_rate)
                bucket.tok_tokens = min(float(self.tpm_limit), bucket.tok_tokens + elapsed * tpm_rate)
                bucket.last_ts = now

            if bucket.req_tokens < 1.0:
                wait_req = (1.0 - bucket.req_tokens) / max(rpm_rate, 1e-3)
                return QuotaDecision(
                    allowed=False,
                    remaining_requests=int(bucket.req_tokens),
                    remaining_tokens=int(bucket.tok_tokens),
                    retry_after_sec=round(wait_req, 3),
                    reason="rpm_exceeded",
                )
            if bucket.tok_tokens < float(tok_cost):
                wait_tok = (float(tok_cost) - bucket.tok_tokens) / max(tpm_rate, 1e-3)
                return QuotaDecision(
                    allowed=False,
                    remaining_requests=int(bucket.req_tokens),
                    remaining_tokens=int(bucket.tok_tokens),
                    retry_after_sec=round(wait_tok, 3),
                    reason="tpm_exceeded",
                )

            bucket.req_tokens -= 1.0
            bucket.tok_tokens -= float(tok_cost)
            return QuotaDecision(
                allowed=True,
                remaining_requests=int(bucket.req_tokens),
                remaining_tokens=int(bucket.tok_tokens),
                retry_after_sec=0.0,
                reason="ok",
            )
