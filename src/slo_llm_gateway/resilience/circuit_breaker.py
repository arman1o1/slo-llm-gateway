"""Half-open circuit breaker with AWS-style decorrelated jittered backoff."""

from __future__ import annotations

import random
import time
from typing import Literal

BreakerState = Literal["closed", "open", "half_open"]


class DecorrelatedJitterCircuitBreaker:
    """Prevents multi-replica gateway stampedes against recovering vLLM pods."""

    def __init__(
        self,
        failure_threshold: int = 4,
        base_recovery_sec: float = 2.0,
        max_recovery_sec: float = 30.0,
        seed: int | None = None,
    ) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.base_recovery_sec = max(0.05, base_recovery_sec)
        self.max_recovery_sec = max(self.base_recovery_sec, max_recovery_sec)
        self._rng = random.Random(seed)
        self._state: BreakerState = "closed"
        self._consecutive_failures: int = 0
        self._opened_until_monotonic: float = 0.0
        self._prev_sleep_sec: float = self.base_recovery_sec
        self._half_open_probe_inflight: bool = False

    @property
    def state(self) -> BreakerState:
        now = time.monotonic()
        if self._state == "open" and now >= self._opened_until_monotonic:
            return "half_open"
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def allow_request(self) -> bool:
        """Return True if a request (or single half-open probe) may proceed."""
        now = time.monotonic()
        if self._state == "closed":
            return True
        if self._state == "open":
            if now < self._opened_until_monotonic:
                return False
            self._state = "half_open"
            self._half_open_probe_inflight = False

        if self._state == "half_open":
            if not self._half_open_probe_inflight:
                self._half_open_probe_inflight = True
                return True
            return False
        return True

    def record_success(self) -> None:
        """Reset circuit breaker on a healthy upstream response."""
        self._state = "closed"
        self._consecutive_failures = 0
        self._prev_sleep_sec = self.base_recovery_sec
        self._half_open_probe_inflight = False

    def record_failure(self) -> None:
        """Increment failure counter and trip open with decorrelated jitter when breached."""
        self._consecutive_failures += 1
        self._half_open_probe_inflight = False
        if self._state == "half_open" or self._consecutive_failures >= self.failure_threshold:
            upper = max(self.base_recovery_sec, self._prev_sleep_sec * 3.0)
            sleep_sec = min(
                self.max_recovery_sec,
                self._rng.uniform(self.base_recovery_sec, upper),
            )
            self._prev_sleep_sec = sleep_sec
            self._opened_until_monotonic = time.monotonic() + sleep_sec
            self._state = "open"

    def snapshot(self) -> dict[str, object]:
        rem = max(0.0, self._opened_until_monotonic - time.monotonic()) if self._state == "open" else 0.0
        return {
            "state": self.state,
            "consecutive_failures": self._consecutive_failures,
            "retry_after_sec": round(rem, 3),
        }
