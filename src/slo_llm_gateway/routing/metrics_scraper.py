"""Fast parser and background poller for vLLM `/metrics` and NVIDIA DCGM gauges."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time

import httpx

from slo_llm_gateway.models import VLLMRuntimeSnapshot

# Matches standard Prometheus text exposition lines (with or without label sets).
_METRIC_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(?P<val>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
)


def parse_vllm_prometheus_text(raw_text: str) -> VLLMRuntimeSnapshot:
    """Parse both vLLM V0 (`gpu_cache_usage_perc`) and V1 (`kv_cache_usage_perc`) metrics.

    Note on vLLM internals: vLLM V1 renamed `vllm:gpu_cache_usage_perc` to `vllm:kv_cache_usage_perc`
    while keeping `0.0..1.0` ratio semantics despite the `_perc` suffix. Supporting both avoids
    silent zero-KV readings across engine upgrades.
    """
    kv_ratio = 0.0
    running = 0
    waiting = 0
    preemptions = 0
    sm_active = 0.0
    dram_active = 0.0
    fb_used = 0.0

    for line in raw_text.splitlines():
        line_s = line.strip()
        if not line_s or line_s.startswith("#"):
            continue
        m = _METRIC_LINE_RE.match(line_s)
        if not m:
            continue
        name = m.group("name")
        try:
            val = float(m.group("val"))
        except ValueError:
            continue

        if name in ("vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc"):
            # Guard against custom exporters emitting 0..100 instead of 0..1
            kv_ratio = max(kv_ratio, val / 100.0 if val > 1.0001 else max(0.0, val))
        elif name == "vllm:num_requests_running":
            running = max(running, int(round(val)))
        elif name == "vllm:num_requests_waiting":
            waiting = max(waiting, int(round(val)))
        elif name in ("vllm:num_preemptions_total", "vllm:num_preemptions"):
            preemptions = max(preemptions, int(round(val)))
        elif name == "DCGM_FI_DEV_SM_ACTIVE":
            sm_active = val / 100.0 if val > 1.0001 else max(0.0, val)
        elif name == "DCGM_FI_DEV_DRAM_ACTIVE":
            dram_active = val / 100.0 if val > 1.0001 else max(0.0, val)
        elif name == "DCGM_FI_DEV_FB_USED":
            fb_used = max(0.0, val)

    return VLLMRuntimeSnapshot(
        gpu_cache_usage_ratio=min(1.0, kv_ratio),
        num_requests_running=running,
        num_requests_waiting=waiting,
        num_preemptions_total=preemptions,
        dcgm_sm_active_ratio=min(1.0, sm_active),
        dcgm_dram_active_ratio=min(1.0, dram_active),
        dcgm_fb_used_mib=fb_used,
        scraped_at_monotonic=time.monotonic(),
        healthy=True,
    )


class VLLMMetricsPoller:
    """Polls local vLLM `/metrics` asynchronously without blocking request paths."""

    def __init__(
        self,
        vllm_base_url: str,
        poll_interval_sec: float = 0.25,
        enabled: bool = True,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.vllm_base_url = vllm_base_url.rstrip("/")
        self.poll_interval_sec = max(0.05, poll_interval_sec)
        self.enabled = enabled
        self._external_client = client is not None
        self._client = client
        self._latest = VLLMRuntimeSnapshot(healthy=enabled)
        self._task: asyncio.Task[None] | None = None

    @property
    def latest(self) -> VLLMRuntimeSnapshot:
        return self._latest

    def inject_snapshot(self, snapshot: VLLMRuntimeSnapshot) -> None:
        """Allow deterministic injection during unit tests and trace replays."""
        self._latest = snapshot

    async def scrape_once(self) -> VLLMRuntimeSnapshot:
        if not self.enabled:
            self._latest = VLLMRuntimeSnapshot(healthy=False, scraped_at_monotonic=time.monotonic())
            return self._latest
        client = self._client or httpx.AsyncClient(timeout=2.0)
        try:
            resp = await client.get(f"{self.vllm_base_url}/metrics")
            resp.raise_for_status()
            self._latest = parse_vllm_prometheus_text(resp.text)
        except httpx.HTTPError:
            self._latest = self._latest.model_copy(
                update={"healthy": False, "scraped_at_monotonic": time.monotonic()}
            )
        finally:
            if self._client is None:
                await client.aclose()
        return self._latest

    async def start(self) -> None:
        if not self.enabled or self._task is not None:
            return
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=2.0)
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    async def _loop(self) -> None:
        while True:
            await self.scrape_once()
            await asyncio.sleep(self.poll_interval_sec)
