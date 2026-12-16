"""HTTP Range loader for the 2024 Azure LLM Inference Trace (`conv` + `code`)."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np

from slo_llm_gateway.models import PriorityTier, TraceRequestRecord, WorkloadType

logger = logging.getLogger(__name__)

CONV_1WEEK_URL = (
    "https://github.com/Azure/AzurePublicDataset/releases/download/"
    "dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv"
)
CODE_1WEEK_URL = (
    "https://github.com/Azure/AzurePublicDataset/releases/download/"
    "dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv"
)

CONV_RANGE_BYTES = "bytes=0-4500000"
CODE_RANGE_BYTES = "bytes=0-2500000"

_DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"


def classify_priority_tier(workload_type: WorkloadType, context_tokens: int) -> PriorityTier:
    """Assign SLO priority tier from workload stream and prompt context length."""
    if workload_type == "conv":
        return "interactive" if context_tokens <= 1024 else "standard"
    return "standard" if context_tokens <= 4096 else "batch"


def _parse_trace_rows(
    csv_text: str,
    limit: int,
    workload_type: WorkloadType,
    speedup_factor: float,
) -> list[tuple[float, WorkloadType, PriorityTier, int, int]]:
    """Parse up to `limit` CSV rows and normalize timestamps relative to stream `t0 = 0.0`."""
    if limit <= 0:
        return []

    parsed: list[tuple[float, WorkloadType, PriorityTier, int, int]] = []
    t0: float | None = None

    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("TIMESTAMP"):
            continue
        parts = line.split(",")
        if len(parts) < 3:
            continue
        try:
            ts = datetime.fromisoformat(parts[0].strip()).timestamp()
            ctx_tokens = max(1, int(parts[1].strip()))
            gen_tokens = max(1, int(parts[2].strip()))
        except ValueError:
            continue

        if t0 is None:
            t0 = ts
        offset_sec = max(0.0, ts - t0) / speedup_factor
        tier = classify_priority_tier(workload_type, ctx_tokens)
        parsed.append((offset_sec, workload_type, tier, ctx_tokens, gen_tokens))
        if len(parsed) >= limit:
            break

    return parsed


def _stream_range_csv(
    client: httpx.Client,
    url: str,
    range_header: str,
    cache_file: Path,
    required_rows: int,
) -> str:
    """Read cached CSV slice or stream an HTTP Range slice from GitHub Releases."""
    if cache_file.is_file():
        cached_text = cache_file.read_text(encoding="utf-8")
        # Header plus at least `required_rows` complete lines.
        if cached_text.count("\n") >= required_rows:
            return cached_text

    chunks: list[bytes] = []
    with client.stream("GET", url, headers={"Range": range_header}) as response:
        if response.status_code >= 500:
            raise httpx.HTTPStatusError(
                f"Upstream transient {response.status_code} from {url}",
                request=response.request,
                response=response,
            )
        response.raise_for_status()
        status_code = response.status_code
        for chunk in response.iter_bytes(chunk_size=65536):
            if chunk:
                chunks.append(chunk)

    raw_text = b"".join(chunks).decode("utf-8", errors="replace").replace("\r\n", "\n")
    if status_code == 206 and not raw_text.endswith("\n") and "\n" in raw_text:
        raw_text = raw_text.rsplit("\n", 1)[0] + "\n"

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_bytes(raw_text.encode("utf-8"))
    return raw_text


def generate_synthetic_burst_trace(
    n: int = 2000,
    seed: int = 42,
) -> list[TraceRequestRecord]:
    """Generate a fat-tailed lognormal + Markov/Hawkes burst trace for offline tests.

    Used only when `offline=True` in airgapped unit tests or as an automatic
    fallback if GitHub Releases returns a transient 5xx error.
    """
    if n <= 0:
        return []

    rng = np.random.default_rng(seed)

    # Two-state Markov-modulated Hawkes arrival intensity calibrated to single-L4 stress:
    # steady baseline (~1.95 req/s) punctuated by self-exciting code+conv burst waves (~12 req/s).
    in_burst = False
    hawkes_excitation = 0.0
    t_now = 0.0
    records: list[TraceRequestRecord] = []

    for idx in range(n):
        if not in_burst:
            if rng.random() < 0.018:
                in_burst = True
                hawkes_excitation = float(rng.uniform(6.0, 9.5))
        else:
            if rng.random() < 0.095:
                in_burst = False

        base_rate = 7.8 if in_burst else 1.95
        rate = base_rate + hawkes_excitation
        if idx > 0:
            dt = float(rng.exponential(1.0 / max(rate, 0.25)))
            t_now += dt
            hawkes_excitation *= float(np.exp(-1.6 * dt))
            if in_burst:
                hawkes_excitation = min(11.5, hawkes_excitation + 0.90)

        # During bursts, fat-tailed repository-level `code` prompts arrive more frequently.
        code_prob = 0.54 if in_burst else 0.36
        workload_type: WorkloadType = "code" if rng.random() < code_prob else "conv"

        if workload_type == "conv":
            ctx = int(np.clip(rng.lognormal(mean=6.55, sigma=0.88), 32, 8192))
            gen = int(np.clip(rng.lognormal(mean=4.05, sigma=0.90), 8, 1200))
        else:
            if in_burst and rng.random() < 0.42:
                # Heavy multi-file context prompts (4k-11k tokens) that hold 250-700 KV blocks.
                ctx = int(np.clip(rng.lognormal(mean=8.75, sigma=0.32), 4097, 11264))
                gen = int(np.clip(rng.lognormal(mean=4.35, sigma=0.75), 24, 1024))
            else:
                ctx = int(np.clip(rng.lognormal(mean=7.30, sigma=0.82), 64, 8192))
                gen = int(np.clip(rng.lognormal(mean=3.45, sigma=0.88), 8, 800))

        tier = classify_priority_tier(workload_type, ctx)
        records.append(
            TraceRequestRecord(
                request_id=idx,
                arrival_offset_sec=round(t_now, 6),
                workload_type=workload_type,
                priority_tier=tier,
                context_tokens=ctx,
                generated_tokens=gen,
            )
        )

    return records


def _scaled_synthetic_fallback(
    total_count: int,
    speedup_factor: float,
    seed: int = 42,
) -> list[TraceRequestRecord]:
    """Generate synthetic trace scaled consistently when `speedup_factor != 2.5`."""
    synthetic = generate_synthetic_burst_trace(n=total_count, seed=seed)
    if abs(speedup_factor - 2.5) < 1e-9:
        return synthetic
    scale = 2.5 / speedup_factor
    return [
        rec.model_copy(update={"arrival_offset_sec": round(rec.arrival_offset_sec * scale, 6)})
        for rec in synthetic
    ]


def load_azure_mixed_trace(
    conv_limit: int = 25000,
    code_limit: int = 25000,
    cache_dir: Path | None = None,
    speedup_factor: float = 2.5,
    offline: bool = False,
) -> list[TraceRequestRecord]:
    """Load, normalize, classify, and merge Azure `conv` + `code` inference traces."""
    if speedup_factor <= 0:
        raise ValueError("speedup_factor must be positive")
    if conv_limit < 0 or code_limit < 0:
        raise ValueError("conv_limit and code_limit must be non-negative")

    total_target = conv_limit + code_limit
    if total_target == 0:
        return []

    if offline:
        return _scaled_synthetic_fallback(total_target, speedup_factor=speedup_factor)

    resolved_cache_dir = cache_dir if cache_dir is not None else _DEFAULT_CACHE_DIR
    conv_cache = resolved_cache_dir / "AzureLLMInferenceTrace_conv_1week_slice.csv"
    code_cache = resolved_cache_dir / "AzureLLMInferenceTrace_code_1week_slice.csv"

    try:
        with httpx.Client(follow_redirects=True, timeout=30.0) as client:
            conv_rows: list[tuple[float, WorkloadType, PriorityTier, int, int]] = []
            code_rows: list[tuple[float, WorkloadType, PriorityTier, int, int]] = []

            if conv_limit > 0:
                conv_csv = _stream_range_csv(
                    client=client,
                    url=CONV_1WEEK_URL,
                    range_header=CONV_RANGE_BYTES,
                    cache_file=conv_cache,
                    required_rows=conv_limit,
                )
                conv_rows = _parse_trace_rows(conv_csv, conv_limit, "conv", speedup_factor)

            if code_limit > 0:
                code_csv = _stream_range_csv(
                    client=client,
                    url=CODE_1WEEK_URL,
                    range_header=CODE_RANGE_BYTES,
                    cache_file=code_cache,
                    required_rows=code_limit,
                )
                code_rows = _parse_trace_rows(code_csv, code_limit, "code", speedup_factor)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code >= 500:
            logger.warning(
                "GitHub Releases returned transient %d; falling back to synthetic burst trace.",
                exc.response.status_code,
            )
            return _scaled_synthetic_fallback(total_target, speedup_factor=speedup_factor)
        raise
    except (httpx.TimeoutException, httpx.NetworkError) as exc:
        logger.warning(
            "Transient network error streaming Azure trace (%s); falling back to synthetic trace.",
            exc,
        )
        return _scaled_synthetic_fallback(total_target, speedup_factor=speedup_factor)

    merged = conv_rows + code_rows
    merged.sort(key=lambda item: item[0])

    return [
        TraceRequestRecord(
            request_id=idx,
            arrival_offset_sec=offset_sec,
            workload_type=wtype,
            priority_tier=tier,
            context_tokens=ctx,
            generated_tokens=gen,
        )
        for idx, (offset_sec, wtype, tier, ctx, gen) in enumerate(merged)
    ]
