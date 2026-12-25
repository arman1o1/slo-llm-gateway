# SLO-Aware Hybrid LLM Inference Gateway (`slo-llm-gateway`)

[![CI & SLO Regression Gate](https://github.com/arman1o1/slo-llm-gateway/actions/workflows/ci-slo-gate.yml/badge.svg)](https://github.com/arman1o1/slo-llm-gateway/actions/workflows/ci-slo-gate.yml)

**Live Cloud Run Control Plane (`asia-south1` Mumbai + Upstash TLS Redis):** https://slo-llm-gateway-368792318038.asia-south1.run.app

Production OpenAI-compatible inference gateway and Kubernetes/KEDA serving control plane that prevents **PagedAttention KV-cache preemption thrashing** and **head-of-line prefill stalls** under bursty, fat-tailed LLM traffic.

Routes live streaming `/v1/chat/completions` traffic across self-hosted **`vLLM`** (`Qwen/Qwen4-35B-A3B-FP8` on multi-GPU Kubernetes; verified live on single-GPU `vLLM` with `Qwen/Qwen3-4B-Instruct-2507`) and managed cloud burst tiers (`gemini-4-hydrogen` / `gemini-4-neon`, `gpt-6.2-sol`, `claude-haiku-5-5`), backed by atomic **Redis Lua dual token-bucket (`RPM` + `TPM`) quotas**, **decorrelated-jitter half-open circuit breakers**, **OpenTelemetry** spans, and **Prometheus + Grafana + NVIDIA DCGM** observability.

---

## Why Queue-Count Autoscaling Breaks on `vLLM`

Standard horizontal pod autoscalers and naive spillover routers trigger on **request queue depth** (`num_requests_waiting >= K`). Under real production traffic (such as the **May 2024 Azure LLM Inference Trace**), conversational turns (`128-800` tokens) collide with fat-tailed coding/document prefills (`2,048-16,384` tokens):

1. **Equal queue weight, 25x unequal KV & prefill cost:** A single `6,400`-token prompt occupies `400` 16-token PagedAttention KV blocks and monopolizes chunked-prefill compute, whereas a `256`-token chat turn needs `16` blocks.
2. **Token-blind spillover wastes cloud budget while still thrashing the GPU:** Queue-depth spillover admits early multi-thousand-token requests onto the GPU until the queue fills, then spills cheap `200`-token chat turns to paid cloud APIs while the local GPU hits `98-100%` KV occupancy and stalls active decode batches.
3. **Stale-scrape thundering herds:** Micro-bursts arriving inside a `250 ms` Prometheus scrape interval see stale `0 waiting` metrics and stampede the `vLLM` scheduler simultaneously.

### How `kv_slo_aware` Solves It

- **Dual-source KV & prefill accounting:** Combines background asynchronous scraping of `vLLM` `/metrics` (`vllm:kv_cache_usage_perc` and legacy V0 `vllm:gpu_cache_usage_perc`, `vllm:num_requests_waiting`, `vllm:num_preemptions_total`) with atomic local tracking of unscraped `inflight_prefill_tokens` and `inflight_kv_tokens`.
- **Online EWMA TTFT projection:** Continuously updates local `vLLM` prefill throughput (`tokens/sec`) from observed first-token latencies and projects marginal TTFT against per-tier SLO budgets (`interactive`: `550 ms`, `standard`: `1,200 ms`, `batch`: `3,500 ms`).
- **Selective heavy-prefill spillover:** Pins high-volume short/medium interactive traffic onto the sunk-cost local `vLLM` GPU while selectively spilling heavy-prefill KV outliers (`>= 2,048` tokens) to the cloud burst tier once effective KV occupancy crosses the high-water mark (`78%`) or projected TTFT breaches tier SLO.

---

## Verified Empirical Results

### 1. `50,000`-Request May 2024 Azure Production LLM Trace (`conv_1week` + `code_1week`)

Replayed `25,000` consecutive conversational arrivals + `25,000` consecutive coding arrivals (`50,000` timestamped production requests, `118.45` offered req/s across a KEDA-scaled `vLLM` pool, 200-resample nonparametric `95%` bootstrap CIs on `p99` TTFT; artifact: [`results/azure_50k_trace_benchmark.json`](results/azure_50k_trace_benchmark.json)):

| Routing Policy | Local / Spilled Req % | Spilled Token % | p50 TTFT | p95 TTFT | p99 TTFT (95% CI) | Overall SLO % (Interactive %) | KV Preemptions (Peak KV %) | Hybrid `$/1M` Tok (vs. Pure Cloud) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `local_only` | `100.0%` / `0.0%` | `0.0%` | `36,356.8 ms` | `73,293.0 ms` | `83,009.6 ms` (`[82,535.8, 84,881.1]`) | `2.17%` (`1.30%`) | `1,380` (`100.0%`) | `$0.0260` (`-95.1%`) |
| `queue_depth_spill` | `84.2%` / `15.8%` | `15.7%` | `892.4 ms` | `2,503.1 ms` | `3,227.5 ms` (`[3,184.1, 3,262.3]`) | `59.48%` (`39.91%`) | `1,009` (`100.0%`) | `$0.1055` (`-80.3%`) |
| **`kv_slo_aware`** | **`90.1%` / `9.9%`** | **`19.2%`** | **`292.0 ms`** | **`843.7 ms`** | **`1,135.7 ms` (`[1,118.6, 1,147.0]`)** | **`99.48%` (`98.59%`)** | **`0` (`90.9%`)** | **`$0.1226` (`-77.1%`)** |

**Key takeaway:** `kv_slo_aware` spills **fewer requests** than `queue_depth_spill` (`9.93%` vs. `15.79%`) while concentrating spillover on KV-heavy prompts (`19.24%` of tokens), eliminating all `1,009` remaining KV-block preemptions, cutting `p99` TTFT by **`2.84x`** (`1,135.7 ms` vs. `3,227.5 ms`), raising interactive SLO attainment from **`39.91%` to `98.59%`**, and cutting serving cost by **`77.05%`** relative to pure cloud inference (`$0.1226` vs. `$0.5342` per `1M` tokens).

### 2. Live Paired GPU Benchmark on Real `vLLM` PagedAttention (`NVIDIA Tesla T4`, `15,360 MiB` VRAM)

Executed `360` live end-to-end SSE streaming requests (`120` real May 2024 Azure `conv` + `code` burst arrivals per policy) through the FastAPI ASGI gateway against a real `vLLM` engine serving `Qwen/Qwen3-4B-Instruct-2507` (`--enable-chunked-prefill`, `--num-gpu-blocks-override 320` = `5,120`-token PagedAttention KV pool; artifact: [`results/gpu_vllm_live_benchmark.json`](results/gpu_vllm_live_benchmark.json)):

| Routing Policy | Local / Spilled Req % | Spilled Token % | p50 TTFT | p95 TTFT | p99 TTFT | p95 TPOT | SLO Attainment % | Scraped Peak GPU KV % | Mean GPU SM Util % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `local_only` | `100.0%` / `0.0%` | `0.0%` | `45,033.5 ms` | `45,143.5 ms` | `45,163.3 ms` | `1,216.2 ms` | `0.00%` | `95.61%` | `99.37%` |
| `queue_depth_spill` | `24.2%` / `75.8%` | `76.6%` | `315.8 ms` | `18,382.5 ms` | `22,247.8 ms` | `1,517.5 ms` | `75.83%` | `98.75%` | `98.92%` |
| **`kv_slo_aware`** | **`38.3%` / `61.7%`** | **`87.8%`** | **`335.1 ms`** | **`1,140.0 ms`** | **`1,593.1 ms`** | **`96.4 ms`** | **`87.50%`** | **`21.94%`** | **`74.89%`** |

**Key takeaway:** Under severe single-GPU overload (`2.02` offered req/s with `3,400`-token `code` bursts on a `994.1` prefill-tok/s Turing T4), `kv_slo_aware` served **`1.59x` more requests locally** than `queue_depth_spill` (`38.33%` vs. `24.17%`) while spilling `87.78%` of heavy token volume, cutting real `vLLM` peak KV occupancy from **`98.75%` to `21.94%`**, `p95` TTFT by **`16.1x`** (`1,140.0 ms` vs. `18,382.5 ms`), and `p95` TPOT by **`15.7x`** (`96.4 ms` vs. `1,517.5 ms`).

---

## Architecture & Repository Layout

```text
slo-llm-gateway/
|-- src/slo_llm_gateway/
|   |-- api/                  # FastAPI SSE gateway (/v1/chat/completions, /metrics, /api/state, /api/replay) + control-plane UI
|   |-- routing/              # vLLM V0/V1 + DCGM Prometheus scraper & KVPressureSLORouter (stale-scrape herd protection)
|   |-- backends/             # True SSE streaming clients for local vLLM & cloud burst (Gemini 4 / OpenAI-compatible)
|   |-- quotas/               # Atomic single-RTT Redis Lua dual token bucket (RPM + TPM) with 15s fast-fail memory fallback
|   |-- resilience/           # AWS-style decorrelated-jitter half-open circuit breaker
|   |-- observability/        # Isolated Prometheus CollectorRegistry (KEDA + DCGM metrics) & OpenTelemetry ASGI tracing
|   |-- traces/               # HTTP 206 Range loader for May 2024 Azure LLM Inference Trace (conv_1week + code_1week)
|   `-- eval/                 # Heap-based PagedAttention discrete-event simulator & 50k-request CI regression gate
|-- charts/slo-llm-gateway/   # Production Helm v2 chart (Gateway, GPU vLLM + speculative draft, KEDA ScaledObject, PDB, ServiceMonitor)
|-- monitoring/               # Prometheus scrape config, multi-burn-rate TTFT SLO alerts, and 9-panel Grafana + DCGM dashboard JSON
|-- scripts/                  # Live single-GPU vLLM + FastAPI paired Azure burst benchmark harness
`-- results/                  # Verified 50k Azure trace & live Tesla T4 GPU vLLM JSON benchmark artifacts
```

---

## Quickstart

### Local Development & Test Suite (`uv`)

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest -v

# Start the OpenAI-compatible gateway and interactive control-plane UI on http://127.0.0.1:8080
uv run slo-gateway serve --port 8080

# Run the 50,000-request May 2024 Azure LLM Inference Trace SLO benchmark
uv run slo-gateway benchmark-50k --conv-limit 25000 --code-limit 25000 --output results/azure_50k_trace_benchmark.json
```

### OpenAI-Compatible Streaming Request

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "x-tenant-id: team-search" \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B-FP8",
    "priority_tier": "interactive",
    "stream": true,
    "messages": [{"role": "user", "content": "Explain chunked prefill head-of-line blocking in vLLM."}]
  }'
```

### Kubernetes Deployment (`Helm` + `KEDA`)

```bash
helm lint charts/slo-llm-gateway
helm upgrade --install slo-gw charts/slo-llm-gateway \
  --namespace llm-serving --create-namespace \
  --set vllm.model="Qwen/Qwen4-35B-A3B-FP8" \
  --set vllm.speculativeDecoding.draftModel="Qwen/Qwen3.5-0.8B" \
  --set keda.enabled=true
```
