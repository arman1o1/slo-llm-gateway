"""Command-line entry points for serving and 50k-trace SLO regression gating."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(prog="slo-gateway", description="SLO-Aware Hybrid LLM Gateway CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    serve_p = sub.add_parser("serve", help="Start the FastAPI gateway server")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8080)

    bench_p = sub.add_parser("benchmark-50k", help="Run the 3-policy Azure trace SLO benchmark gate")
    bench_p.add_argument("--conv-limit", type=int, default=25000)
    bench_p.add_argument("--code-limit", type=int, default=25000)
    bench_p.add_argument("--speedup", type=float, default=2.5)
    bench_p.add_argument("--calibration", type=Path, default=None)
    bench_p.add_argument("--offline", action="store_true", help="Use deterministic burst trace without network")
    bench_p.add_argument("--output", type=Path, default=Path("results/azure_50k_trace_benchmark.json"))

    args = parser.parse_args()
    if args.cmd == "serve":
        uvicorn.run("slo_llm_gateway.api.app:app", host=args.host, port=args.port, reload=False)
    elif args.cmd == "benchmark-50k":
        from slo_llm_gateway.eval.benchmark_50k import run_50k_trace_benchmark

        report = run_50k_trace_benchmark(
            output_path=args.output,
            calibration_path=args.calibration,
            conv_limit=args.conv_limit,
            code_limit=args.code_limit,
            speedup_factor=args.speedup,
            offline=args.offline,
        )
        print(json.dumps(report["policies"], indent=2))


if __name__ == "__main__":
    main()
