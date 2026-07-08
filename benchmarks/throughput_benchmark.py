"""Throughput: autoregressive vs. diffusion decoding, sequential vs. pipelined.

Run with:  python benchmarks/throughput_benchmark.py

Two independent, compounding effects:
  1. Diffusion-style decoding cuts the *sequential step depth* from N tokens to K
     denoising iterations.
  2. Pipelining overlaps context-processing (retrieval) with generation.

Reports the modelled step depth and the measured wall-clock tokens/sec for each
combination. The generators are simulated (no trained weights); costs are modelled
with a small per-step load so the numbers reflect the architecture, not a model.
"""

from __future__ import annotations

import time

from vecdb.parallel import (
    AutoregressiveGenerator,
    DiffusionGenerator,
    ParallelPipeline,
    Request,
)
from vecdb.parallel.generator import SimulatedWork

N_TOKENS = 64
K_ITERS = 8
STEP_LATENCY = 0.001   # per generation step (IO-bound), seconds
RETRIEVAL_LATENCY = 0.006  # retrieval + rerank + context assembly, seconds


def context_stage(q: str) -> str:
    time.sleep(RETRIEVAL_LATENCY)  # simulate retrieval / context assembly
    return f"ctx::{q}"


def run(label: str, pipe: ParallelPipeline, requests, parallel: bool):
    report = pipe.run_parallel(requests) if parallel else pipe.run_sequential(requests)
    depth = requests[0].n_tokens if isinstance(pipe.generator, AutoregressiveGenerator) else pipe.generator.iterations
    print(f"{label:<34}{depth:>8}{report.tokens_per_second:>16,.0f}{report.requests_per_second:>14,.1f}")


def main() -> None:
    reqs = [Request(f"query {i}", n_tokens=N_TOKENS) for i in range(24)]
    work = SimulatedWork(flops=1, latency_s=STEP_LATENCY)
    ar = AutoregressiveGenerator(work)
    df = DiffusionGenerator(iterations=K_ITERS, work=work)

    print(f"tokens/request={N_TOKENS}, diffusion iterations={K_ITERS}, "
          f"gen step={STEP_LATENCY*1e3:.0f}ms, retrieval={RETRIEVAL_LATENCY*1e3:.0f}ms\n")
    print(f"{'configuration':<34}{'depth':>8}{'tokens/sec':>16}{'req/sec':>14}")
    print("-" * 72)
    run("autoregressive, sequential", ParallelPipeline(context_stage, ar), reqs, False)
    run("autoregressive, pipelined", ParallelPipeline(context_stage, ar), reqs, True)
    run("diffusion, sequential", ParallelPipeline(context_stage, df), reqs, False)
    run("diffusion, pipelined", ParallelPipeline(context_stage, df), reqs, True)
    print()
    print(f"Diffusion cuts sequential depth {N_TOKENS} -> {K_ITERS} "
          f"({N_TOKENS / K_ITERS:.0f}x fewer steps); pipelining overlaps retrieval "
          f"with generation on top.")


if __name__ == "__main__":
    main()
