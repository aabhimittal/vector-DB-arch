"""Diffusion-style parallel generation overlapped with retrieval.

Run with:  python examples/parallel_generation_demo.py

Compares autoregressive vs. diffusion decoding (sequential step depth) and shows
the pipeline overlapping context-processing with generation. Generators are
simulated -- the point is the cost structure, not the text.
"""

import time

from vecdb.parallel import (
    AutoregressiveGenerator,
    DiffusionGenerator,
    ParallelPipeline,
    Request,
)
from vecdb.parallel.generator import SimulatedWork


def main():
    n_tokens, iterations = 48, 6
    work = SimulatedWork(flops=1, latency_s=0.001)

    ar = AutoregressiveGenerator(work)
    df = DiffusionGenerator(iterations=iterations, work=work)

    print("Single-request decoding depth:")
    print(f"  autoregressive : {ar.generate('ctx', n_tokens).steps} sequential steps "
          f"for {n_tokens} tokens")
    dr = df.generate("ctx", n_tokens)
    print(f"  diffusion      : {dr.steps} sequential steps for {n_tokens} tokens "
          f"({dr.meta['speedup_vs_ar']:.0f}x fewer steps)\n")

    def retrieve(q):
        time.sleep(0.005)  # simulate retrieval + context assembly
        return f"ctx::{q}"

    reqs = [Request(f"user query {i}", n_tokens=n_tokens) for i in range(16)]
    pipe = ParallelPipeline(retrieve, df)
    seq = pipe.run_sequential(reqs)
    par = pipe.run_parallel(reqs)

    print("Stream of 16 requests (diffusion decoder):")
    print(f"  sequential : {seq.tokens_per_second:,.0f} tok/s  "
          f"({seq.requests_per_second:.1f} req/s)")
    print(f"  pipelined  : {par.tokens_per_second:,.0f} tok/s  "
          f"({par.requests_per_second:.1f} req/s)  "
          f"[{par.tokens_per_second / seq.tokens_per_second:.2f}x from overlap]")


if __name__ == "__main__":
    main()
