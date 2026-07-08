import time

import numpy as np

from vecdb.parallel import (
    AutoregressiveGenerator,
    DiffusionGenerator,
    ParallelPipeline,
    Request,
)
from vecdb.parallel.generator import SimulatedWork


def test_autoregressive_depth_equals_tokens():
    ar = AutoregressiveGenerator(SimulatedWork(flops=1))
    res = ar.generate("ctx", 20)
    assert res.steps == 20
    assert len(res.tokens) == 20


def test_diffusion_depth_equals_iterations():
    df = DiffusionGenerator(iterations=4, work=SimulatedWork(flops=1))
    res = df.generate("ctx", 40)
    assert res.steps == 4  # independent of the 40 tokens produced
    assert len(res.tokens) == 40
    assert res.meta["speedup_vs_ar"] == 10.0


def test_generation_deterministic():
    df = DiffusionGenerator(iterations=3, work=SimulatedWork(flops=1))
    a = df.generate("same-context", 8).tokens
    b = df.generate("same-context", 8).tokens
    assert a == b


def test_diffusion_rejects_zero_iterations():
    try:
        DiffusionGenerator(iterations=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_pipeline_parallel_matches_sequential_output():
    work = SimulatedWork(flops=1)
    gen = DiffusionGenerator(iterations=3, work=work)
    pipe = ParallelPipeline(process_context=lambda q: f"ctx::{q}", generator=gen)
    reqs = [Request(f"query {i}", n_tokens=8) for i in range(10)]
    seq = pipe.run_sequential(reqs)
    par = pipe.run_parallel(reqs)
    # Same results, just produced with overlap.
    assert [r.tokens for r in seq.results] == [r.tokens for r in par.results]
    assert par.total_tokens == 80
    assert par.tokens_per_second > 0


def test_pipeline_overlap_speeds_up_heavy_stages():
    # Retrieval is IO/memory-bound (GIL-releasing); modelling it with a small
    # sleep lets Stage A and Stage B genuinely overlap, so the pipeline beats the
    # sequential baseline.
    gen = AutoregressiveGenerator(SimulatedWork(flops=1, latency_s=0.002))

    def slow_context(q: str) -> str:
        time.sleep(0.002)  # simulate retrieval IO
        return f"ctx::{q}"

    pipe = ParallelPipeline(process_context=slow_context, generator=gen)
    reqs = [Request(f"q{i}", n_tokens=2) for i in range(12)]
    seq = pipe.run_sequential(reqs)
    par = pipe.run_parallel(reqs)
    assert par.wall_seconds < seq.wall_seconds * 0.95
