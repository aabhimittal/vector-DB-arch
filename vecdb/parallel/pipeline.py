"""Overlapping context-processing with token generation.

The throughput thesis: in a RAG serving loop, **context processing** (cache
lookup -> retrieval -> context assembly) and **token generation** are different
resources (retrieval is memory/IO-ish, generation is compute-ish).  Running them
as a two-stage pipeline lets request *N*'s generation overlap request *N+1*'s
retrieval, so a stream of requests is bounded by the *slower* stage rather than by
their sum.

:class:`ParallelPipeline` runs Stage A (a "process context" callable) and Stage B
(a :class:`~vecdb.parallel.generator.Generator`) on separate threads connected by a
queue, and :meth:`run_sequential` provides the no-overlap baseline for comparison.
Pair this with the diffusion decoder (small sequential depth) and both effects
compound.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .generator import GenerationResult, Generator

__all__ = ["Request", "PipelineReport", "ParallelPipeline"]


@dataclass
class Request:
    query: str
    n_tokens: int = 32


@dataclass
class PipelineReport:
    n_requests: int
    total_tokens: int
    wall_seconds: float
    results: list[GenerationResult] = field(default_factory=list)

    @property
    def tokens_per_second(self) -> float:
        return self.total_tokens / self.wall_seconds if self.wall_seconds else 0.0

    @property
    def requests_per_second(self) -> float:
        return self.n_requests / self.wall_seconds if self.wall_seconds else 0.0


class ParallelPipeline:
    def __init__(
        self,
        process_context: Callable[[str], str],
        generator: Generator,
        queue_size: int = 8,
    ) -> None:
        #: Stage A: maps a query to a context id (retrieval + assembly).
        self.process_context = process_context
        #: Stage B: turns a context id into tokens.
        self.generator = generator
        self.queue_size = queue_size

    def run_sequential(self, requests: list[Request]) -> PipelineReport:
        """Baseline: fully process each request before starting the next."""
        start = time.perf_counter()
        results: list[GenerationResult] = []
        for req in requests:
            ctx = self.process_context(req.query)
            results.append(self.generator.generate(ctx, req.n_tokens))
        wall = time.perf_counter() - start
        return PipelineReport(len(requests), sum(r.n_tokens for r in requests), wall, results)

    def run_parallel(self, requests: list[Request]) -> PipelineReport:
        """Two-stage pipeline: Stage A and Stage B run on separate threads."""
        q: queue.Queue = queue.Queue(maxsize=self.queue_size)
        results: list[GenerationResult] = [None] * len(requests)  # type: ignore
        start = time.perf_counter()

        def stage_a() -> None:
            for i, req in enumerate(requests):
                ctx = self.process_context(req.query)
                q.put((i, ctx, req.n_tokens))
            q.put(None)  # sentinel

        def stage_b() -> None:
            while True:
                item = q.get()
                if item is None:
                    break
                i, ctx, n = item
                results[i] = self.generator.generate(ctx, n)

        ta = threading.Thread(target=stage_a)
        tb = threading.Thread(target=stage_b)
        ta.start(); tb.start()
        ta.join(); tb.join()

        wall = time.perf_counter() - start
        return PipelineReport(len(requests), sum(r.n_tokens for r in requests), wall, results)
