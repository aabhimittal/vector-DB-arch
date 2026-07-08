"""Autoregressive vs. diffusion-style (block-parallel) generation.

This is the Nemotron / text-diffusion throughput idea in miniature.

* An **autoregressive** decoder emits tokens one at a time: token ``i`` depends on
  tokens ``0..i-1``, so producing ``N`` tokens has a *sequential depth* of ``N``
  model steps.

* A **diffusion** decoder starts from ``N`` masked positions and *refines them all
  in parallel* over ``K`` denoising iterations (``K << N``).  Every position is
  updated at every iteration, so the sequential depth is only ``K`` -- the whole
  block of ``N`` tokens is produced with ``K`` steps instead of ``N``.

Because latency is driven by sequential depth (each step must wait for the last),
the diffusion decoder's modelled speedup is ``N / K``.  Output text here is
placeholder tokens; the point is the *cost structure*, which is what lets a
context-processing stage and a generation stage run concurrently (see
:mod:`vecdb.parallel.pipeline`).
"""

from __future__ import annotations

from .generator import GenerationResult, Generator, _token

__all__ = ["AutoregressiveGenerator", "DiffusionGenerator"]


class AutoregressiveGenerator(Generator):
    """One token per sequential step: depth == n_tokens."""

    def generate(self, context_id: str, n_tokens: int) -> GenerationResult:
        tokens: list[str] = []
        for i in range(n_tokens):
            self.work.step(i)  # each step waits for the previous one
            tokens.append(_token(context_id, i))
        return GenerationResult(tokens, steps=n_tokens, context_id=context_id,
                                meta={"mode": "autoregressive"})


class DiffusionGenerator(Generator):
    """A block of n_tokens refined over ``iterations`` parallel steps: depth == iterations."""

    def __init__(self, iterations: int = 4, work=None) -> None:
        super().__init__(work)
        if iterations < 1:
            raise ValueError("iterations must be >= 1")
        self.iterations = iterations

    def generate(self, context_id: str, n_tokens: int) -> GenerationResult:
        # All positions are refined together at each iteration; only the number of
        # iterations is sequential, so ``steps`` == iterations regardless of N.
        tokens = [_token(context_id, i, 0) for i in range(n_tokens)]
        for r in range(self.iterations):
            self.work.step(r)  # one parallel refinement sweep
            tokens = [_token(context_id, i, r + 1) for i in range(n_tokens)]
        return GenerationResult(
            tokens,
            steps=self.iterations,
            context_id=context_id,
            meta={"mode": "diffusion", "iterations": self.iterations,
                  "speedup_vs_ar": n_tokens / self.iterations},
        )
