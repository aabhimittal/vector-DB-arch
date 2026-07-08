"""Generation backends for the throughput experiments.

These are **simulated** generators: they produce deterministic placeholder tokens
and model *cost* as a number of sequential "model steps", each carrying a small,
tunable compute load so wall-clock tracks step count.  They exist to study the
*architecture* of parallel generation -- not to produce meaningful text -- so the
throughput numbers are reproducible and hardware-independent.  A real model can be
dropped in behind the same :class:`Generator` interface.
"""

from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

__all__ = ["GenerationResult", "Generator", "SimulatedWork"]


@dataclass
class GenerationResult:
    tokens: list[str]
    steps: int  # number of *sequential* model steps taken (the latency driver)
    context_id: str = ""
    meta: dict = field(default_factory=dict)


class SimulatedWork:
    """A tunable per-step cost so wall-clock reflects sequential depth.

    ``flops`` sets a compute load; ``latency_s`` optionally adds an IO-bound sleep
    (which releases the GIL), modelling the memory/IO character of retrieval and
    letting the two pipeline stages genuinely overlap on CPU.
    """

    def __init__(self, flops: int = 20_000, latency_s: float = 0.0, seed: int = 0) -> None:
        self.flops = flops
        self.latency_s = latency_s
        self._buf = np.random.default_rng(seed).standard_normal(max(flops, 1)).astype(np.float32)

    def step(self, salt: int) -> float:
        # A small deterministic reduction; cost scales with ``flops``.
        val = float(np.sin(self._buf + salt).sum())
        if self.latency_s:
            time.sleep(self.latency_s)
        return val


def _token(context_id: str, position: int, refinement: int = 0) -> str:
    h = hashlib.blake2b(
        f"{context_id}:{position}:{refinement}".encode(), digest_size=3
    ).hexdigest()
    return f"t_{h}"


class Generator(ABC):
    def __init__(self, work: SimulatedWork | None = None) -> None:
        self.work = work or SimulatedWork()

    @abstractmethod
    def generate(self, context_id: str, n_tokens: int) -> GenerationResult:
        ...
