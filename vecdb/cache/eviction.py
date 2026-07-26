"""Eviction policies that bound the cache's memory footprint.

A semantic cache without a bound grows without limit; these policies decide which
entries to drop when an entry count or byte budget is exceeded.  Alongside the
classic recency/frequency policies we add :class:`SemanticDedup`, which removes
entries whose *embedding* is a near-duplicate of a more valuable one -- redundancy
that plain LRU/LFU can't see and that is common when many paraphrased queries hit
the same context.

Each policy exposes ``select_victims(entries, n) -> list[key]``.  An
:class:`CacheEntry` carries the bookkeeping the policies read.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

__all__ = ["CacheEntry", "EvictionPolicy", "LRU", "LFU", "TTLPolicy", "SemanticDedup"]


@dataclass
class CacheEntry:
    key: str
    vector: np.ndarray | None  # None unless the eviction policy needs embeddings
    payload: object
    size_bytes: int
    created_at: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)
    hits: int = 0

    def touch(self) -> None:
        self.last_access = time.time()
        self.hits += 1


class EvictionPolicy(ABC):
    #: Whether this policy reads ``CacheEntry.vector``. When False, the cache can
    #: skip storing the full embedding per entry (the PQ store already holds it
    #: compressed), which is what makes PQVectorStore's memory win real.
    needs_vectors: bool = False

    @abstractmethod
    def select_victims(self, entries: Iterable[CacheEntry], n: int) -> list[str]:
        """Choose up to ``n`` keys to evict."""


class LRU(EvictionPolicy):
    """Evict the least-recently-accessed entries first."""

    def select_victims(self, entries: Iterable[CacheEntry], n: int) -> list[str]:
        ordered = sorted(entries, key=lambda e: e.last_access)
        return [e.key for e in ordered[:n]]


class LFU(EvictionPolicy):
    """Evict the least-frequently-used entries first (ties broken by recency)."""

    def select_victims(self, entries: Iterable[CacheEntry], n: int) -> list[str]:
        ordered = sorted(entries, key=lambda e: (e.hits, e.last_access))
        return [e.key for e in ordered[:n]]


class TTLPolicy(EvictionPolicy):
    """Evict entries older than ``ttl`` seconds; fall back to LRU for the rest."""

    def __init__(self, ttl: float) -> None:
        self.ttl = ttl
        self._lru = LRU()

    def select_victims(self, entries: Iterable[CacheEntry], n: int) -> list[str]:
        entries = list(entries)
        now = time.time()
        expired = [e.key for e in entries if now - e.created_at > self.ttl]
        if len(expired) >= n:
            return expired[:n]
        remaining = [e for e in entries if e.key not in set(expired)]
        return expired + self._lru.select_victims(remaining, n - len(expired))


class SemanticDedup(EvictionPolicy):
    """Evict near-duplicate entries (novel policy).

    For each entry, if another entry with a higher *value* (more hits, then more
    recent) lies within cosine similarity ``threshold``, the lower-value one is a
    redundant duplicate and becomes an eviction candidate.  This reclaims memory
    that recency/frequency policies leave on the table when many paraphrases of a
    query cache essentially the same context.
    """

    needs_vectors = True  # this policy compares embeddings, so entries must keep them

    def __init__(self, threshold: float = 0.97) -> None:
        self.threshold = threshold

    def select_victims(self, entries: Iterable[CacheEntry], n: int) -> list[str]:
        entries = list(entries)
        if len(entries) < 2:
            return []
        # value: prefer keeping high-hit, recent entries.
        order = sorted(entries, key=lambda e: (e.hits, e.last_access), reverse=True)
        vecs = np.vstack([_unit(e.vector) for e in order])
        sims = vecs @ vecs.T
        victims: list[str] = []
        kept: list[int] = []
        for i in range(len(order)):
            duplicate = any(sims[i, j] >= self.threshold for j in kept)
            if duplicate:
                victims.append(order[i].key)
                if len(victims) >= n:
                    break
            else:
                kept.append(i)
        return victims


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)
