"""Semantic cache -- the LMCache-inspired core.

Where LMCache reuses **KV tensors** so an LLM can skip prefill for text it has
already processed, this cache reuses **retrieved context and generated answers**
so a RAG system can skip the retrieval (and optionally generation) step for a
query it has effectively already answered.  A new query is a *hit* when its
embedding is within a similarity threshold of a previously cached query.

The four design objectives map to concrete mechanisms:

* **latency**   -- a hit returns a stored payload, skipping embedding-search +
  rerank + (optionally) generation.
* **accuracy**  -- ``hit_threshold`` gates reuse; an optional ``verify_band``
  marks lower-confidence hits so the caller can revalidate instead of trusting
  blindly.
* **stability** -- deterministic thresholds + ``ttl`` staleness bounds keep
  behaviour reproducible and prevent stale context from lingering.
* **memory**    -- a byte / entry budget triggers pluggable eviction
  (:mod:`vecdb.cache.eviction`); payloads can spill to a warm disk tier
  (:mod:`vecdb.cache.tiers`).

The cache index itself is any :class:`~vecdb.store.base.VectorStore`, so it runs
on the built-in engine or on ChromaDB unchanged.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any

from typing import TYPE_CHECKING

import numpy as np

from ..embeddings import Embedder, HashingEmbedder
from ..store import VecDBStore, VectorStore
from .eviction import CacheEntry, EvictionPolicy, LRU
from .tiers import TieredStore

if TYPE_CHECKING:  # avoid a runtime import cycle; used only for type hints
    from .adaptive_gate import AdaptiveGate
    from .prefetch import QueryPrefetcher

__all__ = ["CacheResult", "CacheStats", "SemanticCache"]


@dataclass
class CacheResult:
    """Outcome of a :meth:`SemanticCache.get`."""

    hit: bool
    payload: Any = None
    score: float = 0.0
    key: str | None = None
    needs_verify: bool = False  # True when a hit lands in the verify band


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    verify_hits: int = 0
    evictions: int = 0

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0


def _estimate_bytes(payload: Any) -> int:
    try:
        return sys.getsizeof(payload) + sum(
            sys.getsizeof(x) for x in (payload if isinstance(payload, (list, tuple)) else [])
        )
    except Exception:  # pragma: no cover - defensive
        return sys.getsizeof(repr(payload))


class SemanticCache:
    def __init__(
        self,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        hit_threshold: float = 0.92,
        verify_band: float = 0.0,
        ttl: float | None = None,
        max_entries: int | None = 10_000,
        max_bytes: int | None = None,
        eviction: EvictionPolicy | None = None,
        warm_dir: str | None = None,
        gate: "AdaptiveGate | None" = None,
        prefetcher: "QueryPrefetcher | None" = None,
    ) -> None:
        self.embedder = embedder or HashingEmbedder()
        # An empty VectorStore is falsy (__len__==0); use `is not None` so a valid
        # but empty store passed by the caller is not silently replaced.
        self.store = store if store is not None else VecDBStore(self.embedder.dim)
        if self.store.dim != self.embedder.dim:
            raise ValueError("store.dim must match embedder.dim")
        # Optional self-tuning threshold (AdaptiveGate) and predictive prefetcher.
        self.gate = gate
        self.prefetcher = prefetcher
        self.hit_threshold = hit_threshold
        # A hit in [hit_threshold - verify_band, hit_threshold) is flagged for
        # optional revalidation instead of being trusted outright.
        self.verify_band = verify_band
        self.ttl = ttl
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.eviction = eviction or LRU()
        self.tiers = TieredStore(hot_capacity=max_entries or 1024, warm_dir=warm_dir)
        self.stats = CacheStats()
        self._entries: dict[str, CacheEntry] = {}
        self._total_bytes = 0
        self._seq = 0

    def _embed(self, query: str | np.ndarray) -> np.ndarray:
        if isinstance(query, str):
            return self.embedder.encode_one(query)
        return np.asarray(query, dtype=np.float32)

    def _expired(self, entry: CacheEntry) -> bool:
        return self.ttl is not None and (time.time() - entry.created_at) > self.ttl

    # --------------------------------------------------------------------- read
    def get(self, query: str | np.ndarray) -> CacheResult:
        if self.store.count() == 0:
            self.stats.misses += 1
            return CacheResult(hit=False)
        vec = self._embed(query)
        hits = self.store.query(vec, k=1)
        if not hits:
            self.stats.misses += 1
            return CacheResult(hit=False)
        top = hits[0]
        entry = self._entries.get(top.id)
        # The AdaptiveGate, when present, owns the threshold and tunes it online.
        threshold = self.gate.threshold if self.gate is not None else self.hit_threshold
        floor = threshold - self.verify_band
        if entry is None or self._expired(entry) or top.score < floor:
            if entry is not None and self._expired(entry):
                self._remove(top.id)  # opportunistic staleness cleanup
            self.stats.misses += 1
            return CacheResult(hit=False, score=top.score)

        payload = self.tiers.get(top.id)
        entry.touch()
        needs_verify = top.score < threshold  # in the verify band
        self.stats.hits += 1
        if needs_verify:
            self.stats.verify_hits += 1
        if self.prefetcher is not None:
            self.prefetcher.observe(top.id)
        return CacheResult(
            hit=True, payload=payload, score=top.score, key=top.id, needs_verify=needs_verify
        )

    def verify(self, correct: bool) -> None:
        """Feed a correctness signal for the last hit back to the AdaptiveGate."""
        if self.gate is not None:
            self.gate.record(correct)

    def predict_next(self) -> list[str]:
        """Keys the prefetcher expects next; warm them with :meth:`warm`."""
        return self.prefetcher.predict() if self.prefetcher is not None else []

    def warm(self, keys) -> None:
        """Promote the given cache keys into the hot tier ahead of demand."""
        for key in keys:
            self.tiers.get(key)  # a hot/warm read promotes the payload to hot

    # -------------------------------------------------------------------- write
    def put(self, query: str | np.ndarray, payload: Any, metadata: dict | None = None) -> str:
        vec = self._embed(query)
        key = f"c{self._seq}"
        self._seq += 1
        size = _estimate_bytes(payload)
        self.store.upsert([key], vec.reshape(1, -1), [metadata or {}])
        self.tiers.put(key, payload)
        # Keep the full embedding in the entry only if the policy compares vectors;
        # otherwise the PQ store already holds it (compressed) and this would double it.
        kept_vec = vec if self.eviction.needs_vectors else None
        self._entries[key] = CacheEntry(key, kept_vec, None, size)
        self._total_bytes += size
        if self.prefetcher is not None:
            self.prefetcher.observe(key)  # track served-key sequence on misses too
        self._enforce_budget()
        return key

    def _enforce_budget(self) -> None:
        while self._over_budget() and len(self._entries) > 0:
            victims = self.eviction.select_victims(self._entries.values(), n=1)
            if not victims:
                # The configured policy found nothing to drop (e.g. SemanticDedup
                # sees no duplicates); fall back to LRU so the hard cap still holds.
                victims = LRU().select_victims(self._entries.values(), n=1)
            if not victims:
                break
            for key in victims:
                self._remove(key)
                self.stats.evictions += 1

    def _over_budget(self) -> bool:
        if self.max_entries is not None and len(self._entries) > self.max_entries:
            return True
        if self.max_bytes is not None and self._total_bytes > self.max_bytes:
            return True
        return False

    def _remove(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        self._total_bytes -= entry.size_bytes
        self.store.delete([key])
        self.tiers.evict(key)

    def __len__(self) -> int:
        return len(self._entries)
