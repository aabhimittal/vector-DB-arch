"""Chunk-artifact cache -- CacheBlend-inspired non-prefix reuse.

LMCache's CacheBlend observation: reusable text rarely appears only as a prefix.
A RAG context is assembled from *chunks* that recur across many different queries
in many different orders.  If you cache the expensive per-chunk artifact (its
embedding, and in a real system its KV block) keyed by the chunk's content, you
can assemble any query's context by reusing already-computed chunk artifacts
regardless of position.

This cache keys on a content hash for exact reuse, so it is complementary to the
fuzzy :class:`~vecdb.cache.semantic_cache.SemanticCache`: the semantic cache short-
circuits whole queries, while this one avoids recomputing chunk-level work on a
miss.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

__all__ = ["ChunkArtifact", "ChunkArtifactCache"]


def content_key(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


@dataclass
class ChunkArtifact:
    key: str
    text: str
    vector: np.ndarray
    extra: dict = field(default_factory=dict)  # slot for a real KV block, etc.


class ChunkArtifactCache:
    """Content-addressed store of per-chunk artifacts with hit/miss accounting."""

    def __init__(self, compute: Callable[[Sequence[str]], np.ndarray]) -> None:
        #: ``compute`` embeds a batch of chunk texts (e.g. ``Embedder.encode``).
        self.compute = compute
        self._store: dict[str, ChunkArtifact] = {}
        self.hits = 0
        self.misses = 0

    def get_or_compute(self, texts: Sequence[str]) -> list[ChunkArtifact]:
        """Return artifacts for ``texts``, computing only the ones not cached."""
        keys = [content_key(t) for t in texts]
        missing_idx = [i for i, k in enumerate(keys) if k not in self._store]
        self.hits += len(texts) - len(missing_idx)
        self.misses += len(missing_idx)
        if missing_idx:
            fresh = self.compute([texts[i] for i in missing_idx])
            for pos, i in enumerate(missing_idx):
                self._store[keys[i]] = ChunkArtifact(keys[i], texts[i], fresh[pos])
        return [self._store[k] for k in keys]

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def __len__(self) -> int:
        return len(self._store)
