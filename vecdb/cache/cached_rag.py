"""A RAG retriever fronted by the semantic cache.

Ties the pieces together into the object the demos and benchmarks use: a
:class:`~vecdb.database.Collection` (chunking + hybrid retrieval) with a
:class:`~vecdb.cache.semantic_cache.SemanticCache` in front of it.  A query first
checks the cache; on a miss it runs real retrieval and populates the cache.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

from ..database import Collection, QueryHit
from ..embeddings import Embedder, HashingEmbedder
from .semantic_cache import SemanticCache

__all__ = ["CachedResult", "CachedRAG"]


@dataclass
class CachedResult:
    hits: list[QueryHit]
    cached: bool
    latency_ms: float
    score: float = 0.0
    needs_verify: bool = False


class CachedRAG:
    def __init__(
        self,
        collection: Collection,
        cache: SemanticCache | None = None,
        embedder: Embedder | None = None,
        k: int = 5,
        mode: str = "hybrid",
    ) -> None:
        self.collection = collection
        self.embedder = embedder or collection.embedder
        # `cache or ...` is wrong here: an empty SemanticCache is falsy (__len__==0),
        # so a valid but empty passed-in cache must be detected with `is not None`.
        self.cache = cache if cache is not None else SemanticCache(embedder=self.embedder)
        self.k = k
        self.mode = mode

    def query(self, text: str, k: int | None = None) -> CachedResult:
        k = k or self.k
        start = time.perf_counter()
        cached = self.cache.get(text)
        if cached.hit:
            return CachedResult(
                hits=cached.payload,
                cached=True,
                latency_ms=(time.perf_counter() - start) * 1e3,
                score=cached.score,
                needs_verify=cached.needs_verify,
            )
        hits = self.collection.query(text, k=k, mode=self.mode)
        self.cache.put(text, hits)
        return CachedResult(
            hits=hits,
            cached=False,
            latency_ms=(time.perf_counter() - start) * 1e3,
        )
