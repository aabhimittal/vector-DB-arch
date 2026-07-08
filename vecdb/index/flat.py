"""Exact brute-force index.

Linear scan over every stored vector.  It is the ground truth used to measure
the *recall* of the approximate HNSW index in the benchmarks and tests, and it is
the right choice for small collections (a few thousand vectors) where an exact
answer is cheap.
"""

from __future__ import annotations

import numpy as np

from ..distance import Metric, distance_fn
from .base import SearchResult, VectorIndex


class FlatIndex(VectorIndex):
    def __init__(self, dim: int, metric: Metric | str = Metric.COSINE) -> None:
        self.dim = dim
        self.metric = Metric(metric)
        self._dist = distance_fn(self.metric)
        self._ids: list[int] = []
        self._vectors = np.empty((0, dim), dtype=np.float32)

    def add(self, id: int, vector: np.ndarray) -> None:
        self.add_batch([id], np.asarray(vector, dtype=np.float32).reshape(1, -1))

    def add_batch(self, ids: list[int], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32).reshape(len(ids), self.dim)
        self._ids.extend(int(i) for i in ids)
        self._vectors = np.vstack([self._vectors, vectors]) if len(self._vectors) else vectors.copy()

    def search(self, query: np.ndarray, k: int) -> list[SearchResult]:
        if not self._ids:
            return []
        dists = self._dist(np.asarray(query, dtype=np.float32), self._vectors)
        k = min(k, len(self._ids))
        # argpartition for the top-k, then sort only that slice.
        top = np.argpartition(dists, k - 1)[:k]
        top = top[np.argsort(dists[top])]
        return [SearchResult(self._ids[i], float(dists[i])) for i in top]

    def __len__(self) -> int:
        return len(self._ids)
