"""Hierarchical Navigable Small World (HNSW) index, implemented from scratch.

HNSW (Malkov & Yashunin, 2016) is the algorithm behind the ANN engines in
Qdrant, Milvus, Weaviate and pgvector.  It builds a multi-layer proximity graph:
the top layers are sparse "express lanes" that let a search zoom across the space
in a few hops, while the dense bottom layer refines the result.  Search is a
greedy best-first walk from the top layer down to layer 0.

This is a readable, dependency-free reference implementation (numpy + heapq).  It
supports insertion, cosine/dot/L2 metrics, the paper's neighbour-selection
heuristic, and tunable ``M`` / ``ef_construction`` / ``ef_search``.  It is meant
to be *correct and legible* rather than SIMD-fast; the benchmarks show it reaching
>0.95 recall@10 against the brute-force baseline.
"""

from __future__ import annotations

import heapq
import math
import random

import numpy as np

from ..distance import Metric, normalize
from .base import SearchResult, VectorIndex


class HNSWIndex(VectorIndex):
    def __init__(
        self,
        dim: int,
        metric: Metric | str = Metric.COSINE,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int | None = None,
    ) -> None:
        self.dim = dim
        self.metric = Metric(metric)
        self.M = M
        self.M_max0 = 2 * M          # layer 0 allows twice as many links
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._mL = 1.0 / math.log(M) if M > 1 else 1.0
        self._rng = random.Random(seed)

        self._vectors: dict[int, np.ndarray] = {}
        # graph[layer][node] -> set of neighbour ids
        self._graph: list[dict[int, set[int]]] = []
        self._entry: int | None = None
        self._top_layer = -1
        #: cumulative count of vector comparisons, for benchmarking selectivity.
        self.distance_count = 0

    # ------------------------------------------------------------------ helpers
    def _prepare(self, vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float32).ravel()
        if vector.shape[0] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vector.shape[0]}")
        # For cosine we store unit vectors so distance reduces to 1 - dot.
        return normalize(vector) if self.metric == Metric.COSINE else vector

    def _distance(self, a: np.ndarray, b: np.ndarray) -> float:
        if self.metric == Metric.L2:
            diff = a - b
            return float(diff @ diff)
        dot = float(a @ b)                      # cosine (unit vecs) and dot
        return -dot if self.metric == Metric.DOT else 1.0 - dot

    def _distances(self, query: np.ndarray, ids: list[int]) -> np.ndarray:
        """Vectorised distance from ``query`` to many nodes in one numpy call.

        Batching the neighbour-distance computation is the single biggest win for
        a pure-Python HNSW: it replaces an inner Python loop of scalar dot products
        with one BLAS call per graph-expansion step.
        """
        self.distance_count += len(ids)
        mat = np.stack([self._vectors[i] for i in ids])
        if self.metric == Metric.L2:
            diff = mat - query
            return np.einsum("ij,ij->i", diff, diff)
        dots = mat @ query
        return -dots if self.metric == Metric.DOT else 1.0 - dots

    def _random_level(self) -> int:
        return int(-math.log(self._rng.random() + 1e-30) * self._mL)

    # ------------------------------------------------------------------- search
    def _search_layer(
        self, query: np.ndarray, entry_points: list[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        """Best-first search within a single layer.

        Returns a max-heap (by distance) of the ``ef`` closest nodes found, stored
        as ``(-dist, id)`` so that ``result[0]`` is always the current worst.
        """
        visited: set[int] = set(entry_points)
        candidates: list[tuple[float, int]] = []   # min-heap by distance
        result: list[tuple[float, int]] = []        # max-heap by distance (negated)
        # Seed via the batched query->node path so subclasses (e.g. HNSW-PQ) only
        # override _distances for the query side and _distance for node<->node.
        for ep, d in zip(entry_points, self._distances(query, list(entry_points))):
            d = float(d)
            heapq.heappush(candidates, (d, ep))
            heapq.heappush(result, (-d, ep))

        while candidates:
            dist_c, c = heapq.heappop(candidates)
            worst = -result[0][0]
            if dist_c > worst and len(result) >= ef:
                break
            fresh = [n for n in self._graph[layer].get(c, ()) if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            dists = self._distances(query, fresh)  # one BLAS call for all edges
            for neighbor, d in zip(fresh, dists):
                d = float(d)
                worst = -result[0][0]
                if d < worst or len(result) < ef:
                    heapq.heappush(candidates, (d, neighbor))
                    heapq.heappush(result, (-d, neighbor))
                    if len(result) > ef:
                        heapq.heappop(result)
        return result

    def _select_neighbors(
        self, query: np.ndarray, candidates: list[tuple[float, int]], m: int
    ) -> list[int]:
        """Paper's heuristic: keep a candidate only if it is closer to the query
        than to any already-selected neighbour, which spreads links across
        directions and avoids clustering all edges on one side."""
        # candidates come in as a max-heap of (-dist, id); sort ascending by dist.
        pool = sorted(((-nd, i) for nd, i in candidates))
        selected: list[int] = []
        for dist_q, cand in pool:
            if len(selected) >= m:
                break
            keep = True
            cand_vec = self._vectors[cand]
            for chosen in selected:
                if self._distance(cand_vec, self._vectors[chosen]) < dist_q:
                    keep = False
                    break
            if keep:
                selected.append(cand)
        # Top up if the heuristic was too aggressive.
        if len(selected) < m:
            for _, cand in pool:
                if cand not in selected:
                    selected.append(cand)
                    if len(selected) >= m:
                        break
        return selected

    # ------------------------------------------------------------------- insert
    def add(self, id: int, vector: np.ndarray) -> None:
        id = int(id)
        vec = self._prepare(vector)
        self._vectors[id] = vec
        level = self._random_level()

        # Grow the graph to hold the new node's layers.
        while len(self._graph) <= level:
            self._graph.append({})
        for layer in range(level + 1):
            self._graph[layer].setdefault(id, set())

        if self._entry is None:
            self._entry = id
            self._top_layer = level
            return

        entry = self._entry
        # Phase 1: greedily descend from the top down to level+1 with ef=1.
        for layer in range(self._top_layer, level, -1):
            entry = self._search_layer(vec, [entry], ef=1, layer=layer)[0][1]

        # Phase 2: from min(level, top) down to 0, insert and wire up links.
        for layer in range(min(level, self._top_layer), -1, -1):
            found = self._search_layer(vec, [entry], self.ef_construction, layer)
            m = self.M_max0 if layer == 0 else self.M
            neighbors = self._select_neighbors(vec, found, self.M)
            for n in neighbors:
                self._graph[layer][id].add(n)
                self._graph[layer][n].add(id)
                # Prune the neighbour if it now exceeds its degree budget.
                if len(self._graph[layer][n]) > m:
                    self._prune(n, layer, m)
            entry = found[0][1] if found else entry

        if level > self._top_layer:
            self._top_layer = level
            self._entry = id

    def _prune(self, node: int, layer: int, m: int) -> None:
        node_vec = self._vectors[node]
        cand = [(-self._distance(node_vec, self._vectors[n]), n) for n in self._graph[layer][node]]
        kept = self._select_neighbors(node_vec, cand, m)
        self._graph[layer][node] = set(kept)

    # ------------------------------------------------------------------- query
    def search(self, query: np.ndarray, k: int, ef_search: int | None = None) -> list[SearchResult]:
        if self._entry is None:
            return []
        q = self._prepare(query)
        ef = max(ef_search or self.ef_search, k)
        entry = self._entry
        for layer in range(self._top_layer, 0, -1):
            entry = self._search_layer(q, [entry], ef=1, layer=layer)[0][1]
        found = self._search_layer(q, [entry], ef=ef, layer=0)
        hits = sorted(((-nd, i) for nd, i in found))[:k]
        return [SearchResult(i, float(d)) for d, i in hits]

    def __len__(self) -> int:
        return len(self._vectors)
