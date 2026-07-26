"""HNSW over product-quantized vectors -- a memory-compressed ANN index.

A plain HNSW graph keeps a full float32 vector per node, so the vectors dominate
its memory (a 128-d index is 512 bytes/vector before the graph edges).  This
variant stores each node as a handful of **product-quantization codes** (e.g. 8
bytes) instead, the same trick FAISS uses for ``HNSWPQ`` / ``IVFPQ``.  The graph
structure and search algorithm are inherited unchanged from
:class:`~vecdb.index.hnsw.HNSWIndex`; only how a vector is *stored* and how
distances are *computed* differ:

* **query -> node** (search + insertion): the query is full precision, the node is
  a code, so distance is **asymmetric** (ADC) -- one codebook lookup table, then a
  table-sum per node.  This is :meth:`_distances`.
* **node -> node** (neighbour selection + pruning): both sides are codes, so
  distance is **symmetric** (SDC), computed by decoding the two codes.  This is
  :meth:`_distance`.

Codebooks need training data, so call :meth:`fit` (or just use :meth:`add_batch`,
which fits on the first batch) before inserting.  Recall is a little below the
uncompressed index in exchange for ~16-64x smaller vector storage.
"""

from __future__ import annotations

import numpy as np

from ..distance import Metric
from .base import SearchResult
from .hnsw import HNSWIndex


class HNSWPQIndex(HNSWIndex):
    def __init__(
        self,
        dim: int,
        metric: Metric | str = Metric.COSINE,
        m: int = 8,
        nbits: int = 8,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        seed: int | None = None,
    ) -> None:
        metric = Metric(metric)
        if metric == Metric.DOT:
            raise ValueError("HNSW-PQ supports cosine and l2 metrics, not dot")
        if dim % m != 0:
            raise ValueError(f"dim {dim} must be divisible by m={m}")
        super().__init__(dim, metric, M, ef_construction, ef_search, seed)
        # Local import keeps the index<->cache module graph acyclic at load time.
        from ..cache.quantization import ProductQuantizer

        self.m = m
        self._pq = ProductQuantizer(m=m, nbits=nbits, seed=seed or 0)
        self._trained = False

    # ------------------------------------------------------------------ training
    def fit(self, vectors: np.ndarray) -> "HNSWPQIndex":
        """Learn the PQ codebooks from a representative sample of vectors."""
        prepared = np.vstack([self._prepare(v) for v in np.asarray(vectors, dtype=np.float32)])
        self._pq.fit(prepared)
        self._sdc = self._pq.symmetric_tables()   # (m, ksub, ksub) for fast node<->node
        self._arange = np.arange(self.m)
        self._trained = True
        return self

    def _encode(self, full: np.ndarray) -> np.ndarray:
        return self._pq.encode(full.reshape(1, -1))[0]

    # ------------------------------------------------------------------ distances
    def _distances(self, query: np.ndarray, ids: list[int]) -> np.ndarray:
        # query -> node : asymmetric distance (query full precision, nodes coded)
        self.distance_count += len(ids)
        codes = np.stack([self._vectors[i] for i in ids])
        return self._pq.asymmetric_distances(query, codes)

    def _distance(self, a: np.ndarray, b: np.ndarray) -> float:
        # node -> node : symmetric distance (both coded) via precomputed SDC tables
        return float(self._sdc[self._arange, a, b].sum())

    # --------------------------------------------------------------------- insert
    def add(self, id: int, vector: np.ndarray) -> None:
        if not self._trained:
            raise RuntimeError("call fit(...) or add_batch(...) before add(); PQ is untrained")
        id = int(id)
        full = self._prepare(vector)
        self._vectors[id] = self._encode(full)     # store the code, not the vector
        level = self._random_level()

        while len(self._graph) <= level:
            self._graph.append({})
        for layer in range(level + 1):
            self._graph[layer].setdefault(id, set())

        if self._entry is None:
            self._entry = id
            self._top_layer = level
            return

        entry = self._entry
        for layer in range(self._top_layer, level, -1):     # descend with full query
            entry = self._search_layer(full, [entry], ef=1, layer=layer)[0][1]

        for layer in range(min(level, self._top_layer), -1, -1):
            found = self._search_layer(full, [entry], self.ef_construction, layer)
            m = self.M_max0 if layer == 0 else self.M
            neighbors = self._select_neighbors(full, found, self.M)
            for n in neighbors:
                self._graph[layer][id].add(n)
                self._graph[layer][n].add(id)
                if len(self._graph[layer][n]) > m:
                    self._prune(n, layer, m)
            entry = found[0][1] if found else entry

        if level > self._top_layer:
            self._top_layer = level
            self._entry = id

    def add_batch(self, ids: list[int], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32).reshape(len(ids), self.dim)
        if not self._trained:
            self.fit(vectors)
        for i, vec in zip(ids, vectors):
            self.add(int(i), vec)

    # ---------------------------------------------------------------------- query
    def search(self, query: np.ndarray, k: int, ef_search: int | None = None) -> list[SearchResult]:
        if not self._trained:
            return []
        return super().search(query, k, ef_search)

    # --------------------------------------------------------------------- memory
    def memory_bytes(self) -> int:
        """Bytes held for the node vectors (PQ codes; excludes graph adjacency)."""
        return len(self._vectors) * self.m

    def compression_ratio(self) -> float:
        """Vector storage vs. an uncompressed float32 HNSW of the same size."""
        if not self._vectors:
            return 1.0
        return (self.dim * 4) / self.m
