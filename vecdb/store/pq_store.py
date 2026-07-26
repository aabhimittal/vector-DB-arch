"""Product-quantized VectorStore -- a memory-compressed cache index.

The `SemanticCache` keeps one vector per cached query.  At scale those keys
dominate memory: a 512-d float32 key is 2 KB, so a million cached queries is
~2 GB just for the index.  :class:`PQVectorStore` stores each key as a handful of
**product-quantization codes** (e.g. 8 bytes) instead, a 16-64x reduction, and
searches them with **asymmetric distance computation (ADC)** so the query stays
full precision.

It is a drop-in :class:`~vecdb.store.base.VectorStore`, so pointing a cache at it
is a one-line change:

    cache = SemanticCache(embedder=emb, store=PQVectorStore(emb.dim, m=8))

Codebooks need training data, so the store runs in an exact float32 mode until
``train_size`` vectors have accumulated, then fits the quantizer, encodes the
backlog, frees the full vectors, and switches to compressed mode.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..cache.quantization import ProductQuantizer
from ..distance import Metric, normalize
from .base import StoreHit, VectorStore, as_matrix


class PQVectorStore(VectorStore):
    def __init__(
        self,
        dim: int,
        m: int = 8,
        nbits: int = 8,
        metric: Metric | str = Metric.COSINE,
        train_size: int = 256,
        seed: int = 0,
    ) -> None:
        if dim % m != 0:
            raise ValueError(f"dim {dim} must be divisible by m={m}")
        self.dim = dim
        self.metric = Metric(metric)
        self.m = m
        self.train_size = train_size
        self._pq = ProductQuantizer(m=m, nbits=nbits, seed=seed)
        self._trained = False

        self._ids: list[str] = []            # row -> id (dead rows kept until compaction)
        self._row_of: dict[str, int] = {}
        self._alive = np.zeros(0, dtype=bool)
        self._codes = np.zeros((0, m), dtype=np.uint8)
        self._full: dict[int, np.ndarray] = {}   # row -> full vec (pre-train only)
        self._meta: dict[int, dict] = {}
        self._docs: dict[int, str | None] = {}
        self._dead = 0

    # ------------------------------------------------------------------ helpers
    def _prep(self, vectors: np.ndarray, n: int) -> np.ndarray:
        vecs = as_matrix(vectors, self.dim, n)
        return normalize(vecs) if self.metric == Metric.COSINE else vecs

    def _keep_full(self) -> bool:
        return not self._trained  # full vectors are only needed before training

    def _maybe_train(self) -> None:
        if self._trained or len(self._full) < self.train_size:
            return
        rows = sorted(self._full)
        train = np.vstack([self._full[r] for r in rows])
        self._pq.fit(train)
        self._codes = self._pq.encode(train)
        # rebuild parallel arrays in row order
        self._ids = [self._ids[r] for r in rows]
        self._alive = np.ones(len(rows), dtype=bool)
        self._row_of = {sid: i for i, sid in enumerate(self._ids)}
        self._meta = {i: self._meta[r] for i, r in enumerate(rows)}
        self._docs = {i: self._docs[r] for i, r in enumerate(rows)}
        self._full = {}  # free the full vectors; codes replace them
        self._dead = 0
        self._trained = True

    def _similarity(self, sq_l2: float) -> float:
        # For unit vectors, ||a-b||^2 = 2 - 2cos, so cos = 1 - d/2.
        if self.metric == Metric.COSINE:
            return 1.0 - float(sq_l2) / 2.0
        return -float(sq_l2)

    # ------------------------------------------------------------------- writes
    def upsert(
        self,
        ids: Sequence[str],
        vectors: np.ndarray,
        metadatas: Sequence[dict] | None = None,
        documents: Sequence[str | None] | None = None,
    ) -> None:
        ids = list(ids)
        vecs = self._prep(vectors, len(ids))
        for i, sid in enumerate(ids):
            if sid in self._row_of:          # replace in place
                row = self._row_of[sid]
                if self._trained:
                    self._codes[row] = self._pq.encode(vecs[i : i + 1])[0]
                if self._keep_full():
                    self._full[row] = vecs[i]
            else:
                row = len(self._ids)
                self._ids.append(sid)
                self._row_of[sid] = row
                self._alive = np.append(self._alive, True)
                if self._trained:
                    code = self._pq.encode(vecs[i : i + 1])
                    self._codes = np.vstack([self._codes, code]) if len(self._codes) else code
                if self._keep_full():
                    self._full[row] = vecs[i]
            self._meta[row] = dict(metadatas[i]) if metadatas else {}
            self._docs[row] = documents[i] if documents else None
        self._maybe_train()

    # -------------------------------------------------------------------- query
    def query(self, vector: np.ndarray, k: int = 5) -> list[StoreHit]:
        if self.count() == 0:
            return []
        q = self._prep(vector, 1)[0]
        if not self._trained:
            return self._exact_query(q, k)

        dists = self._pq.asymmetric_distances(q, self._codes)  # squared L2, per row
        dists = np.where(self._alive, dists, np.inf)
        k = min(k, int(self._alive.sum()))
        if k <= 0:
            return []
        cand = np.argpartition(dists, k - 1)[:k]
        cand = cand[np.argsort(dists[cand])]
        return [self._hit(int(row), self._similarity(dists[row])) for row in cand]

    def _exact_query(self, q: np.ndarray, k: int) -> list[StoreHit]:
        rows = [r for r in self._full if self._alive[r]]
        if not rows:
            return []
        mat = np.vstack([self._full[r] for r in rows])
        d = ((mat - q) ** 2).sum(1)
        k = min(k, len(rows))
        top = np.argpartition(d, k - 1)[:k]
        top = top[np.argsort(d[top])]
        return [self._hit(rows[i], self._similarity(d[i])) for i in top]

    def _hit(self, row: int, score: float) -> StoreHit:
        return StoreHit(self._ids[row], float(score), self._meta.get(row, {}), self._docs.get(row))

    # ------------------------------------------------------------------ deletes
    def delete(self, ids: Sequence[str]) -> None:
        for sid in ids:
            row = self._row_of.pop(sid, None)
            if row is None or not self._alive[row]:
                continue
            self._alive[row] = False
            self._full.pop(row, None)
            self._dead += 1
        if self._trained and self._dead > max(64, len(self._ids) // 2):
            self._compact()

    def _compact(self) -> None:
        keep = np.where(self._alive)[0]
        self._codes = self._codes[keep]
        new_ids = [self._ids[r] for r in keep]
        self._meta = {i: self._meta[r] for i, r in enumerate(keep)}
        self._docs = {i: self._docs[r] for i, r in enumerate(keep)}
        self._full = {i: self._full[r] for i, r in enumerate(keep) if r in self._full}
        self._ids = new_ids
        self._row_of = {sid: i for i, sid in enumerate(new_ids)}
        self._alive = np.ones(len(new_ids), dtype=bool)
        self._dead = 0

    def get(self, id: str) -> StoreHit | None:
        row = self._row_of.get(id)
        if row is None or not self._alive[row]:
            return None
        return self._hit(row, 1.0)

    def count(self) -> int:
        return len(self._row_of)

    # ------------------------------------------------------------------- memory
    def memory_bytes(self) -> int:
        """Bytes held for the vector keys (PQ codes, or full vectors pre-training)."""
        if self._trained:
            return int(self._codes.nbytes)
        return int(sum(v.nbytes for v in self._full.values()))

    def compression_ratio(self) -> float:
        """Achieved vs. storing every live key as float32 (1.0 before training)."""
        if not self._trained:
            return 1.0
        float_bytes = self.count() * self.dim * 4
        return float_bytes / max(self.memory_bytes(), 1)
