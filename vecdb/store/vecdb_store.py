"""VectorStore backed by this repo's from-scratch HNSW / flat index."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..distance import Metric
from ..index import FlatIndex, HNSWIndex, VectorIndex
from .base import StoreHit, VectorStore, as_matrix


class VecDBStore(VectorStore):
    """Adapter mapping the generic store interface onto ``HNSWIndex``/``FlatIndex``.

    String ids are mapped to the integer keys the indexes use internally, and
    distances are converted to *similarities* (higher = closer) so the score is
    consistent with :class:`~vecdb.store.chroma_store.ChromaStore`.
    """

    def __init__(
        self,
        dim: int,
        metric: Metric | str = Metric.COSINE,
        index: str = "hnsw",
        index_kwargs: dict | None = None,
    ) -> None:
        self.dim = dim
        self.metric = Metric(metric)
        self._index_kind = index
        self._index_kwargs = index_kwargs or {}
        self._index: VectorIndex = self._new_index()
        self._int_of: dict[str, int] = {}
        self._str_of: dict[int, str] = {}
        self._meta: dict[int, dict] = {}
        self._docs: dict[int, str | None] = {}
        self._vectors: dict[int, np.ndarray] = {}
        self._next = 0

    def _new_index(self) -> VectorIndex:
        if self._index_kind == "hnsw":
            return HNSWIndex(self.dim, self.metric, **self._index_kwargs)
        if self._index_kind == "flat":
            return FlatIndex(self.dim, self.metric)
        raise ValueError(f"unknown index kind: {self._index_kind!r}")

    def _to_similarity(self, distance: float) -> float:
        if self.metric == Metric.COSINE:
            return 1.0 - distance
        if self.metric == Metric.DOT:
            return -distance
        return -distance  # L2: larger distance -> smaller similarity

    def _rebuild(self) -> None:
        """Rebuild the ANN graph from scratch (used after deletes)."""
        self._index = self._new_index()
        if self._vectors:
            keys = list(self._vectors.keys())
            mat = np.vstack([self._vectors[k] for k in keys])
            self._index.add_batch(keys, mat)

    def upsert(
        self,
        ids: Sequence[str],
        vectors: np.ndarray,
        metadatas: Sequence[dict] | None = None,
        documents: Sequence[str | None] | None = None,
    ) -> None:
        ids = list(ids)
        mat = as_matrix(vectors, self.dim, len(ids))
        new_keys: list[int] = []
        new_rows: list[np.ndarray] = []
        replaced = False
        for row, sid in enumerate(ids):
            if sid in self._int_of:  # replace: drop old vector, rebuild later
                key = self._int_of[sid]
                self._vectors[key] = mat[row]
                replaced = True
            else:
                key = self._next
                self._next += 1
                self._int_of[sid] = key
                self._str_of[key] = sid
                self._vectors[key] = mat[row]
                new_keys.append(key)
                new_rows.append(mat[row])
            self._meta[key] = dict(metadatas[row]) if metadatas else {}
            self._docs[key] = documents[row] if documents else None
        if replaced:
            self._rebuild()
        elif new_keys:
            self._index.add_batch(new_keys, np.vstack(new_rows))

    def query(self, vector: np.ndarray, k: int = 5) -> list[StoreHit]:
        vec = np.asarray(vector, dtype=np.float32).reshape(self.dim)
        hits = self._index.search(vec, k)
        out: list[StoreHit] = []
        for h in hits:
            out.append(
                StoreHit(
                    id=self._str_of[h.id],
                    score=float(self._to_similarity(h.distance)),
                    metadata=self._meta.get(h.id, {}),
                    document=self._docs.get(h.id),
                )
            )
        return out

    def delete(self, ids: Sequence[str]) -> None:
        changed = False
        for sid in ids:
            key = self._int_of.pop(sid, None)
            if key is None:
                continue
            self._str_of.pop(key, None)
            self._meta.pop(key, None)
            self._docs.pop(key, None)
            self._vectors.pop(key, None)
            changed = True
        if changed:
            self._rebuild()

    def get(self, id: str) -> StoreHit | None:
        key = self._int_of.get(id)
        if key is None:
            return None
        return StoreHit(id, 1.0, self._meta.get(key, {}), self._docs.get(key))

    def count(self) -> int:
        return len(self._int_of)
