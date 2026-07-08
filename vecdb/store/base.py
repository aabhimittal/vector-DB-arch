"""A backend-agnostic vector-store interface.

The semantic cache and the RAG pipeline talk to *this* interface, never to a
concrete database.  Two backends implement it -- :class:`~vecdb.store.vecdb_store.VecDBStore`
(the from-scratch engine in this repo) and
:class:`~vecdb.store.chroma_store.ChromaStore` (a thin adapter over the external
``chromadb`` package) -- so callers can swap Chroma for the built-in engine with a
one-line change and identical semantics.

The interface is deliberately *raw-vector* oriented: embedding is the caller's
responsibility, which keeps the store reusable for query-caches, chunk-caches and
document indexes alike.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, NamedTuple, Sequence

import numpy as np


class StoreHit(NamedTuple):
    """A single retrieval result. ``score`` is a similarity (higher is closer)."""

    id: str
    score: float
    metadata: dict
    document: str | None


class VectorStore(ABC):
    """Minimal CRUD + nearest-neighbour interface shared by every backend."""

    dim: int

    @abstractmethod
    def upsert(
        self,
        ids: Sequence[str],
        vectors: np.ndarray,
        metadatas: Sequence[dict] | None = None,
        documents: Sequence[str | None] | None = None,
    ) -> None:
        """Insert or replace vectors keyed by string ``ids``."""

    @abstractmethod
    def query(self, vector: np.ndarray, k: int = 5) -> list[StoreHit]:
        """Return up to ``k`` nearest neighbours as similarity-scored hits."""

    @abstractmethod
    def delete(self, ids: Sequence[str]) -> None:
        """Remove the given ids (missing ids are ignored)."""

    @abstractmethod
    def get(self, id: str) -> StoreHit | None:
        """Fetch a single record by id, or ``None`` if absent."""

    @abstractmethod
    def count(self) -> int:
        """Number of stored vectors."""

    def __len__(self) -> int:
        return self.count()


def as_matrix(vectors: np.ndarray, dim: int, n: int) -> np.ndarray:
    """Coerce input to a contiguous ``(n, dim)`` float32 array."""
    arr = np.asarray(vectors, dtype=np.float32).reshape(n, dim)
    return np.ascontiguousarray(arr)
