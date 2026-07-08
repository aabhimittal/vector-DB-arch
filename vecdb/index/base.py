"""Common interface shared by every vector index."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import NamedTuple

import numpy as np

from ..distance import Metric


class SearchResult(NamedTuple):
    """A single nearest-neighbour hit."""

    id: int
    distance: float


class VectorIndex(ABC):
    """Abstract nearest-neighbour index over integer-keyed vectors."""

    metric: Metric
    dim: int

    @abstractmethod
    def add(self, id: int, vector: np.ndarray) -> None:
        """Insert a single vector under integer key ``id``."""

    def add_batch(self, ids: list[int], vectors: np.ndarray) -> None:
        """Insert a batch of vectors. Overridable for a faster path."""
        for i, vec in zip(ids, vectors):
            self.add(int(i), vec)

    @abstractmethod
    def search(self, query: np.ndarray, k: int) -> list[SearchResult]:
        """Return up to ``k`` nearest neighbours ordered closest-first."""

    @abstractmethod
    def __len__(self) -> int:
        ...
