"""Distance and similarity metrics.

All functions operate on 1-D or 2-D ``numpy`` arrays.  The library stores
vectors in ``float32`` and normalises them for cosine search, but the metrics
here are written to be correct for arbitrary input so they can be reused by the
brute-force index, the HNSW index and the tests.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

__all__ = ["Metric", "normalize", "cosine_distance", "dot_distance", "l2_distance", "distance_fn"]


class Metric(str, Enum):
    """Supported distance metrics.

    ``COSINE`` and ``DOT`` return *distances* (smaller is closer), derived from
    the corresponding similarity so that every index can treat "smaller = better"
    uniformly.
    """

    COSINE = "cosine"
    DOT = "dot"
    L2 = "l2"


def normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalise a vector or a batch of vectors along the last axis."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norm, eps)


def cosine_distance(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine distance in ``[0, 2]`` between ``query`` and each row of ``matrix``."""
    q = normalize(np.atleast_2d(query))
    m = normalize(np.atleast_2d(matrix))
    sims = m @ q.T
    return (1.0 - sims).ravel()


def dot_distance(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Negative inner product (so that smaller is closer)."""
    q = np.atleast_2d(query).astype(np.float32)
    m = np.atleast_2d(matrix).astype(np.float32)
    return (-(m @ q.T)).ravel()


def l2_distance(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance between ``query`` and each row of ``matrix``."""
    q = np.atleast_2d(query).astype(np.float32)
    m = np.atleast_2d(matrix).astype(np.float32)
    diff = m - q
    return np.einsum("ij,ij->i", diff, diff)


_FUNCS = {
    Metric.COSINE: cosine_distance,
    Metric.DOT: dot_distance,
    Metric.L2: l2_distance,
}


def distance_fn(metric: Metric | str):
    """Return the distance function associated with ``metric``."""
    return _FUNCS[Metric(metric)]
