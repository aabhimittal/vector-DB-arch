"""Vector quantization -- the memory-footprint lever of the cache.

A RAG cache that keeps every query/context embedding in float32 grows fast: a
384-d vector is 1,536 bytes, so a million cached entries is ~1.5 GB just for the
keys.  Quantization trades a little recall for a large memory reduction, exactly
as production vector stores (FAISS, Qdrant, Milvus) do.

Two schemes, both implemented from scratch on numpy:

* :class:`ScalarQuantizer` -- per-vector int8 (affine) quantization. 4x smaller,
  near-lossless, trivially fast.
* :class:`ProductQuantizer` -- splits each vector into ``m`` sub-vectors and
  replaces each with the id of the nearest centroid in a learned codebook
  (k-means).  With ``m=8`` sub-quantizers and 256 centroids each, a 64-d float32
  vector (256 bytes) becomes 8 bytes -- 32x smaller -- and search uses an
  asymmetric distance table so queries stay in float precision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ScalarQuantizer", "ProductQuantizer", "kmeans"]


def _kmeans_pp_init(data: np.ndarray, k: int, rng) -> np.ndarray:
    """k-means++ seeding: spread initial centroids by D^2 sampling."""
    n = len(data)
    centroids = [data[rng.integers(n)]]
    closest = ((data - centroids[0]) ** 2).sum(1)
    for _ in range(1, k):
        probs = closest / max(closest.sum(), 1e-12)
        centroids.append(data[rng.choice(n, p=probs)])
        d = ((data - centroids[-1]) ** 2).sum(1)
        closest = np.minimum(closest, d)
    return np.array(centroids, dtype=np.float32)


def kmeans(
    data: np.ndarray, k: int, iters: int = 25, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Tiny Lloyd's-algorithm k-means with k-means++ seeding.

    Returns ``(centroids, assignments)``.
    """
    rng = np.random.default_rng(seed)
    n = len(data)
    k = min(k, n)
    centroids = _kmeans_pp_init(data, k, rng)
    assign = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        # assign each point to nearest centroid (squared L2)
        d = ((data[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
        new_assign = d.argmin(1).astype(np.int32)
        if np.array_equal(new_assign, assign) and _ > 0:
            break
        assign = new_assign
        for c in range(k):
            members = data[assign == c]
            if len(members):
                centroids[c] = members.mean(0)
            else:  # re-seed an empty cluster
                centroids[c] = data[rng.integers(n)]
    return centroids, assign


@dataclass
class ScalarQuantizer:
    """Affine int8 quantization: ``q = round((x - offset) / scale)``.

    Scale/offset are fit per dimension from the training set, giving ~4x
    compression (float32 -> int8) with sub-1% relative error on normalised vectors.
    """

    scale: np.ndarray | None = None
    offset: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> "ScalarQuantizer":
        data = np.asarray(data, dtype=np.float32)
        lo = data.min(0)
        hi = data.max(0)
        self.offset = lo
        self.scale = np.maximum((hi - lo) / 255.0, 1e-8).astype(np.float32)
        return self

    def encode(self, data: np.ndarray) -> np.ndarray:
        data = np.asarray(data, dtype=np.float32)
        q = np.round((data - self.offset) / self.scale)
        return np.clip(q, 0, 255).astype(np.uint8)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return codes.astype(np.float32) * self.scale + self.offset

    @staticmethod
    def bytes_per_vector(dim: int) -> int:
        return dim  # one uint8 per dimension


class ProductQuantizer:
    """Product quantization (Jégou et al., 2011).

    The ``dim``-vector is split into ``m`` contiguous sub-vectors; a separate
    ``2**nbits``-entry codebook is learned per sub-space with k-means.  Encoding a
    vector is then ``m`` codebook lookups, so it costs ``m`` bytes (for
    ``nbits=8``).  Search uses **asymmetric distance computation (ADC)**: the
    (float) query is compared against the codebook centroids once, building a
    lookup table, after which each database vector's distance is an ``m``-entry
    table sum -- no dequantization of the database needed.
    """

    def __init__(self, m: int = 8, nbits: int = 8, seed: int = 0) -> None:
        self.m = m
        self.nbits = nbits
        self.ksub = 2 ** nbits
        self.seed = seed
        self.codebooks: np.ndarray | None = None  # (m, ksub, dsub)
        self.dim: int | None = None
        self.dsub: int | None = None

    def fit(self, data: np.ndarray) -> "ProductQuantizer":
        data = np.asarray(data, dtype=np.float32)
        self.dim = data.shape[1]
        if self.dim % self.m != 0:
            raise ValueError(f"dim {self.dim} not divisible by m={self.m}")
        self.dsub = self.dim // self.m
        self.codebooks = np.zeros((self.m, self.ksub, self.dsub), dtype=np.float32)
        for j in range(self.m):
            sub = data[:, j * self.dsub : (j + 1) * self.dsub]
            centroids, _ = kmeans(sub, self.ksub, seed=self.seed + j)
            self.codebooks[j, : len(centroids)] = centroids
        return self

    def encode(self, data: np.ndarray) -> np.ndarray:
        data = np.asarray(data, dtype=np.float32).reshape(-1, self.dim)
        codes = np.empty((len(data), self.m), dtype=np.uint8)
        for j in range(self.m):
            sub = data[:, j * self.dsub : (j + 1) * self.dsub]
            d = ((sub[:, None, :] - self.codebooks[j][None, :, :]) ** 2).sum(-1)
            codes[:, j] = d.argmin(1).astype(np.uint8)
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        codes = np.asarray(codes).reshape(-1, self.m)
        out = np.empty((len(codes), self.dim), dtype=np.float32)
        for j in range(self.m):
            out[:, j * self.dsub : (j + 1) * self.dsub] = self.codebooks[j][codes[:, j]]
        return out

    def distance_table(self, query: np.ndarray) -> np.ndarray:
        """ADC table: squared-L2 from each query sub-vector to each centroid."""
        query = np.asarray(query, dtype=np.float32).reshape(self.dim)
        table = np.empty((self.m, self.ksub), dtype=np.float32)
        for j in range(self.m):
            q = query[j * self.dsub : (j + 1) * self.dsub]
            table[j] = ((self.codebooks[j] - q) ** 2).sum(1)
        return table

    def asymmetric_distances(self, query: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Approximate squared-L2 distances query->codes using the ADC table."""
        table = self.distance_table(query)
        codes = np.asarray(codes).reshape(-1, self.m)
        return table[np.arange(self.m), codes].sum(1)

    def symmetric_tables(self) -> np.ndarray:
        """Precomputed code<->code (SDC) tables: squared-L2 between every pair of
        centroids per subspace, shape ``(m, ksub, ksub)``.

        With these, the distance between two *coded* vectors is ``m`` table lookups
        (one per subspace) instead of decoding both -- the key to a fast
        graph-construction path in :class:`~vecdb.index.hnsw_pq.HNSWPQIndex`.
        """
        tables = np.empty((self.m, self.ksub, self.ksub), dtype=np.float32)
        for j in range(self.m):
            cb = self.codebooks[j]                     # (ksub, dsub)
            sq = (cb ** 2).sum(1)
            tables[j] = sq[:, None] + sq[None, :] - 2.0 * (cb @ cb.T)
        return np.maximum(tables, 0.0)                 # clamp tiny negatives

    def bytes_per_vector(self) -> int:
        return self.m  # one byte per sub-quantizer at nbits=8
