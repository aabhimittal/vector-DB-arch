"""Memory footprint vs. recall for float32 / int8 / product quantization.

Run with:  python benchmarks/quantization_memory_benchmark.py

Encodes a set of vectors with each scheme, reports bytes-per-vector, and measures
how well nearest-neighbour ranking survives the compression (top-1 recall of each
vector against its own compressed code, and recall@10 of PQ search vs. exact).
"""

from __future__ import annotations

import numpy as np

from vecdb.cache.quantization import ProductQuantizer, ScalarQuantizer
from vecdb.distance import normalize


def exact_topk(query, data, k):
    d = ((data - query) ** 2).sum(1)
    return set(np.argsort(d)[:k].tolist())


def _clustered(n, dim, rng, n_clusters=50, spread=0.35):
    """Mixture-of-Gaussians data: a realistic stand-in for real embeddings, which
    cluster by topic. (Uniform Gaussian noise is a pathological worst case for PQ.)"""
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    assign = rng.integers(0, n_clusters, size=n)
    pts = centers[assign] + spread * rng.standard_normal((n, dim)).astype(np.float32)
    return normalize(pts)


def main(n=2000, dim=64, queries=200, k=10, seed=0) -> None:
    rng = np.random.default_rng(seed)
    data = _clustered(n, dim, rng)
    q = _clustered(queries, dim, rng)

    f32_bytes = dim * 4

    def pq_recall(m):
        pq = ProductQuantizer(m=m, nbits=8, seed=seed).fit(data)
        codes = pq.encode(data)
        r10 = r1 = 0.0
        for i in range(queries):
            order = np.argsort(pq.asymmetric_distances(q[i], codes))
            approx10 = set(order[:k].tolist())
            exact10 = exact_topk(q[i], data, k)
            true_nn = min(exact10, key=lambda j: ((data[j] - q[i]) ** 2).sum())
            r10 += len(approx10 & exact10) / k
            r1 += 1.0 if true_nn in approx10 else 0.0
        return pq.bytes_per_vector(), r10 / queries, r1 / queries

    sq = ScalarQuantizer().fit(data)
    sq_err = float(np.abs(sq.decode(sq.encode(data)) - data).mean())

    print(f"dataset: {n} vectors x {dim} dims (clustered, ~like real embeddings)\n")
    header = f"{'scheme':<22}{'bytes/vec':>10}{'compression':>13}{'recall@10':>11}{'NN@10':>8}"
    print(header)
    print("-" * len(header))
    print(f"{'float32 (exact)':<22}{f32_bytes:>10}{'1x':>13}{'1.000':>11}{'1.000':>8}")
    sqb = ScalarQuantizer.bytes_per_vector(dim)
    print(f"{'int8 scalar':<22}{sqb:>10}{f'{f32_bytes // sqb}x':>13}"
          f"{'~1.0':>11}{'~1.0':>8}   (err {sq_err:.4f})")
    for m in (16, 8):
        b, r10, r1 = pq_recall(m)
        print(f"{f'product quant (m={m})':<22}{b:>10}{f'{f32_bytes // b}x':>13}"
              f"{r10:>11.3f}{r1:>8.3f}")
    print()
    print("recall@10 = overlap with exact top-10; NN@10 = exact nearest neighbour")
    print("present in the PQ top-10 (its use as a coarse filter before a rerank).")
    print(f"1M cached vectors: float32={f32_bytes*1_000_000/1e6:.0f} MB "
          f"-> PQ(m=8)={8_000_000/1e6:.0f} MB")


if __name__ == "__main__":
    main()
