"""Measure HNSW recall and speed against the exact flat index.

Run with:  python benchmarks/recall_benchmark.py

Reports recall@k of the approximate HNSW index versus brute force, plus the query
throughput of each, across a synthetic Gaussian dataset.
"""

from __future__ import annotations

import time

import numpy as np

from vecdb.distance import Metric
from vecdb.index import FlatIndex, HNSWIndex


def recall_at_k(approx, exact) -> float:
    exact_ids = {r.id for r in exact}
    return sum(1 for r in approx if r.id in exact_ids) / len(exact)


def run(n=5000, dim=64, queries=200, k=10, seed=0) -> None:
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n, dim)).astype(np.float32)
    q = rng.standard_normal((queries, dim)).astype(np.float32)
    ids = list(range(n))

    flat = FlatIndex(dim, Metric.COSINE)
    flat.add_batch(ids, data)

    t0 = time.perf_counter()
    hnsw = HNSWIndex(dim, Metric.COSINE, M=16, ef_construction=200, ef_search=64, seed=seed)
    hnsw.add_batch(ids, data)
    build_s = time.perf_counter() - t0

    exact = [flat.search(q[i], k) for i in range(queries)]

    hnsw.distance_count = 0
    t0 = time.perf_counter()
    approx = [hnsw.search(q[i], k) for i in range(queries)]
    hnsw_s = time.perf_counter() - t0
    comparisons_per_query = hnsw.distance_count / queries

    t0 = time.perf_counter()
    for i in range(queries):
        flat.search(q[i], k)
    flat_s = time.perf_counter() - t0

    recall = np.mean([recall_at_k(approx[i], exact[i]) for i in range(queries)])

    print(f"dataset: {n} vectors x {dim} dims, {queries} queries, k={k}")
    print(f"HNSW build time         : {build_s:.2f}s")
    print(f"recall@{k}               : {recall:.4f}")
    print(f"HNSW comparisons/query  : {comparisons_per_query:,.0f}  "
          f"({comparisons_per_query / n:.1%} of the dataset)")
    print(f"flat comparisons/query  : {n:,}  (100.0% of the dataset)")
    print(f"HNSW query throughput   : {queries / hnsw_s:,.0f} q/s")
    print(f"flat query throughput   : {queries / flat_s:,.0f} q/s")
    print()
    print("Note: HNSW examines a small fraction of the dataset -- its algorithmic")
    print("advantage. Wall-clock speedup over a vectorised NumPy scan appears only")
    print("at large N, since this reference build favours legibility over SIMD.")


if __name__ == "__main__":
    run()
