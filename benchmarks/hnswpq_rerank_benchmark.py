"""Benchmark HNSW-PQ (memory-compressed index) and late-interaction reranking.

Run with:  python benchmarks/hnswpq_rerank_benchmark.py

1. HNSW-PQ: recall@10 and vector-storage memory vs. an uncompressed HNSW and
   exact flat search, across PQ code widths (the memory/recall knob).
2. Late interaction: how often MaxSim reranking lifts the passage that actually
   contains the query's rare term above a topically-similar distractor.
"""

from __future__ import annotations

import numpy as np

from vecdb.distance import Metric, normalize
from vecdb.embeddings import HashingEmbedder
from vecdb.index import FlatIndex, HNSWIndex, HNSWPQIndex
from vecdb.rerank import LateInteractionReranker


def _clustered(n, dim=64, seed=0, nclusters=50, spread=0.3):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((nclusters, dim)).astype(np.float32)
    a = rng.integers(0, nclusters, n)
    return normalize(centers[a] + spread * rng.standard_normal((n, dim)).astype(np.float32))


def bench_hnswpq(n=1500, dim=64, queries=100, k=10, seed=0):
    data = _clustered(n, dim, seed)
    q = _clustered(queries, dim, seed + 1)
    ids = list(range(n))

    flat = FlatIndex(dim, Metric.COSINE)
    flat.add_batch(ids, data)
    exact = [{r.id for r in flat.search(q[i], k)} for i in range(queries)]

    def recall(idx):
        tot = 0.0
        for i in range(queries):
            approx = {r.id for r in idx.search(q[i], k)}
            tot += len(approx & exact[i]) / k
        return tot / queries

    hnsw = HNSWIndex(dim, Metric.COSINE, ef_construction=120, ef_search=64, seed=seed)
    hnsw.add_batch(ids, data)

    print("== 1. HNSW-PQ memory-compressed index ==")
    print(f"dataset: {n} x {dim}d, recall@{k} vs exact flat\n")
    print(f"{'index':<22}{'bytes/vec':>10}{'total KB':>10}{'recall@10':>11}")
    print("-" * 53)
    print(f"{'HNSW (float32)':<22}{dim*4:>10}{n*dim*4/1024:>10.0f}{recall(hnsw):>11.3f}")
    for m in (16, 8):
        idx = HNSWPQIndex(dim, Metric.COSINE, m=m, ef_construction=120, ef_search=96, seed=seed)
        idx.add_batch(ids, data)
        print(f"{f'HNSW-PQ (m={m})':<22}{m:>10}{idx.memory_bytes()/1024:>10.1f}"
              f"{recall(idx):>11.3f}")
    print("\nPQ shrinks vector storage ~16-32x; recall trades off with code width")
    print("and ef_search. Pair with a rerank stage to recover top-k precision.")


def bench_rerank(trials=200, seed=0):
    rng = np.random.default_rng(seed)
    emb = HashingEmbedder(dim=512)
    rr = LateInteractionReranker(emb)
    topics = ["billing", "network", "storage", "auth", "scheduler", "cache"]
    filler = ("system service module component request response handler queue "
              "worker thread process buffer session client server protocol").split()

    pooled_first = 0   # single-vector (pooled) ranks the truly-relevant doc first
    maxsim_first = 0   # MaxSim reranks the truly-relevant doc first
    for t in range(trials):
        code = f"e{rng.integers(1000, 9999)}x"          # a rare identifier
        topic = topics[t % len(topics)]
        query = f"{code} {topic} timeout"
        # Relevant passage matches ALL query terms but buries them in a long body,
        # so pooling dilutes the signal.
        body = " ".join(rng.choice(filler, size=40))
        relevant = f"{body} the {code} {topic} timeout occurred {body}"
        # Distractor is SHORT and matches the topic strongly but lacks the code.
        distractor = f"{topic} {topic} timeout overview"

        dv = normalize(emb.encode([relevant, distractor]))
        qv = emb.encode_one(query)
        pooled_first += [relevant, distractor][int(np.argmax(dv @ qv))] == relevant

        rer = rr.rerank(query, [distractor, relevant])   # feed distractor first
        maxsim_first += rer[0].text == relevant

    print("\n== 2. Late-interaction (MaxSim) reranking ==")
    print(f"{trials} queries: rare code + topic, in a LONG relevant passage vs a")
    print("SHORT topical distractor (pooling dilutes the long passage's signal)")
    print(f"pooled single-vector picks the relevant passage first : {pooled_first/trials:.0%}")
    print(f"MaxSim late interaction picks it first                : {maxsim_first/trials:.0%}")


if __name__ == "__main__":
    bench_hnswpq()
    bench_rerank()
