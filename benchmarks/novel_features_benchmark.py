"""Benchmark the three novel cache features.

Run with:  python benchmarks/novel_features_benchmark.py

1. PQVectorStore   -> memory footprint of the cache index (vs float32) + recall.
2. AdaptiveGate    -> converges the hit-threshold to hold a target precision on a
   stream where a known fraction of near-hits are actually wrong.
3. QueryPrefetcher -> prediction precision on a sessionised query stream.
"""

from __future__ import annotations

import random

import numpy as np

from vecdb.cache import AdaptiveGate, QueryPrefetcher, SemanticCache
from vecdb.distance import normalize
from vecdb.embeddings import HashingEmbedder
from vecdb.store import PQVectorStore, VecDBStore


def bench_memory(n=2000, dim=512):
    emb = HashingEmbedder(dim=dim)
    queries = [f"cache query number {i} about topic {i % 50}" for i in range(n)]
    vecs = emb.encode(queries)

    pq = PQVectorStore(dim, m=8, train_size=256)
    flat = VecDBStore(dim, index="flat")
    ids = [f"c{i}" for i in range(n)]
    pq.upsert(ids, vecs)
    flat.upsert(ids, vecs)

    def self_recall(store):
        return sum(any(h.id == ids[i] for h in store.query(vecs[i], k=5))
                   for i in range(0, n, 5)) / (n // 5)

    float_bytes = n * dim * 4
    print("== 1. PQVectorStore memory footprint ==")
    print(f"cached vectors        : {n} x {dim}d")
    print(f"float32 keys          : {float_bytes/1e6:8.2f} MB")
    print(f"PQ keys (m=8)         : {pq.memory_bytes()/1e6:8.2f} MB "
          f"({pq.compression_ratio():.0f}x smaller)")
    print(f"self-recall@5  float32: {self_recall(flat):.3f}   PQ: {self_recall(pq):.3f}")


def bench_adaptive_gate(n=1500, seed=0):
    # Simulate hits whose correctness depends on score: higher score -> more likely
    # correct. A fixed threshold can't track the crossover; the gate converges to
    # the threshold that holds the target precision.
    rng = random.Random(seed)
    start = 0.80
    gate = AdaptiveGate(threshold=start, target_precision=0.85, min_threshold=0.5,
                        max_threshold=0.99, step=0.003, ema=0.8, warmup=30)
    correct = []
    for _ in range(n):
        score = rng.uniform(0.70, 1.0)
        if gate.should_hit(score):
            p_correct = min(1.0, max(0.0, (score - 0.70) / 0.25))  # ramp 0.70->0.95
            hit_correct = rng.random() < p_correct
            gate.record(hit_correct)
            correct.append(hit_correct)
    achieved = np.mean(correct[-300:]) if correct else 0
    print("\n== 2. AdaptiveGate self-tuning ==")
    print(f"target precision      : {gate.target_precision:.2f}")
    print(f"threshold  {start:.2f} -> {gate.threshold:.3f}  "
          f"(converged toward target)")
    print(f"achieved precision    : {achieved:.3f} (last 300 hits)   "
          f"vs {np.mean(correct):.3f} over the whole run")


def bench_prefetch(sessions=200, seed=0):
    # Sessionised stream: each session walks a fixed A->B->C->D chain, so the next
    # query is highly predictable from the last.
    rng = random.Random(seed)
    topics = [[f"t{c}_{s}" for s in range(4)] for c in range(6)]
    pf = QueryPrefetcher(min_count=2, max_predictions=1)
    served = 0
    prefetch_would_hit = 0
    for _ in range(sessions):
        chain = rng.choice(topics)
        for i, key in enumerate(chain):
            preds = pf.predict()          # predict before serving
            pf.observe(key)               # then serve
            served += 1
            if key in preds:
                prefetch_would_hit += 1
    print("\n== 3. QueryPrefetcher prediction ==")
    print(f"served queries        : {served}")
    print(f"prefetch precision    : {pf.precision:.3f}")
    print(f"would-be hot hits     : {prefetch_would_hit}/{served} "
          f"({prefetch_would_hit/served:.0%}) turned cold->hot by prediction")


if __name__ == "__main__":
    bench_memory()
    bench_adaptive_gate()
    bench_prefetch()
