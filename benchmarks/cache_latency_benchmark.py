"""Measure the latency win of the semantic cache on a realistic query stream.

Run with:  python benchmarks/cache_latency_benchmark.py

Builds a small RAG collection, then replays a stream of queries in which many are
paraphrases/repeats of earlier ones (the common RAG traffic pattern). Reports the
cache hit rate and the mean latency of cached hits vs. full-retrieval misses.
"""

from __future__ import annotations

import random
import statistics

from vecdb import Database, HashingEmbedder, RecursiveChunker
from vecdb.cache import CachedRAG, SemanticCache

DOCS = [
    "Pinecone is a managed vector database that handles indexing and scaling. "
    "It stores embeddings and serves low-latency similarity search over namespaces.",
    "HNSW is a graph-based approximate nearest neighbor index. It builds layered "
    "navigable small-world graphs and searches from the top layer down to the base.",
    "BM25 is a sparse lexical ranking function that rewards rare matching terms and "
    "is frequently combined with dense retrieval to form hybrid search.",
    "Product quantization compresses vectors by splitting them into sub-vectors and "
    "replacing each with a codebook id, cutting memory by an order of magnitude.",
    "Retrieval-augmented generation grounds a language model in retrieved context, "
    "so chunking quality and retrieval latency directly shape answer quality.",
]

BASE_QUERIES = [
    "how does approximate nearest neighbor search work",
    "what is hybrid search with bm25 and vectors",
    "how do you reduce the memory footprint of stored vectors",
    "why does chunking matter for RAG quality",
    "what is a managed vector database",
]

PARAPHRASES = {
    "how does approximate nearest neighbor search work": "how does approximate nearest neighbour search work",
    "what is hybrid search with bm25 and vectors": "what is hybrid search combining bm25 and vectors",
    "how do you reduce the memory footprint of stored vectors": "how to reduce memory footprint of stored vectors",
    "why does chunking matter for RAG quality": "why is chunking important for RAG quality",
    "what is a managed vector database": "what is a fully managed vector database",
}


def build_stream(n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    stream = []
    for _ in range(n):
        base = rng.choice(BASE_QUERIES)
        # 60% repeat/paraphrase of a seen query, 40% the base form.
        stream.append(PARAPHRASES[base] if rng.random() < 0.6 else base)
    return stream


def main() -> None:
    emb = HashingEmbedder(dim=512)
    db = Database("/tmp/vecdb_bench")
    col = db.create_collection("kb", embedder=emb)
    col.add_documents(DOCS, chunker=RecursiveChunker(max_chars=200))

    cache = SemanticCache(embedder=emb, hit_threshold=0.9)
    rag = CachedRAG(col, cache=cache, embedder=emb, k=3)

    stream = build_stream(200)
    hit_latency, miss_latency = [], []
    for q in stream:
        res = rag.query(q)
        (hit_latency if res.cached else miss_latency).append(res.latency_ms)

    print(f"queries              : {len(stream)}")
    print(f"cache hit rate       : {cache.stats.hit_rate:.1%}")
    print(f"unique cached entries: {len(cache)}")
    if miss_latency:
        print(f"mean MISS latency    : {statistics.mean(miss_latency):.3f} ms (full retrieval)")
    if hit_latency:
        print(f"mean HIT  latency    : {statistics.mean(hit_latency):.3f} ms (cache)")
    if hit_latency and miss_latency:
        speedup = statistics.mean(miss_latency) / statistics.mean(hit_latency)
        print(f"per-query speedup    : {speedup:.1f}x on a cache hit")


if __name__ == "__main__":
    main()
