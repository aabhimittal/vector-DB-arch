from vecdb import Database, HashingEmbedder, RecursiveChunker
from vecdb.cache import CachedRAG, SemanticCache
from vecdb.cache.chunk_cache import ChunkArtifactCache

DOCS = [
    "Pinecone is a managed vector database for semantic search over embeddings.",
    "HNSW is a graph index for approximate nearest neighbor search.",
    "BM25 is a sparse lexical ranking function used in hybrid retrieval.",
]


def _rag():
    emb = HashingEmbedder(dim=256)
    db = Database("/tmp/vecdb_cache_test")
    col = db.create_collection("kb", embedder=emb)
    col.add_documents(DOCS, chunker=RecursiveChunker(max_chars=200))
    cache = SemanticCache(embedder=emb, hit_threshold=0.9)
    return CachedRAG(col, cache=cache, embedder=emb)


def test_cached_rag_miss_then_hit():
    rag = _rag()
    first = rag.query("graph based nearest neighbor index")
    assert first.cached is False and first.hits
    second = rag.query("graph based nearest neighbor index")
    assert second.cached is True
    assert [h.id for h in first.hits] == [h.id for h in second.hits]


def test_cached_rag_hit_rate_tracked():
    rag = _rag()
    rag.query("sparse lexical ranking bm25")
    rag.query("sparse lexical ranking bm25")
    assert rag.cache.stats.hits >= 1


def test_chunk_artifact_cache_reuse():
    emb = HashingEmbedder(dim=128)
    cache = ChunkArtifactCache(compute=emb.encode)
    a = cache.get_or_compute(["chunk one", "chunk two"])
    assert cache.misses == 2 and cache.hits == 0
    b = cache.get_or_compute(["chunk two", "chunk three"])  # one reused
    assert cache.hits == 1 and cache.misses == 3
    assert len(cache) == 3
    # reused artifact is identical
    assert a[1].key == b[0].key
