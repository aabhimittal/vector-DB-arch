import numpy as np

from vecdb import Database, HashingEmbedder, RecursiveChunker, SemanticChunker

DOCS = [
    "Pinecone is a managed vector database. It handles indexing and scaling for you. "
    "Developers use it to store embeddings for semantic search.",
    "HNSW is a graph based approximate nearest neighbor algorithm. It builds multiple "
    "layers of navigable small world graphs. Search descends from the top layer to the bottom.",
    "BM25 is a sparse lexical ranking function. It rewards rare matching terms. "
    "It is often combined with dense retrieval for hybrid search.",
]


def _make_collection():
    db = Database("/tmp/vecdb_test_ignore")
    emb = HashingEmbedder(dim=512)
    col = db.create_collection("kb", embedder=emb)
    col.add_documents(DOCS, chunker=RecursiveChunker(max_chars=200))
    return db, col


def test_add_and_query_dense():
    _, col = _make_collection()
    assert len(col) > 0
    hits = col.query("graph nearest neighbor layers", k=3, mode="dense")
    assert hits
    assert any("HNSW" in h.text or "graph" in h.text for h in hits)


def test_sparse_query_exact_term():
    _, col = _make_collection()
    hits = col.query("BM25", k=3, mode="sparse")
    assert hits and "BM25" in hits[0].text


def test_hybrid_query_returns_k():
    _, col = _make_collection()
    hits = col.query("vector database semantic search", k=2, mode="hybrid")
    assert len(hits) <= 2 and len(hits) >= 1


def test_semantic_chunker_integration():
    db = Database("/tmp/vecdb_test_ignore2")
    emb = HashingEmbedder(dim=256)
    col = db.create_collection("sem", embedder=emb)
    ids = col.add_documents(DOCS, chunker=SemanticChunker(emb, min_sentences=1))
    assert len(ids) >= len(DOCS)


def test_persistence_roundtrip(tmp_path):
    emb = HashingEmbedder(dim=256)
    db = Database(tmp_path)
    col = db.create_collection("kb", embedder=emb)
    col.add_documents(DOCS, chunker=RecursiveChunker(max_chars=200))
    before = col.query("hybrid search lexical", k=3, mode="hybrid")
    db.save()

    db2 = Database(tmp_path)
    loaded = db2.load_collection("kb", HashingEmbedder(dim=256))
    after = loaded.query("hybrid search lexical", k=3, mode="hybrid")
    assert [h.id for h in before] == [h.id for h in after]
    assert len(loaded) == len(col)


def test_metadata_preserved():
    db = Database("/tmp/vecdb_test_ignore3")
    emb = HashingEmbedder(dim=128)
    col = db.create_collection("meta", embedder=emb)
    col.add_texts(["hello"], metadatas=[{"source": "unit-test"}], document_ids=["d1"])
    hit = col.query("hello", k=1, mode="dense")[0]
    assert hit.metadata["source"] == "unit-test"
    assert hit.document_id == "d1"
