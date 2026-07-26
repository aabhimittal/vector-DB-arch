import numpy as np

from vecdb.database import QueryHit
from vecdb.embeddings import HashingEmbedder
from vecdb.rerank import LateInteractionReranker, maxsim, rerank_hits


def _emb():
    return HashingEmbedder(dim=512)


def test_maxsim_basic_properties():
    emb = _emb()
    a = np.vstack([emb.encode_one("alpha"), emb.encode_one("beta")])
    from vecdb.distance import normalize

    a = normalize(a)
    # identical sets: each query token matches itself (sim 1) -> score == nq
    assert abs(maxsim(a, a) - 2.0) < 1e-4
    assert maxsim(np.zeros((0, 512)), a) == 0.0


def test_exact_term_match_wins():
    rr = LateInteractionReranker(_emb())
    query = "rare token zx9quorum status"
    docs = [
        "a generic passage about system health and monitoring dashboards",
        "the zx9quorum status endpoint returns the current quorum health",
    ]
    res = rr.rerank(query, docs)
    assert res[0].index == 1 and res[0].score > res[1].score


def test_rerank_reorders_query_hits():
    emb = _emb()
    docs = [
        "unrelated content about weather and climate patterns",
        "the invoice total and tax calculation for order 12345",
    ]
    # Pretend pooled retrieval ranked the unrelated doc first.
    hits = [QueryHit(10, docs[0], 0.5, {}, None), QueryHit(11, docs[1], 0.4, {}, None)]
    reordered = rerank_hits("order 12345 invoice tax", hits, embedder=emb)
    assert reordered[0].id == 11


def test_doc_matrix_cached():
    rr = LateInteractionReranker(_emb())
    rr.rerank("q", ["some document text"])
    assert "some document text" in rr._doc_cache
    rr.clear_cache()
    assert not rr._doc_cache


def test_top_k_truncates():
    rr = LateInteractionReranker(_emb())
    docs = [f"document number {i} content" for i in range(5)]
    res = rr.rerank("document content", docs, top_k=2)
    assert len(res) == 2
