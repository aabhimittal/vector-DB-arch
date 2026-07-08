from vecdb.bm25 import BM25Index
from vecdb.fusion import reciprocal_rank_fusion


def test_bm25_ranks_relevant_doc_first():
    idx = BM25Index()
    idx.add(0, "the quick brown fox jumps over the lazy dog")
    idx.add(1, "a treatise on macroeconomic policy and inflation")
    idx.add(2, "foxes are clever animals that hunt at night")
    res = idx.search("fox", k=3)
    assert res[0][0] in (0, 2)
    assert 1 not in [doc for doc, _ in res]


def test_bm25_remove():
    idx = BM25Index()
    idx.add(0, "alpha beta")
    idx.add(1, "alpha gamma")
    idx.remove(0)
    res = idx.search("alpha", k=5)
    assert [doc for doc, _ in res] == [1]
    assert idx.n_docs == 1


def test_bm25_empty():
    idx = BM25Index()
    assert idx.search("anything") == []


def test_rrf_merges_and_orders():
    dense = [10, 20, 30]
    sparse = [30, 40, 10]
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    ids = [doc for doc, _ in fused]
    # 10 and 30 appear in both lists -> should outrank singletons 20/40.
    assert ids[0] in (10, 30)
    assert set(ids[:2]) == {10, 30}


def test_rrf_weights_bias():
    dense = [1, 2]
    sparse = [2, 1]
    fused = reciprocal_rank_fusion([dense, sparse], weights=[5.0, 1.0])
    assert fused[0][0] == 1  # dense-favoured


def test_rrf_weight_length_mismatch():
    try:
        reciprocal_rank_fusion([[1], [2]], weights=[1.0])
    except ValueError:
        return
    raise AssertionError("expected ValueError")
