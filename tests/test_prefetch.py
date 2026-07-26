from vecdb.cache import QueryPrefetcher, SemanticCache
from vecdb.embeddings import HashingEmbedder


def test_learns_transitions_and_predicts():
    pf = QueryPrefetcher(min_count=2, max_predictions=2)
    # Train a repeating A -> B -> C pattern.
    for _ in range(3):
        for key in ("A", "B", "C"):
            pf.observe(key)
    assert pf.predict("A") == ["B"]
    assert pf.predict("B") == ["C"]


def test_min_count_filters_noise():
    pf = QueryPrefetcher(min_count=3)
    pf.observe("A")
    pf.observe("B")  # A->B seen once
    assert pf.predict("A") == []  # below min_count


def test_prediction_precision_tracked():
    pf = QueryPrefetcher(min_count=1)
    # establish A->B
    pf.observe("A"); pf.observe("B")
    # now predict after A, then actually go to B -> a correct prediction
    pf.observe("A")
    preds = pf.predict("A")
    assert preds == ["B"]
    pf.observe("B")  # matches prediction
    assert pf.precision > 0


def test_prefetcher_wired_into_cache_warm():
    emb = HashingEmbedder(dim=256)
    pf = QueryPrefetcher(min_count=1)
    c = SemanticCache(embedder=emb, hit_threshold=0.85, prefetcher=pf)
    # Build an A->B request pattern through the cache twice.
    for _ in range(2):
        for q in ("alpha topic one", "beta topic two"):
            r = c.get(q)
            if not r.hit:
                c.put(q, [q])
    nxt = c.predict_next()
    assert isinstance(nxt, list)
    c.warm(nxt)  # should not raise even if empty
