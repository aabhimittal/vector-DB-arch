import numpy as np
import pytest

from vecdb.distance import Metric
from vecdb.index import FlatIndex, HNSWIndex


def _random_data(n=500, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, dim)).astype(np.float32)


def _recall(approx, exact):
    exact_set = {r.id for r in exact}
    hit = sum(1 for r in approx if r.id in exact_set)
    return hit / len(exact)


@pytest.mark.parametrize("metric", [Metric.COSINE, Metric.L2, Metric.DOT])
def test_flat_matches_bruteforce(metric):
    data = _random_data()
    idx = FlatIndex(dim=data.shape[1], metric=metric)
    idx.add_batch(list(range(len(data))), data)
    q = data[7]
    res = idx.search(q, k=1)
    assert res[0].id == 7  # a point is its own nearest neighbour


def test_hnsw_high_recall_vs_flat():
    data = _random_data(n=800, dim=48)
    ids = list(range(len(data)))
    flat = FlatIndex(dim=48, metric=Metric.COSINE)
    flat.add_batch(ids, data)
    hnsw = HNSWIndex(dim=48, metric=Metric.COSINE, M=16, ef_construction=200, ef_search=100, seed=1)
    hnsw.add_batch(ids, data)

    rng = np.random.default_rng(99)
    recalls = []
    for _ in range(30):
        q = rng.standard_normal(48).astype(np.float32)
        exact = flat.search(q, k=10)
        approx = hnsw.search(q, k=10)
        recalls.append(_recall(approx, exact))
    assert np.mean(recalls) >= 0.9


def test_hnsw_len_and_empty_search():
    idx = HNSWIndex(dim=8)
    assert len(idx) == 0
    assert idx.search(np.zeros(8), k=5) == []
    idx.add(0, np.ones(8))
    assert len(idx) == 1
    assert idx.search(np.ones(8), k=5)[0].id == 0


def test_hnsw_dim_validation():
    idx = HNSWIndex(dim=4)
    with pytest.raises(ValueError):
        idx.add(0, np.ones(5))
