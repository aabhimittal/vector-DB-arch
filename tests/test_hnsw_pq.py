import numpy as np
import pytest

from vecdb.distance import Metric, normalize
from vecdb.index import FlatIndex, HNSWPQIndex


def _clustered(n, dim=64, seed=0, nclusters=40, spread=0.3):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((nclusters, dim)).astype(np.float32)
    a = rng.integers(0, nclusters, n)
    return normalize(centers[a] + spread * rng.standard_normal((n, dim)).astype(np.float32))


def test_add_batch_trains_and_searches():
    data = _clustered(400)
    idx = HNSWPQIndex(64, m=8, ef_construction=100, seed=1)
    idx.add_batch(list(range(len(data))), data)
    assert idx._trained and len(idx) == 400
    res = idx.search(data[5], k=5)
    assert res and res[0].id == 5  # a point should find itself first


def test_memory_compression():
    data = _clustered(300)
    idx = HNSWPQIndex(64, m=8, seed=0)
    idx.add_batch(list(range(len(data))), data)
    assert idx.memory_bytes() == 300 * 8
    assert idx.compression_ratio() == (64 * 4) / 8  # 32x


def test_recall_reasonable_vs_flat():
    data = _clustered(500, seed=2)
    q = _clustered(40, seed=99)
    ids = list(range(len(data)))
    flat = FlatIndex(64, Metric.COSINE)
    flat.add_batch(ids, data)
    idx = HNSWPQIndex(64, Metric.COSINE, m=8, ef_construction=120, ef_search=100, seed=3)
    idx.add_batch(ids, data)
    recalls = []
    for i in range(len(q)):
        exact = {r.id for r in flat.search(q[i], 10)}
        approx = {r.id for r in idx.search(q[i], 10)}
        recalls.append(len(exact & approx) / 10)
    assert np.mean(recalls) >= 0.4  # 32x compression trades some recall


def test_untrained_add_raises_and_search_empty():
    idx = HNSWPQIndex(64, m=8)
    with pytest.raises(RuntimeError):
        idx.add(0, np.ones(64))
    assert idx.search(np.ones(64), k=5) == []


def test_rejects_dot_and_bad_dim():
    with pytest.raises(ValueError):
        HNSWPQIndex(64, metric="dot")
    with pytest.raises(ValueError):
        HNSWPQIndex(63, m=8)  # 63 not divisible by 8


def test_explicit_fit_then_add():
    data = _clustered(200)
    idx = HNSWPQIndex(64, m=8, seed=0)
    idx.fit(data)
    for i, v in enumerate(data):
        idx.add(i, v)
    assert len(idx) == 200
    assert idx.search(data[10], k=3)[0].id == 10
