import numpy as np

from vecdb.distance import normalize
from vecdb.store import PQVectorStore


def _clustered(n, dim=64, seed=0, nclusters=30, spread=0.3):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((nclusters, dim)).astype(np.float32)
    a = rng.integers(0, nclusters, n)
    return normalize(centers[a] + spread * rng.standard_normal((n, dim)).astype(np.float32))


def test_exact_mode_before_training():
    st = PQVectorStore(64, m=8, train_size=1000)  # never reached
    data = _clustered(50)
    st.upsert([f"q{i}" for i in range(50)], data)
    assert not st._trained
    assert st.compression_ratio() == 1.0
    hit = st.query(data[3], k=1)[0]
    assert hit.id == "q3"


def test_trains_and_compresses():
    st = PQVectorStore(64, m=8, train_size=200)
    data = _clustered(400)
    st.upsert([f"q{i}" for i in range(400)], data, [{"i": i} for i in range(400)])
    assert st._trained
    assert st.count() == 400
    assert st.compression_ratio() > 20  # 64*4 bytes -> 8 bytes ~ 32x
    # metadata survives training/compaction
    hit = st.query(data[10], k=1)[0]
    assert hit.metadata["i"] == 10


def test_adc_self_recall_high():
    st = PQVectorStore(64, m=8, train_size=200)
    data = _clustered(500)
    st.upsert([f"q{i}" for i in range(500)], data)
    found = sum(any(h.id == f"q{i}" for h in st.query(data[i], k=5)) for i in range(120))
    assert found / 120 >= 0.9


def test_delete_and_compaction():
    st = PQVectorStore(64, m=8, train_size=100)
    data = _clustered(300)
    ids = [f"q{i}" for i in range(300)]
    st.upsert(ids, data)
    st.delete(ids[:200])  # over half -> triggers compaction
    assert st.count() == 100
    assert st.get("q0") is None and st.get("q250") is not None
    res = st.query(data[250], k=3)
    assert all(h.id.startswith("q") for h in res)


def test_replace_existing_id():
    st = PQVectorStore(64, m=8, train_size=50)
    data = _clustered(80)
    ids = [f"q{i}" for i in range(80)]
    st.upsert(ids, data)
    # move q0 onto q79's location; a query near q79 should now also surface q0
    st.upsert(["q0"], data[79:80])
    assert st.count() == 80
    res = st.query(data[79], k=5)
    assert "q0" in [h.id for h in res]


def test_dim_divisible_by_m():
    try:
        PQVectorStore(63, m=8)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
