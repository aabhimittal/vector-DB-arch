import numpy as np

from vecdb.cache.quantization import ProductQuantizer, ScalarQuantizer, kmeans
from vecdb.distance import normalize


def _data(n=400, dim=64, seed=0):
    rng = np.random.default_rng(seed)
    return normalize(rng.standard_normal((n, dim)).astype(np.float32))


def test_kmeans_deterministic_and_partitions():
    data = _data(200, 16)
    c1, a1 = kmeans(data, k=8, seed=3)
    c2, a2 = kmeans(data, k=8, seed=3)
    assert np.array_equal(a1, a2)
    assert c1.shape == (8, 16)
    assert set(np.unique(a1)).issubset(set(range(8)))


def test_scalar_quantizer_roundtrip_small_error():
    data = _data()
    sq = ScalarQuantizer().fit(data)
    codes = sq.encode(data)
    recon = sq.decode(codes)
    assert codes.dtype == np.uint8
    assert np.abs(recon - data).mean() < 0.02
    assert ScalarQuantizer.bytes_per_vector(64) == 64  # vs 256 for float32


def test_product_quantizer_compression_and_recall():
    data = _data(500, 64)
    pq = ProductQuantizer(m=8, nbits=8, seed=0).fit(data)
    codes = pq.encode(data)
    assert codes.shape == (500, 8)
    assert pq.bytes_per_vector() == 8  # 32x smaller than 256B float32

    # Asymmetric distance should rank a vector's own code as (near) closest.
    correct = 0
    for i in range(50):
        d = pq.asymmetric_distances(data[i], codes)
        if d.argmin() == i:
            correct += 1
    assert correct >= 40  # >=80% top-1 recall under 32x compression


def test_product_quantizer_requires_divisible_dim():
    pq = ProductQuantizer(m=7)
    try:
        pq.fit(_data(50, 64))  # 64 % 7 != 0
    except ValueError:
        return
    raise AssertionError("expected ValueError")
