import numpy as np

from vecdb.embeddings import HashingEmbedder


def test_deterministic():
    emb = HashingEmbedder(dim=128)
    a = emb.encode(["hello world"])
    b = emb.encode(["hello world"])
    assert np.allclose(a, b)


def test_shape_and_norm():
    emb = HashingEmbedder(dim=64)
    out = emb.encode(["one", "two", "three"])
    assert out.shape == (3, 64)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


def test_similar_strings_closer_than_unrelated():
    emb = HashingEmbedder(dim=512)
    run = emb.encode_one("running quickly")
    runs = emb.encode_one("runs quick")
    unrelated = emb.encode_one("banana pancake syrup")
    assert float(run @ runs) > float(run @ unrelated)


def test_encode_one():
    emb = HashingEmbedder(dim=32)
    v = emb.encode_one("solo")
    assert v.shape == (32,)
