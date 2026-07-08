import numpy as np

from vecdb.distance import Metric, cosine_distance, dot_distance, l2_distance, normalize, distance_fn


def test_normalize_unit_length():
    v = np.array([[3.0, 4.0]])
    out = normalize(v)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)


def test_normalize_handles_zero():
    out = normalize(np.zeros((1, 4)))
    assert np.all(np.isfinite(out))


def test_cosine_identical_is_zero():
    v = np.array([1.0, 2.0, 3.0])
    d = cosine_distance(v, v.reshape(1, -1))
    assert np.allclose(d, 0.0, atol=1e-6)


def test_cosine_orthogonal_is_one():
    a = np.array([1.0, 0.0])
    b = np.array([[0.0, 1.0]])
    assert np.allclose(cosine_distance(a, b), 1.0, atol=1e-6)


def test_l2_distance_values():
    a = np.array([0.0, 0.0])
    b = np.array([[3.0, 4.0]])
    assert np.allclose(l2_distance(a, b), 25.0)  # squared


def test_dot_distance_is_negative_similarity():
    a = np.array([1.0, 1.0])
    b = np.array([[2.0, 2.0]])
    assert np.allclose(dot_distance(a, b), -4.0)


def test_distance_fn_dispatch():
    assert distance_fn(Metric.COSINE) is cosine_distance
    assert distance_fn("l2") is l2_distance
