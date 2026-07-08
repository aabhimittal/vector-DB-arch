import importlib.util

import numpy as np
import pytest

from vecdb.embeddings import HashingEmbedder
from vecdb.store import VecDBStore

HAS_CHROMA = importlib.util.find_spec("chromadb") is not None


def _emb():
    return HashingEmbedder(dim=128)


def test_vecdb_store_upsert_query():
    emb = _emb()
    store = VecDBStore(128)
    store.upsert(
        ["a", "b", "c"],
        emb.encode(["red apple fruit", "blue ocean water", "green forest tree"]),
        [{"i": 0}, {"i": 1}, {"i": 2}],
        ["da", "db", "dc"],
    )
    assert store.count() == 3
    hit = store.query(emb.encode_one("red apple fruit"), k=1)[0]
    assert hit.id == "a" and hit.metadata["i"] == 0 and hit.document == "da"
    assert 0.0 <= hit.score <= 1.0001


def test_vecdb_store_delete_and_get():
    emb = _emb()
    store = VecDBStore(128, index="flat")
    store.upsert(["a", "b"], emb.encode(["one", "two"]))
    store.delete(["a"])
    assert store.count() == 1
    assert store.get("a") is None
    assert store.get("b") is not None


def test_vecdb_store_upsert_replace():
    emb = _emb()
    store = VecDBStore(128, index="flat")
    store.upsert(["a"], emb.encode(["cat"]))
    store.upsert(["a"], emb.encode(["dog"]), [{"v": 2}])
    assert store.count() == 1
    hit = store.query(emb.encode_one("dog"), k=1)[0]
    assert hit.id == "a" and hit.metadata["v"] == 2


@pytest.mark.skipif(not HAS_CHROMA, reason="chromadb not installed")
def test_chroma_store_parity():
    from vecdb.store import get_chroma_store

    emb = _emb()
    store = get_chroma_store(128, collection_name="test_parity")
    store.upsert(["a", "b"], emb.encode(["alpha term", "beta term"]), [{"i": 0}, {"i": 1}])
    assert store.count() == 2
    hit = store.query(emb.encode_one("alpha term"), k=1)[0]
    assert hit.id == "a"
