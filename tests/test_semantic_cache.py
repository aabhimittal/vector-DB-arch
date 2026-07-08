import time

import numpy as np

from vecdb.cache import SemanticCache
from vecdb.cache.eviction import LFU, SemanticDedup
from vecdb.embeddings import HashingEmbedder


def _cache(**kw):
    return SemanticCache(embedder=HashingEmbedder(dim=256), **kw)


def test_miss_then_hit():
    c = _cache(hit_threshold=0.9)
    assert c.get("how do vector databases work").hit is False
    c.put("how do vector databases work", ["ctx"])
    r = c.get("how do vector databases work")
    assert r.hit and r.payload == ["ctx"]
    assert c.stats.hit_rate == 0.5


def test_threshold_blocks_unrelated_query():
    c = _cache(hit_threshold=0.95)
    c.put("photosynthesis in plants", ["bio"])
    r = c.get("stock market interest rates")
    assert r.hit is False


def test_ttl_expiry():
    c = _cache(hit_threshold=0.8, ttl=0.05)
    c.put("cached question", ["v"])
    assert c.get("cached question").hit
    time.sleep(0.08)
    assert c.get("cached question").hit is False


def test_verify_band_flags_borderline_hits():
    c = _cache(hit_threshold=0.99, verify_band=0.5)
    c.put("machine learning models", ["v"])
    r = c.get("machine learning model")  # close but below 0.99
    if r.hit:  # a hit inside the band must be flagged for verification
        assert r.needs_verify
        assert c.stats.verify_hits >= 1


def test_max_entries_eviction():
    c = _cache(hit_threshold=0.9, max_entries=3, eviction=LFU())
    for i in range(6):
        c.put(f"unique query number {i} alpha beta", [i])
    assert len(c) <= 3
    assert c.stats.evictions >= 3


def test_semantic_dedup_policy():
    dedup = SemanticDedup(threshold=0.9)
    c = _cache(hit_threshold=0.85, max_entries=2, eviction=dedup)
    c.put("vector database indexing", [1])
    c.put("vector database indexing methods", [2])  # near-duplicate
    c.put("completely different topic banana", [3])
    assert len(c) <= 2
