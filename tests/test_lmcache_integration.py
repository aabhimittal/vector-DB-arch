"""Tests for the optional LMCache+vLLM integration.

The GPU path can't run in CI, so these cover the pure helpers (prompt/env
building), the capability probe, and that the GPU-only engine fails with a clear
error when the dependencies are absent. The RAGKVServer flow is exercised with a
fake engine so the retrieval + two-layer-cache glue is tested without a GPU.
"""

import importlib.util

import pytest

from vecdb import Database, HashingEmbedder, RecursiveChunker
from vecdb.cache import SemanticCache
from vecdb.integrations import lmcache_vllm as L

HAS_VLLM = importlib.util.find_spec("vllm") is not None


def test_lmcache_available_returns_bool():
    assert isinstance(L.lmcache_available(), bool)


def test_env_config_defaults_and_overrides():
    env = L.lmcache_env_config(chunk_size=128, max_local_cpu_size_gb=10)
    assert env["LMCACHE_CHUNK_SIZE"] == "128"
    assert env["LMCACHE_LOCAL_CPU"] == "True"
    assert env["LMCACHE_MAX_LOCAL_CPU_SIZE"] == "10"
    env2 = L.lmcache_env_config(local_cpu=False, extra={"LMCACHE_REMOTE_URL": "redis://x"})
    assert env2["LMCACHE_LOCAL_CPU"] == "False"
    assert env2["LMCACHE_REMOTE_URL"] == "redis://x"


def test_build_rag_prompt_orders_context_before_question():
    prompt = L.build_rag_prompt(["chunk A", "chunk B"], "what is A?", system="SYS")
    assert prompt.startswith("SYS")
    assert prompt.index("chunk A") < prompt.index("what is A?")
    assert "[1] chunk A" in prompt and "[2] chunk B" in prompt


@pytest.mark.skipif(HAS_VLLM, reason="vllm present; skip the missing-dep assertion")
def test_engine_requires_gpu_deps():
    with pytest.raises(ImportError):
        L.LMCachevLLMEngine(model="dummy")


class _FakeEngine:
    """Stand-in for LMCachevLLMEngine; records prompts, returns canned text."""

    model = "fake"

    def __init__(self):
        self.calls = 0

    def generate(self, prompts, max_tokens=128, temperature=0.0):
        self.calls += 1
        return [f"answer::{p.splitlines()[-1]}" for p in prompts]


def _collection():
    emb = HashingEmbedder(dim=256)
    db = Database("/tmp/vecdb_lmcache_test")
    col = db.create_collection("kb", embedder=emb)
    col.add_documents(
        [
            "HNSW is a graph index for approximate nearest neighbor search.",
            "LMCache reuses KV caches across requests to cut time to first token.",
        ],
        chunker=RecursiveChunker(max_chars=160),
    )
    return col, emb


def test_rag_kv_server_generates_and_semantic_cache_short_circuits():
    col, emb = _collection()
    engine = _FakeEngine()
    cache = SemanticCache(embedder=emb, hit_threshold=0.9)
    server = L.RAGKVServer(col, engine, semantic_cache=cache, k=2)

    first = server.answer("what is LMCache")
    assert first.semantic_cache_hit is False
    assert first.answer.startswith("answer::")
    assert first.contexts
    assert engine.calls == 1

    second = server.answer("what is LMCache")  # exact repeat -> L0 hit, no engine call
    assert second.semantic_cache_hit is True
    assert engine.calls == 1  # engine was NOT called again
    assert second.answer == first.answer
