"""Optional integration with the *real* LMCache + vLLM KV cache (GPU only).

Everything else in this repo is an LMCache-*inspired* semantic cache that runs on
CPU.  This module is the bridge to the genuine article: it wires this repo's
vector database in as the **retrieval** layer feeding a vLLM engine whose KV cache
is offloaded/reused by **LMCache** (``LMCacheConnectorV1``).

It imports ``vllm`` and ``lmcache`` **lazily**, exactly like the optional ChromaDB
backend, so importing this module never fails on a CPU-only box.  The heavy,
GPU-only classes raise a clear error if the dependencies (or a CUDA device) are
missing; the prompt/config helpers are pure Python and are unit-tested everywhere.

Run it on Colab or Kaggle with the notebooks in ``notebooks/``.

Grounded on the LMCache docs (docs.lmcache.ai): enable via vLLM's
``KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both")`` and
configure LMCache through ``LMCACHE_*`` environment variables.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Sequence

__all__ = [
    "lmcache_available",
    "lmcache_env_config",
    "build_rag_prompt",
    "DEFAULT_SYSTEM_PROMPT",
    "LMCachevLLMEngine",
    "RAGKVServer",
    "RAGAnswer",
]

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using ONLY the provided "
    "context. If the context is insufficient, say so."
)


# --------------------------------------------------------------------- helpers
def lmcache_available() -> bool:
    """True iff ``vllm`` + ``lmcache`` import and a CUDA device is visible."""
    try:
        import importlib.util

        if importlib.util.find_spec("vllm") is None:
            return False
        if importlib.util.find_spec("lmcache") is None:
            return False
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def lmcache_env_config(
    chunk_size: int = 256,
    local_cpu: bool = True,
    max_local_cpu_size_gb: float = 5.0,
    extra: dict | None = None,
) -> dict[str, str]:
    """Build the ``LMCACHE_*`` environment mapping (pure; no side effects).

    Mirrors the env vars documented in the LMCache quickstart. Apply the result
    with :func:`apply_env` before constructing the engine.
    """
    env = {
        "LMCACHE_CHUNK_SIZE": str(chunk_size),
        "LMCACHE_LOCAL_CPU": "True" if local_cpu else "False",
        "LMCACHE_MAX_LOCAL_CPU_SIZE": str(max_local_cpu_size_gb),
    }
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    return env


def apply_env(env: dict[str, str]) -> None:
    """Set the given environment variables in ``os.environ``."""
    os.environ.update(env)


def build_rag_prompt(
    context_chunks: Sequence[str],
    question: str,
    system: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Assemble a RAG prompt with the retrieved context as a reusable prefix.

    The stable context block is placed *before* the (variable) question so that
    LMCache can reuse the KV of context chunks that recur across queries -- the
    whole point of pairing retrieval with a KV cache.
    """
    context = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context_chunks))
    return f"{system}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


# ------------------------------------------------------------------- GPU engine
class LMCachevLLMEngine:
    """Thin wrapper around a vLLM ``LLM`` with the LMCache KV connector enabled.

    Construction is GPU-only. All heavy imports happen here so that merely
    importing this module stays cheap and safe on CPU.
    """

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.85,
        chunk_size: int = 256,
        max_local_cpu_size_gb: float = 5.0,
        kv_role: str = "kv_both",
        env_extra: dict | None = None,
        **llm_kwargs,
    ) -> None:
        try:
            from vllm import LLM, SamplingParams
            from vllm.config import KVTransferConfig
        except ImportError as exc:  # pragma: no cover - GPU-only path
            raise ImportError(
                "LMCachevLLMEngine requires 'vllm' and 'lmcache' on a CUDA machine. "
                "Install with `pip install vecdb[serving]` and run on a GPU "
                "(see the Colab/Kaggle notebooks in notebooks/)."
            ) from exc

        apply_env(
            lmcache_env_config(
                chunk_size=chunk_size,
                max_local_cpu_size_gb=max_local_cpu_size_gb,
                extra=env_extra,
            )
        )
        self._SamplingParams = SamplingParams
        ktc = KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role=kv_role)
        self.model = model
        self.llm = LLM(
            model=model,
            kv_transfer_config=ktc,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            **llm_kwargs,
        )

    def generate(
        self, prompts: Sequence[str], max_tokens: int = 128, temperature: float = 0.0
    ) -> list[str]:
        params = self._SamplingParams(temperature=temperature, max_tokens=max_tokens)
        outputs = self.llm.generate(list(prompts), params)
        return [o.outputs[0].text for o in outputs]


# --------------------------------------------------------------------- RAG glue
@dataclass
class RAGAnswer:
    query: str
    answer: str
    contexts: list[str]
    latency_ms: float
    semantic_cache_hit: bool = False
    meta: dict = field(default_factory=dict)


class RAGKVServer:
    """RAG server: this repo's retrieval + vLLM/LMCache generation.

    Two caching layers stack here:

    * **L0 semantic cache** (CPU, this repo): a near-duplicate query returns a
      stored answer and skips retrieval *and* generation entirely.
    * **L1/L2 KV cache** (LMCache): on a miss, retrieved context chunks that recur
      across queries have their KV reused inside vLLM, cutting prefill / TTFT.

    ``collection`` is a :class:`vecdb.database.Collection`; ``engine`` is an
    :class:`LMCachevLLMEngine` (or any object with a compatible ``generate``).
    """

    def __init__(
        self,
        collection,
        engine: "LMCachevLLMEngine",
        semantic_cache=None,
        k: int = 4,
        mode: str = "hybrid",
        system: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = 128,
    ) -> None:
        self.collection = collection
        self.engine = engine
        self.semantic_cache = semantic_cache
        self.k = k
        self.mode = mode
        self.system = system
        self.max_tokens = max_tokens

    def answer(self, query: str, k: int | None = None) -> RAGAnswer:
        start = time.perf_counter()
        # L0: semantic query cache (skip retrieval + generation on a near-dup).
        if self.semantic_cache is not None:
            cached = self.semantic_cache.get(query)
            if cached.hit:
                payload = cached.payload
                return RAGAnswer(
                    query=query,
                    answer=payload["answer"],
                    contexts=payload["contexts"],
                    latency_ms=(time.perf_counter() - start) * 1e3,
                    semantic_cache_hit=True,
                )

        hits = self.collection.query(query, k=k or self.k, mode=self.mode)
        contexts = [h.text for h in hits]
        prompt = build_rag_prompt(contexts, query, self.system)
        answer = self.engine.generate([prompt], max_tokens=self.max_tokens)[0]

        if self.semantic_cache is not None:
            self.semantic_cache.put(query, {"answer": answer, "contexts": contexts})

        return RAGAnswer(
            query=query,
            answer=answer,
            contexts=contexts,
            latency_ms=(time.perf_counter() - start) * 1e3,
            semantic_cache_hit=False,
            meta={"model": getattr(self.engine, "model", "unknown")},
        )

    def answer_batch(self, queries: Sequence[str]) -> list[RAGAnswer]:
        return [self.answer(q) for q in queries]
