"""Optional integrations with external serving stacks (GPU-only extras).

These modules import heavy dependencies lazily, so importing this package on a
CPU-only machine is always safe.
"""

from .lmcache_vllm import (
    DEFAULT_SYSTEM_PROMPT,
    LMCachevLLMEngine,
    RAGAnswer,
    RAGKVServer,
    build_rag_prompt,
    lmcache_available,
    lmcache_env_config,
)

__all__ = [
    "lmcache_available",
    "lmcache_env_config",
    "build_rag_prompt",
    "DEFAULT_SYSTEM_PROMPT",
    "LMCachevLLMEngine",
    "RAGAnswer",
    "RAGKVServer",
]
