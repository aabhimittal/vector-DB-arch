"""LMCache-inspired semantic caching layer for RAG.

Reuses retrieved context / answers across semantically-equivalent queries to cut
latency, with quantization, eviction and tiering to bound the memory footprint.
"""

from .adaptive_gate import AdaptiveGate
from .cached_rag import CachedRAG, CachedResult
from .chunk_cache import ChunkArtifact, ChunkArtifactCache
from .eviction import LFU, LRU, CacheEntry, EvictionPolicy, SemanticDedup, TTLPolicy
from .prefetch import QueryPrefetcher
from .quantization import ProductQuantizer, ScalarQuantizer, kmeans
from .semantic_cache import CacheResult, CacheStats, SemanticCache
from .tiers import HotTier, TieredStore, WarmTier

__all__ = [
    "SemanticCache",
    "CacheResult",
    "CacheStats",
    "AdaptiveGate",
    "QueryPrefetcher",
    "CachedRAG",
    "CachedResult",
    "ChunkArtifact",
    "ChunkArtifactCache",
    "ScalarQuantizer",
    "ProductQuantizer",
    "kmeans",
    "EvictionPolicy",
    "LRU",
    "LFU",
    "TTLPolicy",
    "SemanticDedup",
    "CacheEntry",
    "HotTier",
    "WarmTier",
    "TieredStore",
]
