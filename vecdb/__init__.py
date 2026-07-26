"""vecdb -- a novel, from-scratch vector database architecture.

A compact but complete retrieval stack built on nothing heavier than ``numpy``:

* pluggable **embeddings** (offline hashing embedder + optional transformers)
* three **chunking** strategies incl. an adaptive semantic chunker
* an **HNSW** index implemented from scratch, plus an exact flat baseline
* a **BM25** sparse index and **Reciprocal Rank Fusion** for hybrid search
* a persistent, Chroma-style **Collection / Database** API

See the README for the design write-up and benchmarks.
"""

from .bm25 import BM25Index
from .chunking import (
    Chunk,
    Chunker,
    FixedTokenChunker,
    RecursiveChunker,
    SemanticChunker,
)
from .cache import (
    AdaptiveGate,
    CachedRAG,
    ChunkArtifactCache,
    ProductQuantizer,
    QueryPrefetcher,
    ScalarQuantizer,
    SemanticCache,
)
from .database import Collection, Database, QueryHit, Record
from .distance import Metric
from .embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from .fusion import reciprocal_rank_fusion
from .index import FlatIndex, HNSWIndex, HNSWPQIndex, SearchResult, VectorIndex
from .parallel import AutoregressiveGenerator, DiffusionGenerator, ParallelPipeline
from .rerank import LateInteractionReranker, rerank_hits
from .store import PQVectorStore, VecDBStore, VectorStore

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "BM25Index",
    "Chunk",
    "Chunker",
    "FixedTokenChunker",
    "RecursiveChunker",
    "SemanticChunker",
    "Collection",
    "Database",
    "QueryHit",
    "Record",
    "Metric",
    "Embedder",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "reciprocal_rank_fusion",
    "FlatIndex",
    "HNSWIndex",
    "HNSWPQIndex",
    "SearchResult",
    "VectorIndex",
    "LateInteractionReranker",
    "rerank_hits",
    "VecDBStore",
    "PQVectorStore",
    "VectorStore",
    "SemanticCache",
    "AdaptiveGate",
    "QueryPrefetcher",
    "CachedRAG",
    "ChunkArtifactCache",
    "ScalarQuantizer",
    "ProductQuantizer",
    "AutoregressiveGenerator",
    "DiffusionGenerator",
    "ParallelPipeline",
]
