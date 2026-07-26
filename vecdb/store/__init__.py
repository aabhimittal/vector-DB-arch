"""Backend-agnostic vector stores (vecdb built-in + optional ChromaDB)."""

from .base import StoreHit, VectorStore
from .pq_store import PQVectorStore
from .vecdb_store import VecDBStore

__all__ = ["StoreHit", "VectorStore", "VecDBStore", "PQVectorStore", "get_chroma_store"]


def get_chroma_store(*args, **kwargs):
    """Lazily construct a :class:`ChromaStore` (keeps ``chromadb`` optional)."""
    from .chroma_store import ChromaStore

    return ChromaStore(*args, **kwargs)
