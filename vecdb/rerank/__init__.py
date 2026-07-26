"""Reranking stages that refine single-vector retrieval results."""

from __future__ import annotations

from ..embeddings import Embedder
from .late_interaction import LateInteractionReranker, RerankResult, maxsim

__all__ = ["LateInteractionReranker", "RerankResult", "maxsim", "rerank_hits"]


def rerank_hits(query, hits, embedder: Embedder | None = None, top_k: int | None = None,
                reranker: LateInteractionReranker | None = None):
    """Reorder a list of :class:`~vecdb.database.QueryHit` by MaxSim late interaction.

    Retrieval fetches a broad candidate set with cheap pooled vectors; this
    reorders them with token-level MaxSim so exact-term matches rise. Returns a new
    list of the same hit objects in reranked order (truncated to ``top_k``).
    """
    reranker = reranker or LateInteractionReranker(embedder)
    ranked = reranker.rerank(query, [h.text for h in hits], top_k=top_k)
    return [hits[r.index] for r in ranked]
