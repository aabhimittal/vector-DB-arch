"""ColBERT-style late-interaction reranking (MaxSim).

Single-vector retrieval pools a whole passage into one embedding, which blurs
*which* words matched -- a query for a rare identifier can lose to a passage that
is topically similar but never mentions it.  ColBERT (Khattab & Zaharia, 2020)
fixes this with **late interaction**: represent the query and each candidate as a
*set* of per-token vectors and score them with **MaxSim** --

    score(q, d) = sum over query tokens  max over doc tokens  sim(q_i, d_j)

i.e. every query token finds its best-matching document token, and those matches
are summed.  It is applied as a *reranking* stage over the top-N candidates from
cheap single-vector retrieval, so the cost stays bounded.

This module implements the MaxSim mechanism on top of any token-level
:class:`~vecdb.embeddings.Embedder` (each token is embedded independently).  With
the default offline hashing embedder the token vectors capture character-n-gram
overlap, so MaxSim rewards exact / near term matches that pooled retrieval misses.
It is the ColBERT *scoring mechanism*, not a trained ColBERT checkpoint -- swap in
a real multi-vector encoder behind the same interface for production quality.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..distance import normalize
from ..embeddings import Embedder, HashingEmbedder

__all__ = ["RerankResult", "LateInteractionReranker", "maxsim"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str, max_tokens: int) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    return toks[:max_tokens]


def maxsim(query_mat: np.ndarray, doc_mat: np.ndarray) -> float:
    """MaxSim score between two sets of (normalised) token vectors.

    ``query_mat`` is ``(nq, dim)``, ``doc_mat`` is ``(nd, dim)``.  Returns the sum
    over query tokens of the maximum cosine similarity to any document token.
    """
    if query_mat.size == 0 or doc_mat.size == 0:
        return 0.0
    sims = query_mat @ doc_mat.T          # (nq, nd) cosine (rows are unit vectors)
    return float(sims.max(axis=1).sum())


@dataclass
class RerankResult:
    index: int          # position in the input candidate list
    score: float
    text: str


class LateInteractionReranker:
    def __init__(self, embedder: Embedder | None = None, max_tokens: int = 64) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.max_tokens = max_tokens
        self._doc_cache: dict[str, np.ndarray] = {}   # text -> token matrix

    def _encode_tokens(self, text: str) -> np.ndarray:
        toks = _tokens(text, self.max_tokens)
        if not toks:
            return np.zeros((0, self.embedder.dim), dtype=np.float32)
        return normalize(self.embedder.encode(toks))

    def _doc_matrix(self, text: str) -> np.ndarray:
        mat = self._doc_cache.get(text)
        if mat is None:
            mat = self._encode_tokens(text)
            self._doc_cache[text] = mat
        return mat

    def rerank(
        self, query: str, candidates: list[str], top_k: int | None = None
    ) -> list[RerankResult]:
        """Reorder ``candidates`` by MaxSim against ``query``, best first."""
        q_mat = self._encode_tokens(query)
        scored = [
            RerankResult(i, maxsim(q_mat, self._doc_matrix(text)), text)
            for i, text in enumerate(candidates)
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[: top_k or len(scored)]

    def clear_cache(self) -> None:
        self._doc_cache.clear()
