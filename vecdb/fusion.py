"""Rank fusion for hybrid (dense + sparse) retrieval.

Dense and sparse scores live on incomparable scales, so you cannot simply add a
cosine distance to a BM25 score.  Reciprocal Rank Fusion (Cormack et al., 2009)
sidesteps this by fusing on *rank* rather than raw score:

    RRF(d) = sum_over_result_lists( 1 / (k + rank_in_list(d)) )

It is parameter-light, robust, and the default fusion in most hybrid engines.
This module also offers a weighted variant so callers can bias toward dense or
sparse retrieval.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

__all__ = ["reciprocal_rank_fusion"]


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[int]],
    k: int = 60,
    weights: Sequence[float] | None = None,
    top_n: int | None = None,
) -> list[tuple[int, float]]:
    """Fuse several ranked ID lists into one.

    Parameters
    ----------
    result_lists:
        Each element is an ordered list of document IDs, best-first.
    k:
        RRF damping constant; larger ``k`` flattens the contribution of top ranks.
    weights:
        Optional per-list weights (defaults to 1.0 each).
    top_n:
        Truncate the fused output to this many results.
    """
    if weights is None:
        weights = [1.0] * len(result_lists)
    if len(weights) != len(result_lists):
        raise ValueError("weights must match the number of result lists")

    scores: dict[int, float] = defaultdict(float)
    for results, weight in zip(result_lists, weights):
        for rank, doc_id in enumerate(results):
            scores[doc_id] += weight / (k + rank + 1)

    fused = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return fused[:top_n] if top_n is not None else fused
