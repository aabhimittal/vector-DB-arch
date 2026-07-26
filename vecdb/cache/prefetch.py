"""Predictive prefetching for the semantic cache.

RAG query streams are not random: a user (or an agent workflow) asks related
questions in sequence, so the *next* query is often predictable from the last
one.  :class:`QueryPrefetcher` learns a first-order Markov model over cache keys
-- "after serving key A, which key was requested next?" -- and, on each lookup,
names the keys most likely to be needed next so the caller can warm them into the
hot tier before they are asked for.

This turns future cache hits from cold (disk/warm tier) into hot, and lets an
application pre-run expensive retrieval during the idle gap between turns.  The
model is a couple of dictionaries of counts -- O(1) to update, O(candidates) to
predict -- and it degrades gracefully to "no prediction" until it has seen a few
transitions.
"""

from __future__ import annotations

from collections import defaultdict


class QueryPrefetcher:
    def __init__(self, min_count: int = 2, max_predictions: int = 3) -> None:
        self.min_count = min_count
        self.max_predictions = max_predictions
        self._trans: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._last: str | None = None
        self._predicted_last: list[str] = []
        self.hits = 0          # predicted key that was actually requested next
        self.predictions = 0

    def observe(self, key: str) -> None:
        """Record that ``key`` was just requested, updating the transition model."""
        if self._last is not None and self._last != key:
            if self._predicted_last and key in self._predicted_last:
                self.hits += 1
            self._trans[self._last][key] += 1
        self._last = key
        self._predicted_last: list[str] = []

    def predict(self, key: str | None = None) -> list[str]:
        """Return the most likely next keys after ``key`` (defaults to the last)."""
        src = key if key is not None else self._last
        if src is None or src not in self._trans:
            self._predicted_last = []
            return []
        nexts = self._trans[src]
        ranked = sorted(
            (kv for kv in nexts.items() if kv[1] >= self.min_count),
            key=lambda kv: kv[1],
            reverse=True,
        )
        preds = [k for k, _ in ranked[: self.max_predictions]]
        self._predicted_last = preds
        self.predictions += len(preds)
        return preds

    @property
    def precision(self) -> float:
        """Fraction of predicted keys that turned out to be the next request."""
        return self.hits / self.predictions if self.predictions else 0.0
