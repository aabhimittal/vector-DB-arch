"""BM25 sparse lexical index.

Dense vectors are strong at *meaning* but weak at *exact terms*: rare identifiers,
product codes, names and numbers that never made it into the embedding model's
training set.  BM25 -- the classic Okapi ranking function -- covers exactly that
gap, which is why every serious retrieval stack runs it alongside the vector
index.  Fusing the two (see :mod:`vecdb.fusion`) is the "hybrid search" that
Qdrant, Weaviate and Elasticsearch all expose.

This is a compact in-memory implementation with an inverted index, so scoring a
query only touches documents that share a term with it.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

__all__ = ["BM25Index"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._postings: dict[str, dict[int, int]] = defaultdict(dict)  # term -> {doc: tf}
        self._doc_len: dict[int, int] = {}
        self._total_len = 0

    @property
    def n_docs(self) -> int:
        return len(self._doc_len)

    @property
    def avg_len(self) -> float:
        return self._total_len / self.n_docs if self.n_docs else 0.0

    def add(self, id: int, text: str) -> None:
        id = int(id)
        if id in self._doc_len:
            self.remove(id)
        tokens = tokenize(text)
        self._doc_len[id] = len(tokens)
        self._total_len += len(tokens)
        counts: dict[str, int] = defaultdict(int)
        for tok in tokens:
            counts[tok] += 1
        for term, tf in counts.items():
            self._postings[term][id] = tf

    def remove(self, id: int) -> None:
        id = int(id)
        if id not in self._doc_len:
            return
        self._total_len -= self._doc_len.pop(id)
        for docs in self._postings.values():
            docs.pop(id, None)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        if not self.n_docs:
            return []
        scores: dict[int, float] = defaultdict(float)
        avg = self.avg_len
        for term in tokenize(query):
            postings = self._postings.get(term)
            if not postings:
                continue
            # Robertson-Sparck-Jones idf, floored at 0 to avoid negative weights.
            idf = math.log(1 + (self.n_docs - len(postings) + 0.5) / (len(postings) + 0.5))
            for doc, tf in postings.items():
                denom = tf + self.k1 * (1 - self.b + self.b * self._doc_len[doc] / avg)
                scores[doc] += idf * (tf * (self.k1 + 1)) / denom
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:k]
