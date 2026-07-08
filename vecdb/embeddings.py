"""Pluggable embedding providers.

The library ships with a **zero-dependency** deterministic embedder so that the
whole stack (chunking, indexing, hybrid retrieval) runs offline with nothing but
``numpy``.  For production-quality *semantic* vectors, drop in
:class:`SentenceTransformerEmbedder`, which lazily imports ``sentence-transformers``.

Every embedder implements the small :class:`Embedder` interface, so collections
are agnostic to where their vectors come from.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from typing import Iterable, Sequence

import numpy as np

from .distance import normalize

__all__ = ["Embedder", "HashingEmbedder", "SentenceTransformerEmbedder"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Embedder(ABC):
    """Abstract base class for embedding providers."""

    #: Dimensionality of the vectors produced by this embedder.
    dim: int

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a batch of strings into a ``(len(texts), dim)`` float32 array."""

    def encode_one(self, text: str) -> np.ndarray:
        """Convenience wrapper returning a single ``(dim,)`` vector."""
        return self.encode([text])[0]

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        return self.encode(texts)


class HashingEmbedder(Embedder):
    """Deterministic, offline embedder based on hashed character n-grams.

    Each token is expanded into character n-grams (plus the whole token); every
    gram is hashed into one of ``dim`` buckets with a sub-linear tf weighting.
    Because it uses character n-grams rather than whole-word hashing, it captures
    a degree of morphological similarity (``run`` / ``running``) that plain
    bag-of-words hashing misses -- enough to make the retrieval demos meaningful
    without downloading a model.

    It is *not* a substitute for a trained sentence encoder; for true semantic
    search use :class:`SentenceTransformerEmbedder`.  It is, however, fully
    reproducible and dependency-free, which makes it ideal for tests and CI.
    """

    def __init__(self, dim: int = 256, ngram_range: tuple[int, int] = (3, 5)) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.ngram_range = ngram_range

    def _grams(self, token: str) -> Iterable[str]:
        yield token
        padded = f"#{token}#"
        lo, hi = self.ngram_range
        for n in range(lo, hi + 1):
            if len(padded) < n:
                continue
            for i in range(len(padded) - n + 1):
                yield padded[i : i + n]

    def _bucket(self, gram: str) -> tuple[int, float]:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        bucket = h % self.dim
        sign = 1.0 if (h >> 63) & 1 else -1.0  # signed hashing reduces collisions
        return bucket, sign

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in _tokenize(text):
                for gram in self._grams(token):
                    bucket, sign = self._bucket(gram)
                    out[row, bucket] += sign
        # Sub-linear scaling tames very frequent grams before normalisation.
        out = np.sign(out) * np.log1p(np.abs(out))
        return normalize(out)


class SentenceTransformerEmbedder(Embedder):
    """Wrapper around a ``sentence-transformers`` model (optional dependency).

    Imported lazily so that installing ``sentence-transformers`` is only required
    if you actually construct this class.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", **kwargs) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "SentenceTransformerEmbedder requires the 'sentence-transformers' "
                "package. Install it with `pip install vecdb[transformers]`."
            ) from exc
        self._model = SentenceTransformer(model_name, **kwargs)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - heavy dep
        vectors = self._model.encode(
            list(texts), convert_to_numpy=True, normalize_embeddings=True
        )
        return vectors.astype(np.float32)
