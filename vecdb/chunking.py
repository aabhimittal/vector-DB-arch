"""Text chunking strategies.

Chunking is the unglamorous half of retrieval quality: split too coarsely and a
chunk mixes several topics, diluting its embedding; split too finely and you
lose the context a passage needs to be interpretable.  This module offers three
strategies of increasing sophistication:

* :class:`FixedTokenChunker`      -- fixed-size windows with overlap (the baseline).
* :class:`RecursiveChunker`       -- respects paragraph/sentence boundaries.
* :class:`SemanticChunker`        -- *adaptive* splitting at embedding-drift
  boundaries, the novel strategy described below.

``SemanticChunker`` embeds each sentence, walks the document, and starts a new
chunk whenever the running centroid of the current chunk drifts away from the
next sentence by more than an adaptive threshold.  The threshold is derived from
the distribution of consecutive-sentence distances in the document itself
(``mean + z * std``), so it adjusts to how topically dense each document is
instead of relying on a hand-tuned constant.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .distance import normalize
from .embeddings import Embedder

__all__ = ["Chunk", "Chunker", "FixedTokenChunker", "RecursiveChunker", "SemanticChunker"]

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_PARAGRAPH_RE = re.compile(r"\n\s*\n")
_WORD_RE = re.compile(r"\S+")


@dataclass
class Chunk:
    """A contiguous slice of a document."""

    text: str
    start: int
    end: int
    index: int
    metadata: dict = field(default_factory=dict)


def _split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for para in _PARAGRAPH_RE.split(text):
        para = para.strip()
        if not para:
            continue
        parts = _SENTENCE_RE.split(para)
        sentences.extend(p.strip() for p in parts if p.strip())
    return sentences


class Chunker(ABC):
    """Abstract chunking strategy."""

    @abstractmethod
    def split(self, text: str) -> list[Chunk]:
        """Split ``text`` into an ordered list of :class:`Chunk` objects."""


class FixedTokenChunker(Chunker):
    """Fixed-size sliding window over whitespace tokens, with overlap."""

    def __init__(self, chunk_size: int = 200, overlap: int = 40) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str) -> list[Chunk]:
        tokens = [(m.group(), m.start(), m.end()) for m in _WORD_RE.finditer(text)]
        if not tokens:
            return []
        chunks: list[Chunk] = []
        step = self.chunk_size - self.overlap
        idx = 0
        for start in range(0, len(tokens), step):
            window = tokens[start : start + self.chunk_size]
            if not window:
                break
            body = text[window[0][1] : window[-1][2]]
            chunks.append(Chunk(body, window[0][1], window[-1][2], idx))
            idx += 1
            if start + self.chunk_size >= len(tokens):
                break
        return chunks


class RecursiveChunker(Chunker):
    """Greedy packing of sentences into paragraph-aware, size-bounded chunks."""

    def __init__(self, max_chars: int = 800, overlap_sentences: int = 1) -> None:
        self.max_chars = max_chars
        self.overlap_sentences = overlap_sentences

    def split(self, text: str) -> list[Chunk]:
        sentences = _split_sentences(text)
        if not sentences:
            return []
        chunks: list[Chunk] = []
        current: list[str] = []
        length = 0
        idx = 0
        cursor = 0

        def flush(sents: list[str]) -> None:
            nonlocal idx, cursor
            body = " ".join(sents)
            start = text.find(sents[0], cursor)
            start = start if start != -1 else cursor
            end = start + len(body)
            chunks.append(Chunk(body, start, end, idx))
            idx += 1
            cursor = start + len(sents[0])

        for sentence in sentences:
            if current and length + len(sentence) > self.max_chars:
                flush(current)
                current = current[-self.overlap_sentences :] if self.overlap_sentences else []
                length = sum(len(s) for s in current)
            current.append(sentence)
            length += len(sentence)
        if current:
            flush(current)
        return chunks


class SemanticChunker(Chunker):
    """Adaptive semantic chunking (the novel strategy).

    Sentences are embedded once; the document is then scanned left to right while
    maintaining the centroid of the sentences accumulated in the current chunk.
    A boundary is placed before a sentence when *either*:

    * the sentence's distance to the current centroid exceeds an adaptive
      threshold ``mu + z * sigma`` computed from the document's own
      consecutive-sentence distance distribution, or
    * the chunk has reached ``max_chars`` (a hard safety cap).

    Because the threshold is data-driven, the same chunker adapts to a terse FAQ
    and a rambling essay without re-tuning.  ``min_sentences`` prevents pathological
    one-sentence chunks on noisy boundaries.
    """

    def __init__(
        self,
        embedder: Embedder,
        z: float = 0.8,
        min_sentences: int = 2,
        max_chars: int = 1200,
    ) -> None:
        self.embedder = embedder
        self.z = z
        self.min_sentences = min_sentences
        self.max_chars = max_chars

    def split(self, text: str) -> list[Chunk]:
        sentences = _split_sentences(text)
        if len(sentences) <= self.min_sentences:
            return RecursiveChunker(self.max_chars).split(text)

        vectors = normalize(self.embedder.encode(sentences))
        # Distance between each sentence and the next -> adaptive threshold.
        consecutive = 1.0 - np.einsum("ij,ij->i", vectors[:-1], vectors[1:])
        threshold = float(consecutive.mean() + self.z * consecutive.std())

        chunks: list[Chunk] = []
        current_idx: list[int] = []
        centroid = np.zeros(vectors.shape[1], dtype=np.float32)
        idx = 0
        cursor = 0

        def flush() -> None:
            nonlocal idx, cursor, centroid
            body = " ".join(sentences[i] for i in current_idx)
            start = text.find(sentences[current_idx[0]], cursor)
            start = start if start != -1 else cursor
            chunks.append(Chunk(body, start, start + len(body), idx))
            idx += 1
            cursor = start + len(sentences[current_idx[0]])
            current_idx.clear()
            centroid = np.zeros(vectors.shape[1], dtype=np.float32)

        for i, sentence in enumerate(sentences):
            if current_idx:
                mean_vec = centroid / len(current_idx)
                drift = 1.0 - float(mean_vec @ vectors[i]) / (
                    np.linalg.norm(mean_vec) + 1e-12
                )
                over_cap = sum(len(sentences[j]) for j in current_idx) + len(sentence) > self.max_chars
                if (drift > threshold and len(current_idx) >= self.min_sentences) or over_cap:
                    flush()
            current_idx.append(i)
            centroid = centroid + vectors[i]
        if current_idx:
            flush()
        return chunks
