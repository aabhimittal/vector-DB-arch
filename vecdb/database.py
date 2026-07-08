"""High-level database API: collections, hybrid search and persistence.

This ties the pieces together into an ergonomic, Chroma/Qdrant-style interface:

    db = Database("./data")
    col = db.create_collection("docs", embedder=HashingEmbedder())
    col.add_documents(["...", "..."], chunker=SemanticChunker(col.embedder))
    hits = col.query("some question", k=5, mode="hybrid")

A collection owns one dense index (HNSW by default) and one BM25 sparse index over
the same records, and can retrieve with ``dense``, ``sparse`` or ``hybrid`` modes.
Hybrid mode fuses the two rankings with Reciprocal Rank Fusion.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal, Sequence

import numpy as np

from .bm25 import BM25Index
from .chunking import Chunker
from .distance import Metric
from .embeddings import Embedder, HashingEmbedder
from .fusion import reciprocal_rank_fusion
from .index import FlatIndex, HNSWIndex, VectorIndex

Mode = Literal["dense", "sparse", "hybrid"]

__all__ = ["Record", "QueryHit", "Collection", "Database"]


@dataclass
class Record:
    """A stored item: its text, embedding-agnostic metadata and source document."""

    id: int
    text: str
    metadata: dict = field(default_factory=dict)
    document_id: str | None = None


@dataclass
class QueryHit:
    """A search result surfaced to the caller."""

    id: int
    text: str
    score: float
    metadata: dict
    document_id: str | None = None


def _build_index(kind: str, dim: int, metric: Metric, **kwargs) -> VectorIndex:
    if kind == "hnsw":
        return HNSWIndex(dim, metric, **kwargs)
    if kind == "flat":
        return FlatIndex(dim, metric)
    raise ValueError(f"unknown index kind: {kind!r}")


class Collection:
    """A named set of records with a dense index, a sparse index and metadata."""

    def __init__(
        self,
        name: str,
        embedder: Embedder,
        metric: Metric | str = Metric.COSINE,
        index: str = "hnsw",
        index_kwargs: dict | None = None,
    ) -> None:
        self.name = name
        self.embedder = embedder
        self.metric = Metric(metric)
        self.index_kind = index
        self.index_kwargs = index_kwargs or {}
        self._dense: VectorIndex = _build_index(index, embedder.dim, self.metric, **self.index_kwargs)
        self._sparse = BM25Index()
        self._records: dict[int, Record] = {}
        self._vectors: dict[int, np.ndarray] = {}
        self._next_id = 0

    def __len__(self) -> int:
        return len(self._records)

    # ------------------------------------------------------------------- writes
    def add_texts(
        self,
        texts: Sequence[str],
        metadatas: Sequence[dict] | None = None,
        document_ids: Sequence[str | None] | None = None,
    ) -> list[int]:
        """Add already-chunked texts as individual records."""
        if metadatas is not None and len(metadatas) != len(texts):
            raise ValueError("metadatas length must match texts")
        vectors = self.embedder.encode(list(texts))
        ids: list[int] = []
        for i, text in enumerate(texts):
            rid = self._next_id
            self._next_id += 1
            meta = dict(metadatas[i]) if metadatas else {}
            doc_id = document_ids[i] if document_ids else None
            self._records[rid] = Record(rid, text, meta, doc_id)
            self._vectors[rid] = vectors[i]
            self._sparse.add(rid, text)
            ids.append(rid)
        self._dense.add_batch(ids, vectors)
        return ids

    def add_documents(
        self,
        documents: Sequence[str],
        chunker: Chunker,
        metadatas: Sequence[dict] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[int]:
        """Chunk each document with ``chunker`` and add the resulting pieces."""
        texts: list[str] = []
        metas: list[dict] = []
        docs: list[str | None] = []
        for d, doc in enumerate(documents):
            base_meta = dict(metadatas[d]) if metadatas else {}
            doc_id = document_ids[d] if document_ids else f"doc-{d}"
            for chunk in chunker.split(doc):
                texts.append(chunk.text)
                metas.append({**base_meta, "chunk_index": chunk.index, "start": chunk.start})
                docs.append(doc_id)
        if not texts:
            return []
        return self.add_texts(texts, metas, docs)

    # ------------------------------------------------------------------ queries
    def query(
        self,
        text: str,
        k: int = 5,
        mode: Mode = "hybrid",
        weights: tuple[float, float] = (1.0, 1.0),
        rrf_k: int = 60,
    ) -> list[QueryHit]:
        """Retrieve the ``k`` best records for ``text``.

        ``mode`` selects dense (vector), sparse (BM25) or hybrid (RRF-fused)
        retrieval.  ``weights`` biases (dense, sparse) contributions in hybrid mode.
        """
        if not self._records:
            return []
        if mode == "dense":
            return self._dense_query(text, k)
        if mode == "sparse":
            return self._sparse_query(text, k)
        if mode == "hybrid":
            return self._hybrid_query(text, k, weights, rrf_k)
        raise ValueError(f"unknown mode: {mode!r}")

    def _dense_query(self, text: str, k: int) -> list[QueryHit]:
        qvec = self.embedder.encode_one(text)
        results = self._dense.search(qvec, k)
        return [self._to_hit(r.id, 1.0 - r.distance) for r in results]

    def _sparse_query(self, text: str, k: int) -> list[QueryHit]:
        results = self._sparse.search(text, k)
        return [self._to_hit(doc, score) for doc, score in results]

    def _hybrid_query(
        self, text: str, k: int, weights: tuple[float, float], rrf_k: int
    ) -> list[QueryHit]:
        pool = max(k * 4, 20)
        qvec = self.embedder.encode_one(text)
        dense_ids = [r.id for r in self._dense.search(qvec, pool)]
        sparse_ids = [doc for doc, _ in self._sparse.search(text, pool)]
        fused = reciprocal_rank_fusion(
            [dense_ids, sparse_ids], k=rrf_k, weights=list(weights), top_n=k
        )
        return [self._to_hit(doc, score) for doc, score in fused]

    def _to_hit(self, rid: int, score: float) -> QueryHit:
        rec = self._records[rid]
        return QueryHit(rec.id, rec.text, float(score), rec.metadata, rec.document_id)

    # --------------------------------------------------------------- persistence
    def _rebuild_dense(self) -> None:
        self._dense = _build_index(self.index_kind, self.embedder.dim, self.metric, **self.index_kwargs)
        if self._vectors:
            ids = list(self._vectors.keys())
            mat = np.vstack([self._vectors[i] for i in ids])
            self._dense.add_batch(ids, mat)

    def save(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        ids = list(self._records.keys())
        vectors = np.vstack([self._vectors[i] for i in ids]) if ids else np.empty((0, self.embedder.dim), np.float32)
        np.save(path / "vectors.npy", vectors)
        meta = {
            "name": self.name,
            "metric": self.metric.value,
            "index_kind": self.index_kind,
            "index_kwargs": self.index_kwargs,
            "dim": self.embedder.dim,
            "next_id": self._next_id,
            "records": [
                {
                    "id": r.id,
                    "text": r.text,
                    "metadata": r.metadata,
                    "document_id": r.document_id,
                }
                for r in (self._records[i] for i in ids)
            ],
        }
        (path / "collection.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder) -> "Collection":
        path = Path(directory)
        meta = json.loads((path / "collection.json").read_text())
        if embedder.dim != meta["dim"]:
            raise ValueError(
                f"embedder dim {embedder.dim} != stored dim {meta['dim']}"
            )
        col = cls(
            meta["name"],
            embedder,
            metric=meta["metric"],
            index=meta["index_kind"],
            index_kwargs=meta.get("index_kwargs") or {},
        )
        vectors = np.load(path / "vectors.npy")
        for row, rec in enumerate(meta["records"]):
            rid = rec["id"]
            record = Record(rid, rec["text"], rec.get("metadata") or {}, rec.get("document_id"))
            col._records[rid] = record
            col._vectors[rid] = vectors[row]
            col._sparse.add(rid, rec["text"])
        col._next_id = meta["next_id"]
        col._rebuild_dense()
        return col


class Database:
    """A directory-backed container of named collections."""

    def __init__(self, path: str | Path = "./vecdb_data") -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._collections: dict[str, Collection] = {}

    def create_collection(
        self,
        name: str,
        embedder: Embedder | None = None,
        metric: Metric | str = Metric.COSINE,
        index: str = "hnsw",
        index_kwargs: dict | None = None,
    ) -> Collection:
        if name in self._collections:
            raise ValueError(f"collection {name!r} already exists")
        embedder = embedder or HashingEmbedder()
        col = Collection(name, embedder, metric, index, index_kwargs)
        self._collections[name] = col
        return col

    def get_collection(self, name: str) -> Collection:
        return self._collections[name]

    def list_collections(self) -> list[str]:
        return sorted(self._collections)

    def save(self) -> None:
        for name, col in self._collections.items():
            col.save(self.path / name)

    def load_collection(self, name: str, embedder: Embedder) -> Collection:
        col = Collection.load(self.path / name, embedder)
        self._collections[name] = col
        return col
