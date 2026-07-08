"""VectorStore backed by the external ``chromadb`` package (optional dependency).

``chromadb`` is imported lazily, mirroring the pattern used for
``SentenceTransformerEmbedder`` in :mod:`vecdb.embeddings`, so the core library
stays numpy-only.  Install with ``pip install vecdb[chroma]`` to use this backend.

Chroma returns *distances*; we convert them to similarities so the score has the
same meaning as :class:`~vecdb.store.vecdb_store.VecDBStore`.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import StoreHit, VectorStore, as_matrix

# Chroma's space name for each of our metrics.
_SPACE = {"cosine": "cosine", "l2": "l2", "dot": "ip"}


class ChromaStore(VectorStore):
    def __init__(
        self,
        dim: int,
        collection_name: str = "vecdb_cache",
        metric: str = "cosine",
        persist_directory: str | None = None,
        client=None,
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError(
                "ChromaStore requires the 'chromadb' package. "
                "Install it with `pip install vecdb[chroma]`."
            ) from exc

        self.dim = dim
        self.metric = metric
        if client is None:
            client = (
                chromadb.PersistentClient(path=persist_directory)
                if persist_directory
                else chromadb.EphemeralClient()
            )
        self._client = client
        self._col = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": _SPACE.get(metric, "cosine")},
        )

    def _to_similarity(self, distance: float) -> float:
        if self.metric == "cosine":
            return 1.0 - distance
        if self.metric == "dot":
            return -distance
        return -distance

    def upsert(
        self,
        ids: Sequence[str],
        vectors: np.ndarray,
        metadatas: Sequence[dict] | None = None,
        documents: Sequence[str | None] | None = None,
    ) -> None:
        ids = list(ids)
        mat = as_matrix(vectors, self.dim, len(ids))
        # Chroma rejects empty metadata dicts; substitute a placeholder.
        metas = [dict(m) or {"_": ""} for m in (metadatas or [{} for _ in ids])]
        docs = list(documents) if documents else None
        self._col.upsert(
            ids=ids,
            embeddings=mat.tolist(),
            metadatas=metas,
            documents=docs,
        )

    def query(self, vector: np.ndarray, k: int = 5) -> list[StoreHit]:
        vec = np.asarray(vector, dtype=np.float32).reshape(self.dim)
        res = self._col.query(
            query_embeddings=[vec.tolist()],
            n_results=min(k, max(self.count(), 1)),
            include=["metadatas", "documents", "distances"],
        )
        ids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        docs = res.get("documents", [[]])[0]
        out: list[StoreHit] = []
        for i, sid in enumerate(ids):
            meta = metas[i] if metas else {}
            out.append(
                StoreHit(
                    id=sid,
                    score=float(self._to_similarity(dists[i])),
                    metadata=meta if meta != {"_": ""} else {},
                    document=docs[i] if docs else None,
                )
            )
        return out

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self._col.delete(ids=list(ids))

    def get(self, id: str) -> StoreHit | None:
        res = self._col.get(ids=[id], include=["metadatas", "documents"])
        if not res.get("ids"):
            return None
        metas = res.get("metadatas") or [{}]
        docs = res.get("documents") or [None]
        meta = metas[0] or {}
        return StoreHit(id, 1.0, {} if meta == {"_": ""} else meta, docs[0])

    def count(self) -> int:
        return int(self._col.count())
