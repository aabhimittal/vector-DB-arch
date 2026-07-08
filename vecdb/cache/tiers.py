"""Two-tier hot/warm storage for cached payloads.

LMCache keeps KV caches across a GPU -> CPU -> disk hierarchy so that capacity
scales past GPU memory while hot entries stay fast.  We mirror that idea for the
semantic cache with a simple, honest two-tier store:

* :class:`HotTier`  -- payloads live in RAM (a dict). Fast, capacity-bounded.
* :class:`WarmTier` -- payloads are pickled to disk, loaded on demand.

An entry demoted from hot to warm frees RAM but stays retrievable; a warm hit is
promoted back to hot.  This keeps the working set in memory while cold context
spills to disk instead of being evicted outright.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any


class HotTier:
    """In-memory payload store."""

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}

    def get(self, key: str) -> Any | None:
        return self._data.get(key)

    def put(self, key: str, payload: Any) -> None:
        self._data[key] = payload

    def evict(self, key: str) -> Any | None:
        return self._data.pop(key, None)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)


class WarmTier:
    """Disk-backed payload store (one pickle file per key)."""

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        # keys can be arbitrary strings; hash to a filesystem-safe name.
        safe = str(abs(hash(key)))
        return self.dir / f"{safe}.pkl"

    def get(self, key: str) -> Any | None:
        p = self._path(key)
        if not p.exists():
            return None
        with p.open("rb") as fh:
            stored_key, payload = pickle.load(fh)
        return payload if stored_key == key else None

    def put(self, key: str, payload: Any) -> None:
        with self._path(key).open("wb") as fh:
            pickle.dump((key, payload), fh)

    def evict(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def __contains__(self, key: str) -> bool:
        return self._path(key).exists()


class TieredStore:
    """Hot RAM tier with overflow to a warm disk tier.

    ``hot_capacity`` bounds the number of payloads kept in RAM; when exceeded, the
    least-recently-inserted hot payload is demoted to warm.  Reads check hot first,
    then warm (promoting on hit).
    """

    def __init__(self, hot_capacity: int = 1024, warm_dir: str | Path | None = None) -> None:
        self.hot = HotTier()
        self.warm = WarmTier(warm_dir) if warm_dir else None
        self.hot_capacity = hot_capacity
        self._order: list[str] = []

    def put(self, key: str, payload: Any) -> None:
        self.hot.put(key, payload)
        self._order.append(key)
        while len(self.hot) > self.hot_capacity and self._order:
            demote = self._order.pop(0)
            payload_d = self.hot.evict(demote)
            if self.warm is not None and payload_d is not None:
                self.warm.put(demote, payload_d)

    def get(self, key: str) -> Any | None:
        payload = self.hot.get(key)
        if payload is not None:
            return payload
        if self.warm is not None:
            payload = self.warm.get(key)
            if payload is not None:  # promote back to hot
                self.put(key, payload)
            return payload
        return None

    def evict(self, key: str) -> None:
        self.hot.evict(key)
        if key in self._order:
            self._order.remove(key)
        if self.warm is not None:
            self.warm.evict(key)
