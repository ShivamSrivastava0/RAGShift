"""Content-hash cache.

Every stage (chunks, embeddings, indexes, search results) is stored under a hash of
its inputs. Changing only top_k therefore reuses the index, and changing only the
embedder reuses the chunks. Indexes live in memory only; the rest also goes to disk.
"""

from __future__ import annotations

import os
import pickle
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

# Bump when chunking, embedding or ranking code changes results: old entries are then ignored.
CACHE_VERSION = 2


class Cache:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) / "cache" / f"v{CACHE_VERSION}" if root is not None else None
        self._mem: dict[tuple[str, str], Any] = {}
        self.builds: Counter[str] = Counter()
        self.hits: Counter[str] = Counter()

    def get(self, kind: str, key: str, compute: Callable[[], T], persist: bool = True) -> T:
        slot = (kind, key)
        if slot in self._mem:
            self.hits[kind] += 1
            return self._mem[slot]
        path = self.root / kind / f"{key}.pkl" if (persist and self.root) else None
        if path is not None and path.exists():
            try:
                with path.open("rb") as fh:
                    value = pickle.load(fh)
                self.hits[kind] += 1
                self._mem[slot] = value
                return value
            except (pickle.UnpicklingError, EOFError, OSError):
                pass  # corrupt entry: recompute below
        value = compute()
        self.builds[kind] += 1
        self._mem[slot] = value
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            with tmp.open("wb") as fh:
                pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
        return value

    def stats(self) -> dict[str, dict[str, int]]:
        kinds = sorted(set(self.builds) | set(self.hits))
        return {k: {"built": self.builds[k], "reused": self.hits[k]} for k in kinds}
