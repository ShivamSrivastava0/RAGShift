"""Content-hash cache.

Every stage (chunks, embeddings, indexes, search results) is stored under a hash of
its inputs. Changing only top_k therefore reuses the search, and changing only the
embedder reuses the chunks.

Two layers:

* ``Cache.get``: one value per (kind, key). Values live in memory; kinds that pass a
  codec are also written to disk as JSON or ``.npz``.
* ``VectorStore``: embeddings addressed by the hash of the exact text that was embedded,
  one store per model identity. A chunk that two chunkers produce identically (a short
  document is one chunk at size 256 and at size 512) is embedded once, ever.

Nothing is ever loaded with ``pickle``: a cache directory can come from a shared drive or
a CI artifact, and unpickling runs arbitrary code. Arrays load with ``allow_pickle=False``.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

T = TypeVar("T")

# Bump when chunking, embedding or ranking code changes results: old entries are then ignored.
CACHE_VERSION = 3

_KEY_CHARS = frozenset("0123456789abcdefghijklmnopqrstuvwxyz-_")


def _check_key(key: str) -> str:
    """Keys become file names: allow only hash-like names, never a path."""
    if not key or len(key) > 128 or not set(key) <= _KEY_CHARS:
        raise ValueError(f"invalid cache key {key!r}")
    return key


def _atomic_write(path: Path, write: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


@dataclass(frozen=True)
class Codec:
    suffix: str
    dump: Callable[[Any, Path], None]
    load: Callable[[Path], Any]


def _json_dump(value: Any, path: Path) -> None:
    path.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")


def _json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _npz_dump(value: dict[str, np.ndarray], path: Path) -> None:
    with path.open("wb") as fh:
        np.savez(fh, **value)


def _npz_load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


JSON = Codec(".json", _json_dump, _json_load)
ARRAYS = Codec(".npz", _npz_dump, _npz_load)


class Cache:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) / "cache" / f"v{CACHE_VERSION}" if root is not None else None
        self._mem: dict[tuple[str, str], Any] = {}
        self._stores: dict[str, VectorStore] = {}
        self.builds: Counter[str] = Counter()
        self.hits: Counter[str] = Counter()

    def get(self, kind: str, key: str, compute: Callable[[], T], codec: Codec | None = None) -> T:
        """Return the cached value, computing (and persisting, given a codec) on a miss."""
        _check_key(kind)
        _check_key(key)
        slot = (kind, key)
        if slot in self._mem:
            self.hits[kind] += 1
            return self._mem[slot]
        path = self.root / kind / f"{key}{codec.suffix}" if (codec and self.root) else None
        if path is not None and path.exists():
            try:
                value = codec.load(path)  # type: ignore[union-attr]
            except (OSError, ValueError, KeyError):
                value = None  # unreadable entry: recompute below
            if value is not None:
                self.hits[kind] += 1
                self._mem[slot] = value
                return value
        value = compute()
        self.builds[kind] += 1
        self._mem[slot] = value
        if path is not None:
            _atomic_write(path, lambda p: codec.dump(value, p))  # type: ignore[union-attr]
        return value

    def vectors(self, model_key: str) -> VectorStore:
        """The text-addressed embedding store of one model identity."""
        _check_key(model_key)
        if model_key not in self._stores:
            path = self.root / "vectors" / f"{model_key}.npz" if self.root else None
            self._stores[model_key] = VectorStore(path, self)
        return self._stores[model_key]

    def stats(self) -> dict[str, dict[str, int]]:
        kinds = sorted(set(self.builds) | set(self.hits))
        return {k: {"built": self.builds[k], "reused": self.hits[k]} for k in kinds}


def text_key(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


class VectorStore:
    """Embeddings of one model, addressed by a 128-bit hash of the exact text embedded."""

    def __init__(self, path: Path | None, cache: Cache | None = None):
        self.path = path
        self._cache = cache
        self._rows: dict[bytes, int] = {}
        self._vecs: np.ndarray | None = None
        if path is not None and path.exists():
            try:
                with np.load(path, allow_pickle=False) as data:
                    keys, vecs = data["keys"], data["vectors"]
                # a store whose keys and vectors disagree is ignored, never half-used
                if keys.ndim != 2 or keys.shape[1] != 16 or vecs.ndim != 2:
                    raise ValueError("malformed vector store")
                if len(keys) != len(vecs):
                    raise ValueError("vector store keys and vectors differ in length")
                self._vecs = np.ascontiguousarray(vecs, dtype=np.float32)
                self._rows = {k.tobytes(): i for i, k in enumerate(keys)}
            except (OSError, ValueError, KeyError):
                self._rows, self._vecs = {}, None

    def __len__(self) -> int:
        return len(self._rows)

    def encode(
        self, texts: Sequence[str], encode_fn: Callable[[list[str]], np.ndarray]
    ) -> np.ndarray:
        """Vectors for `texts`; only texts never seen by this model are embedded."""
        keys = [text_key(t) for t in texts]
        missing: dict[bytes, str] = {}
        for k, t in zip(keys, texts, strict=True):
            if k not in self._rows and k not in missing:
                missing[k] = t
        if self._cache is not None:
            self._cache.hits["vectors"] += len(keys) - len(missing)
            self._cache.builds["vectors"] += len(missing)
        if missing:
            new = np.ascontiguousarray(encode_fn(list(missing.values())), dtype=np.float32)
            start = len(self._rows)
            self._vecs = new if self._vecs is None else np.concatenate([self._vecs, new])
            for i, k in enumerate(missing):
                self._rows[k] = start + i
            self._save()
        if not keys:
            dim = 0 if self._vecs is None else self._vecs.shape[1]
            return np.zeros((0, dim), dtype=np.float32)
        assert self._vecs is not None
        return self._vecs[[self._rows[k] for k in keys]]

    def _save(self) -> None:
        if self.path is None or self._vecs is None:
            return
        # raw uint8 rows, not an "S16" array: NumPy strips trailing zero bytes from S dtypes
        keys = np.frombuffer(b"".join(self._rows), dtype=np.uint8).reshape(-1, 16)
        vecs = self._vecs

        def write(p: Path) -> None:
            with p.open("wb") as fh:
                np.savez(fh, keys=keys, vectors=vecs)

        _atomic_write(self.path, write)
