"""Vector compression methods and the indexes that search them.

A method is written as a short spec, parts joined by ``+``:

==================  ===================================================  ==============
spec                what is stored per vector                            bytes (d dims)
==================  ===================================================  ==============
``float32``         the original vector (the reference)                  4d
``float16``         half-precision floats                                2d
``int8``            one byte per dimension, per-dimension min/max scale  d
``binary``          one sign bit per dimension (Hamming search)          d/8
``binary+rescore``  sign bits in memory; int8 codes on disk re-score     d/8 (+ d disk)
                    the Hamming shortlist with the float32 query
``dims:256``        first 256 dimensions, re-normalised (Matryoshka)     4 * 256
``dims:256+int8``   truncation, then any of the above                    256
==================  ===================================================  ==============

float16 and int8 are searched asymmetrically: the query stays float32 and is scored
against the stored codes, as scalar-quantized indexes (FAISS, Qdrant) do. Binary search
is symmetric: the query is reduced to sign bits too and documents rank by Hamming
distance, which is what makes binary search fast (XOR + popcount) and what FAISS
`IndexBinaryFlat` and the default binary quantization of most vector databases do. The
re-scoring step then scores the shortlist with the float32 query. Scores are exact for
the stored codes; the only approximation is the compression itself.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

QUANTS = ("float32", "float16", "int8", "binary")
_DIMS = re.compile(r"^dims:(\d+)$")
_BLOCK = 4096  # chunks scored per block, to bound memory on large corpora
_EXCLUDED = -1e9  # score for chunks outside a re-scoring shortlist


class SpecError(ValueError):
    """An invalid compression spec, with a readable message."""


@dataclass(frozen=True)
class Method:
    quant: str = "float32"
    dims: int | None = None
    rescore: bool = False

    @property
    def spec(self) -> str:
        parts = [f"dims:{self.dims}"] if self.dims else []
        if self.quant != "float32" or not parts:
            parts.append(self.quant)
        if self.rescore:
            parts.append("rescore")
        return "+".join(parts)

    @property
    def is_reference(self) -> bool:
        return self.quant == "float32" and self.dims is None

    def bytes_per_vector(self, dim: int) -> float:
        """Bytes held in memory for search, per vector (excludes the rescore store)."""
        d = min(self.dims or dim, dim)
        sizes = {"float32": 4.0 * d, "float16": 2.0 * d, "int8": 1.0 * d}
        return sizes.get(self.quant, float(math.ceil(d / 8)))  # binary: bits, padded to bytes

    def disk_bytes_per_vector(self, dim: int) -> float:
        """Bytes per vector stored anywhere, including int8 codes kept for re-scoring."""
        d = min(self.dims or dim, dim)
        return self.bytes_per_vector(dim) + (float(d) if self.rescore else 0.0)


def parse_method(spec: str) -> Method:
    """Parse ``"dims:256+int8"`` style specs. Order of parts does not matter."""
    text = spec.strip().lower()
    if not text:
        raise SpecError("empty compression spec")
    quant: str | None = None
    dims: int | None = None
    rescore = False
    for part in text.split("+"):
        part = part.strip()
        m = _DIMS.match(part)
        if m:
            if dims is not None:
                raise SpecError(f"{spec!r}: dims given twice")
            dims = int(m.group(1))
            if dims < 8:
                raise SpecError(f"{spec!r}: dims must be at least 8")
        elif part in QUANTS:
            if quant is not None:
                raise SpecError(f"{spec!r}: more than one of {', '.join(QUANTS)}")
            quant = part
        elif part == "rescore":
            rescore = True
        else:
            raise SpecError(
                f"{spec!r}: unknown part {part!r}; use float16, int8, binary, rescore "
                "or dims:N, joined by '+'"
            )
    quant = quant or "float32"
    if rescore and quant != "binary":
        raise SpecError(f"{spec!r}: rescore only applies to binary")
    return Method(quant=quant, dims=dims, rescore=rescore)


def truncate(vectors: np.ndarray, dims: int | None) -> np.ndarray:
    """Keep the first `dims` dimensions and re-normalise (Matryoshka truncation)."""
    v = np.asarray(vectors, dtype=np.float32)
    if dims is None or dims >= v.shape[1]:
        return v
    v = np.ascontiguousarray(v[:, :dims])
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(norms > 0, norms, 1.0)


@dataclass
class Int8Codes:
    """Per-dimension affine int8 codes: v ~= low + scale * code, code in 0..255."""

    codes: np.ndarray  # uint8, (n, d)
    low: np.ndarray  # float32, (d,)
    scale: np.ndarray  # float32, (d,)

    @classmethod
    def fit(cls, v: np.ndarray) -> Int8Codes:
        low = v.min(axis=0)
        span = v.max(axis=0) - low
        scale = np.where(span > 0, span / 255.0, 1.0).astype(np.float32)
        codes = np.clip(np.rint((v - low) / scale), 0, 255).astype(np.uint8)
        return cls(codes, low.astype(np.float32), scale)

    def decode(self, rows: np.ndarray | slice = slice(None)) -> np.ndarray:
        return self.low + self.scale * self.codes[rows].astype(np.float32)

    def scores(self, q: np.ndarray, rows: slice = slice(None)) -> np.ndarray:
        # q . (low + scale * c) = q . low + (q * scale) . c
        c = self.codes[rows].astype(np.float32)
        return (q * self.scale) @ c.T + (q @ self.low)[:, None]


class CompressedIndex:
    """Chunk vectors stored with one `Method`, scored against float32 queries."""

    def __init__(self, method: Method, vectors: np.ndarray, rescore_candidates: int = 400):
        self.method = method
        self.dim = int(vectors.shape[1])
        self.n = int(vectors.shape[0])
        self.rescore_candidates = max(1, int(rescore_candidates))
        v = truncate(vectors, method.dims)
        self.stored_dim = int(v.shape[1])
        self._float: np.ndarray | None = None
        self._int8: Int8Codes | None = None
        self._bits: np.ndarray | None = None
        q = method.quant
        if q == "float32":
            self._float = np.ascontiguousarray(v)
        elif q == "float16":
            self._float = v.astype(np.float16)
        elif q == "int8":
            self._int8 = Int8Codes.fit(v)
        else:
            self._bits = np.packbits(v > 0, axis=1)
            if method.rescore:
                self._int8 = Int8Codes.fit(v)

    def to_arrays(self) -> dict[str, np.ndarray]:
        """The stored codes, for saving with np.savez (no pickled objects)."""
        out: dict[str, np.ndarray] = {}
        if self._float is not None:
            out["float"] = self._float
        if self._bits is not None:
            out["bits"] = self._bits
        if self._int8 is not None:
            out.update(codes=self._int8.codes, low=self._int8.low, scale=self._int8.scale)
        return out

    @classmethod
    def from_arrays(
        cls, method: Method, arrays: dict[str, np.ndarray], dim: int, rescore_candidates: int
    ) -> CompressedIndex:
        """Rebuild an index from `to_arrays()` output without the original vectors."""
        self = cls.__new__(cls)
        self.method, self.dim = method, int(dim)
        self.rescore_candidates = max(1, int(rescore_candidates))
        self._float = arrays.get("float")
        self._bits = arrays.get("bits")
        self._int8 = None
        if "codes" in arrays:
            self._int8 = Int8Codes(arrays["codes"], arrays["low"], arrays["scale"])
        stored = next(a for a in (self._float, self._bits, arrays.get("codes")) if a is not None)
        self.n = int(stored.shape[0])
        self.stored_dim = min(method.dims or self.dim, self.dim)
        return self

    @property
    def memory_bytes(self) -> int:
        return int(round(self.n * self.method.bytes_per_vector(self.dim)))

    @property
    def disk_bytes(self) -> int:
        return int(round(self.n * self.method.disk_bytes_per_vector(self.dim)))

    def _binary_scores(self, q: np.ndarray) -> np.ndarray:
        # symmetric: sign(q) . sign(v) = dims - 2 * hamming(bits(q), bits(v)). With
        # sq = sign(q) and s = 2b - 1, sq . s = 2 (sq . b) - sum(sq).
        assert self._bits is not None
        q = np.where(q > 0, 1.0, -1.0).astype(np.float32)
        out = np.empty((q.shape[0], self.n), dtype=np.float32)
        qsum = q.sum(axis=1, keepdims=True)
        for s in range(0, self.n, _BLOCK):
            b = np.unpackbits(self._bits[s : s + _BLOCK], axis=1, count=self.stored_dim)
            out[:, s : s + _BLOCK] = 2.0 * (q @ b.T.astype(np.float32)) - qsum
        return out

    def _blocked_scores(self, q: np.ndarray) -> np.ndarray:
        # float16 and int8 are widened to float32 one block at a time, never all at once
        out = np.empty((q.shape[0], self.n), dtype=np.float32)
        for s in range(0, self.n, _BLOCK):
            rows = slice(s, s + _BLOCK)
            if self._float is not None:
                out[:, rows] = q @ self._float[rows].astype(np.float32).T
            else:
                assert self._int8 is not None
                out[:, rows] = self._int8.scores(q, rows)
        return out

    def chunk_scores(self, queries: np.ndarray) -> np.ndarray:
        """Approximate inner products, shape (queries, chunks)."""
        q = truncate(queries, self.method.dims)
        if self._float is not None and self._float.dtype == np.float32:
            return q @ self._float.T
        if self._bits is None:
            return self._blocked_scores(q)
        coarse = self._binary_scores(q)
        if not self.method.rescore:
            return coarse
        # keep the best Hamming candidates, re-score them with the float32 query and int8
        assert self._int8 is not None
        m = min(self.rescore_candidates, self.n)
        shortlist = np.argpartition(-coarse, m - 1, axis=1)[:, :m]
        out = np.full_like(coarse, _EXCLUDED)
        for row in range(q.shape[0]):
            ids = shortlist[row]
            dec = self._int8.decode(ids)
            out[row, ids] = dec @ q[row]
        return out
