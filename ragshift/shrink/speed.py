"""Search speed of each compression method, measured with FAISS.

RAGShift's own scoring (`methods.CompressedIndex`) is written for exactness, not speed:
in NumPy, float32 search uses optimised BLAS while int8 and binary codes are unpacked
first, so compressed search *looks* slower than it is. Speed is therefore measured with
the kernels a real index uses:

==================  ==================================================================
method              FAISS index timed
==================  ==================================================================
``float32``         ``IndexFlatIP``
``float16``         ``IndexScalarQuantizer(QT_fp16)``, inner product
``int8``            ``IndexScalarQuantizer(QT_8bit)``, inner product
``binary``          ``IndexBinaryFlat`` (Hamming: XOR + popcount)
``binary+rescore``  ``IndexBinaryFlat`` shortlist, then int8 re-scoring of the shortlist
``dims:N``          any of the above on the first N dimensions
==================  ==================================================================

Protocol: exact (flat) search, one thread, one query at a time (how a search server
answers a request), a few warm-up queries, then the median over up to 100 queries.
Numbers depend on the machine and are relative: they compare methods on the same
vectors, not RAGShift against a vector database.

FAISS is optional (``pip install "ragshift[speed]"``); without it no speed is reported.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ragshift.shrink.methods import Int8Codes, Method, truncate

MAX_TIMED_QUERIES = 100
WARMUP = 5
# Below this, per-query overhead (Python call, FAISS setup) dominates and ratios mislead.
MIN_VECTORS = 20_000


def available() -> bool:
    try:
        import faiss  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass(frozen=True)
class Speed:
    ms_per_query: float  # median, single thread, one query at a time
    n_queries: int


def _searcher(
    method: Method, vectors: np.ndarray, k: int, rescore_candidates: int
) -> Callable[[np.ndarray], object]:
    import faiss

    v = np.ascontiguousarray(truncate(vectors, method.dims), dtype=np.float32)
    d = v.shape[1]
    q = method.quant
    if q == "float32":
        index = faiss.IndexFlatIP(d)
        index.add(v)
        return lambda x: index.search(x, k)
    if q in ("float16", "int8"):
        qt = faiss.ScalarQuantizer.QT_fp16 if q == "float16" else faiss.ScalarQuantizer.QT_8bit
        index = faiss.IndexScalarQuantizer(d, qt, faiss.METRIC_INNER_PRODUCT)
        index.train(v)
        index.add(v)
        return lambda x: index.search(x, k)
    # binary: FAISS packs bits in whole bytes; pad dims to a multiple of 8
    bits_d = -(-d // 8) * 8
    padded = np.zeros((v.shape[0], bits_d), dtype=bool)
    padded[:, :d] = v > 0
    binary = faiss.IndexBinaryFlat(bits_d)
    binary.add(np.packbits(padded, axis=1))

    def to_bits(x: np.ndarray) -> np.ndarray:
        b = np.zeros((x.shape[0], bits_d), dtype=bool)
        b[:, :d] = x > 0
        return np.packbits(b, axis=1)

    if not method.rescore:
        return lambda x: binary.search(to_bits(x), k)
    codes = Int8Codes.fit(v)
    m = min(rescore_candidates, v.shape[0])

    def search(x: np.ndarray) -> np.ndarray:
        _, ids = binary.search(to_bits(x), m)
        row = ids[0]
        s = codes.decode(row) @ x[0]
        return row[np.argpartition(-s, min(k, len(row)) - 1)[:k]]

    return search


def measure(
    method: Method,
    vectors: np.ndarray,
    queries: np.ndarray,
    k: int,
    rescore_candidates: int,
) -> Speed | None:
    """Median milliseconds per query for `method` on these vectors, or None without FAISS."""
    if not available() or len(queries) == 0:
        return None
    import faiss

    q = np.ascontiguousarray(truncate(queries, method.dims), dtype=np.float32)
    k = min(k, vectors.shape[0])
    threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        search = _searcher(method, vectors, k, rescore_candidates)
        for i in range(min(WARMUP, len(q))):
            search(q[i : i + 1])
        timed = q[:MAX_TIMED_QUERIES]
        times = []
        for i in range(len(timed)):
            t = time.perf_counter()
            search(timed[i : i + 1])
            times.append(time.perf_counter() - t)
    finally:
        faiss.omp_set_num_threads(threads)
    return Speed(ms_per_query=float(np.median(times)) * 1000.0, n_queries=len(timed))
