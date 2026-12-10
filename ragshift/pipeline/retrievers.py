"""Retrievers: exact dense search, BM25, and hybrid score fusion.

Every retriever scores chunks and turns them into document scores with MaxP
(a document scores as its best chunk), because relevance labels are per document.

Dense search is exact inner product over every chunk (the arithmetic of FAISS
IndexFlatIP, done in NumPy). Ranking is made independent of corpus order: scores are
rounded to 1e-6 (so tiny floating-point noise between BLAS kernels cannot reorder
documents) and ties break by document id. Without this, reordering the corpus alone
could change results, and the MigrationBench no-op control would raise false alarms.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable

import numpy as np

from ragshift.pipeline.chunkers import ChunkSet
from ragshift.pipeline.embedders import Embedder

RANK_DEPTH = 100  # results are cached at this depth and truncated to each setup's top_k
SCORE_DECIMALS = 6
_WORD = re.compile(r"\w+")
_BATCH = 64


def doc_id_order(doc_ids: list[str]) -> np.ndarray:
    """Position of each document in sorted-id order: the tie-breaker."""
    order = np.empty(len(doc_ids), dtype=np.int64)
    order[np.argsort(np.asarray(doc_ids, dtype=object), kind="stable")] = np.arange(len(doc_ids))
    return order


def top_docs(scores: np.ndarray, depth: int, tiebreak: np.ndarray) -> np.ndarray:
    """Indices of the `depth` best documents per row; higher score first, then lower doc id."""
    depth = min(depth, scores.shape[1])
    rounded = np.round(scores.astype(np.float64), SCORE_DECIMALS)
    keys = (np.broadcast_to(tiebreak, rounded.shape), -rounded)
    return np.lexsort(keys, axis=-1)[:, :depth]


class Retriever:
    chunks: ChunkSet

    def doc_scores(
        self, texts: list[str], query_prefix: str = "", query_vectors: np.ndarray | None = None
    ) -> np.ndarray:
        """Document scores, shape (queries, documents). Dense retrievers use
        `query_vectors` when given instead of embedding `texts` again."""
        raise NotImplementedError

    def rank(
        self,
        texts: list[str],
        depth: int,
        query_prefix: str = "",
        query_vectors: np.ndarray | None = None,
    ) -> np.ndarray:
        tiebreak = getattr(self, "_tiebreak", None)
        if tiebreak is None:
            tiebreak = self._tiebreak = doc_id_order(self.chunks.doc_ids)
        out = []
        for i in range(0, len(texts), _BATCH):
            qv = None if query_vectors is None else query_vectors[i : i + _BATCH]
            scores = self.doc_scores(texts[i : i + _BATCH], query_prefix, qv)
            out.append(top_docs(scores, depth, tiebreak))
        return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.int64)

    def memory_bytes(self) -> int:
        raise NotImplementedError


class DenseRetriever(Retriever):
    def __init__(
        self,
        chunks: ChunkSet,
        vectors: np.ndarray,
        embedder: Callable[[], Embedder],
        batch_size: int = 32,
    ):
        self.chunks = chunks
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._embedder_factory = embedder
        self.batch_size = batch_size
        self.dim = int(self.vectors.shape[1]) if self.vectors.ndim == 2 else 0

    def encode_queries(self, texts: list[str], query_prefix: str) -> np.ndarray:
        model = self._embedder_factory()
        return model.encode([query_prefix + t for t in texts], batch_size=self.batch_size)

    def doc_scores(
        self, texts: list[str], query_prefix: str = "", query_vectors: np.ndarray | None = None
    ) -> np.ndarray:
        q = query_vectors if query_vectors is not None else self.encode_queries(texts, query_prefix)
        chunk_scores = q @ self.vectors.T
        return np.maximum.reduceat(chunk_scores, self.chunks.starts, axis=1)

    def memory_bytes(self) -> int:
        return int(len(self.chunks) * self.dim * 4)


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class BM25Retriever(Retriever):
    """Okapi BM25 over chunks (Lucene-style idf), then MaxP to documents."""

    def __init__(self, chunks: ChunkSet, k1: float = 0.9, b: float = 0.4):
        self.chunks = chunks
        self.k1, self.b = k1, b
        n = len(chunks)
        lengths = np.zeros(n, dtype=np.float32)
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, text in enumerate(chunks.texts):
            counts = Counter(tokenize(text))
            lengths[i] = sum(counts.values())
            for term, tf in counts.items():
                ids, tfs = postings.setdefault(term, ([], []))
                ids.append(i)
                tfs.append(tf)
        avgdl = float(lengths.mean()) if n else 1.0
        norm = k1 * (1 - b + b * lengths / max(avgdl, 1e-9))
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.n_postings = 0
        for term, (ids, tfs) in postings.items():
            ids_a = np.asarray(ids, dtype=np.int64)
            tf_a = np.asarray(tfs, dtype=np.float32)
            idf = math.log(1 + (n - len(ids) + 0.5) / (len(ids) + 0.5))
            weights = idf * tf_a * (k1 + 1) / (tf_a + norm[ids_a])
            self._postings[term] = (ids_a, weights.astype(np.float32))
            self.n_postings += len(ids)

    def chunk_scores(self, texts: list[str]) -> np.ndarray:
        scores = np.zeros((len(texts), len(self.chunks)), dtype=np.float32)
        for row, text in enumerate(texts):
            for term in tokenize(text):
                hit = self._postings.get(term)
                if hit is not None:
                    np.add.at(scores[row], hit[0], hit[1])
        return scores

    def doc_scores(
        self, texts: list[str], query_prefix: str = "", query_vectors: np.ndarray | None = None
    ) -> np.ndarray:
        return np.maximum.reduceat(self.chunk_scores(texts), self.chunks.starts, axis=1)

    def memory_bytes(self) -> int:
        # one int32 chunk id + one float32 weight per posting
        return int(self.n_postings * 8)


def _minmax(x: np.ndarray) -> np.ndarray:
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return (x - lo) / span


class HybridRetriever(Retriever):
    """alpha * dense + (1 - alpha) * BM25, after min-max normalising each per query."""

    def __init__(self, dense: DenseRetriever, sparse: BM25Retriever, alpha: float = 0.5):
        if dense.chunks is not sparse.chunks and dense.chunks.doc_ids != sparse.chunks.doc_ids:
            raise ValueError("hybrid retrieval needs both retrievers on the same chunks")
        self.dense, self.sparse, self.alpha = dense, sparse, alpha
        self.chunks = dense.chunks

    def doc_scores(
        self, texts: list[str], query_prefix: str = "", query_vectors: np.ndarray | None = None
    ) -> np.ndarray:
        d = _minmax(self.dense.doc_scores(texts, query_prefix, query_vectors))
        s = _minmax(self.sparse.doc_scores(texts))
        return self.alpha * d + (1 - self.alpha) * s

    def memory_bytes(self) -> int:
        return self.dense.memory_bytes() + self.sparse.memory_bytes()
