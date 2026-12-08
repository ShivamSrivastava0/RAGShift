"""A dense retriever whose chunk vectors are stored with a compression method."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ragshift.pipeline.chunkers import ChunkSet
from ragshift.pipeline.embedders import Embedder
from ragshift.pipeline.retrievers import Retriever
from ragshift.shrink.methods import CompressedIndex, Method


class CompressedDenseRetriever(Retriever):
    """Same interface as DenseRetriever (MaxP document scores, doc-id tie-breaks), so it
    drops into hybrid retrieval and the latency probe unchanged."""

    def __init__(
        self,
        chunks: ChunkSet,
        vectors: np.ndarray,
        method: Method,
        embedder: Callable[[], Embedder],
        batch_size: int = 32,
        rescore_candidates: int = 400,
    ):
        self.chunks = chunks
        self.method = method
        self.index = CompressedIndex(method, vectors, rescore_candidates)
        self.dim = self.index.dim
        self._embedder_factory = embedder
        self.batch_size = batch_size

    def doc_scores(
        self, texts: list[str], query_prefix: str = "", query_vectors: np.ndarray | None = None
    ) -> np.ndarray:
        if query_vectors is None:
            model = self._embedder_factory()
            query_vectors = model.encode([query_prefix + t for t in texts], self.batch_size)
        chunk_scores = self.index.chunk_scores(np.asarray(query_vectors, dtype=np.float32))
        return np.maximum.reduceat(chunk_scores, self.chunks.starts, axis=1)

    def memory_bytes(self) -> int:
        return self.index.memory_bytes
