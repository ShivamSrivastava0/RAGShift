"""Runs one pipeline setup end to end through the content-hash cache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ragshift import costs
from ragshift.cache import JSON, Cache
from ragshift.config import ChunkerConfig, EmbedderConfig, PipelineConfig, RagShiftConfig
from ragshift.data import Dataset, load_dataset
from ragshift.hashing import stable_hash
from ragshift.pipeline.chunkers import ChunkSet, chunk_corpus
from ragshift.pipeline.embedders import (
    load_embedder,
    passage_identity,
    query_identity,
    resolve_prefixes,
)
from ragshift.pipeline.retrievers import (
    RANK_DEPTH,
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    Retriever,
)
from ragshift.progress import SILENT, Reporter


@dataclass
class SetupResult:
    name: str
    pipeline: PipelineConfig
    rankings: dict[str, list[str]]  # qid -> doc ids, length top_k
    n_chunks: int
    dim: int | None
    index_bytes: int
    passage_tokens: int
    embed_cost_usd: float  # one-off cost of embedding the corpus
    query_cost_per_1k_usd: float
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    mask: int = 0
    # chunks longer than the model's token limit (the model only reads their start)
    over_limit: int | None = None
    token_limit: int | None = None


class Engine:
    def __init__(
        self,
        config: RagShiftConfig,
        dataset: Dataset | None = None,
        cache: Cache | None = None,
        reporter: Reporter | None = None,
    ):
        self.config = config
        self.reporter = reporter or SILENT
        self.dataset = dataset if dataset is not None else load_dataset(config.dataset)
        self.cache = cache if cache is not None else Cache(Path(config.cache_dir))
        self.data_fp = self.dataset.fingerprint()
        self.qids = self.dataset.qids
        self.query_texts = [self.dataset.queries[q] for q in self.qids]
        self._queries_fp = stable_hash(self.query_texts)

    # ---- stages, each cached under a hash of its inputs -------------------------------

    def chunk_key(self, ch: ChunkerConfig) -> str:
        return stable_hash({"data": self.data_fp, "chunker": ch.model_dump()})

    def chunks(self, ch: ChunkerConfig) -> ChunkSet:
        return self.cache.get(
            "chunks", self.chunk_key(ch), lambda: chunk_corpus(self.dataset.corpus, ch)
        )

    def embed_key(self, ch: ChunkerConfig, em: EmbedderConfig) -> str:
        return stable_hash({"chunks": self.chunk_key(ch), "embedder": passage_identity(em)})

    def encode(self, em: EmbedderConfig, texts: list[str]) -> np.ndarray:
        """Embed texts (prefixes already applied) through the model's text-addressed store:
        a text this model has embedded before, in any run or setup, is not embedded again."""
        store = self.cache.vectors(stable_hash(passage_identity(em)))
        return store.encode(texts, lambda t: self._embed_with_progress(em, t))

    def _embed_with_progress(self, em: EmbedderConfig, texts: list[str]) -> np.ndarray:
        with self.reporter.task(f"Loading {em.model}", 1) as advance:
            model = load_embedder(em)
            advance(1)
        if not texts:
            return np.zeros((0, model.dim), dtype=np.float32)
        # Longest texts first across the whole set, not per slice: each batch then holds
        # texts of similar length, so the model pads (and computes) far less. Each text's
        # vector does not depend on its batch-mates (padding is masked out); rows are put
        # back in the caller's order.
        order = np.argsort([-len(t) for t in texts], kind="stable")
        step = max(em.batch_size * 16, 512)
        out = np.empty((len(texts), model.dim), dtype=np.float32)
        on = getattr(model, "device", "cpu")
        with self.reporter.task(f"Embedding with {em.model} on {on}", len(texts)) as advance:
            for i in range(0, len(texts), step):
                rows = order[i : i + step]
                out[rows] = model.encode([texts[j] for j in rows], em.batch_size)
                advance(len(rows))
        return out

    def passage_vectors(self, ch: ChunkerConfig, em: EmbedderConfig) -> dict:
        def compute() -> dict:
            cs = self.chunks(ch)
            _, passage_prefix = resolve_prefixes(em)
            texts = [passage_prefix + t for t in cs.texts]
            return {"vectors": self.encode(em, texts), "tokens": self._count_tokens(em, texts)}

        return self.cache.get("embeddings", self.embed_key(ch, em), compute)

    def _count_tokens(self, em: EmbedderConfig, texts: list[str]) -> int:
        """Tokens for API cost. Only needed when the model has a price, so a local model
        is never loaded just to count."""
        if costs.price_per_million(em.model, self.config.costs) <= 0:
            return int(sum(len(t.split()) for t in texts))
        return int(sum(load_embedder(em).count_tokens(texts)))

    def token_limits(self, ch: ChunkerConfig, em: EmbedderConfig) -> dict:
        """How many chunks exceed the model's token limit, counted with its own tokenizer
        (special tokens included, as the model counts them)."""

        def compute() -> dict:
            model = load_embedder(em)
            limit = getattr(model, "max_tokens", None)
            if not limit:
                return {"limit": None, "over": 0}
            _, passage_prefix = resolve_prefixes(em)
            texts = [passage_prefix + t for t in self.chunks(ch).texts]
            counts = model.count_tokens(texts, special=True)
            return {"limit": int(limit), "over": int(sum(c > limit for c in counts))}

        return self.cache.get("limits", self.embed_key(ch, em), compute, JSON)

    def query_vectors(self, p: PipelineConfig) -> np.ndarray | None:
        if p.retriever.kind == "bm25" or p.embedder is None:
            return None
        qp = self.query_prefix(p)
        return self.encode(p.embedder, [qp + t for t in self.query_texts])

    def _dense(self, p: PipelineConfig) -> DenseRetriever:
        em = p.embedder
        assert em is not None

        def build() -> DenseRetriever:
            vecs = self.passage_vectors(p.chunker, em)["vectors"]
            return DenseRetriever(
                self.chunks(p.chunker), vecs, lambda: load_embedder(em), em.batch_size
            )

        return self.cache.get("index", "dense-" + self.embed_key(p.chunker, em), build)

    def _bm25(self, p: PipelineConfig) -> BM25Retriever:
        r = p.retriever
        key = stable_hash({"chunks": self.chunk_key(p.chunker), "k1": r.bm25_k1, "b": r.bm25_b})
        return self.cache.get(
            "index",
            "bm25-" + key,
            lambda: BM25Retriever(self.chunks(p.chunker), r.bm25_k1, r.bm25_b),
        )

    def retriever(self, p: PipelineConfig) -> Retriever:
        kind = p.retriever.kind
        if kind == "faiss":
            return self._dense(p)
        if kind == "bm25":
            return self._bm25(p)
        return HybridRetriever(self._dense(p), self._bm25(p), p.retriever.alpha)

    def query_prefix(self, p: PipelineConfig) -> str:
        if p.retriever.kind == "bm25" or p.embedder is None:
            return ""
        return resolve_prefixes(p.embedder)[0]

    def results_key(self, p: PipelineConfig) -> str:
        r = p.retriever
        key: dict = {
            "chunks": self.chunk_key(p.chunker),
            "kind": r.kind,
            "queries": self._queries_fp,
        }
        if r.kind in ("faiss", "hybrid") and p.embedder is not None:
            key["embedder"] = query_identity(p.embedder)
        if r.kind in ("bm25", "hybrid"):
            key["bm25"] = [r.bm25_k1, r.bm25_b]
        if r.kind == "hybrid":
            key["alpha"] = r.alpha
        key["depth"] = max(RANK_DEPTH, r.top_k)
        return stable_hash(key)

    def rank(self, p: PipelineConfig) -> dict[str, list[str]]:
        """Ranked doc ids per query, truncated to the setup's top_k. top_k is not part of
        the cache key, so setups that differ only in top_k share one search."""
        depth = max(RANK_DEPTH, p.retriever.top_k)

        def compute() -> dict[str, list[str]]:
            ret = self.retriever(p)
            qv = self.query_vectors(p)
            idx = ret.rank(self.query_texts, depth, self.query_prefix(p), qv)
            doc_ids = ret.chunks.doc_ids
            return {q: [doc_ids[i] for i in row] for q, row in zip(self.qids, idx, strict=True)}

        full = self.cache.get("results", self.results_key(p), compute, JSON)
        k = p.retriever.top_k
        return {q: docs[:k] for q, docs in full.items()}

    # ---- one setup ---------------------------------------------------------------------

    def run_setup(self, p: PipelineConfig, name: str, mask: int = 0) -> SetupResult:
        rankings = self.rank(p)
        cs = self.chunks(p.chunker)
        kind = p.retriever.kind
        dim: int | None = None
        index_bytes = 0
        tokens = 0
        over_limit: int | None = None
        token_limit: int | None = None
        if kind in ("faiss", "hybrid") and p.embedder is not None:
            emb = self.passage_vectors(p.chunker, p.embedder)
            dim = int(emb["vectors"].shape[1])
            index_bytes += len(cs) * dim * 4
            tokens = int(emb["tokens"])
            lim = self.token_limits(p.chunker, p.embedder)
            over_limit, token_limit = lim["over"], lim["limit"]
        if kind in ("bm25", "hybrid"):
            index_bytes += self._bm25(p).memory_bytes()

        model_name = p.embedder.model if (p.embedder is not None and kind != "bm25") else None
        price = costs.price_per_million(model_name, self.config.costs)
        query_cost = 0.0
        if price > 0 and p.embedder is not None:
            qp = self.query_prefix(p)
            q_tokens = load_embedder(p.embedder).count_tokens([qp + t for t in self.query_texts])
            query_cost = float(np.mean(q_tokens)) * 1000 * price / 1e6

        result = SetupResult(
            name=name,
            pipeline=p,
            rankings=rankings,
            n_chunks=len(cs),
            dim=dim,
            index_bytes=int(index_bytes),
            passage_tokens=tokens,
            embed_cost_usd=tokens * price / 1e6,
            query_cost_per_1k_usd=query_cost,
            mask=mask,
            over_limit=over_limit,
            token_limit=token_limit,
        )
        cc = self.config.costs
        if cc.measure_latency:
            sample = self.query_texts[: cc.latency_queries]
            result.latency_p50_ms, result.latency_p95_ms = costs.measure_latency(
                self.retriever(p), sample, self.query_prefix(p), p.retriever.top_k, cc.warmup
            )
        return result
