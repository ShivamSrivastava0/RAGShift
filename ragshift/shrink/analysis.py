"""Shrink analysis: compress the baseline's vectors with each method and measure the cost.

For every method the same questions are searched twice, against the float32 index (the
reference) and against the compressed one. Two checks, with the statistics of
`ragshift run`:

* Label-free agreement. a_q = |top-k(compressed) & top-k(float32)| / k per question; the
  paired bootstrap gives a CI for the mean, and the non-inferiority rule on
  d_q = a_q - 1 with margin 1 - min_agreement gives PASS / WARN / BLOCK / INCONCLUSIVE.
  No labels needed, so it runs on real logged queries.
* Labelled quality, when qrels exist: the usual gate on the chosen metric
  (compressed minus float32, per question). This is the verdict that decides.

The recommendation is the smallest index whose deciding verdict is PASS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from ragshift import __version__
from ragshift.cache import JSON
from ragshift.config import ConfigError, PipelineConfig, RagShiftConfig
from ragshift.engine import Engine
from ragshift.hashing import stable_hash
from ragshift.metrics import score_queries
from ragshift.pipeline.embedders import load_embedder
from ragshift.pipeline.retrievers import HybridRetriever, Retriever
from ragshift.shrink.methods import Method, parse_method
from ragshift.shrink.retriever import CompressedDenseRetriever
from ragshift.shrink.speed import MIN_VECTORS, Speed
from ragshift.shrink.speed import available as speed_available
from ragshift.shrink.speed import measure as measure_speed
from ragshift.stats import Interval, bootstrap_indices, mde, paired_bootstrap
from ragshift.verdict import decide

GB = 1024**3


@dataclass
class MethodResult:
    method: Method
    memory_bytes: int
    disk_bytes: int
    agreement: np.ndarray  # per question, in [0, 1]
    agreement_ci: Interval
    agreement_mde: float
    agreement_verdict: str
    top1_kept: float  # share of questions whose first result is unchanged
    n_changed: int  # questions whose top-k set changed
    scores: np.ndarray | None = None  # labelled metric per question
    diff: Interval | None = None
    mde: float | None = None
    quality_verdict: str | None = None
    speed: Speed | None = None  # FAISS search time, when measured

    @property
    def spec(self) -> str:
        return self.method.spec

    @property
    def verdict(self) -> str:
        """The deciding verdict: labelled when labels exist, otherwise agreement."""
        return self.quality_verdict or self.agreement_verdict


@dataclass
class ShrinkResult:
    config: RagShiftConfig
    pipeline: PipelineConfig | None  # None when the vectors were supplied directly
    qids: list[str]
    n_vectors: int
    dim: int
    top_k: int
    metric: str | None  # None when the dataset has no labels
    reference_scores: np.ndarray | None
    reference_bytes: int
    methods: list[MethodResult]
    chosen: MethodResult | None
    data_fingerprint: str
    dataset_name: str = ""
    n_documents: int = 0
    source: str = "pipeline"  # "pipeline" (config + dataset) or "vectors" (supplied arrays)
    queries_note: str | None = None  # how the questions were obtained, when not real queries
    reference_speed: Speed | None = None  # float32 FAISS search time, when measured
    speed_note: str | None = None  # why speed is missing, or what it covers
    methods_note: str | None = None  # methods skipped because they cannot apply
    cache_stats: dict = field(default_factory=dict)
    created: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%dT%H-%M-%S"))
    version: str = __version__
    out_dir: Path | None = None

    @property
    def has_labels(self) -> bool:
        return self.metric is not None

    @property
    def saved_bytes(self) -> int:
        return self.reference_bytes - self.chosen.memory_bytes if self.chosen else 0

    @property
    def reduction(self) -> float:
        """Index size of the chosen method as a fraction of float32 (1.0 if none chosen)."""
        if not self.chosen or not self.reference_bytes:
            return 1.0
        return self.chosen.memory_bytes / self.reference_bytes

    def monthly_saving(self) -> float | None:
        price = self.config.shrink.price_per_gb_month
        if price is None or self.chosen is None:
            return None
        return self.saved_bytes / GB * price

    def projected_monthly_saving(self) -> float | None:
        """Monthly saving at shrink.project_vectors, when both price and scale are set."""
        price = self.config.shrink.price_per_gb_month
        proj = self.projected(self.chosen.method) if self.chosen else None
        if price is None or proj is None:
            return None
        return (proj[0] - proj[1]) / GB * price

    def speedup(self, m: MethodResult) -> float | None:
        """float32 time / method time (above 1 = faster), when both were measured."""
        if self.reference_speed is None or m.speed is None or m.speed.ms_per_query <= 0:
            return None
        return self.reference_speed.ms_per_query / m.speed.ms_per_query

    def projected_disk_extra(self, method: Method) -> int | None:
        """Bytes kept on disk for re-scoring at shrink.project_vectors vectors (0 if none)."""
        n = self.config.shrink.project_vectors
        if not n:
            return None
        return round(
            n * (method.disk_bytes_per_vector(self.dim) - method.bytes_per_vector(self.dim))
        )

    def projected(self, method: Method | None) -> tuple[int, int] | None:
        """(float32 bytes, method bytes) at shrink.project_vectors vectors."""
        n = self.config.shrink.project_vectors
        if not n:
            return None
        ref = Method()
        m = method or ref
        return round(n * ref.bytes_per_vector(self.dim)), round(n * m.bytes_per_vector(self.dim))


def agreement_at_k(
    ref: dict[str, list[str]], new: dict[str, list[str]], qids: list[str], k: int
) -> np.ndarray:
    """Share of the reference top-k each question keeps (1.0 = same set)."""
    out = np.empty(len(qids))
    for i, q in enumerate(qids):
        a = ref.get(q, [])[:k]
        b = set(new.get(q, [])[:k])
        out[i] = (sum(d in b for d in a) / len(a)) if a else 1.0
    return out


def parse_methods(specs: list[str]) -> list[Method]:
    """Parse and de-duplicate specs, dropping the float32 reference."""
    parsed: list[Method] = []
    for s in specs:
        m = parse_method(s)
        if not m.is_reference and m not in parsed:
            parsed.append(m)
    return parsed


def fit_to_dim(methods: list[Method], dim: int) -> tuple[list[Method], str | None]:
    """Drop `dims:N` methods with N >= dim: truncating to the full width changes nothing,
    so it would be reported as a free, perfect compression that does not exist."""
    kept = [m for m in methods if m.dims is None or m.dims < dim]
    skipped = [m.spec for m in methods if m not in kept]
    if not kept:
        raise ConfigError(
            "No compression method to try"
            + (f": {', '.join(skipped)} need more than {dim} dimensions." if skipped else ".")
        )
    if not skipped:
        return kept, None
    return kept, (
        f"Skipped {', '.join(skipped)}: the vectors have only {dim} dimensions, "
        "so there is nothing to truncate."
    )


def evaluate_method(
    m: Method,
    ref_rank: dict[str, list[str]],
    new_rank: dict[str, list[str]],
    qids: list[str],
    k: int,
    n_vec: int,
    dim: int,
    cfg: RagShiftConfig,
    idx: np.ndarray,
) -> MethodResult:
    """Label-free part of a method's result: agreement with the float32 top-k."""
    gate = cfg.gate
    agr = agreement_at_k(ref_rank, new_rank, qids, k)
    d = agr - 1.0
    ci = paired_bootstrap(d, confidence=gate.confidence, indices=idx)
    a_mde = mde(d, gate.confidence, gate.power)
    return MethodResult(
        method=m,
        memory_bytes=round(n_vec * m.bytes_per_vector(dim)),
        disk_bytes=round(n_vec * m.disk_bytes_per_vector(dim)),
        agreement=agr,
        agreement_ci=Interval(ci.mean + 1.0, ci.lo + 1.0, ci.hi + 1.0),
        agreement_mde=a_mde,
        agreement_verdict=decide(ci.lo, ci.hi, a_mde, 1.0 - cfg.shrink.min_agreement),
        top1_kept=float(
            np.mean([ref_rank[q][:1] == new_rank[q][:1] for q in qids]) if qids else 1.0
        ),
        n_changed=int(sum(set(ref_rank[q]) != set(new_rank[q]) for q in qids)),
    )


def time_methods(
    result: ShrinkResult,
    vectors: np.ndarray,
    queries: np.ndarray,
    say,
) -> None:
    """Fill in FAISS search times for float32 and every method (no-op without FAISS)."""
    sc = result.config.shrink
    if not sc.measure_speed:
        return
    if result.n_vectors < MIN_VECTORS:
        result.speed_note = (
            f"Search speed not measured: under {MIN_VECTORS:,} vectors, fixed per-query "
            "overhead dominates."
        )
        return
    if not speed_available():
        result.speed_note = 'Search speed not measured: pip install "ragshift[speed]" (FAISS).'
        return
    say(f"Timing search with FAISS ({len(queries[:100])} queries, one thread)")
    k = result.top_k
    cand = sc.rescore_multiplier * k
    result.reference_speed = measure_speed(Method(), vectors, queries, k, cand)
    for m in result.methods:
        m.speed = measure_speed(m.method, vectors, queries, k, cand)


def sort_methods(results: list[MethodResult]) -> list[MethodResult]:
    """Smallest index first; ties go to the better agreement."""
    return sorted(results, key=lambda r: (r.memory_bytes, -float(r.agreement.mean())))


def pick(results: list[MethodResult]) -> MethodResult | None:
    """The smallest index whose deciding verdict is PASS."""
    safe = [r for r in sort_methods(results) if r.verdict == "PASS"]
    return safe[0] if safe else None


def _check_pipeline(p: PipelineConfig) -> None:
    if p.retriever.kind == "bm25" or p.embedder is None:
        raise ConfigError(
            "shrink compresses embedding vectors; the baseline uses BM25 only, so there is "
            "nothing to shrink. Use retriever.kind faiss or hybrid."
        )


def _compressed_retriever(eng: Engine, p: PipelineConfig, method: Method) -> Retriever:
    em = p.embedder
    assert em is not None
    vectors = eng.passage_vectors(p.chunker, em)["vectors"]
    dense = CompressedDenseRetriever(
        eng.chunks(p.chunker),
        vectors,
        method,
        lambda: load_embedder(em),
        em.batch_size,
        rescore_candidates=eng.config.shrink.rescore_multiplier * p.retriever.top_k,
    )
    if p.retriever.kind == "hybrid":
        return HybridRetriever(dense, eng._bm25(p), p.retriever.alpha)  # type: ignore[arg-type]
    return dense


def compressed_rankings(eng: Engine, p: PipelineConfig, method: Method) -> dict[str, list[str]]:
    """Top-k doc ids per question from the compressed index, cached like float32 results
    (keyed by everything that decides them: the search inputs, the method, k and the
    re-scoring depth), so re-running shrink or tune does not search again."""
    k = p.retriever.top_k
    key = stable_hash(
        {
            "search": eng.results_key(p),
            "method": method.spec,
            "k": k,
            "rescore": eng.config.shrink.rescore_multiplier * k,
        }
    )

    def compute() -> dict[str, list[str]]:
        ret = _compressed_retriever(eng, p, method)
        idx = ret.rank(eng.query_texts, k, eng.query_prefix(p), eng.query_vectors(p))
        doc_ids = ret.chunks.doc_ids
        return {q: [doc_ids[i] for i in row] for q, row in zip(eng.qids, idx, strict=True)}

    return eng.cache.get("results", "shrink-" + key, compute, JSON)


def run_shrink(
    eng: Engine,
    methods: list[str] | None = None,
) -> ShrinkResult:
    cfg = eng.config
    p = cfg.baseline
    _check_pipeline(p)
    say = eng.reporter.step
    sc, gate = cfg.shrink, cfg.gate
    parsed = parse_methods(methods or sc.methods)

    say("Reference search (float32)")
    ref_rank = eng.rank(p)
    vectors = eng.passage_vectors(p.chunker, p.embedder)["vectors"]  # type: ignore[arg-type]
    n_vec, dim = int(vectors.shape[0]), int(vectors.shape[1])
    parsed, methods_note = fit_to_dim(parsed, dim)
    qids = eng.qids
    k = p.retriever.top_k
    idx = bootstrap_indices(len(qids), gate.n_boot, gate.seed)

    labelled = eng.dataset.has_labels
    metric = gate.metric if labelled else None
    ref_scores = score_queries(gate.metric, ref_rank, eng.dataset.qrels, qids) if labelled else None

    results: list[MethodResult] = []
    for i, m in enumerate(parsed, start=1):
        say(f"Method {i}/{len(parsed)}: {m.spec}")
        new_rank = compressed_rankings(eng, p, m)
        r = evaluate_method(m, ref_rank, new_rank, qids, k, n_vec, dim, cfg, idx)
        if labelled:
            assert ref_scores is not None
            s = score_queries(gate.metric, new_rank, eng.dataset.qrels, qids)
            dq = s - ref_scores
            r.scores = s
            r.diff = paired_bootstrap(dq, confidence=gate.confidence, indices=idx)
            r.mde = mde(dq, gate.confidence, gate.power)
            r.quality_verdict = decide(r.diff.lo, r.diff.hi, r.mde, gate.margin)
        results.append(r)

    result = ShrinkResult(
        config=cfg,
        pipeline=p,
        qids=qids,
        n_vectors=n_vec,
        dim=dim,
        top_k=k,
        metric=metric,
        reference_scores=ref_scores,
        reference_bytes=round(n_vec * Method().bytes_per_vector(dim)),
        methods=sort_methods(results),
        chosen=pick(results),
        data_fingerprint=eng.data_fp,
        dataset_name=eng.dataset.name,
        n_documents=len(eng.dataset.corpus),
        methods_note=methods_note,
        cache_stats=eng.cache.stats(),
    )
    time_methods(result, vectors, eng.query_vectors(p), say)
    if result.reference_speed is not None and p.retriever.kind == "hybrid":
        result.speed_note = "Speed covers the dense (vector) search only, not BM25 fusion."
    return result
