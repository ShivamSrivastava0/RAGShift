"""Python API: preview, run and recommend.

from ragshift import load_config, run
result = run(load_config("ragshift.yaml"))
print(result.verdict, result.attribution.main_cause)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from ragshift import __version__
from ragshift.attribution import Attribution, attribute
from ragshift.cache import Cache
from ragshift.config import ConfigError, RagShiftConfig
from ragshift.data import Dataset
from ragshift.engine import Engine, SetupResult
from ragshift.metrics import score_queries
from ragshift.preview import PreviewResult, compare_rankings
from ragshift.progress import Reporter
from ragshift.recommend import Recommendation
from ragshift.recommend import recommend as _recommend
from ragshift.shadow import ShadowResult, run_shadow, setup_name
from ragshift.stats import Interval, bootstrap_indices, mde, paired_bootstrap
from ragshift.verdict import decide, exit_code


@dataclass
class RunResult:
    config: RagShiftConfig
    dataset: Dataset
    preview: PreviewResult
    shadow: ShadowResult
    metric: str
    qids: list[str]
    scores: dict[str, np.ndarray]  # setup name -> per-question metric
    diff: Interval
    mde: float
    verdict: str
    attribution: Attribution
    recommendation: Recommendation | None
    cache_stats: dict
    created: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%dT%H-%M-%S"))
    version: str = __version__
    out_dir: Path | None = None

    @property
    def baseline(self) -> SetupResult:
        return self.shadow.baseline

    @property
    def candidate(self) -> SetupResult:
        return self.shadow.candidate

    @property
    def exit_code(self) -> int:
        return exit_code(self.verdict, self.config.gate.fail_on)


def _engine(
    config: RagShiftConfig,
    dataset: Dataset | None,
    cache: Cache | None,
    reporter: Reporter | None = None,
) -> Engine:
    if reporter is not None and dataset is None:
        reporter.step(f"Loading dataset ({config.dataset.name or config.dataset.kind})")
    return Engine(config, dataset, cache, reporter)


def preview(
    config: RagShiftConfig,
    dataset: Dataset | None = None,
    cache: Cache | None = None,
    *,
    reporter: Reporter | None = None,
) -> PreviewResult:
    """Label-free: retrieval only, for the baseline and the candidate."""
    eng = _engine(config, dataset, cache, reporter)
    eng.reporter.step("Searching with the baseline")
    base = eng.rank(config.baseline)
    eng.reporter.step("Searching with the candidate")
    cand = eng.rank(config.candidate)
    return compare_rankings(base, cand, eng.dataset.queries)


def run(
    config: RagShiftConfig,
    dataset: Dataset | None = None,
    cache: Cache | None = None,
    *,
    do_recommend: bool | None = None,
    write: bool = True,
    out_dir: str | Path | None = None,
    reporter: Reporter | None = None,
) -> RunResult:
    """Preview, shadow, prove, attribute, cost, recommend, and write the report and proof."""
    eng = _engine(config, dataset, cache, reporter)
    if not eng.dataset.has_labels:
        raise ConfigError("`run` needs relevance labels (qrels); `preview` works without them")
    gate = config.gate
    shadow = run_shadow(eng)
    qids = eng.qids
    qrels = eng.dataset.qrels

    scores = {
        s.name: score_queries(gate.metric, s.rankings, qrels, qids) for s in shadow.setups.values()
    }
    base, cand = shadow.baseline, shadow.candidate
    pv = compare_rankings(base.rankings, cand.rankings, eng.dataset.queries)

    eng.reporter.step("Bootstrapping the verdict and Shapley blame")
    d = scores[cand.name] - scores[base.name]
    idx = bootstrap_indices(len(qids), gate.n_boot, gate.seed)
    diff = paired_bootstrap(d, confidence=gate.confidence, indices=idx)
    m = mde(d, gate.confidence, gate.power)
    verdict = decide(diff.lo, diff.hi, m, gate.margin)

    per_mask = {mask: scores[s.name] for mask, s in shadow.setups.items()}
    attribution = attribute(shadow.components, per_mask, idx, gate.confidence)

    rec = None
    want_rec = config.recommend.enabled if do_recommend is None else do_recommend
    if want_rec:
        eng.reporter.step("Finding the cheapest safe setup")
        options: list[SetupResult] = []
        if config.recommend.include_mixed:
            options.extend(s for m_, s in shadow.setups.items() if m_ != 0)
        else:
            options.append(cand)
        taken = set(scores)
        for i, p in enumerate(config.recommend.candidates, start=1):
            name = p.name or f"option {i}"
            while name in taken:
                name += "'"
            taken.add(name)
            s = eng.run_setup(p, name)
            scores[name] = score_queries(gate.metric, s.rankings, qrels, qids)
            options.append(s)
        rec = _recommend(base, options, scores, gate, config.recommend)

    result = RunResult(
        config=config,
        dataset=eng.dataset,
        preview=pv,
        shadow=shadow,
        metric=gate.metric,
        qids=qids,
        scores=scores,
        diff=diff,
        mde=m,
        verdict=verdict,
        attribution=attribution,
        recommendation=rec,
        cache_stats=eng.cache.stats(),
    )
    if write:
        from ragshift.report import write_outputs

        root = Path(out_dir) if out_dir else Path(config.cache_dir) / "runs" / result.created
        result.out_dir = write_outputs(result, root)
    return result


def recommend(
    config: RagShiftConfig, dataset: Dataset | None = None, cache: Cache | None = None, **kw
) -> Recommendation | None:
    return run(config, dataset, cache, do_recommend=True, **kw).recommendation


def shrink(
    config: RagShiftConfig,
    dataset: Dataset | None = None,
    cache: Cache | None = None,
    *,
    methods: list[str] | None = None,
    write: bool = True,
    out_dir: str | Path | None = None,
    reporter: Reporter | None = None,
):
    """Compress the baseline's vectors with each method and check what it costs.

    Works without labels (agreement with the float32 top-k); with labels it also gates
    the labelled metric. Returns a `ShrinkResult`; `.chosen` is the smallest safe index.
    Writes report.md and proof.json unless `write=False`.
    """
    from ragshift.shrink.analysis import run_shrink

    result = run_shrink(_engine(config, dataset, cache, reporter), methods)
    if write:
        from ragshift.shrink.report import write_outputs

        root = Path(out_dir) if out_dir else Path(config.cache_dir) / "shrink" / result.created
        result.out_dir = write_outputs(result, root)
    return result


def shrink_vectors(
    doc_vectors: np.ndarray,
    query_vectors: np.ndarray | None = None,
    config: RagShiftConfig | None = None,
    *,
    methods: list[str] | None = None,
    top_k: int = 10,
    name: str = "vectors",
    write: bool = False,
    out_dir: str | Path | None = None,
    reporter: Reporter | None = None,
):
    """Shrink check on embedding arrays exported from any model or vector database.

    Label-free: compares each compressed index's top-k with the float32 top-k. Pass
    vectors of real logged queries when you have them. Writes report.md and proof.json
    only when `write=True` (to `out_dir`, or under `config.cache_dir`).
    """
    from ragshift.shrink.vectors import default_config
    from ragshift.shrink.vectors import shrink_vectors as _run

    cfg = config or default_config()
    result = _run(
        doc_vectors,
        query_vectors,
        config=cfg,
        methods=methods,
        top_k=top_k,
        name=name,
        reporter=reporter,
    )
    if write or out_dir is not None:
        from ragshift.shrink.report import write_outputs

        root = Path(out_dir) if out_dir else Path(cfg.cache_dir) / "shrink" / result.created
        result.out_dir = write_outputs(result, root)
    return result


def tune(
    config: RagShiftConfig,
    dataset: Dataset | None = None,
    cache: Cache | None = None,
    *,
    write: bool = True,
    out_dir: str | Path | None = None,
    reporter: Reporter | None = None,
):
    """Try every combination in `config.tune` and pick the best setup that holds up on
    held-out questions. Needs relevance labels. Returns a `TuneResult`; `.chosen` is the
    setup to use. Writes report.md, proof.json and tuned.yaml unless `write=False`."""
    from ragshift.tune import run_tune

    result = run_tune(_engine(config, dataset, cache, reporter))
    if write:
        from ragshift.tune_report import write_outputs

        root = Path(out_dir) if out_dir else Path(config.cache_dir) / "tune" / result.created
        result.out_dir = write_outputs(result, root)
    return result


def build(
    config: RagShiftConfig,
    out_dir: str | Path | None = None,
    *,
    compression: str | None = None,
    reporter: Reporter | None = None,
):
    """Write the baseline pipeline (chunks, compressed vectors, manifest) to a folder
    that `Index.load` searches. Defaults: build.out and build.compression."""
    from ragshift.index import build_index

    return build_index(config, out_dir, compression=compression, reporter=reporter)


__all__ = [
    "RunResult",
    "build",
    "tune",
    "preview",
    "run",
    "recommend",
    "shrink",
    "shrink_vectors",
    "setup_name",
]
