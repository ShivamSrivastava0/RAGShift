"""`ragshift tune`: try a grid of settings and pick the best one that holds up.

How the pick is made, in order:

1. Every combination of the options in `tune:` is built (chunker x embedder x retriever
   x top_k x compression), plus the baseline itself. Each is scored per question with
   the labelled metric. Embeddings and searches go through the cache, so a model embeds
   each chunk set once however many setups share it.
2. Questions are split with a fixed seed into a tuning part and a held-out part (the same
   split as the recommender). Choosing only looks at the tuning part.
3. The setup with the best tuning score is the "best". Every setup whose paired bootstrap
   interval against the best stays above -margin is "as good as the best"; among those
   the one with the smallest index is chosen (then the lowest embedding cost).
4. The chosen setup is checked once against the baseline on the held-out questions. That
   check is never used to choose, so its number is an honest estimate: picking the top
   of many tries on the same questions overstates how good the winner is (the winner's
   curse), and the held-out number shows by how much.

The result says to switch only when the held-out check passes; otherwise it keeps the
baseline. Needs relevance labels: picking "the best" needs a quality score.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from ragshift import __version__, costs
from ragshift.config import ConfigError, PipelineConfig, RagShiftConfig, merge_pipeline
from ragshift.engine import Engine
from ragshift.hashing import stable_hash
from ragshift.metrics import score_queries
from ragshift.recommend import split_questions
from ragshift.shrink.methods import Method, parse_method
from ragshift.stats import Interval, bootstrap_indices, mde, paired_bootstrap
from ragshift.verdict import decide


@dataclass
class TunedSetup:
    name: str
    pipeline: PipelineConfig
    method: Method
    n_chunks: int
    dim: int | None
    index_bytes: int
    embed_cost_usd: float
    scores: np.ndarray  # per question, all questions, in qids order
    tune_mean: float = 0.0
    held_mean: float = 0.0
    vs_best: Interval | None = None  # tuning part: this - best
    as_good_as_best: bool = False
    frontier: bool = False  # no other setup is both smaller and better on tuning
    is_baseline: bool = False

    @property
    def compression(self) -> str:
        return self.method.spec


@dataclass
class TuneResult:
    config: RagShiftConfig
    metric: str
    qids: list[str]
    setups: list[TunedSetup]  # best tuning score first
    baseline: TunedSetup
    best: TunedSetup
    chosen: TunedSetup  # the setup to use: the pick when held-out passed, else baseline
    pick: TunedSetup  # what tuning picked, before the held-out check
    n_tune: int
    n_held: int
    held: Interval  # pick - baseline on held-out questions
    held_mde: float
    held_verdict: str
    dataset_name: str
    data_fingerprint: str
    cache_stats: dict = field(default_factory=dict)
    created: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%dT%H-%M-%S"))
    version: str = __version__
    out_dir: object = None

    @property
    def switches(self) -> bool:
        return not self.chosen.is_baseline

    @property
    def held_best(self) -> TunedSetup:
        """The setup that scored highest on held-out questions. Reported, never used to
        choose: it shows how far the pick is from what hindsight would have picked."""
        return max(self.setups, key=lambda s: s.held_mean)


def short_model(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def setup_label(p: PipelineConfig, m: Method) -> str:
    ch, r = p.chunker, p.retriever
    parts = []
    if r.kind != "bm25" and p.embedder is not None:
        parts.append(short_model(p.embedder.model))
    parts.append(f"{ch.strategy} {ch.size}" + (f"/{ch.overlap}" if ch.overlap else ""))
    parts.append(r.kind if r.kind != "hybrid" else f"hybrid {r.alpha:g}")
    parts.append(f"k{r.top_k}")
    if r.kind != "bm25":
        parts.append(m.spec)
    return ", ".join(parts)


def grid(cfg: RagShiftConfig) -> list[tuple[PipelineConfig, Method]]:
    """Every (pipeline, compression) to try, baseline first, duplicates removed."""
    t = cfg.tune
    base = cfg.baseline.model_dump()
    base.pop("name", None)
    chunkers = t.chunkers or [{}]
    embedders: list[dict | None] = list(t.embedders) or [None]
    retrievers = t.retrievers or [{}]
    top_ks: list[int | None] = list(t.top_k) or [None]
    methods = [parse_method(s) for s in t.compression]
    n = len(chunkers) * len(embedders) * len(retrievers) * len(top_ks) * len(methods)
    if n > t.max_setups:
        raise ConfigError(
            f"tune would try {n} setups, more than tune.max_setups ({t.max_setups}). "
            "Drop some options or raise tune.max_setups."
        )
    out: list[tuple[PipelineConfig, Method]] = [(cfg.baseline, Method())]
    seen = {_key(cfg.baseline, Method())}
    for ch, em, rt, k, m in itertools.product(chunkers, embedders, retrievers, top_ks, methods):
        data = merge_pipeline(base, {"chunker": ch, "retriever": rt})
        if em is not None:
            data["embedder"] = em  # replaced, not merged: a pin of one model must not leak
        if k is not None:
            data["retriever"] = {**data["retriever"], "top_k": k}
        try:
            p = PipelineConfig.model_validate(data)
        except Exception as err:  # pydantic ValidationError, with field names
            raise ConfigError(
                f"tune option is not valid ({setup_hint(ch, em, rt)}): {err}"
            ) from None
        if p.retriever.kind == "bm25":
            m = Method()  # nothing to compress
        elif p.embedder is None:
            raise ConfigError("tune: a faiss or hybrid setup needs an embedder")
        key = _key(p, m)
        if key not in seen:
            seen.add(key)
            out.append((p, m))
    return out


def setup_hint(ch: dict, em: dict | None, rt: dict) -> str:
    parts = [
        f"chunker {ch}" if ch else "",
        f"embedder {em}" if em else "",
        f"retriever {rt}" if rt else "",
    ]
    return ", ".join(x for x in parts if x) or "baseline"


def _key(p: PipelineConfig, m: Method) -> tuple[str, str]:
    data = p.model_dump()
    data.pop("name", None)
    if data["retriever"]["kind"] == "bm25":
        data["embedder"] = None
    return stable_hash(data), m.spec


def _rankings(eng: Engine, p: PipelineConfig, m: Method) -> dict[str, list[str]]:
    if m.is_reference or p.retriever.kind == "bm25":
        return eng.rank(p)
    from ragshift.shrink.analysis import compressed_rankings

    return compressed_rankings(eng, p, m)


def _measure(eng: Engine, p: PipelineConfig, m: Method, metric: str) -> TunedSetup:
    rankings = _rankings(eng, p, m)
    scores = score_queries(metric, rankings, eng.dataset.qrels, eng.qids)
    cs = eng.chunks(p.chunker)
    kind = p.retriever.kind
    dim = None
    index_bytes = 0
    embed_cost = 0.0
    if kind != "bm25" and p.embedder is not None:
        emb = eng.passage_vectors(p.chunker, p.embedder)
        dim = int(emb["vectors"].shape[1])
        index_bytes += round(len(cs) * m.bytes_per_vector(dim))
        price = costs.price_per_million(p.embedder.model, eng.config.costs)
        embed_cost = int(emb["tokens"]) * price / 1e6
    if kind != "faiss":
        index_bytes += eng._bm25(p).memory_bytes()
    return TunedSetup(
        name=setup_label(p, m),
        pipeline=p,
        method=m,
        n_chunks=len(cs),
        dim=dim,
        index_bytes=int(index_bytes),
        embed_cost_usd=float(embed_cost),
        scores=scores,
    )


def _cost(s: TunedSetup) -> tuple:
    return (s.index_bytes, s.embed_cost_usd, -s.tune_mean)


def mark_frontier(setups: list[TunedSetup]) -> None:
    """Pareto frontier on (index size, tuning score): a setup is on it when no other
    setup is at least as small and at least as good, and strictly better at one."""
    for s in setups:
        s.frontier = not any(
            o is not s
            and o.index_bytes <= s.index_bytes
            and o.tune_mean >= s.tune_mean
            and (o.index_bytes < s.index_bytes or o.tune_mean > s.tune_mean)
            for o in setups
        )


def run_tune(eng: Engine) -> TuneResult:
    cfg = eng.config
    if not eng.dataset.has_labels:
        raise ConfigError(
            "tune picks settings by search quality, so it needs relevance labels (qrels). "
            "Without labels, use `ragshift run` to check one change, or `ragshift shrink`."
        )
    gate = cfg.gate
    metric = gate.metric
    plan = grid(cfg)
    say = eng.reporter.step
    setups: list[TunedSetup] = []
    for i, (p, m) in enumerate(plan, start=1):
        say(f"Setup {i}/{len(plan)}: {setup_label(p, m)}")
        s = _measure(eng, p, m, metric)
        s.is_baseline = i == 1
        setups.append(s)

    tune_idx, held_idx = split_questions(
        len(eng.qids), cfg.recommend.held_out, cfg.recommend.split_seed
    )
    boot = bootstrap_indices(tune_idx.size, gate.n_boot, gate.seed)
    for s in setups:
        s.tune_mean = float(s.scores[tune_idx].mean()) if tune_idx.size else 0.0
        s.held_mean = float(s.scores[held_idx].mean()) if held_idx.size else 0.0
    mark_frontier(setups)

    best = max(setups, key=lambda s: (s.tune_mean, -s.index_bytes))
    for s in setups:
        if s is best:
            s.vs_best = Interval(0.0, 0.0, 0.0)
        else:
            d = s.scores[tune_idx] - best.scores[tune_idx]
            s.vs_best = paired_bootstrap(d, confidence=gate.confidence, indices=boot)
        s.as_good_as_best = s.vs_best.lo > -gate.margin
    pick = min((s for s in setups if s.as_good_as_best), key=_cost)

    baseline = setups[0]
    d_held = pick.scores[held_idx] - baseline.scores[held_idx]
    held = paired_bootstrap(d_held, gate.n_boot, gate.confidence, gate.seed + 1)
    held_mde = mde(d_held, gate.confidence, gate.power)
    held_verdict = decide(held.lo, held.hi, held_mde, gate.margin)
    chosen = pick if held_verdict == "PASS" else baseline

    setups.sort(key=lambda s: (-s.tune_mean, s.index_bytes))
    return TuneResult(
        config=cfg,
        metric=metric,
        qids=list(eng.qids),
        setups=setups,
        baseline=baseline,
        best=best,
        chosen=chosen,
        pick=pick,
        n_tune=int(tune_idx.size),
        n_held=int(held_idx.size),
        held=held,
        held_mde=held_mde,
        held_verdict=held_verdict,
        dataset_name=eng.dataset.name,
        data_fingerprint=eng.data_fp,
        cache_stats=eng.cache.stats(),
    )


def tuned_config(r: TuneResult) -> dict:
    """A ragshift.yaml whose baseline is the chosen setup, ready for `ragshift build`."""
    data = r.config.model_dump(mode="json", exclude_defaults=True)
    for key in ("candidate", "tune", "recommend"):
        data.pop(key, None)
    p = r.chosen.pipeline.model_dump(mode="json", exclude_defaults=True)
    p.pop("name", None)
    if r.chosen.pipeline.retriever.kind == "bm25":
        p.pop("embedder", None)
    if isinstance(p.get("embedder"), dict):
        # always write the model, even when it equals a default
        p["embedder"] = {"model": r.chosen.pipeline.embedder.model, **p["embedder"]}  # type: ignore[union-attr]
    data["baseline"] = p
    build = dict(data.get("build") or {})
    build["compression"] = r.chosen.compression
    data["build"] = build
    return data


__all__ = ["TuneResult", "TunedSetup", "grid", "run_tune", "tuned_config"]
