"""ShrinkBench: does the label-free shrink verdict agree with the labelled one?

`ragshift shrink` decides from agreement with the float32 top-k when there are no labels.
That is only useful if it reaches the same decision the labels would. For each model,
dataset and compression method this runs both checks on the same questions and counts
how often they agree on ship (PASS) versus don't ship (anything else).

Datasets are split into *tuning* (the ones the defaults, such as the re-scoring shortlist
depth, were chosen on) and *held-out* (never looked at while choosing them), and the
summary reports the held-out cases separately.

The method list includes Matryoshka truncation on models that were not trained for it:
a compression that should fail, so the check is tested in both directions. With FAISS
installed, indexes of 20,000+ vectors also get a measured search speed.

`run_speedbench` times search alone on random unit vectors at larger sizes: speed
depends on the index size and dimension, not on what the vectors mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ragshift.api import shrink
from ragshift.cache import Cache
from ragshift.config import parse_config
from ragshift.progress import Reporter
from ragshift.shrink.methods import Method, parse_method
from ragshift.shrink.speed import available as speed_available
from ragshift.shrink.speed import measure

DEFAULT_EMBEDDER = "BAAI/bge-small-en-v1.5"
DEFAULT_DATASETS = ("scifact", "nfcorpus")
TUNING_DATASETS = ("scifact", "nfcorpus")  # defaults were chosen on these
DEFAULT_METHODS = ("float16", "int8", "binary+rescore", "binary", "dims:256", "dims:128")
SPEED_METHODS = ("float16", "int8", "binary+rescore", "binary")


@dataclass
class ShrinkBenchRow:
    dataset: str
    spec: str
    memory_ratio: float  # compressed / float32
    agreement: float
    agreement_lo: float
    agreement_verdict: str
    change: float
    change_lo: float
    change_hi: float
    quality_verdict: str
    model: str = DEFAULT_EMBEDDER
    n_vectors: int = 0
    speedup: float | None = None  # float32 time / method time, when measured

    @property
    def same_call(self) -> bool:
        return (self.agreement_verdict == "PASS") == (self.quality_verdict == "PASS")

    @property
    def false_ship(self) -> bool:
        return self.agreement_verdict == "PASS" and self.quality_verdict != "PASS"

    @property
    def held_out(self) -> bool:
        return self.dataset not in TUNING_DATASETS


def _as_tuple(x: str | tuple[str, ...]) -> tuple[str, ...]:
    return (x,) if isinstance(x, str) else tuple(x)


def run_shrinkbench(
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
    embedder: str | tuple[str, ...] = DEFAULT_EMBEDDER,
    methods: tuple[str, ...] = DEFAULT_METHODS,
    max_queries: int | None = None,
    cache_dir: str = ".ragshift",
    reporter: Reporter | None = None,
) -> list[ShrinkBenchRow]:
    cache = Cache(Path(cache_dir))
    rows: list[ShrinkBenchRow] = []
    models = _as_tuple(embedder)
    jobs = [(m, d) for m in models for d in datasets]
    for i, (model, name) in enumerate(jobs, start=1):
        if reporter is not None:
            reporter.step(f"Run {i}/{len(jobs)}: {name} with {model}")
        ds: dict = {"kind": "toy"} if name == "toy" else {"kind": "beir", "name": name}
        if max_queries:
            ds["max_queries"] = max_queries
        cfg = parse_config(
            {
                "dataset": ds,
                "baseline": {
                    "chunker": {"strategy": "sentence", "size": 256, "overlap": 32},
                    "embedder": {"model": model},
                    "retriever": {"kind": "faiss", "top_k": 10},
                },
                "gate": {"metric": "ndcg@10", "margin": 0.02},
                "shrink": {"methods": list(methods), "min_agreement": 0.9},
                "cache_dir": cache_dir,
            }
        )
        res = shrink(cfg, cache=cache, write=False, reporter=_BarsOnly(reporter))
        for m in res.methods:
            assert m.diff is not None and m.quality_verdict is not None
            rows.append(
                ShrinkBenchRow(
                    dataset=name,
                    spec=m.spec,
                    memory_ratio=m.memory_bytes / res.reference_bytes,
                    agreement=m.agreement_ci.mean,
                    agreement_lo=m.agreement_ci.lo,
                    agreement_verdict=m.agreement_verdict,
                    change=m.diff.mean,
                    change_lo=m.diff.lo,
                    change_hi=m.diff.hi,
                    quality_verdict=m.quality_verdict,
                    model=model,
                    n_vectors=res.n_vectors,
                    speedup=res.speedup(m),
                )
            )
    return rows


class _BarsOnly(Reporter):
    def __init__(self, outer: Reporter | None):
        self.outer = outer

    def task(self, description: str, total: int):
        if self.outer is None:
            return super().task(description, total)
        return self.outer.task(description, total)


def _short(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def _summary(rows: list[ShrinkBenchRow], label: str) -> str:
    same = sum(r.same_call for r in rows)
    false_ship = sum(r.false_ship for r in rows)
    return (
        f"{label}: same ship / don't-ship call in {same}/{len(rows)} cases; "
        f"label-free said ship where labels said don't in {false_ship}."
    )


def shrinkbench_markdown(rows: list[ShrinkBenchRow], embedder: str | tuple[str, ...]) -> str:
    models = ", ".join(_short(m) for m in _as_tuple(embedder))
    out = [
        f"## ShrinkBench ({models}; top 10, ndcg@10 margin 0.02, min agreement 0.90)",
        "",
        "| model | dataset | vectors | method | index vs float32 | speed vs float32 "
        "| kept top-10 | label-free verdict | ndcg@10 change | CI | labelled verdict "
        "| same call |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        speed = "-" if r.speedup is None else f"{r.speedup:.2f}x"
        name = r.dataset + ("" if r.held_out else " (tuning)")
        out.append(
            f"| {_short(r.model)} | {name} | {r.n_vectors:,} | {r.spec} | {r.memory_ratio:.1%} "
            f"| {speed} | {r.agreement:.3f} | {r.agreement_verdict} | {r.change:+.3f} "
            f"| [{r.change_lo:+.3f}, {r.change_hi:+.3f}] | {r.quality_verdict} "
            f"| {'yes' if r.same_call else '**no**'} |"
        )
    held = [r for r in rows if r.held_out]
    out += ["", _summary(rows, "All cases")]
    if held and len(held) < len(rows):
        out += ["", _summary(held, "Held-out datasets only")]
    out += [
        "",
        "Speed: float32 search time / method search time, FAISS exact search, one thread, "
        "median of single queries; '-' = not measured (index under 20,000 vectors or FAISS "
        "not installed).",
        "",
    ]
    return "\n".join(out)


@dataclass
class SpeedRow:
    n_vectors: int
    dim: int
    spec: str
    ms_per_query: float
    speedup: float


def run_speedbench(
    sizes: tuple[int, ...] = (100_000, 1_000_000),
    dim: int = 384,
    methods: tuple[str, ...] = SPEED_METHODS,
    rescore_candidates: int = 300,
    seed: int = 0,
    reporter: Reporter | None = None,
) -> list[SpeedRow]:
    """Search time per method on random unit vectors (FAISS, one thread, single queries)."""
    if not speed_available():
        raise RuntimeError('the speed bench needs FAISS: pip install "ragshift[speed]"')
    rng = np.random.default_rng(seed)
    rows: list[SpeedRow] = []
    for n in sizes:
        if reporter is not None:
            reporter.step(f"{n:,} vectors x {dim} dims")
        v = rng.standard_normal((n, dim), dtype=np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        q = rng.standard_normal((100, dim), dtype=np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        ref = measure(Method(), v, q, 10, rescore_candidates)
        assert ref is not None
        rows.append(SpeedRow(n, dim, "float32", ref.ms_per_query, 1.0))
        for spec in methods:
            s = measure(parse_method(spec), v, q, 10, rescore_candidates)
            assert s is not None
            rows.append(SpeedRow(n, dim, spec, s.ms_per_query, ref.ms_per_query / s.ms_per_query))
        del v
    return rows


def speedbench_markdown(rows: list[SpeedRow], rescore_candidates: int = 300) -> str:
    out = [
        "## Search speed (FAISS exact search, one thread, median of 100 single queries, top 10)",
        "",
        "| vectors | dims | method | ms / query | vs float32 |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        out.append(
            f"| {r.n_vectors:,} | {r.dim} | {r.spec} | {r.ms_per_query:.2f} | {r.speedup:.2f}x |"
        )
    out += [
        "",
        f"binary+rescore re-scores a Hamming shortlist of {rescore_candidates} with int8 codes. "
        "Random unit vectors: speed depends on size and dimension, not content.",
        "",
    ]
    return "\n".join(out)
