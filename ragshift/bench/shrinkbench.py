"""ShrinkBench: does the label-free shrink verdict agree with the labelled one?

`ragshift shrink` decides from agreement with the float32 top-k when there are no labels.
That is only useful if it reaches the same decision the labels would. For each dataset
and compression method this runs both checks on the same questions and counts how often
they agree on ship (PASS) versus don't ship (anything else).

The method list includes Matryoshka truncation on a model that was not trained for it
(bge-small v1.5): a compression that should fail, so the check is tested in both
directions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ragshift.api import shrink
from ragshift.cache import Cache
from ragshift.config import parse_config
from ragshift.progress import Reporter

DEFAULT_EMBEDDER = "BAAI/bge-small-en-v1.5"
DEFAULT_DATASETS = ("scifact", "nfcorpus")
DEFAULT_METHODS = ("float16", "int8", "binary+rescore", "binary", "dims:256", "dims:128")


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

    @property
    def same_call(self) -> bool:
        return (self.agreement_verdict == "PASS") == (self.quality_verdict == "PASS")


def run_shrinkbench(
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
    embedder: str = DEFAULT_EMBEDDER,
    methods: tuple[str, ...] = DEFAULT_METHODS,
    max_queries: int | None = None,
    cache_dir: str = ".ragshift",
    reporter: Reporter | None = None,
) -> list[ShrinkBenchRow]:
    cache = Cache(Path(cache_dir))
    rows: list[ShrinkBenchRow] = []
    for i, name in enumerate(datasets, start=1):
        if reporter is not None:
            reporter.step(f"Dataset {i}/{len(datasets)}: {name}")
        ds: dict = {"kind": "toy"} if name == "toy" else {"kind": "beir", "name": name}
        if max_queries:
            ds["max_queries"] = max_queries
        cfg = parse_config(
            {
                "dataset": ds,
                "baseline": {
                    "chunker": {"strategy": "sentence", "size": 256, "overlap": 32},
                    "embedder": {"model": embedder},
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


def shrinkbench_markdown(rows: list[ShrinkBenchRow], embedder: str) -> str:
    out = [
        f"## ShrinkBench ({embedder}, top 10, ndcg@10 margin 0.02, min agreement 0.90)",
        "",
        "| dataset | method | index vs float32 | kept top-10 | label-free verdict "
        "| ndcg@10 change | CI | labelled verdict | same call |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        out.append(
            f"| {r.dataset} | {r.spec} | {r.memory_ratio:.1%} | {r.agreement:.3f} "
            f"| {r.agreement_verdict} | {r.change:+.3f} | [{r.change_lo:+.3f}, {r.change_hi:+.3f}] "
            f"| {r.quality_verdict} | {'yes' if r.same_call else '**no**'} |"
        )
    same = sum(r.same_call for r in rows)
    false_ship = sum(r.agreement_verdict == "PASS" and r.quality_verdict != "PASS" for r in rows)
    out += [
        "",
        f"Label-free and labelled verdicts made the same ship / don't-ship call in "
        f"{same}/{len(rows)} cases; label-free said ship where labels said don't in "
        f"{false_ship}.",
        "",
    ]
    return "\n".join(out)
