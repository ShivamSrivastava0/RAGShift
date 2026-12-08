"""MigrationBench.

Each scenario plants one fault with a known cause next to a harmless decoy change in a
different component, so the blame has to pick the right one. A no-op control (shuffled
document order) measures false alarms. Only fault scripts are published, never copies of
the data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ragshift.api import run
from ragshift.cache import Cache
from ragshift.config import parse_config
from ragshift.progress import Reporter

DEFAULT_EMBEDDER = "BAAI/bge-small-en-v1.5"
WEAK_EMBEDDER = "sentence-transformers/paraphrase-MiniLM-L3-v2"
# e5 models are trained with "query: " / "passage: " prefixes on every input; bge v1.5
# turned out to work almost as well without its prefix (first SciFact run: +0.005), so
# the forgotten-prefix fault is planted on an e5 baseline instead.
PREFIX_EMBEDDER = "intfloat/e5-small-v2"


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    candidate: dict
    metric: str
    fault: str | None  # component that should be blamed; None for the no-op
    expected: tuple[str, ...]  # acceptable verdicts
    baseline: dict | None = None  # overrides for this scenario's baseline pipeline


SCENARIOS: list[Scenario] = [
    Scenario(
        "query-prefix-removed",
        f"'query: ' prefix forgotten on {PREFIX_EMBEDDER} (decoy: top_k 10 -> 20)",
        {"embedder": {"query_prefix": ""}, "retriever": {"top_k": 20}},
        "ndcg@10",
        "embedder",
        ("BLOCK", "WARN"),
        baseline={"embedder": {"model": PREFIX_EMBEDDER}},
    ),
    Scenario(
        "chunk-size-unit",
        "Chunk size meant in tokens read as 16 words, no overlap (decoy: top_k 10 -> 20)",
        {"chunker": {"strategy": "fixed", "size": 16, "overlap": 0}, "retriever": {"top_k": 20}},
        "ndcg@10",
        "chunker",
        ("BLOCK", "WARN"),
    ),
    Scenario(
        "top-k-cut",
        "top_k cut from 10 to 3 (decoy: shuffled document order)",
        {"retriever": {"top_k": 3}, "chunker": {"shuffle_seed": 13}},
        "recall@10",
        "top_k",
        ("BLOCK", "WARN"),
    ),
    Scenario(
        "weak-embedder",
        f"Much weaker embedding model, {WEAK_EMBEDDER} (decoy: top_k 10 -> 20)",
        {"embedder": {"model": WEAK_EMBEDDER}, "retriever": {"top_k": 20}},
        "ndcg@10",
        "embedder",
        ("BLOCK",),
    ),
    Scenario(
        "no-op",
        "No-op control: shuffled document order",
        {"chunker": {"shuffle_seed": 13}},
        "ndcg@10",
        None,
        ("PASS",),
    ),
]


class _Quiet(Reporter):
    """Inside a scenario, show embedding bars but not every setup step."""

    def __init__(self, outer: Reporter | None):
        self.outer = outer

    def task(self, description: str, total: int):
        if self.outer is None:
            return super().task(description, total)
        return self.outer.task(description, total)


@dataclass
class BenchRow:
    scenario: Scenario
    verdict: str
    change: float
    ci: tuple[float, float]
    blamed: str | None
    flagged_ok: bool
    blame_ok: bool


def base_config(dataset: dict, embedder: str, max_queries: int | None, cache_dir: str) -> dict:
    ds = dict(dataset)
    if max_queries:
        ds["max_queries"] = max_queries
    return {
        "dataset": ds,
        "baseline": {
            "chunker": {"strategy": "sentence", "size": 256, "overlap": 32},
            "embedder": {"model": embedder},
            "retriever": {"kind": "faiss", "top_k": 10},
        },
        "gate": {"metric": "ndcg@10", "margin": 0.02},
        "costs": {"measure_latency": False},
        "recommend": {"enabled": False},
        "cache_dir": cache_dir,
    }


def run_bench(
    dataset: dict | None = None,
    embedder: str = DEFAULT_EMBEDDER,
    weak_embedder: str = WEAK_EMBEDDER,
    max_queries: int | None = None,
    cache_dir: str = ".ragshift",
    scenarios: list[Scenario] | None = None,
    reporter: Reporter | None = None,
) -> list[BenchRow]:
    dataset = dataset or {"kind": "beir", "name": "scifact"}
    cache = Cache(Path(cache_dir))  # shared, so the baseline is embedded once
    rows = []
    todo = scenarios or SCENARIOS
    for i, sc in enumerate(todo, start=1):
        if reporter is not None:
            reporter.step(f"Scenario {i}/{len(todo)}: {sc.name}")
        data = base_config(dataset, embedder, max_queries, cache_dir)
        if sc.baseline:
            from ragshift.config import merge_pipeline

            data["baseline"] = merge_pipeline(data["baseline"], sc.baseline)
        cand = {k: dict(v) for k, v in sc.candidate.items()}
        if cand.get("embedder", {}).get("model") == WEAK_EMBEDDER:
            cand["embedder"]["model"] = weak_embedder
        data["candidate"] = cand
        data["gate"] = {**data["gate"], "metric": sc.metric}
        cfg = parse_config(data)
        res = run(cfg, cache=cache, do_recommend=False, write=False, reporter=_Quiet(reporter))
        main = res.attribution.main_cause
        blamed = main.component if main is not None and abs(main.value) > 1e-12 else None
        if sc.fault is None:
            blame_ok = blamed is None or abs(main.value) < cfg.gate.margin  # type: ignore[union-attr]
        else:
            blame_ok = blamed == sc.fault
        rows.append(
            BenchRow(
                scenario=sc,
                verdict=res.verdict,
                change=res.diff.mean,
                ci=(res.diff.lo, res.diff.hi),
                blamed=blamed,
                flagged_ok=res.verdict in sc.expected,
                blame_ok=blame_ok,
            )
        )
    return rows


def bench_markdown(rows: list[BenchRow], dataset_name: str) -> str:
    out = [
        f"## MigrationBench on {dataset_name}",
        "",
        "| scenario | planted in | metric | change | CI | verdict | expected | blamed | ok |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        sc = r.scenario
        ok = "yes" if (r.flagged_ok and r.blame_ok) else "**no**"
        out.append(
            f"| {sc.name} | {sc.fault or 'none'} | {sc.metric} | {r.change:+.3f} "
            f"| [{r.ci[0]:+.3f}, {r.ci[1]:+.3f}] | {r.verdict} | {'/'.join(sc.expected)} "
            f"| {r.blamed or '-'} | {ok} |"
        )
    faults = [r for r in rows if r.scenario.fault]
    noop = [r for r in rows if not r.scenario.fault]
    out += [
        "",
        f"Faults flagged: {sum(r.flagged_ok for r in faults)}/{len(faults)}; "
        f"right component blamed: {sum(r.blame_ok for r in faults)}/{len(faults)}; "
        f"false alarms on no-op: {sum(not r.flagged_ok for r in noop)}/{len(noop)}",
        "",
    ]
    return "\n".join(out)
