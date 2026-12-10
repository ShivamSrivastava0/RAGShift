"""TuneBench: does the setup `ragshift tune` picks hold up on questions it never saw?

For each BEIR dataset, start from a common default (bge-small, 256-token sentence chunks,
dense search, float32) and tune over models, chunk sizes, retrievers and compression.
Each tune is repeated with several question splits. Rankings are cached, so extra splits
only redo the statistics.

What is reported, per dataset and split:

- the pick and whether its held-out check passed (switch) or the baseline was kept;
- the pick's change against the baseline on held-out questions, with its interval;
- optimism: the pick's tuning score minus its held-out score (the winner's curse);
- regret: the best held-out score of any setup (hindsight, never used to choose)
  minus the held-out score of the setup actually chosen;
- index size of the chosen setup relative to the baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ragshift.api import tune
from ragshift.cache import Cache
from ragshift.config import parse_config
from ragshift.costs import ratio
from ragshift.data import load_dataset
from ragshift.progress import Reporter

DATASETS = ("scifact", "nfcorpus", "fiqa", "arguana", "scidocs")
MODELS = ("BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5", "intfloat/e5-small-v2")
SPLITS = (7, 11, 13)
BASELINE = {
    "chunker": {"strategy": "sentence", "size": 256, "overlap": 32},
    "embedder": {"model": MODELS[0]},
    "retriever": {"kind": "faiss", "top_k": 10},
}
GRID = {
    "chunkers": [{"size": 256, "overlap": 32}, {"size": 512, "overlap": 64}],
    "embedders": [{"model": m} for m in MODELS],
    "retrievers": [{"kind": "faiss"}, {"kind": "hybrid"}, {"kind": "bm25"}],
    "compression": ["float32", "int8", "binary+rescore"],
}


@dataclass
class TuneBenchRow:
    dataset: str
    split_seed: int
    n_setups: int
    n_questions: int
    pick: str
    chosen: str
    switched: bool
    held_change: float  # pick - baseline, held-out
    held_lo: float
    held_hi: float
    held_verdict: str
    optimism: float  # pick: tuning - held-out
    regret: float  # hindsight-best held-out - chosen held-out
    hindsight_best: str
    size_vs_baseline: float  # chosen bytes / baseline bytes
    baseline_held: float
    chosen_held: float


def run_tunebench(
    datasets: tuple[str, ...] = DATASETS,
    splits: tuple[int, ...] = SPLITS,
    cache_dir: str = ".ragshift",
    reporter: Reporter | None = None,
) -> list[TuneBenchRow]:
    cache = Cache(Path(cache_dir))
    rows: list[TuneBenchRow] = []
    for name in datasets:
        ds_cfg: dict = {"kind": "toy"} if name == "toy" else {"kind": "beir", "name": name}
        dataset = None
        for seed in splits:
            if reporter is not None:
                reporter.step(f"{name}, split {seed}")
            cfg = parse_config(
                {
                    "dataset": ds_cfg,
                    "baseline": BASELINE if name != "toy" else {"embedder": {"model": "hash:64"}},
                    "tune": GRID if name != "toy" else {"retrievers": GRID["retrievers"]},
                    "gate": {"metric": "ndcg@10", "margin": 0.02},
                    "recommend": {"split_seed": seed},
                    "costs": {"measure_latency": False},
                    "cache_dir": cache_dir,
                }
            )
            dataset = dataset or load_dataset(cfg.dataset)
            r = tune(
                cfg, dataset, cache, write=False, reporter=reporter if seed == splits[0] else None
            )
            b, c = r.baseline, r.chosen
            rows.append(
                TuneBenchRow(
                    dataset=name,
                    split_seed=seed,
                    n_setups=len(r.setups),
                    n_questions=len(r.qids),
                    pick=r.pick.name,
                    chosen=c.name,
                    switched=r.switches,
                    held_change=r.held.mean,
                    held_lo=r.held.lo,
                    held_hi=r.held.hi,
                    held_verdict=r.held_verdict,
                    optimism=r.pick.tune_mean - r.pick.held_mean,
                    regret=r.held_best.held_mean - c.held_mean,
                    hindsight_best=r.held_best.name,
                    size_vs_baseline=c.index_bytes / b.index_bytes if b.index_bytes else 1.0,
                    baseline_held=b.held_mean,
                    chosen_held=c.held_mean,
                )
            )
    return rows


def tunebench_markdown(rows: list[TuneBenchRow]) -> str:
    n = len(rows)
    switched = [r for r in rows if r.switched]
    worse = [r for r in switched if r.chosen_held < r.baseline_held]
    n_sets, n_splits = len({r.dataset for r in rows}), len({r.split_seed for r in rows})
    lines = [
        "# TuneBench",
        "",
        f"{n} tunes ({n_sets} datasets x {n_splits} "
        f"question splits), {rows[0].n_setups if rows else 0} setups each. Switched in "
        f"{len(switched)}/{n}; a switch scored below the baseline on held-out questions in "
        f"{len(worse)}/{len(switched)}.",
        "",
        "| dataset | split | chosen | held-out change (CI) | verdict | size vs today | "
        "optimism | regret |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        v = r.size_vs_baseline
        size = (
            "same" if v == 1 else f"{ratio(1.0, v)} smaller" if v < 1 else f"{ratio(v, 1.0)} larger"
        )
        lines.append(
            f"| {r.dataset} | {r.split_seed} | {r.chosen if r.switched else 'keep baseline'} | "
            f"{r.held_change:+.3f} ({r.held_lo:+.3f}, {r.held_hi:+.3f}) | {r.held_verdict} | "
            f"{size} | {r.optimism:+.3f} | {r.regret:.3f} |"
        )
    if rows:
        mean_opt = sum(r.optimism for r in rows) / n
        mean_regret = sum(r.regret for r in rows) / n
        gain = sum(r.chosen_held - r.baseline_held for r in rows) / n
        lines += [
            "",
            f"Mean held-out gain over the baseline: {gain:+.3f} nDCG@10. Mean optimism of the "
            f"pick (tuning minus held-out): {mean_opt:+.3f}. Mean regret against the hindsight "
            f"best: {mean_regret:.3f}.",
        ]
    return "\n".join(lines) + "\n"
