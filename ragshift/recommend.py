"""What should we ship instead? The cheapest setup that still passes.

Questions are split with a fixed seed into a tuning part and a held-out part. Setups that
PASS on the tuning part are ranked by cost; the cheapest is then checked on the held-out
part, and the first one that also passes there is recommended. Choosing and checking on
different questions stops a setup that only looked good by luck from being picked.
The baseline always passes against itself, so it is the fallback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ragshift.config import GateConfig, RecommendConfig
from ragshift.engine import SetupResult
from ragshift.stats import mde, paired_bootstrap
from ragshift.verdict import decide


@dataclass
class OptionResult:
    setup: SetupResult
    tune_delta: float
    tune_lo: float
    tune_hi: float
    tune_verdict: str
    held_delta: float | None = None
    held_lo: float | None = None
    held_hi: float | None = None
    held_verdict: str | None = None


@dataclass
class Recommendation:
    options: list[OptionResult]  # ranked: tuning-PASS options by cost first
    chosen: OptionResult | None
    baseline: SetupResult
    n_tune: int
    n_held: int
    rank_by: str

    @property
    def keeps_baseline(self) -> bool:
        return self.chosen is not None and self.chosen.setup.pipeline.fingerprint() == (
            self.baseline.pipeline.fingerprint()
        )


def split_questions(n: int, held_out: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n)
    n_held = min(max(1, round(n * held_out)), n - 1) if n > 1 else 0
    return np.sort(perm[n_held:]), np.sort(perm[:n_held])


def cost_key(s: SetupResult, rank_by: str) -> tuple:
    lat = s.latency_p95_ms if s.latency_p95_ms is not None else math.inf
    cost = s.embed_cost_usd + s.query_cost_per_1k_usd
    if rank_by == "embed_cost":
        return (cost, s.index_bytes, lat)
    if rank_by == "latency_p95":
        return (lat, s.index_bytes, cost)
    return (s.index_bytes, cost, lat)


def recommend(
    baseline: SetupResult,
    options: list[SetupResult],
    scores: dict[str, np.ndarray],
    gate: GateConfig,
    cfg: RecommendConfig,
) -> Recommendation:
    """`scores` maps setup name -> per-question metric scores (same question order)."""
    base_scores = scores[baseline.name]
    n = base_scores.size
    tune, held = split_questions(n, cfg.held_out, cfg.split_seed)

    def check(name: str, part: np.ndarray, seed_offset: int) -> tuple[float, float, float, str]:
        d = scores[name][part] - base_scores[part]
        iv = paired_bootstrap(d, gate.n_boot, gate.confidence, gate.seed + seed_offset)
        return (
            iv.mean,
            iv.lo,
            iv.hi,
            decide(iv.lo, iv.hi, mde(d, gate.confidence, gate.power), gate.margin),
        )

    seen: set[str] = set()
    unique: list[SetupResult] = []
    for s in [baseline, *options]:
        fp = s.pipeline.fingerprint()
        if fp not in seen:
            seen.add(fp)
            unique.append(s)

    results = []
    for s in unique:
        delta, lo, hi, v = check(s.name, tune, 0)
        results.append(OptionResult(s, delta, lo, hi, v))

    passing = [r for r in results if r.tune_verdict == "PASS"]
    passing.sort(key=lambda r: (*cost_key(r.setup, cfg.rank_by), -r.tune_delta))
    chosen = None
    for r in passing:
        r.held_delta, r.held_lo, r.held_hi, r.held_verdict = check(r.setup.name, held, 1)
        if r.held_verdict == "PASS":
            chosen = r
            break
    rest = [r for r in results if r.tune_verdict != "PASS"]
    rest.sort(key=lambda r: cost_key(r.setup, cfg.rank_by))
    return Recommendation(
        options=passing + rest,
        chosen=chosen,
        baseline=baseline,
        n_tune=int(tune.size),
        n_held=int(held.size),
        rank_by=cfg.rank_by,
    )
