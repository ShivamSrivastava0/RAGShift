"""Paired bootstrap confidence interval and minimum detectable effect."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np


@dataclass
class Interval:
    mean: float
    lo: float
    hi: float


def bootstrap_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    """Resampling plan shared by every statistic of a run, so intervals are comparable."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n), dtype=np.int64)


def paired_bootstrap(
    d: np.ndarray,
    n_boot: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
    indices: np.ndarray | None = None,
) -> Interval:
    """CI for the mean of per-question differences d_q = candidate_q - baseline_q.

    Resample questions with replacement, recompute the mean each time, and take the
    (1-c)/2 and (1+c)/2 percentiles.
    """
    d = np.asarray(d, dtype=np.float64)
    if d.size == 0:
        return Interval(0.0, 0.0, 0.0)
    idx = indices if indices is not None else bootstrap_indices(d.size, n_boot, seed)
    means = np.empty(idx.shape[0])
    step = max(1, 2_000_000 // max(d.size, 1))  # bound memory on large query sets
    for s in range(0, idx.shape[0], step):
        means[s : s + step] = d[idx[s : s + step]].mean(axis=1)
    alpha = 1 - confidence
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Interval(float(d.mean()), float(lo), float(hi))


def mde(d: np.ndarray, confidence: float = 0.95, power: float = 0.8) -> float:
    """Smallest true mean difference this many questions would detect with the given power.

    (z_{1-alpha/2} + z_power) * SD(d) / sqrt(n); about 2.8 * SD / sqrt(n) at 95% / 80%.
    """
    d = np.asarray(d, dtype=np.float64)
    n = d.size
    if n < 2:
        return math.inf
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2) + NormalDist().inv_cdf(power)
    return float(z * d.std(ddof=1) / math.sqrt(n))
