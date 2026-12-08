"""Who caused it? Exact Shapley values over the 2^k mixed setups, plus pairwise interactions.

v(S) is the metric when the components in S use the candidate's version and the rest use
the baseline's. A component's Shapley value is its average effect at the moment it is
switched from old to new, averaged over every switching order:

    phi_i = sum over S not containing i of |S|! (n-|S|-1)! / n! * [v(S + i) - v(S)]

Shapley values are linear in v, so per-question values average into the totals and can
be bootstrapped over questions for confidence intervals.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np

from ragshift.stats import Interval


def shapley_values(values: dict[int, np.ndarray | float], n: int) -> list[np.ndarray | float]:
    """Exact Shapley values. `values` maps a bitmask of switched players to v(S)."""
    out: list = []
    for i in range(n):
        bit = 1 << i
        total: np.ndarray | float = 0.0
        for s in range(1 << n):
            if s & bit:
                continue
            size = s.bit_count()
            weight = factorial(size) * factorial(n - size - 1) / factorial(n)
            total = total + weight * (np.asarray(values[s | bit]) - np.asarray(values[s]))
        out.append(total)
    return out


def interaction(values: dict[int, np.ndarray | float], i: int, j: int) -> np.ndarray | float:
    """2^k factorial interaction of i and j with everything else at baseline:
    v(i, j) - v(i) - v(j) + v(none)."""
    a, b = 1 << i, 1 << j
    return (
        np.asarray(values[a | b])
        - np.asarray(values[a])
        - np.asarray(values[b])
        + np.asarray(values[0])
    )


@dataclass
class Share:
    component: str
    value: float
    lo: float
    hi: float

    @property
    def clear(self) -> bool:
        """The confidence interval excludes zero: the effect is distinguishable from noise."""
        return self.lo > 0 or self.hi < 0


@dataclass
class InteractionTerm:
    a: str
    b: str
    value: float
    lo: float
    hi: float


@dataclass
class Attribution:
    shares: list[Share]
    interactions: list[InteractionTerm]
    total: float

    @property
    def main_cause(self) -> Share | None:
        """The component with the largest effect whose CI excludes zero; None if no
        component's effect can be told apart from noise."""
        clear = [s for s in self.shares if s.clear]
        if not clear:
            return None
        return max(clear, key=lambda s: abs(s.value))


def _interval(per_q: np.ndarray, idx: np.ndarray, confidence: float) -> Interval:
    means = per_q[idx].mean(axis=1)
    alpha = 1 - confidence
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Interval(float(per_q.mean()), float(lo), float(hi))


def attribute(
    components: list[str],
    per_question: dict[int, np.ndarray],
    boot_idx: np.ndarray,
    confidence: float = 0.95,
) -> Attribution:
    """Shapley shares and pairwise interactions, each with a bootstrap CI over questions."""
    n = len(components)
    if n == 0:
        return Attribution([], [], 0.0)
    full = (1 << n) - 1
    phis = shapley_values(per_question, n)
    shares = []
    for comp, phi in zip(components, phis, strict=True):
        iv = _interval(np.asarray(phi), boot_idx, confidence)
        shares.append(Share(comp, iv.mean, iv.lo, iv.hi))
    terms = []
    for i in range(n):
        for j in range(i + 1, n):
            iv = _interval(np.asarray(interaction(per_question, i, j)), boot_idx, confidence)
            terms.append(InteractionTerm(components[i], components[j], iv.mean, iv.lo, iv.hi))
    total = float(np.mean(per_question[full]) - np.mean(per_question[0]))
    return Attribution(shares, terms, total)
