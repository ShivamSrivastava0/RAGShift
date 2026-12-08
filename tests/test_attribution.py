import itertools

import numpy as np
import pytest

from ragshift.attribution import attribute, interaction, shapley_values

# Worked example from the plan. Bit 0 = chunker, bit 1 = embedder, bit 2 = top_k.
PLAN = {
    0b000: 0.700,
    0b001: 0.660,
    0b010: 0.705,
    0b100: 0.690,
    0b011: 0.650,
    0b101: 0.648,
    0b110: 0.695,
    0b111: 0.636,
}


def test_plan_example():
    chunker, embedder, top_k = shapley_values(PLAN, 3)
    assert chunker == pytest.approx(-0.049, abs=5e-4)
    assert embedder == pytest.approx(-0.003, abs=5e-4)
    assert top_k == pytest.approx(-0.012, abs=5e-4)
    assert interaction(PLAN, 0, 1) == pytest.approx(-0.015)


def test_efficiency_sums_to_total():
    rng = np.random.default_rng(0)
    for n in range(1, 6):
        v = {m: rng.random() for m in range(1 << n)}
        assert sum(shapley_values(v, n)) == pytest.approx(v[(1 << n) - 1] - v[0])


def test_null_player_gets_zero():
    # player 1 never changes anything
    v = {m: 0.5 + 0.1 * (m & 1) - 0.2 * (m >> 2 & 1) for m in range(8)}
    phi = shapley_values(v, 3)
    assert phi[1] == pytest.approx(0.0)


def test_symmetry():
    # players 0 and 1 are interchangeable
    v = {m: -0.1 * ((m & 1) + (m >> 1 & 1)) + 0.03 * (m >> 2 & 1) for m in range(8)}
    phi = shapley_values(v, 3)
    assert phi[0] == pytest.approx(phi[1])


def test_matches_permutation_definition():
    rng = np.random.default_rng(5)
    n = 4
    v = {m: rng.random() for m in range(1 << n)}
    perms = list(itertools.permutations(range(n)))
    brute = [0.0] * n
    for order in perms:
        mask = 0
        for p in order:
            brute[p] += v[mask | 1 << p] - v[mask]
            mask |= 1 << p
    brute = [b / len(perms) for b in brute]
    assert shapley_values(v, n) == pytest.approx(brute)


def test_per_question_attribution_with_ci():
    rng = np.random.default_rng(1)
    nq = 200
    per_q = {m: rng.random(nq) * 0.1 + PLAN[m] for m in PLAN}
    idx = rng.integers(0, nq, size=(1000, nq))
    a = attribute(["chunker", "embedder", "top_k"], per_q, idx)
    assert sum(s.value for s in a.shares) == pytest.approx(a.total)
    assert all(s.lo <= s.value <= s.hi for s in a.shares)
    assert len(a.interactions) == 3
