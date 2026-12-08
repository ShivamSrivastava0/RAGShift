import numpy as np
import pytest

from ragshift.stats import mde, paired_bootstrap
from ragshift.verdict import decide, exit_code


def test_verdict_rules():
    margin = 0.02
    assert decide(-0.01, 0.03, mde=0.01, margin=margin) == "PASS"
    assert decide(-0.02, 0.00, mde=0.05, margin=margin) == "PASS"  # L == -margin passes
    assert decide(-0.08, -0.05, mde=0.01, margin=margin) == "BLOCK"
    assert decide(-0.04, 0.00, mde=0.01, margin=margin) == "WARN"
    assert decide(-0.04, 0.00, mde=0.05, margin=margin) == "INCONCLUSIVE"


def test_all_verdicts_reachable_from_data():
    rng = np.random.default_rng(0)
    margin = 0.02

    def verdict(d):
        iv = paired_bootstrap(d, n_boot=2000, seed=1)
        return decide(iv.lo, iv.hi, mde(d), margin)

    assert verdict(rng.normal(0.0, 0.05, 2000)) == "PASS"
    assert verdict(rng.normal(-0.10, 0.05, 2000)) == "BLOCK"
    assert verdict(rng.normal(-0.02, 0.05, 2000)) == "WARN"
    assert verdict(rng.normal(-0.02, 0.30, 20)) == "INCONCLUSIVE"


def test_bootstrap_is_reproducible_and_centred():
    d = np.random.default_rng(3).normal(-0.05, 0.1, 300)
    a = paired_bootstrap(d, n_boot=3000, seed=7)
    b = paired_bootstrap(d, n_boot=3000, seed=7)
    assert (a.lo, a.hi) == (b.lo, b.hi)
    assert a.lo < a.mean < a.hi
    assert a.mean == pytest.approx(d.mean())


def test_identical_pipelines_pass():
    d = np.zeros(50)
    iv = paired_bootstrap(d, n_boot=500)
    assert (iv.lo, iv.hi) == (0.0, 0.0)
    assert decide(iv.lo, iv.hi, mde(d), 0.0) == "PASS"


def test_mde_matches_formula():
    d = np.random.default_rng(0).normal(0, 0.2, 400)
    assert mde(d) == pytest.approx(2.8 * d.std(ddof=1) / 20, rel=0.01)


def test_exit_codes():
    fail_on = ["BLOCK", "INCONCLUSIVE"]
    assert exit_code("PASS", fail_on) == 0
    assert exit_code("WARN", fail_on) == 0
    assert exit_code("BLOCK", fail_on) == 1
    assert exit_code("INCONCLUSIVE", fail_on) == 1
