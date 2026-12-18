"""Synthetic validation of conformal BH selection (no benchmark data involved)."""

import numpy as np

from src.evaluation.conformal_selection import bh_select, conformal_pvalues, fdp_power


def test_pvalues_range_and_monotone():
    cal = np.array([0.1, 0.5, 0.9])
    p = conformal_pvalues(cal, np.array([-1.0, 0.5, 2.0]))
    assert p[0] == 1.0  # below every calibration null
    assert np.isclose(p[2], 1.0 / 4.0)  # above every calibration null: 1/(n0+1)
    assert np.all(np.diff(p) <= 0)  # higher score -> smaller p


def test_bh_select_empty_and_none():
    assert bh_select(np.array([]), 0.1).size == 0
    assert not bh_select(np.array([0.9, 0.8, 0.7]), 0.1).any()


def test_bh_textbook_example():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205])
    sel = bh_select(p, 0.05)
    assert sel.tolist() == [True, True, False, False, False, False, False, False]


def _simulate(n_cal0, reps, seed, alpha=0.10, pi1=0.10, m=1000, cal_mean=0.0):
    rng = np.random.default_rng(seed)
    fdps, powers = [], []
    for _ in range(reps):
        cal = rng.normal(cal_mean, 1.0, n_cal0)
        hit = rng.random(m) < pi1
        s = np.where(hit, rng.normal(2.0, 1.0, m), rng.normal(0.0, 1.0, m))
        f, pw = fdp_power(bh_select(conformal_pvalues(cal, s), alpha), hit)
        fdps.append(f)
        powers.append(pw)
    return np.array(fdps), np.array(powers)


def test_fdr_matches_theory_under_exchangeability():
    # Theory: FDR = alpha * pi0 = 0.09. Measured with a large calibration set it is ~0.088.
    fdps, powers = _simulate(n_cal0=5000, reps=200, seed=0)
    assert 0.07 <= fdps.mean() <= 0.11  # controlled AND not vacuously conservative
    assert powers.mean() > 0.15  # the procedure is not vacuous


def test_resolution_limit_small_calibration_set():
    # Smallest possible p-value is 1/(n0+1); BH needs p_(k) <= alpha*k/m, so with n0=500 and
    # m=1000 at least ~20 test points must beat every calibration null. Often none do.
    fdps, powers = _simulate(n_cal0=500, reps=200, seed=0)
    assert fdps.mean() <= 0.10  # still valid
    assert (powers == 0).mean() > 0.3  # but frequently selects nothing


def test_fdr_not_controlled_when_calibration_is_shifted():
    """Negative control: calibration nulls drawn from an easier distribution break the guarantee."""
    fdps, _ = _simulate(n_cal0=500, reps=200, seed=1, cal_mean=-1.0)
    assert fdps.mean() > 0.10 + 0.05
