"""Conformal hit selection with Benjamini-Hochberg FDR control.

Hit calling is treated as outlier testing against the null class (non-hits):
calibration NULLS only are used to build conformal p-values, then BH is applied
to the test p-values (construction of Bates, Candes, Lei, Romano, Sesia, 2023).
Under exchangeability of calibration nulls and test nulls the FDR is controlled
at ``alpha * pi0``. Only the *ranking* of the scores matters.
"""

from __future__ import annotations

import numpy as np

__all__ = ["conformal_pvalues", "bh_select", "fdp_power"]


def conformal_pvalues(null_cal_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    """Conformal p-values ``(1 + #{cal null >= s_j}) / (n0 + 1)``; large score = hit-like."""
    cal = np.sort(np.asarray(null_cal_scores, dtype=float))
    s = np.asarray(test_scores, dtype=float)
    n0 = len(cal)
    n_ge = n0 - np.searchsorted(cal, s, side="left")
    return (1.0 + n_ge) / (n0 + 1.0)


def bh_select(pvals: np.ndarray, alpha: float) -> np.ndarray:
    """Boolean mask of BH rejections at level ``alpha``."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p, kind="stable")
    below = p[order] <= alpha * (np.arange(1, m + 1) / m)
    if not below.any():
        return np.zeros(m, dtype=bool)
    k = int(np.max(np.nonzero(below)[0]))
    cutoff = p[order][k]
    return p <= cutoff


def fdp_power(selected: np.ndarray, is_hit: np.ndarray) -> tuple[float, float]:
    """Realized false-discovery proportion and power (TPR) of a selection."""
    sel = np.asarray(selected, dtype=bool)
    hit = np.asarray(is_hit, dtype=bool)
    n_sel = int(sel.sum())
    fdp = float((sel & ~hit).sum()) / max(1, n_sel)
    n_hit = int(hit.sum())
    power = float((sel & hit).sum()) / n_hit if n_hit else float("nan")
    return fdp, power
