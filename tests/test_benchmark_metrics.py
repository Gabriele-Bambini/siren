"""Unit tests for the benchmark evaluation primitives and the leakage-safe split.

Network-free: every test builds its own frame, so CI never downloads anything.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.benchmark import (
    attainable_rho_ceiling,
    enrichment_at_budget,
    leakage_safe_split,
    normalised_auprc,
)


def test_enrichment_is_one_for_an_uninformative_score():
    rng = np.random.default_rng(0)
    hits = np.zeros(1000, dtype=bool)
    hits[:100] = True
    rng.shuffle(hits)
    enrichment = enrichment_at_budget(hits, rng.normal(size=1000), budget=0.1)
    assert 0.3 < enrichment < 2.0  # random ranking fluctuates around 1.0


def test_enrichment_is_maximal_for_a_perfect_score():
    hits = np.array([True] * 10 + [False] * 990)
    score = np.where(hits, 1.0, 0.0)
    # 10 hits in a 1000-pair panel, 2% budget = 20 ranked -> precision 0.5, base 0.01
    assert enrichment_at_budget(hits, score, budget=0.02) == pytest.approx(50.0)


def test_enrichment_respects_the_minimum_k_floor():
    hits = np.array([True, True, False, False, False])
    # budget*n < min_k, so all five are ranked and enrichment collapses to 1.0
    assert enrichment_at_budget(hits, np.arange(5.0), budget=0.02, min_k=10) == pytest.approx(1.0)


def test_normalised_auprc_is_one_for_random_and_above_for_informative():
    rng = np.random.default_rng(1)
    hits = rng.random(2000) < 0.1
    assert normalised_auprc(hits, rng.normal(size=2000)) == pytest.approx(1.0, abs=0.25)
    informative = hits.astype(float) + 0.3 * rng.normal(size=2000)
    assert normalised_auprc(hits, informative) > 3.0


def test_normalised_auprc_is_nan_without_both_classes():
    assert np.isnan(normalised_auprc(np.zeros(10, dtype=bool), np.arange(10.0)))
    assert np.isnan(normalised_auprc(np.ones(10, dtype=bool), np.arange(10.0)))


def test_oracle_ceiling_is_below_one_when_effects_are_noisy():
    rng = np.random.default_rng(2)
    effect = np.abs(rng.normal(size=500))
    hits = effect > np.quantile(effect, 0.9)
    ceiling = attainable_rho_ceiling(hits, effect)
    assert 0.0 < ceiling < 1.0  # a binary oracle cannot rank a continuous target perfectly


def test_oracle_ceiling_drops_as_the_panel_gets_sparser():
    rng = np.random.default_rng(3)
    effect = np.abs(rng.normal(size=4000))
    dense = attainable_rho_ceiling(effect > np.quantile(effect, 0.70), effect)
    sparse = attainable_rho_ceiling(effect > np.quantile(effect, 0.98), effect)
    assert dense > sparse  # the comparison that makes raw rho non-comparable


def _synthetic_training_frame() -> pd.DataFrame:
    rows = []
    for chrom, n_elements in (("chr1", 40), ("chr2", 30), ("chr19", 25)):
        for i in range(n_elements):
            start = 1_000_000 + i * 200_000
            rows.append(
                {
                    "chrom": chrom,
                    "chromStart": start,
                    "chromEnd": start + 500,
                    "sig": i % 7 == 0,
                    "absy": float(i % 7 == 0),
                }
            )
    # one training element deliberately placed 1 kb from a chr19 test element
    rows.append({"chrom": "chr19", "chromStart": 1_001_500, "chromEnd": 1_002_000, "sig": False, "absy": 0.0})
    return pd.DataFrame(rows)


def test_leakage_safe_split_is_disjoint_and_halo_clean():
    from src.utils.leakage import check_halo_overlap

    frame = _synthetic_training_frame()
    train, test, heldout = leakage_safe_split(frame, target_fraction=0.15, halo_bp=25_000)
    assert len(train) > 0 and len(test) > 0
    assert len(train) + len(test) == len(frame)
    assert heldout, "at least one chromosome must be held out"

    keys = ["chrom", "chromStart", "chromEnd"]
    shared = set(map(tuple, train[keys].values)) & set(map(tuple, test[keys].values))
    assert not shared, "an element may not appear on both sides of the split"

    violations = check_halo_overlap(
        list(zip(train["chrom"], train["chromStart"], train["chromEnd"])),
        list(zip(test["chrom"], test["chromStart"], test["chromEnd"])),
        halo_bp=25_000,
    )
    assert violations == []


def test_leakage_safe_split_is_deterministic():
    frame = _synthetic_training_frame()
    first = leakage_safe_split(frame)
    second = leakage_safe_split(frame)
    assert first[2] == second[2]
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])
