#!/usr/bin/env python3
"""Experiment 3 - what a transferred model still gets wrong: its error bars.

Experiments 1-2 show that the *ranking* produced by a K562-trained model
survives transfer to unseen cell types. Its *uncertainty* does not: a
split-conformal interval calibrated on K562 is nominally 90% but over- or
under-covers by up to 14 points on a new panel, which is the difference
between an honest and a misleading screening prior.

This script quantifies the damage and the fix:

- ``global_calibration``: the K562 conformal radius applied unchanged, with
  empirical coverage, mean interval width and the Winkler interval score.
- ``local_recalibration``: the same point predictions, with the radius
  recomputed from ``n`` labelled target pairs (element-disjoint from the
  evaluation pairs, ``N_REPEATS`` seeded draws).
- ``selective_prediction``: risk-coverage behaviour when pairs are ranked by
  seed-ensemble dispersion and the least confident ones are abstained on.

All three use the released library (``src.evaluation.conformal`` and
``src.evaluation.metrics``) rather than ad-hoc code.

Outputs ``results/exp3_conformal_under_shift.json``.

Run: ``python scripts/exp3_conformal_under_shift.py``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.benchmark import (  # noqa: E402
    FEATURES_ACTIVITY,
    ensure_tables,
    leakage_safe_split,
    load_panel,
    panels_by_cell_type,
)
from src.evaluation.conformal import (  # noqa: E402
    ConformalEnsemble,
    conformal_quantile,
    selective_metrics,
)
from src.evaluation.metrics import coverage, winkler  # noqa: E402

ALPHA = 0.10
N_SEEDS = 5
N_REPEATS = 50
LOCAL_SIZES = (25, 50, 100)
RETENTIONS = (1.0, 0.8, 0.6, 0.4)


def _fit_ensemble(frame: pd.DataFrame) -> List[object]:
    from lightgbm import LGBMRegressor

    models = []
    for seed in range(N_SEEDS):
        model = LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=40,
            random_state=seed,
            verbose=-1,
        )
        model.fit(frame[FEATURES_ACTIVITY].values, frame["y"].values)
        models.append(model)
    return models


def _seed_matrix(models: Sequence[object], frame: pd.DataFrame) -> np.ndarray:
    """``(n_pairs, n_seeds)`` prediction matrix of the signed-effect ensemble."""
    matrix = frame[FEATURES_ACTIVITY].values
    return np.column_stack([m.predict(matrix) for m in models])


def main() -> int:
    tables = ensure_tables(REPO / "data" / "raw")
    train_side, in_context, heldout_chroms = leakage_safe_split(load_panel(tables["training"]))
    heldout = load_panel(tables["heldout"])

    rng = np.random.RandomState(0)
    is_calibration = rng.rand(len(train_side)) < 0.25
    calibration = train_side[is_calibration].reset_index(drop=True)
    fit_frame = train_side[~is_calibration].reset_index(drop=True)
    models = _fit_ensemble(fit_frame)

    calibration_seeds = _seed_matrix(models, calibration)
    calibration_errors = np.abs(calibration_seeds.mean(axis=1) - calibration["y"].values)
    q_global = conformal_quantile(calibration_errors, alpha=ALPHA)
    print(
        f"fit={len(fit_frame)} calibration={len(calibration)} "
        f"held-out chromosomes={heldout_chroms} | K562 q90={q_global:.4f}"
    )

    panels = [("K562_in_context", in_context)]
    panels += [(f"{cell}_heldout_screen", frame) for cell, frame in panels_by_cell_type(heldout)]

    results: Dict[str, object] = {
        "config": {
            "alpha": ALPHA,
            "nominal_coverage": 1 - ALPHA,
            "n_seeds": N_SEEDS,
            "n_repeats": N_REPEATS,
            "local_sizes": list(LOCAL_SIZES),
            "q_global_k562": round(float(q_global), 5),
            "n_calibration": int(len(calibration)),
            "heldout_chromosomes": heldout_chroms,
        },
        "panels": {},
    }

    for tag, panel in panels:
        seeds = _seed_matrix(models, panel)
        point = seeds.mean(axis=1)
        truth = panel["y"].values
        errors = np.abs(point - truth)
        radii = ConformalEnsemble.radius_from_seeds(seeds)

        global_block = {
            "coverage": round(float(coverage(truth, point - q_global, point + q_global)), 4),
            "mean_width": round(float(2 * q_global), 5),
            "winkler": round(float(winkler(truth, point - q_global, point + q_global, alpha=ALPHA)), 5),
            "median_abs_error": round(float(np.median(errors)), 5),
        }

        local_block: Dict[str, Dict[str, float]] = {}
        element_ids = panel["element_id"].values
        unique_elements = np.unique(element_ids)
        for n_local in LOCAL_SIZES:
            covs: List[float] = []
            widths: List[float] = []
            for repeat in range(N_REPEATS):
                local_rng = np.random.RandomState(repeat)
                shuffled = local_rng.permutation(unique_elements)
                # element-disjoint: calibration elements never reappear in evaluation
                calib_elements: set = set()
                n_taken = 0
                for element in shuffled:
                    calib_elements.add(element)
                    n_taken += int((element_ids == element).sum())
                    if n_taken >= n_local:
                        break
                mask = pd.Series(element_ids).isin(calib_elements).values
                if mask.sum() < 10 or (~mask).sum() < 50:
                    continue
                q_local = conformal_quantile(errors[mask], alpha=ALPHA)
                covs.append(float(coverage(truth[~mask], point[~mask] - q_local, point[~mask] + q_local)))
                widths.append(2 * q_local)
            if covs:
                local_block[str(n_local)] = {
                    "coverage_mean": round(float(np.mean(covs)), 4),
                    "coverage_sd": round(float(np.std(covs, ddof=1)) if len(covs) > 1 else 0.0, 4),
                    "mean_width": round(float(np.mean(widths)), 5),
                    "n_repeats": len(covs),
                }

        selective = selective_metrics(errors, radii, retentions=RETENTIONS)
        results["panels"][tag] = {
            "n_pairs": int(len(panel)),
            "hit_rate": round(float(panel["sig"].mean()), 4),
            "global_calibration": global_block,
            "local_recalibration": local_block,
            "selective_prediction": {
                "aurc": round(float(selective["aurc"]), 5),
                "overall_risk": round(float(selective["overall_risk"]), 5),
                "curve": [
                    {k: (round(v, 5) if isinstance(v, float) else v) for k, v in point_.items()}
                    for point_ in selective["curve"]
                ],
            },
        }
        local_report = " ".join(
            f"n={n}:{block['coverage_mean']:.3f}" for n, block in local_block.items()
        ) or "n/a (panel too small)"
        print(
            f"{tag:26s} n={len(panel):5d} | global coverage={global_block['coverage']:.3f} "
            f"(nominal {1 - ALPHA:.2f}) | local recalibration {local_report}"
        )

    out_path = REPO / "results" / "exp3_conformal_under_shift.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwritten -> {out_path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
