#!/usr/bin/env python3
"""Experiment 1 - why cross-cell-type transfer only *looked* like it collapsed.

Two correctable choices produce the apparent "specificity wall" in CRISPRi
enhancer-gene prediction:

1. **Feature provenance.** Scoring a pair in a new cell type with chromatin
   activity measured in the *training* cell type throws away exactly the
   element-specific information the model relies on. Conditions ``B_matched``
   (activity measured in the panel's own cell type) and ``D_stale`` (activity
   borrowed from the distance-matched K562 training element) isolate this.
2. **A panel-dependent summary statistic.** Whole-panel Spearman rho on
   ``|EffectSize|`` is bounded by what a *perfect significance oracle* attains
   on the same panel, and that ceiling varies ~4x across the benchmark's cell
   types. Reporting rho as a fraction of its ceiling, together with
   budget-relative enrichment, makes panels comparable.

The model is a gradient-boosting regressor on ``|EffectSize|`` trained **only**
on the K562 training panel, split leakage-safely by chromosome with 25 kb halo
deconfliction. It never sees a pair from any evaluation panel.

Outputs ``results/exp1_provenance_ceiling.json``.

Run: ``python scripts/exp1_provenance_and_ceiling.py``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.benchmark import (  # noqa: E402
    ACTIVITY_FEATURES,
    FEATURES_ACTIVITY,
    FEATURES_DISTANCE,
    attainable_rho_ceiling,
    enrichment_at_budget,
    ensure_tables,
    leakage_safe_split,
    load_panel,
    normalised_auprc,
    panels_by_cell_type,
)

N_SEEDS = 5
N_BOOT = 2000
BUDGETS = (0.01, 0.02, 0.05)


def _fit_ensemble(frame: pd.DataFrame, features: Sequence[str], target: str) -> List[object]:
    """Train ``N_SEEDS`` LightGBM regressors; their mean prediction is the score."""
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
        model.fit(frame[list(features)].values, frame[target].values)
        models.append(model)
    return models


def _predict(models: Sequence[object], frame: pd.DataFrame, features: Sequence[str]) -> np.ndarray:
    """Seed-averaged prediction, which removes run-to-run ranking jitter."""
    matrix = frame[list(features)].values
    return np.mean([m.predict(matrix) for m in models], axis=0)


def _stale_activity(panel: pd.DataFrame, donors: pd.DataFrame) -> pd.DataFrame:
    """Replace the panel's activity block with distance-matched K562 values.

    For every evaluation pair we copy the activity vector of the training-panel
    element whose ``log_dist`` is closest. The resulting features keep the
    marginal distribution and the distance-activity coupling of the training
    cell type while carrying *no* information about the evaluation element -
    a faithful stand-in for "features computed in the wrong cell type".
    """
    ordered = donors.sort_values("log_dist").reset_index(drop=True)
    positions = np.searchsorted(ordered["log_dist"].values, panel["log_dist"].values)
    positions = np.clip(positions, 0, len(ordered) - 1)
    swapped = panel.copy()
    swapped[list(ACTIVITY_FEATURES)] = ordered.loc[positions, list(ACTIVITY_FEATURES)].values
    return swapped


def _cluster_bootstrap_delta(
    hits: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    elements: np.ndarray,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired bootstrap of ``nAUPRC(a) - nAUPRC(b)``, resampling *elements*.

    Pairs sharing a perturbed element are not independent (the same genomic
    sequence, the same chromatin measurement), so the resampling unit is the
    element, not the pair.
    """
    rng = np.random.RandomState(seed)
    unique, inverse = np.unique(elements, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    deltas: List[float] = []
    for _ in range(N_BOOT):
        picked = rng.randint(0, len(unique), len(unique))
        idx = np.concatenate([members[g] for g in picked])
        if hits[idx].sum() < 3:
            continue
        deltas.append(normalised_auprc(hits[idx], score_a[idx]) - normalised_auprc(hits[idx], score_b[idx]))
    if len(deltas) < 100:
        return {"median": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_valid": len(deltas)}
    ordered = np.sort(np.asarray(deltas, dtype=float))
    return {
        "median": float(np.median(ordered)),
        "ci_low": float(ordered[int(0.025 * len(ordered))]),
        "ci_high": float(ordered[int(0.975 * len(ordered))]),
        "n_valid": len(ordered),
    }


POWER_COLUMN = "PowerAtEffectSize25"
POWER_THRESHOLD = 0.8


def _score_panel(panel: pd.DataFrame, score: np.ndarray) -> Dict[str, float]:
    """All reported metrics for one (panel, scoring) combination."""
    hits = panel["sig"].values.astype(bool)
    effect = panel["absy"].values
    rho = float(pd.Series(score).rank().corr(pd.Series(effect).rank()))
    ceiling = attainable_rho_ceiling(hits, effect)
    out: Dict[str, float] = {
        "rho": round(rho, 4),
        "rho_ceiling": round(ceiling, 4),
        "rho_fraction_of_ceiling": round(rho / ceiling, 4) if ceiling and np.isfinite(ceiling) else float("nan"),
        "normalised_auprc": round(normalised_auprc(hits, score), 3),
    }
    for budget in BUDGETS:
        out[f"enrichment_at_{int(budget * 100)}pct"] = round(enrichment_at_budget(hits, score, budget), 3)
    return out


def main() -> int:
    tables = ensure_tables(REPO / "data" / "raw")
    training = load_panel(tables["training"])
    heldout = load_panel(tables["heldout"])
    train_frame, in_context, heldout_chroms = leakage_safe_split(training)
    print(
        f"training pairs={len(train_frame)} in-context test={len(in_context)} "
        f"held-out chromosomes={heldout_chroms}"
    )

    models_distance = _fit_ensemble(train_frame, FEATURES_DISTANCE, "absy")
    models_activity = _fit_ensemble(train_frame, FEATURES_ACTIVITY, "absy")

    panels: List[Tuple[str, pd.DataFrame]] = [("K562_in_context", in_context)]
    panels += [(f"{cell}_heldout_screen", frame) for cell, frame in panels_by_cell_type(heldout)]

    rng = np.random.RandomState(0)
    results: Dict[str, object] = {
        "config": {
            "n_seeds": N_SEEDS,
            "n_bootstrap": N_BOOT,
            "budgets": list(BUDGETS),
            "heldout_chromosomes": heldout_chroms,
            "n_training_pairs": int(len(train_frame)),
            "features_activity": list(FEATURES_ACTIVITY),
        },
        "panels": {},
    }

    for tag, panel in panels:
        hits = panel["sig"].values.astype(bool)
        elements = panel["element_id"].values
        scrambled = panel.copy()
        scrambled[list(ACTIVITY_FEATURES)] = panel[list(ACTIVITY_FEATURES)].values[
            rng.permutation(len(panel))
        ]
        scores = {
            "A_distance_only": _predict(models_distance, panel, FEATURES_DISTANCE),
            "B_matched_activity": _predict(models_activity, panel, FEATURES_ACTIVITY),
            "C_scrambled_activity": _predict(models_activity, scrambled, FEATURES_ACTIVITY),
            "D_stale_activity": _predict(
                models_activity, _stale_activity(panel, train_frame), FEATURES_ACTIVITY
            ),
        }
        entry: Dict[str, object] = {
            "n_pairs": int(len(panel)),
            "n_elements": int(panel["element_id"].nunique()),
            "hit_rate": round(float(hits.mean()), 4),
            "conditions": {name: _score_panel(panel, score) for name, score in scores.items()},
            "contrasts": {},
        }
        for other in ("A_distance_only", "C_scrambled_activity", "D_stale_activity"):
            entry["contrasts"][f"B_matched_minus_{other}"] = _cluster_bootstrap_delta(
                hits, scores["B_matched_activity"], scores[other], elements
            )

        # Robustness: the oracle ceiling depends on measurement power, so re-score
        # the matched condition on pairs powered to detect a 25% effect. If the
        # ceiling were an artefact of a few underpowered pairs, this would move it.
        if POWER_COLUMN in panel.columns:
            powered = panel[panel[POWER_COLUMN] >= POWER_THRESHOLD]
            if len(powered) >= 20 and powered["sig"].nunique() > 1:
                mask = (panel[POWER_COLUMN] >= POWER_THRESHOLD).values
                entry["powered_subset"] = {
                    "power_column": POWER_COLUMN,
                    "power_threshold": POWER_THRESHOLD,
                    "n_pairs": int(len(powered)),
                    "n_dropped": int(len(panel) - len(powered)),
                    "B_matched_activity": _score_panel(
                        powered, scores["B_matched_activity"][mask]
                    ),
                }
        results["panels"][tag] = entry
        cond = entry["conditions"]
        print(
            f"{tag:26s} n={len(panel):5d} hit={entry['hit_rate']:.3f} | "
            f"matched: enr@2%={cond['B_matched_activity']['enrichment_at_2pct']:5.2f} "
            f"nAUPRC={cond['B_matched_activity']['normalised_auprc']:5.2f} "
            f"rho={cond['B_matched_activity']['rho']:+.3f} "
            f"({cond['B_matched_activity']['rho_fraction_of_ceiling']:.0%} of ceiling "
            f"{cond['B_matched_activity']['rho_ceiling']:.3f}) | "
            f"stale: enr@2%={cond['D_stale_activity']['enrichment_at_2pct']:5.2f} "
            f"rho={cond['D_stale_activity']['rho']:+.3f}"
        )

    out_path = REPO / "results" / "exp1_provenance_ceiling.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwritten -> {out_path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
