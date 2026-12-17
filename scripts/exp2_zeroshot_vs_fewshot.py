#!/usr/bin/env python3
"""Experiment 2 - how many labelled pairs does a new cell type cost?

Once the scoring features are measured in the target cell type (Experiment 1),
the practical question becomes: before deploying in a cell type that has never
been screened, how many labelled element-gene pairs must be collected?

Three conditions are compared on the *same* element-disjoint evaluation split
of each target panel:

- ``zero_shot``       : the K562-trained model, no target labels at all.
- ``k562_plus_target``: the same model refit with ``n`` labelled target pairs
  added and up-weighted.
- ``target_only``     : trained on those ``n`` target pairs alone - the
  headroom an in-context model would have.

Adaptation and evaluation pairs never share a perturbed element, so a gain
cannot come from memorising an element. Every configuration is repeated over
``N_REPEATS`` seeded draws and reported as mean +/- SD.

Outputs ``results/exp2_zeroshot_vs_fewshot.json``.

Run: ``python scripts/exp2_zeroshot_vs_fewshot.py``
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
    enrichment_at_budget,
    ensure_tables,
    leakage_safe_split,
    load_panel,
    normalised_auprc,
    panels_by_cell_type,
)

N_REPEATS = 20
ADAPTATION_SIZES = (0, 25, 50, 100, 200, 400)
MIN_PANEL = 300
TARGET_WEIGHT = 20.0


def _train(frame: pd.DataFrame, seed: int, weights: np.ndarray | None = None):
    from lightgbm import LGBMRegressor

    model = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=40,
        random_state=seed,
        verbose=-1,
    )
    model.fit(frame[FEATURES_ACTIVITY].values, frame["absy"].values, sample_weight=weights)
    return model


def _metrics(panel: pd.DataFrame, score: np.ndarray) -> Dict[str, float]:
    hits = panel["sig"].values.astype(bool)
    return {
        "normalised_auprc": normalised_auprc(hits, score),
        "enrichment_at_2pct": enrichment_at_budget(hits, score, 0.02),
    }


def _summarise(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    return {"mean": round(float(arr.mean()), 3), "sd": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 3), "n": int(arr.size)}


def main() -> int:
    tables = ensure_tables(REPO / "data" / "raw")
    train_frame, _, heldout_chroms = leakage_safe_split(load_panel(tables["training"]))
    heldout = load_panel(tables["heldout"])
    base_models = [_train(train_frame, seed) for seed in range(3)]

    results: Dict[str, object] = {
        "config": {
            "n_repeats": N_REPEATS,
            "adaptation_sizes": list(ADAPTATION_SIZES),
            "target_weight": TARGET_WEIGHT,
            "min_panel_size": MIN_PANEL,
            "heldout_chromosomes": heldout_chroms,
        },
        "panels": {},
    }

    for cell_type, panel in panels_by_cell_type(heldout):
        if len(panel) < MIN_PANEL:
            print(f"{cell_type}: {len(panel)} pairs - too small for an element-disjoint curve, skipped")
            continue
        elements = panel["element_id"].values
        unique_elements = np.unique(elements)
        curve: Dict[str, Dict[str, Dict[str, float]]] = {}

        for n_adapt in ADAPTATION_SIZES:
            scores: Dict[str, Dict[str, List[float]]] = {
                cond: {"normalised_auprc": [], "enrichment_at_2pct": []}
                for cond in ("zero_shot", "k562_plus_target", "target_only")
            }
            n_eval_seen: List[int] = []
            for repeat in range(N_REPEATS):
                rng = np.random.RandomState(repeat)
                shuffled = rng.permutation(unique_elements)
                adapt_elements = set(shuffled[: max(1, len(shuffled) // 2)])
                is_adapt = pd.Series(elements).isin(adapt_elements).values
                evaluation = panel[~is_adapt]
                adaptation = panel[is_adapt]
                if len(evaluation) < 80 or int(evaluation["sig"].sum()) < 5:
                    continue
                n_eval_seen.append(len(evaluation))

                zero = np.mean([m.predict(evaluation[FEATURES_ACTIVITY].values) for m in base_models], axis=0)
                for key, value in _metrics(evaluation, zero).items():
                    scores["zero_shot"][key].append(value)
                if n_adapt == 0:
                    continue

                take = min(n_adapt, len(adaptation))
                sample = adaptation.sample(take, random_state=repeat)
                combined = pd.concat([train_frame, sample], ignore_index=True)
                weights = np.concatenate([np.ones(len(train_frame)), np.full(take, TARGET_WEIGHT)])
                mixed = _train(combined, repeat, weights)
                for key, value in _metrics(evaluation, mixed.predict(evaluation[FEATURES_ACTIVITY].values)).items():
                    scores["k562_plus_target"][key].append(value)

                if int(sample["sig"].sum()) >= 2:
                    local = _train(sample, repeat)
                    for key, value in _metrics(evaluation, local.predict(evaluation[FEATURES_ACTIVITY].values)).items():
                        scores["target_only"][key].append(value)

            curve[str(n_adapt)] = {
                cond: {metric: _summarise(vals) for metric, vals in metrics.items()}
                for cond, metrics in scores.items()
                if any(len(v) for v in metrics.values())
            }
        results["panels"][cell_type] = {
            "n_pairs": int(len(panel)),
            "n_elements": int(len(unique_elements)),
            "median_eval_pairs": int(np.median(n_eval_seen)) if n_eval_seen else 0,
            "hit_rate": round(float(panel["sig"].mean()), 4),
            "curve": curve,
        }

        zero = curve["0"]["zero_shot"]["normalised_auprc"]["mean"]
        print(f"\n{cell_type} (n={len(panel)}, hit rate {panel['sig'].mean():.3f})")
        print(f"  {'n_target':>9s} {'k562+target':>22s} {'target_only':>22s}   [zero-shot nAUPRC {zero:.2f}]")
        for n_adapt in ADAPTATION_SIZES[1:]:
            block = curve[str(n_adapt)]
            mixed = block.get("k562_plus_target", {}).get("normalised_auprc", {})
            only = block.get("target_only", {}).get("normalised_auprc", {})
            fmt = lambda d: f"{d.get('mean', float('nan')):.2f} +/- {d.get('sd', float('nan')):.2f}"  # noqa: E731
            print(f"  {n_adapt:>9d} {fmt(mixed):>22s} {fmt(only):>22s}")

    out_path = REPO / "results" / "exp2_zeroshot_vs_fewshot.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwritten -> {out_path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
