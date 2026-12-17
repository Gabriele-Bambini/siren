#!/usr/bin/env python3
"""Render the publication figures from the experiment result files.

Reads ``results/exp{1,2,3}_*.json`` and writes, in both PNG (300 dpi) and PDF:

- ``fig1_metric_decides_conclusion`` - the same model and the same predictions,
  summarised three ways: raw Spearman rho, budget-relative enrichment, and rho
  as a fraction of its attainable ceiling.
- ``fig2_provenance_forest`` - paired-bootstrap effect of feature provenance.
- ``fig3_deployment_protocol`` - labelled pairs needed for ranking (none) and
  for calibrated intervals (~50).

Run after the three experiment scripts: ``python scripts/make_figures.py``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"

# Validated categorical slots (see the project's data-visualisation notes):
# blue = the deployable condition, orange = the condition that breaks it,
# aqua = the distance-only reference, grey = the null control.
C_MATCHED = "#257de0"
C_STALE = "#f47230"
C_DISTANCE = "#00b894"
C_NULL = "#9c9c9c"
INK = "#191919"
INK_SOFT = "#666666"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)

SHORT = {
    "K562_in_context": "K562 in-context",
    "GM12878_heldout_screen": "GM12878",
    "HCT116_heldout_screen": "HCT116",
    "Jurkat_heldout_screen": "Jurkat",
    "K562_heldout_screen": "K562 new screen",
    "WTC11_heldout_screen": "WTC11",
}
ORDER = [
    "K562_in_context",
    "K562_heldout_screen",
    "GM12878_heldout_screen",
    "HCT116_heldout_screen",
    "Jurkat_heldout_screen",
    "WTC11_heldout_screen",
]


def _load(name: str) -> Dict:
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(f"missing {path.relative_to(REPO)}; run the experiment scripts first")
    return json.loads(path.read_text())


def _tidy(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=0)


def _save(fig, stem: str) -> None:
    for suffix, kwargs in ((".png", {"dpi": 300}), (".pdf", {})):
        fig.savefig(RESULTS / f"{stem}{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)
    print(f"  wrote results/{stem}.png and .pdf")


def figure1(exp1: Dict) -> None:
    panels = [p for p in ORDER if p in exp1["panels"]]
    labels = [SHORT[p] for p in panels]
    x = np.arange(len(panels))
    get = lambda p, cond, key: exp1["panels"][p]["conditions"][cond][key]  # noqa: E731

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
    width = 0.38

    ax = axes[0]
    matched = [get(p, "B_matched_activity", "rho") for p in panels]
    stale = [get(p, "D_stale_activity", "rho") for p in panels]
    ax.bar(x - width / 2, matched, width, color=C_MATCHED, label="context-matched features")
    ax.bar(x + width / 2, stale, width, color=C_STALE, label="training-cell-type features")
    for xi, (m, s) in enumerate(zip(matched, stale)):
        ax.text(xi - width / 2, m + 0.012, f"{m:.2f}", ha="center", fontsize=7.5, color=INK)
        ax.text(xi + width / 2, s + 0.012, f"{s:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.axhline(0, color="#cccccc", lw=0.8)
    ax.set_ylabel("Spearman $\\rho$ on |effect size|")
    ax.set_title("a  The statistic that built the wall", loc="left", fontweight="bold")
    ax.set_ylim(-0.05, max(matched) * 1.35)
    ax.legend(loc="upper right")

    ax = axes[1]
    matched_e = [get(p, "B_matched_activity", "enrichment_at_2pct") for p in panels]
    stale_e = [get(p, "D_stale_activity", "enrichment_at_2pct") for p in panels]
    ax.bar(x - width / 2, matched_e, width, color=C_MATCHED)
    ax.bar(x + width / 2, stale_e, width, color=C_STALE)
    for xi, (m, s) in enumerate(zip(matched_e, stale_e)):
        ax.text(xi - width / 2, m + 0.3, f"{m:.1f}x", ha="center", fontsize=7.5, color=INK)
        ax.text(xi + width / 2, s + 0.3, f"{s:.1f}x", ha="center", fontsize=7.5, color=INK)
    ax.axhline(1.0, color=C_NULL, ls="--", lw=1)
    ax.text(-0.45, 1.45, "random screening", ha="left", fontsize=7.5, color=INK_SOFT)
    ax.set_ylabel("fold enrichment at a 2% screening budget")
    ax.set_title("b  The same predictions, scored as deployed", loc="left", fontweight="bold")
    ax.set_ylim(0, max(matched_e) * 1.25)

    ax = axes[2]
    frac = [100 * get(p, "B_matched_activity", "rho_fraction_of_ceiling") for p in panels]
    ceiling = [get(p, "B_matched_activity", "rho_ceiling") for p in panels]
    ax.bar(x, frac, width * 1.5, color=C_MATCHED)
    for xi, (f, c) in enumerate(zip(frac, ceiling)):
        ax.text(xi, f + 1.4, f"{f:.0f}%", ha="center", fontsize=7.5, color=INK)
        ax.text(xi, 2.0, f"ceiling\n{c:.2f}", ha="center", fontsize=6.8, color="white")
    in_context = frac[panels.index("K562_in_context")]
    ax.axhline(in_context, color=C_NULL, ls="--", lw=1, label="K562 in-context level")
    ax.legend(loc="upper right")
    ax.set_ylabel("$\\rho$ as % of the attainable ceiling")
    ax.set_title("c  Corrected for what is achievable", loc="left", fontweight="bold")
    ax.set_ylim(0, max(frac) * 1.3)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, rotation=28, ha="right")
        _tidy(ax)
    fig.suptitle(
        "One K562-trained model, one set of held-out panels - the summary statistic decides the conclusion",
        fontsize=11, fontweight="bold", y=1.04, x=0.5,
    )
    fig.text(
        0.5, -0.06,
        "A perfect significance oracle reaches only $\\rho$ = 0.22-0.79 depending on the panel, so raw $\\rho$ is not comparable "
        "across cell types (c).\nRanking quality out of context (20-53% of ceiling) is comparable to in-context (42%), and "
        "every panel is enriched 2.6-15.6x over random at a 2% budget (b).",
        ha="center", fontsize=8, color=INK_SOFT,
    )
    fig.tight_layout()
    _save(fig, "fig1_metric_decides_conclusion")


def figure2(exp1: Dict) -> None:
    panels = [p for p in ORDER if p in exp1["panels"]]
    contrasts = [
        ("B_matched_minus_D_stale_activity", "vs training-cell-type features", C_STALE),
        ("B_matched_minus_C_scrambled_activity", "vs scrambled features (null)", C_NULL),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    offsets = (0.17, -0.17)
    for (key, label, color), dy in zip(contrasts, offsets):
        ys, xs, los, his = [], [], [], []
        for i, panel in enumerate(panels):
            block = exp1["panels"][panel]["contrasts"][key]
            ys.append(len(panels) - 1 - i + dy)
            xs.append(block["median"])
            los.append(block["median"] - block["ci_low"])
            his.append(block["ci_high"] - block["median"])
        ax.errorbar(
            xs, ys, xerr=[los, his], fmt="o", color=color, ecolor=color,
            elinewidth=1.6, capsize=3, markersize=6, label=label,
            markeredgecolor="white", markeredgewidth=1.2,
        )
    ax.axvline(0, color=INK_SOFT, lw=1, ls="--")
    ax.set_yticks(range(len(panels)))
    ax.set_yticklabels([SHORT[p].replace("\n", " ") for p in reversed(panels)], fontsize=9)
    ax.set_xlabel("gain in normalised AUPRC from context-matched features\n(paired bootstrap over elements, 95% CI)")
    ax.set_title(
        "Feature provenance, not cell-type biology, drives the apparent transfer failure",
        loc="left", fontweight="bold", fontsize=10.5, pad=34,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    _tidy(ax)
    ax.set_xscale("symlog", linthresh=1.0)
    fig.text(
        0.0, -0.09,
        "Points right of zero: scoring a pair with chromatin activity measured in its own cell type beats scoring it with "
        "activity\nborrowed from the training cell type. The null control (grey) bounds how much of the gain is the activity "
        "block per se.",
        ha="left", fontsize=8, color=INK_SOFT,
    )
    fig.tight_layout()
    _save(fig, "fig2_provenance_forest")


def figure3(exp2: dict, exp3: dict) -> None:
    cells = sorted(exp2["panels"])
    sizes = [int(n) for n in exp2["config"]["adaptation_sizes"] if int(n) > 0]
    fig = plt.figure(figsize=(11.6, 6.6))
    grid = fig.add_gridspec(2, len(cells), height_ratios=[1.0, 1.15], hspace=0.55, wspace=0.28)

    # --- row 1: one small multiple per target cell type (no colour/linestyle double duty)
    for column, cell in enumerate(cells):
        ax = fig.add_subplot(grid[0, column])
        curve = exp2["panels"][cell]["curve"]
        zero = curve["0"]["zero_shot"]["normalised_auprc"]["mean"]
        mixed = [curve[str(n)]["k562_plus_target"]["normalised_auprc"]["mean"] for n in sizes]
        mixed_sd = [curve[str(n)]["k562_plus_target"]["normalised_auprc"]["sd"] for n in sizes]
        only = [
            curve[str(n)].get("target_only", {}).get("normalised_auprc", {}).get("mean", np.nan)
            for n in sizes
        ]
        ax.axhline(zero, color=C_MATCHED, lw=1.8)
        ax.fill_between(
            sizes,
            np.asarray(mixed) - np.asarray(mixed_sd),
            np.asarray(mixed) + np.asarray(mixed_sd),
            color=C_STALE, alpha=0.15, linewidth=0,
        )
        ax.plot(sizes, mixed, color=C_STALE, lw=1.8, marker="o", markersize=4)
        ax.plot(sizes, only, color=C_DISTANCE, lw=1.8, marker="s", markersize=4, ls="--")
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(n) for n in sizes], fontsize=8)
        ax.set_ylim(0, max([zero, *mixed, *[v for v in only if np.isfinite(v)]]) * 1.3)
        prefix = "a  " if column == 0 else ""
        ax.set_title(
            f"{prefix}{cell}  (hit rate {exp2['panels'][cell]['hit_rate']:.1%})",
            loc="left", fontsize=9.5, fontweight="bold",
        )
        if column == 0:
            ax.set_ylabel("normalised AUPRC\n(1 = random)")
        ax.set_xlabel("labelled target pairs", fontsize=8.5)
        ax.axhline(1.0, color=C_NULL, lw=0.8, ls=":")
        _tidy(ax)

    handles = [
        plt.Line2D([], [], color=C_MATCHED, lw=1.8, label="zero-shot: K562 model, no target labels"),
        plt.Line2D([], [], color=C_STALE, lw=1.8, marker="o", markersize=4,
                   label="K562 model + n target labels (mean $\\pm$ SD)"),
        plt.Line2D([], [], color=C_DISTANCE, lw=1.8, ls="--", marker="s", markersize=4,
                   label="trained on the n target labels only"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3)

    # --- row 2: conformal coverage, global vs locally recalibrated
    ax = fig.add_subplot(grid[1, :])
    panels = [p_ for p_ in ORDER if p_ in exp3["panels"]]
    x = np.arange(len(panels))
    width = 0.38
    glob = [exp3["panels"][p_]["global_calibration"]["coverage"] for p_ in panels]
    local = [
        exp3["panels"][p_]["local_recalibration"].get("50", {}).get("coverage_mean", np.nan)
        for p_ in panels
    ]
    ax.bar(x - width / 2, glob, width, color=C_STALE, label="K562 calibration applied unchanged")
    ax.bar(x + width / 2, local, width, color=C_MATCHED, label="recalibrated on 50 target pairs")
    for xi, (g, l_) in enumerate(zip(glob, local)):
        ax.text(xi - width / 2, g - 0.013, f"{g:.3f}", ha="center", fontsize=7.5, color="white")
        if np.isfinite(l_):
            ax.text(xi + width / 2, l_ - 0.013, f"{l_:.3f}", ha="center", fontsize=7.5, color="white")
        else:
            ax.text(xi + width / 2, 0.728, "panel too\nsmall to split", ha="center",
                    fontsize=6.8, color=INK_SOFT)
    ax.axhline(0.90, color=INK, ls="--", lw=1)
    ax.text(len(panels) - 0.42, 0.902, "nominal 90%", ha="right", va="bottom",
            fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[p_] for p_ in panels], fontsize=8.5)
    ax.set_ylim(0.715, 0.985)
    ax.set_ylabel("empirical coverage of the\n90% prediction interval")
    ax.set_title(
        "b  Uncertainty does not transfer - but 50 labelled pairs repair it",
        loc="left", fontweight="bold",
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    _tidy(ax)

    fig.suptitle(
        "What a new cell type costs: nothing for the ranking, ~50 labelled pairs for honest error bars",
        fontsize=11.5, fontweight="bold", y=1.035,
    )
    _save(fig, "fig3_deployment_protocol")


def main() -> int:
    exp1 = _load("exp1_provenance_ceiling.json")
    exp2 = _load("exp2_zeroshot_vs_fewshot.json")
    exp3 = _load("exp3_conformal_under_shift.json")
    print("rendering figures:")
    figure1(exp1)
    figure2(exp1)
    figure3(exp2, exp3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
