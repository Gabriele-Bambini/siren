#!/usr/bin/env python3
"""Figure 1 of the manuscript, drawn only from results/audit_guarantee/results.json."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
r = json.load(open(os.path.join(root, "results/audit_guarantee/results.json")))
d1 = r["D1"]["per_chromosome"]
ch = list(d1)
x = np.arange(len(ch))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.15, 1, 1.1]})

# (a) raw enrichment vs ceiling
E = np.array([d1[c]["enrichment"] for c in ch]); M = np.array([d1[c]["enrichment_ceiling"] for c in ch])
ax[0].bar(x, M, .7, color="#e6e6e6", label="ceiling min(1/f, 1/prevalence)")
ax[0].bar(x, E, .7, color="#1f77b4", label="observed enrichment at top 2%")
for i, c in enumerate(ch):
    ax[0].text(i, M[i] + 1, f"{d1[c]['enrichment_over_ceiling']:.2f}", ha="center", fontsize=7.5)
ax[0].set_xticks(x, ch, rotation=45)
ax[0].set_ylabel("enrichment (x)")
ax[0].set_title("a  Enrichment is capped by prevalence\n(number = observed / ceiling)", fontsize=9.5, loc="left")
ax[0].set_ylim(0, 64)
ax[0].legend(fontsize=7, frameon=False, loc="upper right")

# (b) AP distance -> AP activity per chromosome
for i, c in enumerate(ch):
    ax[1].plot([i, i], [d1[c]["AP_dist"], d1[c]["AP_act"]], c="#999999", lw=1.5)
ax[1].scatter(x, [d1[c]["AP_dist"] for c in ch], c="#1f77b4", s=26, zorder=3, label="distance only")
ax[1].scatter(x, [d1[c]["AP_act"] for c in ch], c="#d95f02", s=26, zorder=3, label="distance + activity")
ax[1].set_xticks(x, ch, rotation=45)
ax[1].set_ylabel("average precision (leave-one-chromosome-out)")
ax[1].set_title("b  Activity adds to distance\non every eligible chromosome", fontsize=9.5, loc="left")
ax[1].legend(fontsize=7, frameon=False, loc="lower left")

# (c) sign base rate among Significant pairs, per dataset
rows = [(k.split("Dataset=")[1] + (" (train)" if k.startswith("K562_train") else " (held-out)"), v)
        for k, v in r["D2_sign_base_rate"].items() if "|Dataset=" in k and v["n_significant"] >= 25]
rows.sort(key=lambda t: t[1]["frac_negative"])
ax[2].barh(range(len(rows)), [v["frac_negative"] for _, v in rows], color="#7570b3")
ax[2].axvline(.5, c="k", lw=1, ls="--")
ax[2].set_yticks(range(len(rows)), [f"{n} (n={v['n_significant']})" for n, v in rows], fontsize=7.5)
ax[2].set_xlim(0, 1)
ax[2].set_xlabel("fraction of significant pairs with negative effect")
ax[2].set_title("c  The majority class is not stable\nacross screens", fontsize=9.5, loc="left")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = os.path.join(root, "paper")
fig.savefig(os.path.join(out, "fig1_audit.png"), dpi=200)
fig.savefig(os.path.join(out, "fig1_audit.pdf"))
print("fig1 written")
