#!/usr/bin/env python3
"""Mechanical report from results/audit_guarantee/results.json. No new analysis is done here."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = sys.argv[1] if len(sys.argv) > 1 else "results/audit_guarantee"
r = json.load(open(os.path.join(D, "results.json")))
L = []
w = L.append


def f(x, n=3):
    return "NA" if x is None else f"{x:.{n}f}"


w("# Audit and FDR-guarantee results (mechanical report)\n")
w(f"Specification frozen at `{r['meta']['prereg_commit']}`; R={r['meta']['reps']} replicates, "
  f"B={r['meta']['boot']} bootstrap draws. Label: `Regulated`. Nothing below was tuned.\n")
dr = r["decision_rules"]
w("## Decision rules (as fixed before the run)\n")
w("| rule | S_dist | S_act |\n|---|---|---|")
w(f"| E1 cluster/pair CI-width ratio for dAP >= 1.10 | {f(dr['E1_dAP_width_ratio'], 2)} -> {dr['E1_dAP_width_ratio_ge_1.10']} | (same quantity) |")
w(f"| E2 FDR_hat <= 0.10 | {dr['E2_dist_fdr_le_0.10']} | {dr['E2_act_fdr_le_0.10']} |")
w(f"| E3 median FDR_hat over chromosomes <= 0.10 | {f(dr['E3_dist_median_fdr'])} -> {dr['E3_dist_median_le_0.10']} | {f(dr['E3_act_median_fdr'])} -> {dr['E3_act_median_le_0.10']} |")
w(f"| E3 chromosomes above 0.10 | {dr['E3_dist_chromosomes_above_0.10']} | {dr['E3_act_chromosomes_above_0.10']} |")
w(f"| E4 violations (CI lower bound > 0.10) | {dr['E4_dist_violations']['k']} of {dr['E4_dist_violations']['n_eligible']} | {dr['E4_act_violations']['k']} of {dr['E4_act_violations']['n_eligible']} |")
w("\n**How to read the guarantee rules.** FDP is 0 when nothing is selected, so `FDR_hat <= alpha` is "
  "met trivially by a procedure that stays silent. Always read FDR together with power and the fraction of "
  "empty selections below.\n")

e1 = r["E1"]
w("## E1 / S3: does activity add to distance? (LOCO, pooled over eligible chromosomes)\n")
w(f"AP(S_dist)={f(e1['AP_dist_pooled'])}, AP(S_act)={f(e1['AP_act_pooled'])}, dAP={f(e1['dAP_point'])}; "
  f"95% CI pair bootstrap {[round(x, 3) for x in e1['dAP_ci_pair']]} (width {f(e1['dAP_width_pair'])}), "
  f"cluster bootstrap {[round(x, 3) for x in e1['dAP_ci_cluster']]} (width {f(e1['dAP_width_cluster'])}); "
  f"width ratio {f(e1['dAP_width_ratio'], 2)}. Chromosomes with dAP>0: {f(r['S3']['frac_chromosomes_dAP_positive'], 2)}.\n")

w("## D1: per-chromosome LOCO metrics\n")
w("| chr | n | prevalence | AUROC dist | AUROC act | AP dist | AP act | P@2% dist | enrichment | ceiling | enrich/ceiling |\n|---|---|---|---|---|---|---|---|---|---|---|")
for c, v in r["D1"]["per_chromosome"].items():
    w(f"| {c} | {v['n']} | {f(v['prevalence'])} | {f(v['AUROC_dist'])} | {f(v['AUROC_act'])} | {f(v['AP_dist'])} | "
      f"{f(v['AP_act'])} | {f(v['P_at_2pct_dist'])} | {f(v['enrichment'], 1)} | {f(v['enrichment_ceiling'], 1)} | {f(v['enrichment_over_ceiling'], 2)} |")
w("")


def table(title, block, keyname):
    w(f"## {title}\n")
    w(f"| {keyname} | n | pos | score | FDR_hat @0.10 [95% cluster CI] | power | mean selected | empty |\n|---|---|---|---|---|---|---|---|")
    for c, v in block.items():
        n = v.get("n_test", v.get("n_target"))
        for s in ("dist", "act"):
            x = v[s]["0.10"]
            ci = x.get("fdr_ci95_cluster_boot")
            cis = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
            w(f"| {c} | {n} | {v['n_pos']} | {s} | {f(x['fdr_hat'])} {cis} | {f(x['power'])} | {f(x['mean_selected'], 1)} | {f(x['frac_empty'], 2)} |")
    w("")


w("## E2: exchangeable random splits\n")
w("| score | alpha | FDR_hat | SD of FDP | power | mean selected | empty | FDR given non-empty |\n|---|---|---|---|---|---|---|---|")
for s in ("dist", "act"):
    for a, v in r["E2"][s].items():
        w(f"| {s} | {a} | {f(v['fdr_hat'])} | {f(v['fdp_sd'])} | {f(v['power'])} | {f(v['mean_selected'], 1)} | {f(v['frac_empty'], 2)} | {f(v['fdr_given_nonempty'])} |")
w("")
table("E3: chromosome shift", r["E3"], "held-out chr")
table("E4: cell-type shift (K562 fit/calibration)", r["E4"], "target")
w("## S1: recalibration with target nulls (alpha 0.10)\n")
w("| target | score | FDR_hat | power | valid replicates |\n|---|---|---|---|---|")
for c, v in r["S1"].items():
    for s in ("dist", "act"):
        x = v[s]["0.10"]
        w(f"| {c} | {s} | {f(x['fdr_hat']) if x else 'NA'} | {f(x['power']) if x else 'NA'} | {x['n_valid_replicates'] if x else 0} |")
w("")
table("S2: leave-one-dataset-out within K562", r["S2"], "held-out dataset")

w("## D2 / D3: label counts and sign base rate\n")
w("| group | n | Regulated | prev | Significant | prev | fraction negative among Significant |\n|---|---|---|---|---|---|---|")
for k, v in r["D3_counts"].items():
    d2 = r["D2_sign_base_rate"].get(k, {})
    w(f"| {k} | {v['n']} | {v['regulated']} | {f(v['prev_regulated'])} | {v['significant']} | {f(v['prev_significant'])} | {f(d2.get('frac_negative'))} |")
open(os.path.join(D, "REPORT.md"), "w").write("\n".join(L) + "\n")

# ---- figure: E3 FDR and power per chromosome; S2 FDR per held-out dataset
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
cols = {"dist": "#1f77b4", "act": "#d95f02"}
names = {"dist": "distance only", "act": "distance + activity"}
chs = list(r["E3"])
x = np.arange(len(chs))
for j, s in enumerate(("dist", "act")):
    m = [r["E3"][c][s]["0.10"]["fdr_hat"] for c in chs]
    ci = np.array([r["E3"][c][s]["0.10"]["fdr_ci95_cluster_boot"] for c in chs])
    ax[0].errorbar(x + (j - .5) * .2, m, yerr=[np.array(m) - ci[:, 0], ci[:, 1] - np.array(m)], fmt="o", ms=4,
                   color=cols[s], capsize=2, label=names[s])
    ax[1].bar(x + (j - .5) * .38, [r["E3"][c][s]["0.10"]["power"] for c in chs], .38, color=cols[s], label=names[s])
ax[0].axhline(.10, ls="--", c="k", lw=1)
ax[0].set_xticks(x, chs, rotation=45)
ax[0].set_ylabel("realized FDR (alpha = 0.10)")
ax[0].set_title("E3: held-out chromosome", fontsize=10)
ax[0].legend(fontsize=7, frameon=False)
ax[1].set_xticks(x, chs, rotation=45)
ax[1].set_ylabel("power (fraction of hits called)")
ax[1].set_title("E3: power is near zero", fontsize=10)
ds = list(r["S2"])
xd = np.arange(len(ds))
for j, s in enumerate(("dist", "act")):
    m = [r["S2"][c][s]["0.10"]["fdr_hat"] for c in ds]
    ci = np.array([r["S2"][c][s]["0.10"]["fdr_ci95_cluster_boot"] for c in ds])
    ax[2].errorbar(xd + (j - .5) * .2, m, yerr=[np.array(m) - ci[:, 0], ci[:, 1] - np.array(m)], fmt="o", ms=4,
                   color=cols[s], capsize=2)
ax[2].axhline(.10, ls="--", c="k", lw=1)
ax[2].set_xticks(xd, ds, rotation=20)
ax[2].set_ylabel("realized FDR (alpha = 0.10)")
ax[2].set_title("S2: held-out screen (secondary)", fontsize=10)
for a_ in ax:
    a_.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(D, "fig_guarantee.png"), dpi=200)
fig.savefig(os.path.join(D, "fig_guarantee.pdf"))
print("report + figure written")
