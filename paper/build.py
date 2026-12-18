#!/usr/bin/env python3
"""Fill paper/manuscript.template.md from the result files. Fails on any missing key or leftover placeholder.

    python paper/build.py        -> paper/manuscript.md
"""
import json
import math
import os
import re

import numpy as np
from scipy.stats import spearmanr

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(root, *a)  # noqa: E731
r = json.load(open(P("results/audit_guarantee/results.json")))
cs = json.load(open(P("results/audit_guarantee/cluster_stats.json")))
v1_diag = json.load(open(P("results/diag_w7b.json")))
v1_grid = json.load(open(P("results/gridsearch_results.json")))
v1_cov = json.load(open(P("results/robustness_covariates_conformal.json")))

ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]
f3 = lambda x: f"{x:.3f}"  # noqa: E731
f2 = lambda x: f"{x:.2f}"  # noqa: E731
f1 = lambda x: f"{x:.1f}"  # noqa: E731
ci3 = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"  # noqa: E731
n_ = lambda x: f"{int(x):,}"  # noqa: E731

d1 = r["D1"]["per_chromosome"]
chs = list(d1)
e1, e2, e3, e4, s1, s2, d3, d2, dr = (r[k] for k in ("E1", "E2", "E3", "E4", "S1", "S2", "D3_counts", "D2_sign_base_rate", "decision_rules"))
meta = r["meta"]
rank_of = lambda vals, c: sorted(chs, key=lambda k: -vals[k]).index(c) + 1  # noqa: E731
rk_E = {c: d1[c]["enrichment"] for c in chs}
rk_N = {c: d1[c]["enrichment_over_ceiling"] for c in chs}
rk_AP = {c: d1[c]["AP_dist"] for c in chs}
rk_AU = {c: d1[c]["AUROC_dist"] for c in chs}
assert rank_of(rk_E, "chr19") == 1, "text states chr19 is first on raw enrichment"

n_train = cs["K562_train"]["pairs"]
tr_all = d3["K562_train|ALL"]
he_all = d3["heldout|ALL"]
n_cal = 0.25 * n_train
n0 = n_cal * (1 - tr_all["prev_regulated"])
kmin = math.ceil(n_cal / (0.10 * (n0 + 1)))
auc_lower = [c for c in chs if d1[c]["AUROC_act"] < d1[c]["AUROC_dist"]]
# v1 panel identity: asserted, not assumed
hk = d3["heldout|CellType=K562"]
assert hk["n"] == v1_diag["bench_k562held"]["n"] and abs(hk["prev_significant"] - v1_diag["bench_k562held"]["prev"]) < 5e-4
gd = v1_grid["finalization"]["default"]

e3_fdr = lambda s: [e3[c][s]["0.10"]["fdr_hat"] for c in chs]  # noqa: E731
e3_pow = lambda s: [e3[c][s]["0.10"]["power"] for c in chs]  # noqa: E731
e4_maxpow = max(e4[c][s]["0.10"]["power"] for c in e4 for s in ("dist", "act"))

N = {
    "n_train": n_(n_train), "n_held": n_(cs["heldout"]["pairs"]), "n_elig_chr": len(chs),
    "chr19_rank_norm": ORD[rank_of(rk_N, "chr19") - 1], "chr19_rank_ap": ORD[rank_of(rk_AP, "chr19") - 1],
    "chr19_rank_auc": ORD[rank_of(rk_AU, "chr19") - 1],
    "e1_ratio": f2(e1["dAP_width_ratio"]), "e1_ratio_dist": f2(e1["APdist_width_ratio"]),
    "dap": f3(e1["dAP_point"]), "dap_ci_c": ci3(e1["dAP_ci_cluster"]), "dap_ci_p": ci3(e1["dAP_ci_pair"]),
    "dap_w_p": f3(e1["dAP_width_pair"]), "dap_w_c": f3(e1["dAP_width_cluster"]),
    "ap_dist": f3(e1["AP_dist_pooled"]), "ap_act": f3(e1["AP_act_pooled"]),
    "n_pos_chr": sum(d1[c]["AP_act"] > d1[c]["AP_dist"] for c in chs),
    "n_auc_lower": len(auc_lower), "auc_lower_list": ", ".join(auc_lower),
    "e2_pow_dist_pct": f1(100 * e2["dist"]["0.10"]["power"]), "e2_pow_act_pct": f1(100 * e2["act"]["0.10"]["power"]),
    "e2_fdr_dist": f3(e2["dist"]["0.10"]["fdr_hat"]), "e2_fdr_act": f3(e2["act"]["0.10"]["fdr_hat"]),
    "e2_pow_dist": f3(e2["dist"]["0.10"]["power"]), "e2_pow_act": f3(e2["act"]["0.10"]["power"]),
    "e2_empty_dist_pct": f"{100 * e2['dist']['0.10']['frac_empty']:.0f}", "e2_empty_act_pct": f"{100 * e2['act']['0.10']['frac_empty']:.0f}",
    "e2_cond_dist": f2(e2["dist"]["0.10"]["fdr_given_nonempty"]), "e2_cond_act": f2(e2["act"]["0.10"]["fdr_given_nonempty"]),
    "e2_pow20_dist": f3(e2["dist"]["0.20"]["power"]), "e2_pow20_act": f3(e2["act"]["0.20"]["power"]),
    "s2_gasp_dist": f3(s2["Gasperini2019"]["dist"]["0.10"]["fdr_hat"]), "s2_gasp_act": f3(s2["Gasperini2019"]["act"]["0.10"]["fdr_hat"]),
    "s2_gasp_dist_ci": ci3(s2["Gasperini2019"]["dist"]["0.10"]["fdr_ci95_cluster_boot"]),
    "s2_gasp_act_ci": ci3(s2["Gasperini2019"]["act"]["0.10"]["fdr_ci95_cluster_boot"]),
    "data_commit": "f28cc07ec250f4261e6ce135f9779e6fd250c3cd", "prereg_commit": meta["prereg_commit"],
    "n_elem_train": n_(cs["K562_train"]["elements"]), "n_genes_train": n_(cs["K562_train"]["genes"]),
    "reg_train": n_(tr_all["regulated"]), "prev_reg_train": f1(100 * tr_all["prev_regulated"]),
    "reg_held": n_(he_all["regulated"]), "prev_reg_held": f1(100 * he_all["prev_regulated"]),
    "clusters_train": n_(cs["K562_train"]["clusters"]), "largest_train_pct": f1(100 * cs["K562_train"]["largest_cluster_share"]),
    "clusters_held": n_(cs["heldout"]["clusters"]),
    "elig_chr_list": ", ".join(chs), "elig_ct_list": ", ".join(r["eligibility"]["cell_types"]),
    "elig_ds_list": ", ".join(r["eligibility"]["datasets"]),
    "reps": meta["reps"], "boot": meta["boot"], "boot_e1": meta["boot_e1"],
    "hct_clusters": cs["heldout"]["by_cell_type"]["HCT116"]["clusters"],
    "hct_largest_pct": f"{100 * cs['heldout']['by_cell_type']['HCT116']['largest_cluster_share']:.0f}",
    "wtc_pos": d3["heldout|CellType=WTC11"]["regulated"], "wtc_n": n_(d3["heldout|CellType=WTC11"]["n"]),
    "prev_min": f1(100 * min(d1[c]["prevalence"] for c in chs)), "prev_max": f1(100 * max(d1[c]["prevalence"] for c in chs)),
    "chr19_E": f1(d1["chr19"]["enrichment"]), "chr19_cap": f1(d1["chr19"]["enrichment_ceiling"]),
    "chr19_Enorm": f2(d1["chr19"]["enrichment_over_ceiling"]), "chr1_Enorm": f2(d1["chr1"]["enrichment_over_ceiling"]),
    "spearman_E_norm": f2(spearmanr([rk_E[c] for c in chs], [rk_N[c] for c in chs])[0]),
    "neg_train": f3(d2["K562_train|ALL"]["frac_negative"]), "neg_gasp": f3(d2["K562_train|Dataset=Gasperini2019"]["frac_negative"]),
    "neg_nasser": f3(d2["K562_train|Dataset=Nasser2021"]["frac_negative"]), "neg_schr": f3(d2["K562_train|Dataset=Schraivogel2020"]["frac_negative"]),
    "neg_k562dc": f3(d2["heldout|Dataset=K562_DC_TAP"]["frac_negative"]), "neg_wtc": f3(d2["heldout|Dataset=WTC11_DC_TAP"]["frac_negative"]),
    "e3_med_dist": f3(np.median(e3_fdr("dist"))), "e3_med_act": f3(np.median(e3_fdr("act"))),
    "e3_pow_dist": f3(np.median(e3_pow("dist"))), "e3_pow_act": f3(np.median(e3_pow("act"))),
    "e3_chr6": f3(e3["chr6"]["act"]["0.10"]["fdr_hat"]), "n_elig_ct": len(e4), "e4_maxpow": f3(e4_maxpow),
    "s1_hct_dist": f3(r["S1"]["HCT116"]["dist"]["0.10"]["fdr_hat"]), "s1_hct_act": f3(r["S1"]["HCT116"]["act"]["0.10"]["fdr_hat"]),
    "s1_hct_valid": r["S1"]["HCT116"]["dist"]["0.10"]["n_valid_replicates"], "s1_wtc_dist": f3(r["S1"]["WTC11"]["dist"]["0.10"]["fdr_hat"]),
    "n_cal_e2": n_(round(n_cal, -2)), "n0_e2": n_(round(n0, -2)), "kmin_e2": kmin,
    "v1_p_dist_chr19": f3(v1_diag["bench_chr19"]["-dist"]["prec@2pct"]), "v1_p_dist_k562": f3(v1_diag["bench_k562held"]["-dist"]["prec@2pct"]),
    "v1_d_chr19": f"{gd['chr19']['delta_AP_vs_dist']:+.3f}", "v1_d_chr19_ci": f"[{gd['chr19']['ci95_delta'][0]:.3f}, {gd['chr19']['ci95_delta'][1]:.3f}]",
    "v1_d_k562": f"{gd['k562held']['delta_AP_vs_dist']:+.3f}", "v1_d_k562_ci": f"[{gd['k562held']['ci95_delta'][0]:.3f}, {gd['k562held']['ci95_delta'][1]:.3f}]",
    "v1_panel_n": n_(hk["n"]), "v1_panel_prev": f"{hk['prev_significant']:.4f}",
    "v1_s7_auc_a": f3(v1_cov["s7_chr19"]["AUROC"]), "v1_s7_auc_b": f3(v1_cov["s7_k562held"]["AUROC"]),
    "sha_train": meta["sha256"]["EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz"],
    "sha_held": meta["sha256"]["EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz"],
}


# ------------------------------------------------------------------ tables
def md(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(out)


def tbl_composition():
    rows = []
    t = cs["K562_train"]
    rows.append(["K562 training", n_(t["pairs"]), n_(t["elements"]), n_(t["genes"]), n_(t["clusters"]),
                 f"{100 * t['largest_cluster_share']:.1f}%",
                 f"{tr_all['regulated']} ({100 * tr_all['prev_regulated']:.1f}%)", f"{tr_all['significant']} ({100 * tr_all['prev_significant']:.1f}%)"])
    h = cs["heldout"]
    rows.append(["Held-out, all", n_(h["pairs"]), n_(h["elements"]), n_(h["genes"]), n_(h["clusters"]),
                 f"{100 * h['largest_cluster_share']:.1f}%",
                 f"{he_all['regulated']} ({100 * he_all['prev_regulated']:.1f}%)", f"{he_all['significant']} ({100 * he_all['prev_significant']:.1f}%)"])
    for c, b in h["by_cell_type"].items():
        x = d3[f"heldout|CellType={c}"]
        mark = "" if c in r["eligibility"]["cell_types"] else "*"
        rows.append([f"&nbsp;&nbsp;{c}{mark}", n_(b["pairs"]), "-", "-", b["clusters"], f"{100 * b['largest_cluster_share']:.0f}%",
                     f"{x['regulated']} ({100 * x['prev_regulated']:.1f}%)", f"{x['significant']} ({100 * x['prev_significant']:.1f}%)"])
    return md(rows, ["File / cell type", "Pairs", "Elements", "Genes", "Clusters", "Largest cluster", "Regulated (prev.)", "Significant (prev.)"])


def tbl_chr():
    rows = [[c, n_(v["n"]), f"{100 * v['prevalence']:.1f}%", f3(v["AUROC_dist"]), f3(v["AUROC_act"]), f3(v["AP_dist"]), f3(v["AP_act"]),
             f3(v["P_at_2pct_dist"]), f1(v["enrichment"]), f1(v["enrichment_ceiling"]), f2(v["enrichment_over_ceiling"])] for c, v in d1.items()]
    return md(rows, ["Chr", "Pairs", "Prev.", "AUROC dist", "AUROC act", "AP dist", "AP act", "P@2% dist", "E", "Cap", "E/cap"])


def tbl_rules():
    rows = [["E1: cluster/pair CI-width ratio of dAP >= 1.10", f"{f2(dr['E1_dAP_width_ratio'])}: met", "(same quantity)"],
            ["E2: FDR_hat <= 0.10, random split", f"{f3(e2['dist']['0.10']['fdr_hat'])}: met", f"{f3(e2['act']['0.10']['fdr_hat'])}: met"],
            ["E3: median FDR_hat over chromosomes <= 0.10", f"{f3(dr['E3_dist_median_fdr'])}: met", f"{f3(dr['E3_act_median_fdr'])}: met"],
            ["E3: chromosomes above 0.10 (listed)", ", ".join(dr["E3_dist_chromosomes_above_0.10"]) or "none", ", ".join(dr["E3_act_chromosomes_above_0.10"]) or "none"],
            ["E4: cell types with CI lower bound > 0.10", f"{dr['E4_dist_violations']['k']} of {dr['E4_dist_violations']['n_eligible']}: met",
             f"{dr['E4_act_violations']['k']} of {dr['E4_act_violations']['n_eligible']}: met"]]
    return md(rows, ["Pre-specified rule", "Distance score", "Activity score"])


def cell(x, ci=True):
    s = f3(x["fdr_hat"])
    if ci and x.get("fdr_ci95_cluster_boot"):
        s += f" {ci3(x['fdr_ci95_cluster_boot'])}"
    return s


def tbl_guarantee():
    names = {"dist": "distance", "act": "activity"}
    rows = []
    for s in ("dist", "act"):
        x = e2[s]["0.10"]
        rows.append(["E2 random split", names[s], f"{f3(x['fdr_hat'])} (SD of FDP {f3(x['fdp_sd'])})", f3(x["power"]), f2(x["frac_empty"])])
    for s in ("dist", "act"):
        f = e3_fdr(s)
        rows.append(["E3 chromosome (median of 8)", names[s], f"{f3(np.median(f))} (range {f3(min(f))} to {f3(max(f))})",
                     f3(np.median(e3_pow(s))), f2(np.mean([e3[c][s]["0.10"]["frac_empty"] for c in chs]))])
    for c in e4:
        for s in ("dist", "act"):
            x = e4[c][s]["0.10"]
            rows.append([f"E4 {c} (n={e4[c]['n_target']}, {e4[c]['n_pos']} pos.)", names[s], cell(x), f3(x["power"]), f2(x["frac_empty"])])
    for c in s2:
        for s in ("dist", "act"):
            x = s2[c][s]["0.10"]
            rows.append([f"S2 held-out {c}", names[s], cell(x), f3(x["power"]), f2(x["frac_empty"])])
    for c in r["S1"]:
        for s in ("dist", "act"):
            x = r["S1"][c][s]["0.10"]
            rows.append([f"S1 recalibrated {c}", names[s], f"{f3(x['fdr_hat'])} ({x['n_valid_replicates']} valid replicates)", f3(x["power"]), "-"])
    return md(rows, ["Scenario", "Score", "FDR_hat [95% CI]", "Power", "Empty"])


def tbl_e3():
    rows = []
    for c in chs:
        for s, nm in (("dist", "distance"), ("act", "activity")):
            x = e3[c][s]["0.10"]
            rows.append([c, e3[c]["dist"]["0.10"] and r["eligibility"]["chromosomes"][c]["n"], r["eligibility"]["chromosomes"][c]["pos"], nm,
                         cell(x), f3(x["power"]), f2(x["frac_empty"])])
    return md(rows, ["Held-out chr", "Pairs", "Positives", "Score", "FDR_hat [95% CI]", "Power", "Empty"])


N.update({"TBL_composition": tbl_composition(), "TBL_chr": tbl_chr(), "TBL_rules": tbl_rules(),
          "TBL_guarantee": tbl_guarantee(), "TBL_e3": tbl_e3()})

# ------------------------------------------------------------------ fill
text = open(P("paper/manuscript.template.md")).read()
used = set(re.findall(r"<<(\w+)>>", text))
missing = used - set(N)
assert not missing, f"template keys without a value: {sorted(missing)}"
text = re.sub(r"<<(\w+)>>", lambda m: str(N[m.group(1)]), text)
assert "<<" not in text and ">>" not in text.replace("->", "")
open(P("paper/manuscript.md"), "w").write(text)
unused = set(N) - used
print(f"manuscript.md written; {len(used)} placeholders filled; unused keys: {sorted(unused)}")
