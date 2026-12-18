#!/usr/bin/env python3
"""Pre-specified analysis. Implements analysis/PREREGISTRATION.md (frozen at commit a7c90bd).

No scenario, score, label, feature set or threshold may be added, dropped or changed here
without an entry in analysis/DEVIATIONS.md.

Usage:
    python analysis/run_audit_guarantee.py --data <crispr_data dir> --out <dir> [--reps 200] [--boot 1000]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.evaluation.conformal_selection import conformal_pvalues  # noqa: E402

SEED0 = 20261218
ALPHAS = (0.05, 0.10, 0.20)
A0 = 0.10  # primary alpha
HALO = 25_000
TRAIN_F = "EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz"
HELD_F = "EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz"
CATS = ["H3K27ac", "High H3K27ac", "No H3K27ac", "CTCF element", "H3K27me3 element"]
NUM = ["H3K27ac.RPM", "H3K27ac.percentile", "H3K27ac.RPM.expandedRegion",
       "H3K27ac.expandedRegion.percentile", "DHS.RPM", "DHS.percentile", "CTCF.RPM",
       "H3K27me3.RPM", "H3K4me1.RPM", "H3K27ac_peak_overlap", "CTCF_peak_overlap",
       "H3K27me3_peak_overlap", "H3K4me1_peak_overlap"]


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- data
def components(d: pd.DataFrame) -> np.ndarray:
    """Connected components of the bipartite element-gene graph (per file)."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e, g in zip(d.eid.values, d.measuredGeneEnsemblId.values):
        a, b = find(("E", e)), find(("G", g))
        if a != b:
            parent[a] = b
    roots = [find(("E", e)) for e in d.eid.values]
    return pd.factorize(pd.Series(roots).astype(str))[0]


def load(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, sep="\t", low_memory=False)
    d = d[d.ValidConnection.astype(str).str.upper() == "TRUE"].copy()
    d["distanceToTSS"] = pd.to_numeric(d["distanceToTSS"], errors="coerce")
    d = d.dropna(subset=["distanceToTSS"])
    d["eid"] = d.chrom.astype(str) + ":" + d.chromStart.astype(str) + "-" + d.chromEnd.astype(str)
    d = d.drop_duplicates(["eid", "measuredGeneEnsemblId", "CellType"]).reset_index(drop=True)
    tf = lambda s: s.astype(str).str.upper().eq("TRUE")  # noqa: E731
    d["y"] = tf(d["Regulated"]).astype(int)
    d["ysig"] = tf(d["Significant"]).astype(int)
    d["comp"] = components(d)
    return d


def features(d: pd.DataFrame) -> np.ndarray:
    X = pd.DataFrame({"log_dist": np.log10(d.distanceToTSS.values + 1.0)})
    for c in NUM:
        X[c] = pd.to_numeric(d[c], errors="coerce").values
    X["ubiq"] = d["measuredGeneUbiquitousExpressed"].astype(str).str.upper().eq("TRUE").astype(int).values
    for k, cat in enumerate(CATS):
        X[f"cat{k}"] = (d["elementChromatinCategory"] == cat).astype(int).values
    return X.to_numpy(dtype=float)


def halo_keep(pc, ps, pe, tc, ts_, te_, halo=HALO) -> np.ndarray:
    """True for pool elements NOT within `halo` bp of any test element (same chromosome)."""
    keep = np.ones(len(pc), dtype=bool)
    for c in np.unique(pc):
        t = tc == c
        if not t.any():
            continue
        o = np.argsort(ts_[t])
        starts, ends = ts_[t][o], te_[t][o]
        runmax = np.maximum.accumulate(ends)
        pm = np.where(pc == c)[0]
        a, b = ps[pm] - halo, pe[pm] + halo
        idx = np.searchsorted(starts, b, side="left")
        ov = (idx > 0) & (runmax[np.maximum(idx - 1, 0)] > a)
        keep[pm[ov]] = False
    return keep


# ----------------------------------------------------------------------------- splitting
def split_comps(comp: np.ndarray, fracs, rng) -> np.ndarray:
    """Assign each cluster to a part so that part sizes follow `fracs` (by pairs)."""
    u, inv, cnt = np.unique(comp, return_inverse=True, return_counts=True)
    perm = rng.permutation(len(u))
    size = cnt[perm]
    start = (np.cumsum(size) - size) / cnt.sum()
    bounds = np.cumsum(fracs)[:-1]
    part_perm = np.searchsorted(bounds, start, side="right")
    part = np.empty(len(u), dtype=int)
    part[perm] = part_perm
    return part[inv]


def comp_groups(comp: np.ndarray):
    o = np.argsort(comp, kind="stable")
    cuts = np.flatnonzero(np.diff(comp[o])) + 1
    return np.split(o, cuts)


def comp_boot_idx(groups, rng) -> np.ndarray:
    pick = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[i] for i in pick])


# ----------------------------------------------------------------------------- scores
def fit_scores(Xfit, yfit, Xs, seed):
    m = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                       random_state=int(seed), n_jobs=1, verbose=-1)
    m.fit(Xfit, yfit)
    return [m.predict_proba(X)[:, 1] for X in Xs]


# ----------------------------------------------------------------------------- BH (vectorized over replicates)
def bh_matrix(P: np.ndarray, hit: np.ndarray, alpha: float):
    R, m = P.shape
    Ps = np.take_along_axis(P, np.argsort(P, axis=1, kind="stable"), axis=1)
    below = Ps <= (alpha * np.arange(1, m + 1) / m)[None, :]
    kidx = np.where(below.any(1), m - 1 - np.argmax(below[:, ::-1], axis=1), -1)
    cutoff = np.where(kidx >= 0, Ps[np.arange(R), np.maximum(kidx, 0)], -1.0)
    sel = P <= cutoff[:, None]
    nsel = sel.sum(1)
    fdp = (sel & ~hit[None, :]).sum(1) / np.maximum(1, nsel)
    power = (sel & hit[None, :]).sum(1) / max(1, int(hit.sum()))
    return fdp, power, nsel


def bh_one(p, hit, alpha):
    """BH on a single p-vector -> (FDP, power, n_selected) as plain floats."""
    fdp, pw, ns = bh_matrix(np.asarray(p)[None, :], hit, alpha)
    return float(fdp[0]), float(pw[0]), float(ns[0])


def summarize_P(P, hit):
    out = {}
    for a in ALPHAS:
        fdp, pw, ns = bh_matrix(P, hit, a)
        ne = ns > 0
        out[f"{a:.2f}"] = {"fdr_hat": float(fdp.mean()), "power": float(pw.mean()),
                           "mean_selected": float(ns.mean()), "frac_empty": float((~ne).mean()),
                           "fdr_given_nonempty": float(fdp[ne].mean()) if ne.any() else None,
                           "fdp_sd": float(fdp.std())}
    return out


def boot_fdr(P, hit, comp, B, seed, alpha=A0):
    groups = comp_groups(comp)
    rng = np.random.default_rng(seed)
    v = np.empty(B)
    for b in range(B):
        idx = comp_boot_idx(groups, rng)
        v[b] = bh_matrix(P[:, idx], hit[idx], alpha)[0].mean()
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# ----------------------------------------------------------------------------- replicate workers
def rep_fixed_test(k, Xp, yp, cp, dp, Xt, dt, fracs):
    """Fit/calibration split of the pool by cluster; p-values on a FIXED test set, both scores."""
    rng = np.random.default_rng(SEED0 + k)
    part = split_comps(cp, fracs, rng)
    fit, cal = part == 0, part == 1
    s_cal, s_test = fit_scores(Xp[fit], yp[fit], [Xp[cal], Xt], SEED0 + k)
    nul = yp[cal] == 0
    return (conformal_pvalues(-dp[cal][nul], -dt), conformal_pvalues(s_cal[nul], s_test))


def rep_target(k, Xp, yp, cp, dp, Xt, yt, dt, ct):
    """E4 + S1: K562 fit/cal (2:1) -> fixed target (E4) and 50/50 target recalibration (S1)."""
    rng = np.random.default_rng(SEED0 + k)
    part = split_comps(cp, (2 / 3, 1 / 3), rng)
    fit, cal = part == 0, part == 1
    s_cal, s_t = fit_scores(Xp[fit], yp[fit], [Xp[cal], Xt], SEED0 + k)
    nul = yp[cal] == 0
    p_dist = conformal_pvalues(-dp[cal][nul], -dt)
    p_act = conformal_pvalues(s_cal[nul], s_t)
    # S1: recalibrate on target nulls (half of target clusters), test on the other half
    tp = split_comps(ct, (0.5, 0.5), rng)
    tcal, tte = tp == 0, tp == 1
    s1 = None  # replicate invalid when a half is empty or has no calibration null (few clusters)
    if tte.sum() > 0 and (yt[tcal] == 0).sum() > 0:
        s1 = {}
        for name, sc in (("dist", -dt), ("act", s_t)):
            cn = sc[tcal][yt[tcal] == 0]
            p = conformal_pvalues(cn, sc[tte])
            s1[name] = {f"{a:.2f}": bh_one(p, yt[tte].astype(bool), a)[:2] for a in ALPHAS}
    return p_dist, p_act, s1


def rep_exch(k, X, y, comp, d):
    """E2: random 50/25/25 split by cluster; test set varies per replicate."""
    rng = np.random.default_rng(SEED0 + k)
    part = split_comps(comp, (0.5, 0.25, 0.25), rng)
    fit, cal, te = part == 0, part == 1, part == 2
    s_cal, s_te = fit_scores(X[fit], y[fit], [X[cal], X[te]], SEED0 + k)
    nul = y[cal] == 0
    res = {}
    for name, (c, t) in {"dist": (-d[cal], -d[te]), "act": (s_cal, s_te)}.items():
        p = conformal_pvalues(c[nul], t)
        res[name] = {f"{a:.2f}": bh_one(p, y[te].astype(bool), a) for a in ALPHAS}
    return res


# ----------------------------------------------------------------------------- scenario runners
def run_fixed_test(name, pool, test, reps, boot, fracs=(2 / 3, 1 / 3)):
    Xp, yp, cp, dp = features(pool), pool.y.values, pool.comp.values, pool.distanceToTSS.values.astype(float)
    Xt, yt, dt = features(test), test.y.values, test.distanceToTSS.values.astype(float)
    t0 = time.time()
    outs = Parallel(n_jobs=4)(delayed(rep_fixed_test)(k, Xp, yp, cp, dp, Xt, dt, fracs) for k in range(reps))
    hit = yt.astype(bool)
    res = {"n_test": int(len(test)), "n_pos": int(hit.sum()), "n_pool": int(len(pool))}
    for si, sname in enumerate(("dist", "act")):
        P = np.vstack([o[si] for o in outs])
        res[sname] = summarize_P(P, hit)
        res[sname]["0.10"]["fdr_ci95_cluster_boot"] = boot_fdr(P, hit, test.comp.values, boot, SEED0 + 17 + si)
    say(f"  {name}: done in {time.time() - t0:.0f}s")
    return res


def ap_boot(yv, sd, sa, comp, B, seed):
    rng = np.random.default_rng(seed)
    groups = comp_groups(comp)
    n = len(yv)
    pair_d, clus_d, pair_a, clus_a = [], [], [], []
    for _ in range(B):
        ip = rng.integers(0, n, n)
        ic = comp_boot_idx(groups, rng)
        for idx, dl, al in ((ip, pair_d, pair_a), (ic, clus_d, clus_a)):
            if yv[idx].sum() == 0:
                continue
            a_d = average_precision_score(yv[idx], sd[idx])
            a_a = average_precision_score(yv[idx], sa[idx])
            dl.append(a_a - a_d)
            al.append(a_d)
    w = lambda v: float(np.percentile(v, 97.5) - np.percentile(v, 2.5))  # noqa: E731
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"dAP_ci_pair": ci(pair_d), "dAP_ci_cluster": ci(clus_d),
            "dAP_width_pair": w(pair_d), "dAP_width_cluster": w(clus_d),
            "dAP_width_ratio": w(clus_d) / w(pair_d),
            "APdist_ci_pair": ci(pair_a), "APdist_ci_cluster": ci(clus_a),
            "APdist_width_ratio": w(clus_a) / w(pair_a)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--boot_e1", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr = load(os.path.join(a.data, TRAIN_F))
    he = load(os.path.join(a.data, HELD_F))
    R, B = a.reps, a.boot
    meta = {"prereg_commit": "a7c90bd", "reps": R, "boot": B, "boot_e1": a.boot_e1, "seed0": SEED0,
            "versions": {"numpy": np.__version__, "pandas": pd.__version__},
            "sha256": {f: hashlib.sha256(open(os.path.join(a.data, f), "rb").read()).hexdigest()
                       for f in (TRAIN_F, HELD_F)}}
    res = {"meta": meta}

    # ---- eligibility (reported first)
    ch = tr.groupby("chrom").agg(n=("y", "size"), pos=("y", "sum"))
    elig_chr = [c for c, r in ch.iterrows() if r.n >= 400 and r.pos >= 10]
    ct = he.groupby("CellType").agg(n=("y", "size"), pos=("y", "sum"))
    elig_ct = [c for c, r in ct.iterrows() if r.n >= 200 and r.pos >= 8]
    ds = tr.groupby("Dataset").agg(n=("y", "size"), pos=("y", "sum"))
    elig_ds = [c for c, r in ds.iterrows() if r.n >= 300 and r.pos >= 10]
    res["eligibility"] = {"chromosomes": {c: ch.loc[c].astype(int).to_dict() for c in elig_chr},
                          "cell_types": {c: ct.loc[c].astype(int).to_dict() for c in elig_ct},
                          "datasets": {c: ds.loc[c].astype(int).to_dict() for c in elig_ds},
                          "not_eligible_chromosomes": [c for c in ch.index if c not in elig_chr],
                          "not_eligible_cell_types": [c for c in ct.index if c not in elig_ct]}
    say(f"ELIGIBLE chromosomes={elig_chr} cell_types={elig_ct} datasets={elig_ds}")
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)

    # ---- D2 / D3 descriptive counts
    d3, d2 = {}, {}
    for fname, df in (("K562_train", tr), ("heldout", he)):
        groups = [("ALL", df)] + [(f"CellType={c}", g) for c, g in df.groupby("CellType")] \
                 + [(f"Dataset={c}", g) for c, g in df.groupby("Dataset")]
        for gname, g in groups:
            key = f"{fname}|{gname}"
            d3[key] = {"n": int(len(g)), "regulated": int(g.y.sum()), "prev_regulated": float(g.y.mean()),
                       "significant": int(g.ysig.sum()), "prev_significant": float(g.ysig.mean())}
            sg = g[g.ysig == 1]
            if len(sg):
                fn = float((sg.EffectSize < 0).mean())
                d2[key] = {"n_significant": int(len(sg)), "frac_negative": fn, "acc_all_negative": fn}
    res["D3_counts"], res["D2_sign_base_rate"] = d3, d2

    # ---- E1 (LOCO) + D1
    say("E1/D1: leave-one-chromosome-out")
    Xtr = features(tr)
    dist_tr = tr.distanceToTSS.values.astype(float)
    idx_all, s_act = [], []
    for c in elig_chr:
        te = (tr.chrom == c).values
        s_act.append(fit_scores(Xtr[~te], tr.y.values[~te], [Xtr[te]], SEED0)[0])
        idx_all.append(np.where(te)[0])
    ii = np.concatenate(idx_all)
    sa, sd, yv, cv = np.concatenate(s_act), -dist_tr[ii], tr.y.values[ii], tr.comp.values[ii]
    chrom_v = tr.chrom.values[ii]
    res["E1"] = {"AP_dist_pooled": float(average_precision_score(yv, sd)),
                 "AP_act_pooled": float(average_precision_score(yv, sa)),
                 "dAP_point": float(average_precision_score(yv, sa) - average_precision_score(yv, sd)),
                 **ap_boot(yv, sd, sa, cv, a.boot_e1, SEED0 + 5)}
    d1, f = {}, 0.02
    for c in elig_chr:
        m = chrom_v == c
        y_, s1_, s2_ = yv[m], sd[m], sa[m]
        n = int(m.sum())
        k = int(math.ceil(f * n))
        pi = float(y_.mean())
        prec = float(y_[np.argsort(-s1_, kind="stable")[:k]].mean())
        e = prec / pi if pi > 0 else None
        emax = min(1 / f, 1 / pi) if pi > 0 else None
        d1[c] = {"n": n, "prevalence": pi, "AUROC_dist": float(roc_auc_score(y_, s1_)),
                 "AUROC_act": float(roc_auc_score(y_, s2_)), "AP_dist": float(average_precision_score(y_, s1_)),
                 "AP_act": float(average_precision_score(y_, s2_)), "P_at_2pct_dist": prec, "k": k,
                 "enrichment": e, "enrichment_ceiling": emax, "enrichment_over_ceiling": (e / emax if e else None)}
    ap_d = {c: v["AP_dist"] for c, v in d1.items()}
    res["D1"] = {"per_chromosome": d1,
                 "chr19_rank_by_AP_dist_among_eligible": (sorted(ap_d, key=ap_d.get, reverse=True).index("chr19") + 1
                                                          if "chr19" in ap_d else None),
                 "n_eligible": len(ap_d)}
    pos_frac = float(np.mean([(v["AP_act"] - v["AP_dist"]) > 0 for v in d1.values()]))
    res["S3"] = {"frac_chromosomes_dAP_positive": pos_frac}
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)

    # ---- E2
    say("E2: exchangeable random splits")
    Xk, yk, ck = Xtr, tr.y.values, tr.comp.values
    outs = Parallel(n_jobs=4)(delayed(rep_exch)(k, Xk, yk, ck, dist_tr) for k in range(R))
    e2 = {}
    for s in ("dist", "act"):
        e2[s] = {}
        for al in ALPHAS:
            key = f"{al:.2f}"
            fd = np.array([o[s][key][0] for o in outs])
            pw = np.array([o[s][key][1] for o in outs])
            ns = np.array([o[s][key][2] for o in outs])
            ne = ns > 0
            e2[s][key] = {"fdr_hat": float(fd.mean()), "fdp_sd": float(fd.std()), "se_of_mean": float(fd.std() / math.sqrt(R)),
                          "fdp_p2.5_p97.5": [float(np.percentile(fd, 2.5)), float(np.percentile(fd, 97.5))],
                          "power": float(pw.mean()), "mean_selected": float(ns.mean()),
                          "frac_empty": float((~ne).mean()),
                          "fdr_given_nonempty": float(fd[ne].mean()) if ne.any() else None}
    res["E2"] = e2
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)

    # ---- E3
    say("E3: chromosome shift")
    res["E3"] = {}
    for c in elig_chr:
        te = (tr.chrom == c).values
        res["E3"][c] = run_fixed_test(f"E3 {c}", tr[~te], tr[te], R, B)
        json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)

    # ---- E4 + S1
    say("E4/S1: cell-type shift")
    res["E4"], res["S1"] = {}, {}
    for cell in elig_ct:
        tgt = he[he.CellType == cell].reset_index(drop=True)
        keep = halo_keep(tr.chrom.values, tr.chromStart.values, tr.chromEnd.values,
                         tgt.chrom.values, tgt.chromStart.values, tgt.chromEnd.values)
        pool = tr[keep]
        Xp, yp, cp, dp = features(pool), pool.y.values, pool.comp.values, pool.distanceToTSS.values.astype(float)
        Xt, yt, dt, ctt = features(tgt), tgt.y.values, tgt.distanceToTSS.values.astype(float), tgt.comp.values
        outs = Parallel(n_jobs=4)(delayed(rep_target)(k, Xp, yp, cp, dp, Xt, yt, dt, ctt) for k in range(R))
        hit = yt.astype(bool)
        e4 = {"n_target": int(len(tgt)), "n_pos": int(hit.sum()), "n_pool_after_halo": int(len(pool)),
              "n_removed_by_halo": int((~keep).sum())}
        s1 = {}
        for si, s in enumerate(("dist", "act")):
            P = np.vstack([o[si] for o in outs])
            e4[s] = summarize_P(P, hit)
            e4[s]["0.10"]["fdr_ci95_cluster_boot"] = boot_fdr(P, hit, tgt.comp.values, B, SEED0 + 31 + si)
            s1[s] = {}
            valid = [o[2] for o in outs if o[2] is not None]
            for al in ALPHAS:
                key = f"{al:.2f}"
                if not valid:
                    s1[s][key] = None
                    continue
                v = np.array([o[s][key] for o in valid])
                s1[s][key] = {"fdr_hat": float(v[:, 0].mean()), "power": float(v[:, 1].mean()),
                              "n_valid_replicates": len(valid)}
        res["E4"][cell], res["S1"][cell] = e4, s1
        say(f"  E4 {cell} done")
        json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)

    # ---- S2
    say("S2: leave-one-dataset-out (K562)")
    res["S2"] = {}
    for dname in elig_ds:
        te = (tr.Dataset == dname).values
        tgt = tr[te].reset_index(drop=True)
        keep = halo_keep(tr.chrom.values, tr.chromStart.values, tr.chromEnd.values,
                         tgt.chrom.values, tgt.chromStart.values, tgt.chromEnd.values)
        pool = tr[(~te) & keep]
        res["S2"][dname] = run_fixed_test(f"S2 {dname}", pool, tgt, R, B)
        json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)

    # ---- decision rules (mechanical, as fixed in section 5)
    dr = {"E1_dAP_width_ratio_ge_1.10": res["E1"]["dAP_width_ratio"] >= 1.10,
          "E1_dAP_width_ratio": res["E1"]["dAP_width_ratio"]}
    for s in ("dist", "act"):
        dr[f"E2_{s}_fdr_le_0.10"] = res["E2"][s]["0.10"]["fdr_hat"] <= 0.10
        vals = [res["E3"][c][s]["0.10"]["fdr_hat"] for c in elig_chr]
        dr[f"E3_{s}_median_fdr"] = float(np.median(vals))
        dr[f"E3_{s}_median_le_0.10"] = float(np.median(vals)) <= 0.10
        dr[f"E3_{s}_chromosomes_above_0.10"] = [c for c in elig_chr if res["E3"][c][s]["0.10"]["fdr_hat"] > 0.10]
        viol = [c for c in elig_ct if res["E4"][c][s]["0.10"]["fdr_ci95_cluster_boot"][0] > 0.10]
        dr[f"E4_{s}_violations"] = {"cell_types": viol, "k": len(viol), "n_eligible": len(elig_ct)}
    res["decision_rules"] = dr
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    say("DONE")


if __name__ == "__main__":
    main()
