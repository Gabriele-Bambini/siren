# Results

## Current: `audit_guarantee/`

Produced by `analysis/run_audit_guarantee.py` from the specification in
`analysis/PREREGISTRATION.md`. `results.json` is the single source for every number in
`paper/manuscript.md`; `REPORT.md` and `fig_guarantee.*` are generated from it; `run.log` is the
log of the run; `cluster_stats.json` comes from `analysis/descriptive_stats.py`.

## Superseded: v1 files in this directory

These files come from the first release. They are kept so that the claims made from them can be
checked, and they are **not** reproducible from this repository as it stands. Do not cite them as
results. Details: Section 3.7 of `paper/manuscript.md`.

| File | Problem |
|---|---|
| `diag_w7b.json`, `gridsearch_results.json` | Used by the manuscript to show that the v1 baseline is not better than distance alone (the manuscript quotes them for that purpose). Label `Significant`, not `Regulated`. |
| `fig2_precision_at_k.*`, `fig2_precision_curves.json` | Precision@k of the v1 backbone against baselines on two test sets; the "K562 held-out panel" is the set of K562 rows of the benchmark's held-out file, and the distance-only score matches or exceeds the backbone there (see `diag_w7b.json`). |
| `fig3_baserate_trap.*` | Enformer sign-agreement figure; values typed into `scripts/hpc_figs23.py`; withdrawn with the Enformer claim (below). |
| `fig_transfer_matrix.*` | Built from values typed into `scripts/hpc_fig_transfer.py`. |
| `robustness_ranker.json`, `robustness_twostage.json`, `robustness_covariates_conformal.json` | No generating script; one reports AUROC below chance (0.170, 0.301); one reported interval excludes the difference recomputed from its own AP values. |

The Enformer in-silico-deletion result (delta rho = -0.275) has no per-pair data in the repository
and was not re-run.
