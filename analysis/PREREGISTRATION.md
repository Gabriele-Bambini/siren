# Pre-specification: metric audit and FDR guarantee for CRISPRi enhancer-gene calling

**Frozen at the commit that adds this file.** The file is never edited afterwards.
Every later change is logged, with date and reason, in `analysis/DEVIATIONS.md`.
The git commit timestamp and the push to GitHub are the only evidence of the freezing order.

## 0. Status of earlier claims

The v1 README called an Enformer evaluation "pre-registered". It was not: the thresholds
existed only as code comments, in a single-commit repository, and the replication (W3b) was
redesigned after the first probe (W3) failed. That word is withdrawn. This document is the
first frozen specification of the project.

## 1. Data (fixed)

* Source: `EngreitzLab/CRISPR_comparison`, commit `f28cc07ec250f4261e6ce135f9779e6fd250c3cd`,
  directory `resources/crispr_data/` (benchmark of Gschwind et al.).
* `EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz`
  sha256 `9eddfe18f6797ba33db8ba7e75378cc6af6b79cbb83f62d470c6e0cefed79405` (10,356 rows).
* `EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz`
  sha256 `7783534a5ecd0a3b4bccb1923d60c0507536afb81dc0c886392667df4e5ffd38` (4,378 rows).
* Rows kept: `ValidConnection == "TRUE"`, non-missing `distanceToTSS`; duplicate
  (element, gene) pairs collapsed to the first row.
* Element = (`chrom`, `chromStart`, `chromEnd`). Gene = `measuredGeneEnsemblId`.
* **Primary label: `Regulated`** (significant AND negative effect: the benchmark's own
  definition of a positive). Secondary label: `Significant`. The v1 code used a significance
  label; this difference is itself reported (D3).
* **Cluster** = connected component of the bipartite element-gene graph, built separately for
  each file. All splits and all bootstraps resample clusters, never single pairs, unless a
  pair bootstrap is explicitly requested (E1 comparator).

## 2. What had been seen before this freeze (disclosure)

Seen: every number in `results/*.json` and the figures (single-chromosome chr19 test and one
K562 held-out panel, v1 definitions); the benchmark README (471 positives of 10,356 in K562 and
190 of 4,378 held-out); the column names and row counts above.
Not seen: any per-chromosome, per-dataset or per-cell-type prevalence; any leave-one-chromosome-out
result; any conformal p-value; any result using the `Regulated` label.

## 3. Scores (no tuning, no selection among variants)

* `S_dist` = `-distanceToTSS`. No fitting. Conformal p-values depend only on rank, so any
  monotone decreasing function of distance gives the same result.
* `S_act` = LightGBM binary classifier, fixed hyper-parameters: `n_estimators=300`,
  `learning_rate=0.03`, `num_leaves=15`, `min_child_samples=30`, `subsample=0.8`,
  `subsample_freq=1`, `colsample_bytree=0.8`, `reg_lambda=1.0`, no class re-weighting,
  `random_state` = replicate seed. Features: `log10(distanceToTSS+1)`, `H3K27ac.RPM`,
  `H3K27ac.percentile`, `H3K27ac.RPM.expandedRegion`, `H3K27ac.expandedRegion.percentile`,
  `DHS.RPM`, `DHS.percentile`, `CTCF.RPM`, `H3K27me3.RPM`, `H3K4me1.RPM`, the four
  `*_peak_overlap` columns, `measuredGeneUbiquitousExpressed` (0/1) and one-hot
  `elementChromatinCategory`.
* Excluded on purpose: `direct_*`, `indirect_*`, `imputed_indirect_rate` (derived from
  dataset-level effect rates), `Power*`, `pValueAdjusted`, `EffectSize`, `Dataset`,
  `Reference`, `name`, coordinates, `CellType`.

## 4. Procedures

**Halo.** In every scenario with a held-out locus, training and calibration elements within
25 kb of any test element are removed (`src.utils.leakage.check_halo_overlap`).

**Conformal p-values for hit calling.** Calibration NULLS only (`Regulated == 0`). For test
pair `j` with score `s_j`: `p_j = (1 + #{i in calibration nulls : s_i >= s_j}) / (n0 + 1)`.
Select with Benjamini-Hochberg on `{p_j}` at level `alpha`. Under exchangeability of
calibration nulls and test nulls this controls FDR at `alpha * pi0` (the outlier-testing
construction of Bates et al., 2023). Primary `alpha = 0.10`; `0.05` and `0.20` also reported.
Realized FDP = selected nulls / max(1, selected). `FDR_hat` = mean FDP over replicates.
Power = selected positives / all positives.

**Replicates.** `R = 200`. Seeds `numpy.random.default_rng(20261218 + k)`, `k` = replicate index.

**Bootstrap.** Percentile intervals over clusters, `B = 2000` (`B = 1000` for FDR_hat, where
the test p-values are resampled by cluster and BH is re-run for each of the R replicates).

**Eligibility.** A held-out chromosome is eligible if it has >= 400 pairs and >= 10 positives.
A target cell type or dataset is eligible if it has >= 200 pairs (>= 300 for datasets) and
>= 8 positives (>= 10 for datasets). The eligible lists are reported before any result.

## 5. Confirmatory estimands (4; each has its decision rule fixed here)

**E1. Interval inflation from pair-level resampling.** Leave-one-chromosome-out (LOCO)
predictions pooled over eligible chromosomes; `S_act` trained on all other chromosomes after
halo removal. Quantity: `dAP = AP(S_act) - AP(S_dist)`. Compare the 95% CI width of the pair
bootstrap with the cluster bootstrap. *Rule:* cluster/pair width ratio >= 1.10 for `dAP`.
Also reported for `AP(S_dist)`.

**E2. Guarantee under exchangeability.** All K562 pairs split by cluster into 50% fit, 25%
calibration, 25% test, `R = 200`. *Rule:* `FDR_hat <= 0.10` at `alpha = 0.10`, for each score.

**E3. Guarantee under chromosome shift.** For each eligible chromosome `c`: test = pairs with
element on `c`; fit and calibration = other chromosomes (halo-clean), split 2:1 by cluster,
`R = 200`. *Rule:* median over eligible chromosomes of `FDR_hat_c` is `<= 0.10`, for each
score. The chromosomes with `FDR_hat_c > 0.10` are listed by name.

**E4. Guarantee under cell-type shift.** Fit and calibration from K562 (2:1 by cluster,
`R = 200`, halo-clean with respect to the target loci), applied to each eligible cell type of
the held-out file. *Rule:* a **violation** is declared for a cell type if the lower bound of the
95% cluster-bootstrap CI of `FDR_hat` exceeds 0.10. The outcome is reported as "violation in k
of n eligible cell types", whichever k is observed, including k = 0.

## 6. Secondary and descriptive items (reported, never used for a headline claim)

* **S1.** Recalibration: split each target cell type 50/50 by cluster, calibrate with target
  nulls, test on the rest (`R = 200`): `FDR_hat` and power.
* **S2.** Leave-one-dataset-out within K562 (screen shift): `FDR_hat` per eligible dataset.
* **S3.** Does activity add to distance? `dAP` from E1 with its cluster CI and the power
  difference under E3. "Improvement" is claimed only if the cluster CI excludes 0 AND
  `dAP > 0` on >= 60% of eligible chromosomes. Otherwise the text says "no detectable gain".
* **D1.** Per eligible chromosome: `n`, prevalence `pi`, AUROC, `P@2%`, raw enrichment
  `E = P@k / pi`, ceiling `E_max = min(1/f, 1/pi)` (`f` = top fraction), `E / E_max`.
  Identity used: `P@k = TPR * pi / f`, hence `E = TPR / f <= min(1/f, 1/pi)`.
  Position of chr19 within the per-chromosome distribution of `AP(S_dist)`.
* **D2.** Sign base rate among `Significant` pairs: fraction with negative effect, and accuracy
  of the constant "all negative" predictor.
* **D3.** Prevalence and counts under `Regulated` and `Significant`, per file.

## 7. Outcomes that count as results (decided now)

* **Guarantee holds** if E2 and E3 meet their rules.
* **Guarantee breaks under shift** if E3 or E4 fail their rules; the size of the break is the
  result.
* A mixed outcome is reported as mixed. No scenario, score, label, feature set or threshold
  may be added, dropped or changed after this commit to rescue a result.
* No p-values are used for headline claims; claims rest on the decision rules above and on
  cluster-bootstrap intervals.

## 8. Implementation validation (allowed before touching real data)

The BH/conformal routine is validated on synthetic exchangeable data (`tests/`): realized FDR
must be `<= alpha` within Monte Carlo error. This uses no benchmark data.

## 9. Known limits (stated now)

* Exchangeability is formally violated by clustered pairs; E2 tests this empirically.
* K562 pools several screens with different power and prevalence (S2 probes this).
* Held-out cell types are few; per-cell-type conclusions have wide intervals.
* ATAC peaks used in v1 are not available here; the benchmark's own activity columns replace
  them, so `S_act` is not the v1 model.
