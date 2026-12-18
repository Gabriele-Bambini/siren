---
title: "Metric hygiene and the limits of conformal hit calling on a CRISPRi enhancer-gene benchmark: a pre-specified audit"
author: "Gabriele Bambini (Università Commerciale Luigi Bocconi, Milano, Italia)"
date: "Draft of 18 December 2026. Not peer reviewed."
---

## Abstract

**Background.** Methods that predict which enhancers regulate which genes are evaluated on CRISPR interference screens, where positives are rare and distance to the transcription start site is a strong reference predictor. Reported performance depends on choices that are seldom examined: the label, the top-k metric, the resampling unit and the baselines.

**Methods.** We audited these choices on the ENCODE EPCrisprBenchmark (10,356 K562 pairs for training and leave-one-chromosome-out validation; 4,378 held-out pairs from other screens and cell types), using a specification committed and pushed before any outcome was read. We compared a distance-only score with a gradient-boosting score that adds the benchmark's chromatin-activity features, and we tested conformal selection (Benjamini-Hochberg applied to conformal p-values) as a way to control the false discovery rate (FDR) of hit calls under random splits and under chromosome, cell-type and screen shift.

**Results.** Top-2% enrichment is capped by the inverse prevalence: chr19 ranked first of 8 chromosomes on raw enrichment and seventh after dividing by the cap. Interval widths from resampling pairs were smaller than those from resampling connected element-gene clusters by a factor of 1.20. Adding activity features to distance raised average precision by 0.113 (cluster 95% CI [0.058, 0.178]), with a positive difference on 8 of 8 chromosomes. All three pre-specified FDR decision rules (random, chromosome and cell-type splits) were met, but mainly because the procedure rarely selected anything: power at a nominal FDR of 0.10 was 1.3% to 6.1% under random splits. When a whole screen was held out, realized FDR reached 0.239 to 0.300 at a nominal 0.10.

**Conclusions.** The reliable positive findings are a replicable gain of activity features over distance, and a set of quantitative corrections to common evaluation practice. Conformal hit calling is valid but nearly silent at these sample sizes, and its guarantee does not survive a change of screen. We withdraw several claims of an earlier release of this repository (Section 3.7).

## 1. Introduction

Predicting which candidate enhancers regulate which genes is a central problem in regulatory genomics. Perturbation screens with CRISPR interference (CRISPRi) provide the closest thing to ground truth, and compilations of such screens now serve as benchmarks for predictive models [1]. The benchmark of Gschwind et al. combines screens in K562 cells with held-out screens in other cell types, and a supervised model evaluated with it is reported to reach state-of-the-art performance [1]. Earlier screens that feed such compilations include [3,4,5], and the activity-by-contact model [2,5] set the standard for proposing enhancer-gene links from chromatin state.

Evaluating on such data is harder than it looks. Positives are a few percent of tested pairs, so precision at a fixed top fraction is bounded by the prevalence. Pairs are not independent: one element is tested against several genes and one gene against several elements. The sign of significant effects differs across screens, so a constant predictor can look strong in one screen and weak in another. And a "calibrated" score is only as useful as the number of hits it can call at a stated error rate.

We make four contributions. First, a specification written and pushed before the analysis, with every deviation logged. Second, a quantified audit of four evaluation choices on the public benchmark. Third, a replication, under leave-one-chromosome-out validation, of the observation that activity features add to distance. Fourth, a test of conformal selection for FDR-controlled hit calling, reporting its power next to its error rate and its behaviour under three kinds of shift. We also correct claims of an earlier release of this repository.

## 2. Methods

### 2.1 Data and labels

We used the public benchmark of Gschwind et al. [1] as distributed in the `EngreitzLab/CRISPR_comparison` repository at commit `f28cc07ec250f4261e6ce135f9779e6fd250c3cd`: the K562 training file (10,356 element-gene pairs, 3,941 elements, 2,113 genes) and the held-out file (4,378 pairs from five cell types and eight datasets). File hashes are in Section 6. All rows have a valid connection. Duplicate pairs within a cell type were collapsed.

The primary label is `Regulated`: a significant effect (adjusted p < 0.05) with negative sign, which is the benchmark's definition of a positive. It contains 471 positives (4.5%) in the K562 training file and 190 (4.3%) in the held-out file. The secondary label, `Significant`, also includes positive effects, which are more likely to be indirect.

### 2.2 Units of resampling

An element is a genomic interval and a gene is an Ensembl identifier. Pairs sharing an element or a gene are dependent, so we defined a *cluster* as a connected component of the bipartite element-gene graph, built separately for each file. The K562 training file has 663 clusters (largest: 9.5% of pairs); the held-out file has 186. All splits and all cluster bootstraps resample clusters, never single pairs, except where a pair bootstrap is shown for comparison.

### 2.3 Scores

The *distance score* is the negative distance between the element and the transcription start site. It needs no fitting, and conformal p-values depend only on ranks.

The *activity score* is a LightGBM [6] classifier with fixed hyper-parameters (300 trees, learning rate 0.03, 15 leaves, minimum 30 samples per leaf, 0.8 row and column subsampling, L2 penalty 1, no class re-weighting) and no tuning. Its features are log-distance, the benchmark's H3K27ac, DHS, CTCF, H3K27me3 and H3K4me1 signals and peak overlaps, an indicator of ubiquitously expressed genes, and the element chromatin category. Columns derived from dataset-level effect rates, statistical power, p-values, dataset identity and coordinates were excluded.

### 2.4 Validation scenarios

*Leave-one-chromosome-out (LOCO).* Each chromosome with at least 400 pairs and 10 positives (8 chromosomes: chr1, chr11, chr12, chr19, chr3, chr6, chr8, chrX) was held out in turn and predicted by a model trained on the others. Pooled average precision (AP) is computed over these predictions, and the difference is dAP = AP(activity) - AP(distance).

*E2, random split.* All K562 pairs were split by cluster into 50% fit, 25% calibration and 25% test, 200 times.

*E3, chromosome shift.* For each eligible chromosome, fit and calibration data came from the other chromosomes (split 2:1 by cluster, 200 replicates) and the test set was the held-out chromosome.

*E4, cell-type shift.* Fit and calibration data came from K562, with all elements within 25 kb of any target element removed, and the test set was one cell type of the held-out file with at least 200 pairs and 8 positives (HCT116, K562, WTC11). Note that the K562 rows of the held-out file are different screens of the same cell type.

*S1, recalibration.* The target set was split 50/50 by cluster, calibration null scores came from the target half, and the other half was the test set. Replicates with an empty half were skipped.

*S2, screen shift.* Each K562 training dataset with at least 300 pairs and 10 positives (Gasperini2019, Nasser2021, Schraivogel2020) was held out in turn, with the same 25 kb halo rule.

### 2.5 Conformal selection

We treat hit calling as outlier testing against the class of non-hits [7]. For a test pair with score s, the conformal p-value is p = (1 + #{calibration non-hits with score >= s}) / (n0 + 1), where n0 is the number of calibration non-hits. We apply the Benjamini-Hochberg procedure [8] to the test p-values. If calibration and test non-hits are exchangeable, the FDR is controlled at alpha times the non-hit fraction [7]; related selection procedures are given in [9]. The primary level is alpha = 0.10, with 0.05 and 0.20 also reported. For each replicate the false discovery proportion (FDP) is the fraction of selected pairs that are non-hits, taken as 0 when nothing is selected, and FDR_hat is its mean over replicates. Power is the fraction of positives selected. Because the smallest possible p-value is 1/(n0 + 1), the procedure cannot select anything unless enough test pairs score above all calibration non-hits; we therefore always report the fraction of empty selections. The implementation was checked on synthetic exchangeable data, where the realized FDR was close to the theoretical 0.09, and on a shifted-calibration negative control, where control was lost (`tests/test_conformal_selection.py`).

### 2.6 Uncertainty

Percentile intervals come from 2000 bootstrap draws for AP differences and 1000 for FDR_hat, resampling clusters of the test set (for FDR_hat, the p-values of each replicate are resampled and the Benjamini-Hochberg step is repeated). In E2 the test set changes with every replicate, so we report the spread of the FDP instead.

### 2.7 Pre-specification

The analysis plan, including data hashes, scores, scenarios, eligibility rules, decision rules and the outcomes that would count as results, was committed and pushed as `a7c90bd` before any per-chromosome, per-dataset or per-cell-type outcome was read. The summary results of the earlier release had been seen before the specification was written; this is disclosed in the specification. Clarifications made before the full run and observations made after it are logged in `analysis/DEVIATIONS.md`. A crash-only smoke run on the real data was executed with its output discarded unread.

## 3. Results

### 3.1 Structure of the benchmark

| File / cell type | Pairs | Elements | Genes | Clusters | Largest cluster | Regulated (prev.) | Significant (prev.) |
|---|---|---|---|---|---|---|---|
| K562 training | 10,356 | 3,941 | 2,113 | 663 | 9.5% | 471 (4.5%) | 546 (5.3%) |
| Held-out, all | 4,378 | 1,697 | 535 | 186 | 8.8% | 190 (4.3%) | 274 (6.3%) |
| &nbsp;&nbsp;GM12878* | 68 | - | - | 9 | 76% | 16 (23.5%) | 21 (30.9%) |
| &nbsp;&nbsp;HCT116 | 396 | - | - | 5 | 65% | 34 (8.6%) | 40 (10.1%) |
| &nbsp;&nbsp;Jurkat* | 75 | - | - | 5 | 85% | 7 (9.3%) | 7 (9.3%) |
| &nbsp;&nbsp;K562 | 1,918 | - | - | 157 | 7% | 118 (6.2%) | 171 (8.9%) |
| &nbsp;&nbsp;WTC11 | 1,921 | - | - | 22 | 20% | 15 (0.8%) | 35 (1.8%) |

*Table 1. Composition of the benchmark files. Prevalence is that of the `Regulated` label. Cell types marked \* were not eligible for E4.*

The held-out file contains very few clusters for some cell types (HCT116: 5 clusters, the largest holding 65% of pairs), which limits what any resampling can say about them. WTC11 has only 15 positives among 1,921 pairs.

### 3.2 Top-fraction enrichment is capped by prevalence

At a top fraction f, enrichment E equals the true-positive rate divided by f, so E cannot exceed min(1/f, 1/prevalence). Prevalence of `Regulated` varies from 1.9% to 5.0% across the eligible chromosomes. On raw enrichment of the distance score at the top 2%, chr19 ranks first of 8 (21.7x). After dividing by the cap (50.0x) it ranks seventh (0.43), whereas chr1 reaches 0.88. Across chromosomes, the Spearman correlation between raw and cap-normalized enrichment is only 0.19 (Figure 1a, Table 2). In terms of AP chr19 ranks fifth and in terms of AUROC seventh of 8. A single headline enrichment from one low-prevalence chromosome therefore says little about a method.

![Figure 1. (a) Observed top-2% enrichment of the distance score against its ceiling, per held-out chromosome; the number is observed divided by ceiling. (b) Average precision of the distance score and of the activity score, per chromosome, under leave-one-chromosome-out validation. (c) Fraction of significant pairs with a negative effect, per dataset with at least 25 significant pairs.](fig1_audit.png)

| Chr | Pairs | Prev. | AUROC dist | AUROC act | AP dist | AP act | P@2% dist | E | Cap | E/cap |
|---|---|---|---|---|---|---|---|---|---|---|
| chr1 | 826 | 5.0% | 0.927 | 0.918 | 0.632 | 0.679 | 0.882 | 17.8 | 20.1 | 0.88 |
| chr11 | 1,401 | 4.7% | 0.921 | 0.963 | 0.448 | 0.619 | 0.517 | 11.0 | 21.2 | 0.52 |
| chr12 | 595 | 3.4% | 0.879 | 0.930 | 0.516 | 0.621 | 0.667 | 19.8 | 29.8 | 0.67 |
| chr19 | 2,260 | 1.9% | 0.843 | 0.886 | 0.407 | 0.453 | 0.413 | 21.7 | 50.0 | 0.43 |
| chr3 | 802 | 2.5% | 0.920 | 0.893 | 0.260 | 0.420 | 0.294 | 11.8 | 40.1 | 0.29 |
| chr6 | 508 | 4.5% | 0.913 | 0.956 | 0.353 | 0.480 | 0.455 | 10.0 | 22.1 | 0.45 |
| chr8 | 793 | 3.8% | 0.752 | 0.915 | 0.292 | 0.511 | 0.438 | 11.6 | 26.4 | 0.44 |
| chrX | 965 | 3.8% | 0.927 | 0.949 | 0.510 | 0.700 | 0.550 | 14.3 | 26.1 | 0.55 |

*Table 2. Leave-one-chromosome-out metrics per eligible chromosome. AP, average precision; P@2%, precision in the top 2% of the distance ranking; E, enrichment; cap, min(1/0.02, 1/prevalence).*

### 3.3 Resampling pairs understates uncertainty

For dAP, the 95% interval from resampling pairs is [0.062, 0.162] (width 0.100), and from resampling clusters [0.058, 0.178] (width 0.120): a ratio of 1.20. For the AP of the distance score alone the ratio is 1.21. The pre-specified threshold of 1.10 was met. The effect is moderate here because clusters are small relative to the data (largest 9.5%); it may be larger in compilations in which more elements or genes are shared.

### 3.4 The majority class is not stable across screens

Among significant pairs, the fraction with a negative effect is 0.863 in the K562 training file (0.896 in Gasperini2019, 0.739 in Nasser2021, 0.920 in Schraivogel2020), but 0.387 in the K562 DC-TAP screen and 0.429 in the WTC11 DC-TAP screen (Figure 1c). A constant "always negative" predictor therefore scores 0.863 in one setting and below chance in others. Sign-concordance numbers reported without the matching constant baseline cannot be interpreted.

### 3.5 Activity features add to distance

Under LOCO validation with the `Regulated` label, AP of the distance score is 0.404 and AP of the activity score is 0.518: dAP = 0.113, cluster 95% CI [0.058, 0.178]. The difference is positive on 8 of 8 chromosomes (Figure 1b), meeting the pre-specified claim rule (interval excludes 0 and a positive sign on at least 60% of chromosomes). AUROC is lower for the activity score on 2 chromosomes (chr1, chr3) even though AP is higher on all of them, so the gain is concentrated at the top of the ranking. This agrees in direction with the supervised models of Gschwind et al. [1]; we do not compare with their model, whose features and protocol differ.

### 3.6 Conformal hit calling: valid, nearly silent, fragile under screen shift

| Pre-specified rule | Distance score | Activity score |
|---|---|---|
| E1: cluster/pair CI-width ratio of dAP >= 1.10 | 1.20: met | (same quantity) |
| E2: FDR_hat <= 0.10, random split | 0.034: met | 0.070: met |
| E3: median FDR_hat over chromosomes <= 0.10 | 0.001: met | 0.014: met |
| E3: chromosomes above 0.10 (listed) | none | chr6 |
| E4: cell types with CI lower bound > 0.10 | 0 of 3: met | 0 of 3: met |

*Table 3. The pre-specified decision rules and their outcome (alpha = 0.10).*

All four confirmatory rules were met (Table 3). Under random splits (E2), FDR_hat at alpha = 0.10 was 0.034 for the distance score and 0.070 for the activity score, but power was only 0.013 and 0.061, and 88% and 65% of replicates selected nothing. Conditional on selecting something, the mean FDP was 0.27 and 0.20, above the nominal level, as expected: the guarantee concerns the mean over replicates including empty ones. At alpha = 0.20 the power was 0.080 and 0.209.

| Scenario | Score | FDR_hat [95% CI] | Power | Empty |
|---|---|---|---|---|
| E2 random split | distance | 0.034 (SD of FDP 0.097) | 0.013 | 0.88 |
| E2 random split | activity | 0.070 (SD of FDP 0.118) | 0.061 | 0.65 |
| E3 chromosome (median of 8) | distance | 0.001 (range 0.000 to 0.069) | 0.000 | 0.90 |
| E3 chromosome (median of 8) | activity | 0.014 (range 0.002 to 0.383) | 0.034 | 0.72 |
| E4 HCT116 (n=396, 34 pos.) | distance | 0.030 [0.000, 0.077] | 0.018 | 0.80 |
| E4 HCT116 (n=396, 34 pos.) | activity | 0.118 [0.001, 0.455] | 0.020 | 0.65 |
| E4 K562 (n=1918, 118 pos.) | distance | 0.000 [0.000, 0.024] | 0.000 | 1.00 |
| E4 K562 (n=1918, 118 pos.) | activity | 0.008 [0.001, 0.032] | 0.031 | 0.75 |
| E4 WTC11 (n=1921, 15 pos.) | distance | 0.004 [0.000, 0.144] | 0.003 | 0.99 |
| E4 WTC11 (n=1921, 15 pos.) | activity | 0.000 [0.000, 0.002] | 0.000 | 1.00 |
| S2 held-out Gasperini2019 | distance | 0.239 [0.179, 0.297] | 0.172 | 0.29 |
| S2 held-out Gasperini2019 | activity | 0.300 [0.239, 0.356] | 0.320 | 0.20 |
| S2 held-out Nasser2021 | distance | 0.002 [0.000, 0.018] | 0.001 | 0.99 |
| S2 held-out Nasser2021 | activity | 0.031 [0.002, 0.106] | 0.033 | 0.85 |
| S2 held-out Schraivogel2020 | distance | 0.000 [0.000, 0.000] | 0.000 | 1.00 |
| S2 held-out Schraivogel2020 | activity | 0.000 [0.000, 0.002] | 0.000 | 1.00 |
| S1 recalibrated HCT116 | distance | 0.373 (159 valid replicates) | 0.120 | - |
| S1 recalibrated HCT116 | activity | 0.187 (159 valid replicates) | 0.238 | - |
| S1 recalibrated K562 | distance | 0.005 (200 valid replicates) | 0.002 | - |
| S1 recalibrated K562 | activity | 0.061 (200 valid replicates) | 0.154 | - |
| S1 recalibrated WTC11 | distance | 0.124 (200 valid replicates) | 0.121 | - |
| S1 recalibrated WTC11 | activity | 0.069 (200 valid replicates) | 0.086 | - |

*Table 4. Realized FDR (FDR_hat), 95% cluster-bootstrap interval, power and fraction of empty selections at alpha = 0.10. E3 rows give the median over the eight chromosomes (range of FDR_hat in brackets); per-chromosome values are in Supplementary Table S1. S1 recalibrates on target non-hits.*

Under chromosome shift (E3), the median FDR_hat was 0.001 and 0.014, and median power 0.000 and 0.034. One chromosome exceeded the nominal level for the activity score: chr6, with FDR_hat 0.383, though with a very wide interval. Under cell-type shift (E4) no violation was declared (the lower interval bound did not exceed 0.10 in any of 3 cell types), but power was at most 0.031, so the result is uninformative about whether the guarantee holds there.

Holding out an entire screen was different (S2, secondary). Leaving out Gasperini2019, FDR_hat was 0.239 for the distance score (95% CI [0.179, 0.297]) and 0.300 for the activity score ([0.239, 0.356]), well above the nominal 0.10 (Figure 2). Recalibrating with non-hits from the target cell type (S1) did not restore control in HCT116 (FDR_hat 0.373 and 0.187 for the two scores, over 159 valid replicates; HCT116 has 5 clusters), and for WTC11 the distance score gave 0.124.

![Figure 2. Conformal selection at alpha = 0.10. Left: realized FDR per held-out chromosome with 95% cluster-bootstrap intervals. Centre: power per chromosome. Right: realized FDR when a whole screen is held out (secondary analysis).](../results/audit_guarantee/fig_guarantee.png)

The low power has a simple cause. With n0 calibration non-hits the smallest attainable p-value is 1/(n0 + 1), and Benjamini-Hochberg with m test pairs at level alpha selects k pairs only if p <= alpha k / m. If all selected pairs carry the smallest p-value, at least m / (alpha (n0 + 1)) test pairs must score above every calibration non-hit. In E2 (about 2,600 pairs each in calibration and test, with about 2,500 non-hits among the calibration pairs) this means at least 11 test pairs. With a prevalence of a few percent and an AUROC mostly near 0.9 (Table 2), that rarely happens.

### 3.7 Corrections to the earlier release

The first release of this repository (tag v1.0) made claims that we withdraw or qualify.

1. *"Pre-registered."* The thresholds existed only as code comments in a single-commit repository, and the replication of the sequence-model evaluation was redesigned after the first probe failed. The word is withdrawn.
2. *Headline baseline.* The earlier release reported a distance-plus-ATAC model with precision at 2% of 0.40 and 0.605 on two test sets. In the same files the distance score alone reached 0.422 and 0.605 (`results/diag_w7b.json`), and paired AP differences between the two were +0.021 (95% CI [-0.043, 0.078]) and -0.005 ([-0.044, 0.031]) (`results/gridsearch_results.json`). The earlier release therefore showed no detectable gain over distance, under its own label (`Significant`) and features (ENCODE ATAC peaks). The new result in Section 3.5 uses a different label and different features, so it does not contradict the earlier one; it cannot be decomposed into the contribution of each change.
3. *"K562 held-out panel."* The panel of 1,918 pairs with prevalence 0.0892 is the set of K562 rows of the benchmark's held-out file, which are different screens, not left-out chromosomes as one figure label stated.
4. *Sequence-model evaluation.* The reported change in test correlation from adding in-silico deletion scores of a pretrained sequence model, -0.275, is outside its own reported interval [-0.21, +0.13]; the value is typed in two figure scripts, the per-pair data are not in the repository, and the evaluation used a subset of about 300 pairs sampled to contain roughly half significant pairs, so its prevalence is not that of the benchmark. We did not repeat this evaluation, which requires the reference genome and model weights, and we withdraw the claim until it is re-run. A published assessment of such models reports that they largely miss distal enhancer effects [10].
5. *Robustness files.* Three result files (`robustness_ranker.json`, `robustness_twostage.json`, `robustness_covariates_conformal.json`) have no generating script in the repository. One reports AUROC of 0.170 and 0.301, below chance, which suggests a sign error, and for one comparison the reported interval (0.121 to 0.252) excludes the difference recomputed from the reported AP values (0.051 in absolute value; ranker against backbone on the K562 panel). They should not be cited.
6. *Transfer figure.* The matrix of transfer correlations is built from values typed into the figure script, and the conformal-coverage statement under transfer has no committed output.

## 4. Discussion

*What is positive.* The activity features added to distance on every eligible chromosome, which is a replicable and plausible finding even if it is not new. The audit produced concrete numbers for four practices that are easy to fix: report the prevalence cap next to enrichment, resample clusters, report the matching constant predictor per dataset, and put power next to the error rate of any selection procedure.

*What is not.* Conformal selection with calibration sets of a few thousand pairs controls the FDR by being quiet, and it loses control when the screen changes. This should not be read as a failure of conformal selection in general: it follows from a calibration set that is small relative to the resolution needed (smallest p-value 1/(n0 + 1)), from dependence among pairs, and from a real distribution shift between screens. We did not evaluate approaches that use the data more efficiently, such as cross-fitting, or approaches that model the shift explicitly.

*Recommendations.* (i) Report prevalence and the enrichment cap beside any top-fraction metric. (ii) Resample connected clusters of the element-gene graph. (iii) Report constant-predictor baselines per dataset, not pooled. (iv) For any selection with an error guarantee, report power and the fraction of empty selections, and validate under the shift in which it will be used. (v) Write and timestamp the analysis plan before the analysis.

### 4.1 Limitations

The audit uses one benchmark. Eight chromosomes were eligible for LOCO, and the largest one (chr19) contributes 28% of the pairs. HCT116 has 5 clusters and WTC11 has 15 positives, so their intervals are wide and E4 is weakly informative. Hyper-parameters were fixed and one model class was used. No comparison with the published supervised model was made. The calibration set size limits conformal resolution (Section 3.6). The secondary analyses (S1 to S3) were pre-specified but sit outside the four confirmatory rules, and the spread of the FDP across E2 replicates does not measure uncertainty about the data, because the replicates reuse the same pairs. Labels are noisy: screens differ in power, and `Regulated` excludes real positive effects. Our literature search for prior use of conformal selection on CRISPRi benchmarks was limited to PubMed, which does not index statistics and machine-learning venues; it is not evidence that none exists.

## 5. Conclusions

On a public CRISPRi enhancer-gene benchmark, a distance-only score is a strong baseline that chromatin-activity features improve on consistently. Common evaluation choices, notably the top-fraction enrichment, the resampling unit and the constant predictor, can change conclusions. Conformal hit calling with FDR control is valid under exchangeability but, at these sample sizes, calls few hits and loses its guarantee when a whole screen is held out.

## 6. Data and code availability

Code, specification, results and this manuscript: <https://github.com/Gabriele-Bambini/siren>. The specification is `analysis/PREREGISTRATION.md` (commit `a7c90bd`); the analysis script is `analysis/run_audit_guarantee.py`; the machine-generated report is `results/audit_guarantee/REPORT.md`. The numbers in this manuscript are filled from `results/audit_guarantee/results.json` by `paper/build.py`. Data: `EngreitzLab/CRISPR_comparison`, commit `f28cc07ec250f4261e6ce135f9779e6fd250c3cd`; `training_K562` sha256 `9eddfe18f6797ba33db8ba7e75378cc6af6b79cbb83f62d470c6e0cefed79405`; `heldout_5_cell_types` sha256 `7783534a5ecd0a3b4bccb1923d60c0507536afb81dc0c886392667df4e5ffd38`. Benchmark tables remain under their original licences.

## 7. Declarations

*AI assistance.* An AI assistant (Claude Code, Anthropic) was used to write analysis code, run the analyses and draft this manuscript under the author's direction. [Author to confirm the wording and to check the target server's policy on AI disclosure before submission.]

*Competing interests and funding.* [Author to complete.]

## References

1. Gschwind AR, Mualim KS, Karbalayghareh A, et al. An encyclopedia of human enhancer-gene regulatory interactions. *Nature* 657:179-190 (2026). doi:10.1038/s41586-026-10781-4. Preprint: bioRxiv 2023, doi:10.1101/2023.11.09.563812.
2. Fulco CP, Nasser J, Jones TR, et al. Activity-by-contact model of enhancer-promoter regulation from thousands of CRISPR perturbations. *Nat Genet* 51:1664-1669 (2019). doi:10.1038/s41588-019-0538-0.
3. Gasperini M, Hill AJ, McFaline-Figueroa JL, et al. A genome-wide framework for mapping gene regulation via cellular genetic screens. *Cell* 176:377-390 (2019). doi:10.1016/j.cell.2018.11.029.
4. Schraivogel D, Gschwind AR, Milbank JH, et al. Targeted Perturb-seq enables genome-scale genetic screens in single cells. *Nat Methods* 17:629-635 (2020). doi:10.1038/s41592-020-0837-5.
5. Nasser J, Bergman DT, Fulco CP, et al. Genome-wide enhancer maps link risk variants to disease genes. *Nature* 593:238-243 (2021). doi:10.1038/s41586-021-03446-x.
6. Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems* 30 (2017).
7. Bates S, Candès E, Lei L, Romano Y, Sesia M. Testing for outliers with conformal p-values. *Annals of Statistics* 51(1):149-178 (2023).
8. Benjamini Y, Hochberg Y. Controlling the false discovery rate: a practical and powerful approach to multiple testing. *J R Stat Soc B* 57(1):289-300 (1995).
9. Jin Y, Candès EJ. Selection by prediction with conformal p-values. *Journal of Machine Learning Research* 24(244):1-41 (2023).
10. Karollus A, Mauermeier T, Gagneur J. Current sequence-based models capture gene expression determinants in promoters but mostly ignore distal enhancers. *Genome Biol* 24:56 (2023). doi:10.1186/s13059-023-02899-9.

## Supplementary Table S1. Conformal selection per held-out chromosome (E3, alpha = 0.10)

| Held-out chr | Pairs | Positives | Score | FDR_hat [95% CI] | Power | Empty |
|---|---|---|---|---|---|---|
| chr1 | 826 | 41 | distance | 0.069 [0.000, 0.219] | 0.163 | 0.33 |
| chr1 | 826 | 41 | activity | 0.044 [0.000, 0.153] | 0.136 | 0.34 |
| chr11 | 1401 | 66 | distance | 0.000 [0.000, 0.002] | 0.000 | 1.00 |
| chr11 | 1401 | 66 | activity | 0.018 [0.000, 0.089] | 0.013 | 0.90 |
| chr12 | 595 | 20 | distance | 0.000 [0.000, 0.260] | 0.000 | 1.00 |
| chr12 | 595 | 20 | activity | 0.010 [0.000, 0.084] | 0.077 | 0.65 |
| chr19 | 2260 | 43 | distance | 0.023 [0.000, 0.079] | 0.016 | 0.92 |
| chr19 | 2260 | 43 | activity | 0.084 [0.005, 0.150] | 0.053 | 0.75 |
| chr3 | 802 | 20 | distance | 0.000 [0.000, 0.211] | 0.000 | 1.00 |
| chr3 | 802 | 20 | activity | 0.002 [0.000, 0.535] | 0.001 | 0.99 |
| chr6 | 508 | 23 | distance | 0.029 [0.000, 0.747] | 0.003 | 0.94 |
| chr6 | 508 | 23 | activity | 0.383 [0.000, 0.572] | 0.161 | 0.26 |
| chr8 | 793 | 30 | distance | 0.000 [0.000, 0.000] | 0.000 | 1.00 |
| chr8 | 793 | 30 | activity | 0.002 [0.000, 0.037] | 0.002 | 0.98 |
| chrX | 965 | 37 | distance | 0.001 [0.000, 0.629] | 0.001 | 0.99 |
| chrX | 965 | 37 | activity | 0.004 [0.000, 0.245] | 0.015 | 0.89 |
