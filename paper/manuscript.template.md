---
title: "Metric hygiene and the limits of conformal hit calling on a CRISPRi enhancer-gene benchmark: a pre-specified audit"
author: "Gabriele Bambini (Università Commerciale Luigi Bocconi, Milano, Italia)"
date: "Draft of 18 December 2026. Not peer reviewed."
---

## Abstract

**Background.** Methods that predict which enhancers regulate which genes are evaluated on CRISPR interference screens, where positives are rare and distance to the transcription start site is a strong reference predictor. Reported performance depends on choices that are seldom examined: the label, the top-k metric, the resampling unit and the baselines.

**Methods.** We audited these choices on the ENCODE EPCrisprBenchmark (<<n_train>> K562 pairs for training and leave-one-chromosome-out validation; <<n_held>> held-out pairs from other screens and cell types), using a specification committed and pushed before any outcome was read. We compared a distance-only score with a gradient-boosting score that adds the benchmark's chromatin-activity features, and we tested conformal selection (Benjamini-Hochberg applied to conformal p-values) as a way to control the false discovery rate (FDR) of hit calls under random splits and under chromosome, cell-type and screen shift.

**Results.** Top-2% enrichment is capped by the inverse prevalence: chr19 ranked first of <<n_elig_chr>> chromosomes on raw enrichment and <<chr19_rank_norm>> after dividing by the cap. Interval widths from resampling pairs were smaller than those from resampling connected element-gene clusters by a factor of <<e1_ratio>>. Adding activity features to distance raised average precision by <<dap>> (cluster 95% CI <<dap_ci_c>>), with a positive difference on <<n_pos_chr>> of <<n_elig_chr>> chromosomes. All three pre-specified FDR decision rules (random, chromosome and cell-type splits) were met, but mainly because the procedure rarely selected anything: power at a nominal FDR of 0.10 was <<e2_pow_dist_pct>>% to <<e2_pow_act_pct>>% under random splits. When a whole screen was held out, realized FDR reached <<s2_gasp_dist>> to <<s2_gasp_act>> at a nominal 0.10.

**Conclusions.** The reliable positive findings are a replicable gain of activity features over distance, and a set of quantitative corrections to common evaluation practice. Conformal hit calling is valid but nearly silent at these sample sizes, and its guarantee does not survive a change of screen. We withdraw several claims of an earlier release of this repository (Section 3.7).

## 1. Introduction

Predicting which candidate enhancers regulate which genes is a central problem in regulatory genomics. Perturbation screens with CRISPR interference (CRISPRi) provide the closest thing to ground truth, and compilations of such screens now serve as benchmarks for predictive models [1]. The benchmark of Gschwind et al. combines screens in K562 cells with held-out screens in other cell types, and a supervised model evaluated with it is reported to reach state-of-the-art performance [1]. Earlier screens that feed such compilations include [3,4,5], and the activity-by-contact model [2,5] set the standard for proposing enhancer-gene links from chromatin state.

Evaluating on such data is harder than it looks. Positives are a few percent of tested pairs, so precision at a fixed top fraction is bounded by the prevalence. Pairs are not independent: one element is tested against several genes and one gene against several elements. The sign of significant effects differs across screens, so a constant predictor can look strong in one screen and weak in another. And a "calibrated" score is only as useful as the number of hits it can call at a stated error rate.

We make four contributions. First, a specification written and pushed before the analysis, with every deviation logged. Second, a quantified audit of four evaluation choices on the public benchmark. Third, a replication, under leave-one-chromosome-out validation, of the observation that activity features add to distance. Fourth, a test of conformal selection for FDR-controlled hit calling, reporting its power next to its error rate and its behaviour under three kinds of shift. We also correct claims of an earlier release of this repository.

## 2. Methods

### 2.1 Data and labels

We used the public benchmark of Gschwind et al. [1] as distributed in the `EngreitzLab/CRISPR_comparison` repository at commit `<<data_commit>>`: the K562 training file (<<n_train>> element-gene pairs, <<n_elem_train>> elements, <<n_genes_train>> genes) and the held-out file (<<n_held>> pairs from five cell types and eight datasets). File hashes are in Section 6. All rows have a valid connection. Duplicate pairs within a cell type were collapsed.

The primary label is `Regulated`: a significant effect (adjusted p < 0.05) with negative sign, which is the benchmark's definition of a positive. It contains <<reg_train>> positives (<<prev_reg_train>>%) in the K562 training file and <<reg_held>> (<<prev_reg_held>>%) in the held-out file. The secondary label, `Significant`, also includes positive effects, which are more likely to be indirect.

### 2.2 Units of resampling

An element is a genomic interval and a gene is an Ensembl identifier. Pairs sharing an element or a gene are dependent, so we defined a *cluster* as a connected component of the bipartite element-gene graph, built separately for each file. The K562 training file has <<clusters_train>> clusters (largest: <<largest_train_pct>>% of pairs); the held-out file has <<clusters_held>>. All splits and all cluster bootstraps resample clusters, never single pairs, except where a pair bootstrap is shown for comparison.

### 2.3 Scores

The *distance score* is the negative distance between the element and the transcription start site. It needs no fitting, and conformal p-values depend only on ranks.

The *activity score* is a LightGBM [6] classifier with fixed hyper-parameters (300 trees, learning rate 0.03, 15 leaves, minimum 30 samples per leaf, 0.8 row and column subsampling, L2 penalty 1, no class re-weighting) and no tuning. Its features are log-distance, the benchmark's H3K27ac, DHS, CTCF, H3K27me3 and H3K4me1 signals and peak overlaps, an indicator of ubiquitously expressed genes, and the element chromatin category. Columns derived from dataset-level effect rates, statistical power, p-values, dataset identity and coordinates were excluded.

### 2.4 Validation scenarios

*Leave-one-chromosome-out (LOCO).* Each chromosome with at least 400 pairs and 10 positives (<<n_elig_chr>> chromosomes: <<elig_chr_list>>) was held out in turn and predicted by a model trained on the others. Pooled average precision (AP) is computed over these predictions, and the difference is dAP = AP(activity) - AP(distance).

*E2, random split.* All K562 pairs were split by cluster into 50% fit, 25% calibration and 25% test, <<reps>> times.

*E3, chromosome shift.* For each eligible chromosome, fit and calibration data came from the other chromosomes (split 2:1 by cluster, <<reps>> replicates) and the test set was the held-out chromosome.

*E4, cell-type shift.* Fit and calibration data came from K562, with all elements within 25 kb of any target element removed, and the test set was one cell type of the held-out file with at least 200 pairs and 8 positives (<<elig_ct_list>>). Note that the K562 rows of the held-out file are different screens of the same cell type.

*S1, recalibration.* The target set was split 50/50 by cluster, calibration null scores came from the target half, and the other half was the test set. Replicates with an empty half were skipped.

*S2, screen shift.* Each K562 training dataset with at least 300 pairs and 10 positives (<<elig_ds_list>>) was held out in turn, with the same 25 kb halo rule.

### 2.5 Conformal selection

We treat hit calling as outlier testing against the class of non-hits [7]. For a test pair with score s, the conformal p-value is p = (1 + #{calibration non-hits with score >= s}) / (n0 + 1), where n0 is the number of calibration non-hits. We apply the Benjamini-Hochberg procedure [8] to the test p-values. If calibration and test non-hits are exchangeable, the FDR is controlled at alpha times the non-hit fraction [7]; related selection procedures are given in [9]. The primary level is alpha = 0.10, with 0.05 and 0.20 also reported. For each replicate the false discovery proportion (FDP) is the fraction of selected pairs that are non-hits, taken as 0 when nothing is selected, and FDR_hat is its mean over replicates. Power is the fraction of positives selected. Because the smallest possible p-value is 1/(n0 + 1), the procedure cannot select anything unless enough test pairs score above all calibration non-hits; we therefore always report the fraction of empty selections. The implementation was checked on synthetic exchangeable data, where the realized FDR was close to the theoretical 0.09, and on a shifted-calibration negative control, where control was lost (`tests/test_conformal_selection.py`).

### 2.6 Uncertainty

Percentile intervals come from <<boot_e1>> bootstrap draws for AP differences and <<boot>> for FDR_hat, resampling clusters of the test set (for FDR_hat, the p-values of each replicate are resampled and the Benjamini-Hochberg step is repeated). In E2 the test set changes with every replicate, so we report the spread of the FDP instead.

### 2.7 Pre-specification

The analysis plan, including data hashes, scores, scenarios, eligibility rules, decision rules and the outcomes that would count as results, was committed and pushed as `<<prereg_commit>>` before any per-chromosome, per-dataset or per-cell-type outcome was read. The summary results of the earlier release had been seen before the specification was written; this is disclosed in the specification. Clarifications made before the full run and observations made after it are logged in `analysis/DEVIATIONS.md`. A crash-only smoke run on the real data was executed with its output discarded unread.

## 3. Results

### 3.1 Structure of the benchmark

<<TBL_composition>>

*Table 1. Composition of the benchmark files. Prevalence is that of the `Regulated` label. Cell types marked \* were not eligible for E4.*

The held-out file contains very few clusters for some cell types (HCT116: <<hct_clusters>> clusters, the largest holding <<hct_largest_pct>>% of pairs), which limits what any resampling can say about them. WTC11 has only <<wtc_pos>> positives among <<wtc_n>> pairs.

### 3.2 Top-fraction enrichment is capped by prevalence

At a top fraction f, enrichment E equals the true-positive rate divided by f, so E cannot exceed min(1/f, 1/prevalence). Prevalence of `Regulated` varies from <<prev_min>>% to <<prev_max>>% across the eligible chromosomes. On raw enrichment of the distance score at the top 2%, chr19 ranks first of <<n_elig_chr>> (<<chr19_E>>x). After dividing by the cap (<<chr19_cap>>x) it ranks <<chr19_rank_norm>> (<<chr19_Enorm>>), whereas chr1 reaches <<chr1_Enorm>>. Across chromosomes, the Spearman correlation between raw and cap-normalized enrichment is only <<spearman_E_norm>> (Figure 1a, Table 2). In terms of AP chr19 ranks <<chr19_rank_ap>> and in terms of AUROC <<chr19_rank_auc>> of <<n_elig_chr>>. A single headline enrichment from one low-prevalence chromosome therefore says little about a method.

![Figure 1. (a) Observed top-2% enrichment of the distance score against its ceiling, per held-out chromosome; the number is observed divided by ceiling. (b) Average precision of the distance score and of the activity score, per chromosome, under leave-one-chromosome-out validation. (c) Fraction of significant pairs with a negative effect, per dataset with at least 25 significant pairs.](fig1_audit.png)

<<TBL_chr>>

*Table 2. Leave-one-chromosome-out metrics per eligible chromosome. AP, average precision; P@2%, precision in the top 2% of the distance ranking; E, enrichment; cap, min(1/0.02, 1/prevalence).*

### 3.3 Resampling pairs understates uncertainty

For dAP, the 95% interval from resampling pairs is <<dap_ci_p>> (width <<dap_w_p>>), and from resampling clusters <<dap_ci_c>> (width <<dap_w_c>>): a ratio of <<e1_ratio>>. For the AP of the distance score alone the ratio is <<e1_ratio_dist>>. The pre-specified threshold of 1.10 was met. The effect is moderate here because clusters are small relative to the data (largest <<largest_train_pct>>%); it may be larger in compilations in which more elements or genes are shared.

### 3.4 The majority class is not stable across screens

Among significant pairs, the fraction with a negative effect is <<neg_train>> in the K562 training file (<<neg_gasp>> in Gasperini2019, <<neg_nasser>> in Nasser2021, <<neg_schr>> in Schraivogel2020), but <<neg_k562dc>> in the K562 DC-TAP screen and <<neg_wtc>> in the WTC11 DC-TAP screen (Figure 1c). A constant "always negative" predictor therefore scores <<neg_train>> in one setting and below chance in others. Sign-concordance numbers reported without the matching constant baseline cannot be interpreted.

### 3.5 Activity features add to distance

Under LOCO validation with the `Regulated` label, AP of the distance score is <<ap_dist>> and AP of the activity score is <<ap_act>>: dAP = <<dap>>, cluster 95% CI <<dap_ci_c>>. The difference is positive on <<n_pos_chr>> of <<n_elig_chr>> chromosomes (Figure 1b), meeting the pre-specified claim rule (interval excludes 0 and a positive sign on at least 60% of chromosomes). AUROC is lower for the activity score on <<n_auc_lower>> chromosomes (<<auc_lower_list>>) even though AP is higher on all of them, so the gain is concentrated at the top of the ranking. This agrees in direction with the supervised models of Gschwind et al. [1]; we do not compare with their model, whose features and protocol differ.

### 3.6 Conformal hit calling: valid, nearly silent, fragile under screen shift

<<TBL_rules>>

*Table 3. The pre-specified decision rules and their outcome (alpha = 0.10).*

All four confirmatory rules were met (Table 3). Under random splits (E2), FDR_hat at alpha = 0.10 was <<e2_fdr_dist>> for the distance score and <<e2_fdr_act>> for the activity score, but power was only <<e2_pow_dist>> and <<e2_pow_act>>, and <<e2_empty_dist_pct>>% and <<e2_empty_act_pct>>% of replicates selected nothing. Conditional on selecting something, the mean FDP was <<e2_cond_dist>> and <<e2_cond_act>>, above the nominal level, as expected: the guarantee concerns the mean over replicates including empty ones. At alpha = 0.20 the power was <<e2_pow20_dist>> and <<e2_pow20_act>>.

<<TBL_guarantee>>

*Table 4. Realized FDR (FDR_hat), 95% cluster-bootstrap interval, power and fraction of empty selections at alpha = 0.10. E3 rows give the median over the eight chromosomes (range of FDR_hat in brackets); per-chromosome values are in Supplementary Table S1. S1 recalibrates on target non-hits.*

Under chromosome shift (E3), the median FDR_hat was <<e3_med_dist>> and <<e3_med_act>>, and median power <<e3_pow_dist>> and <<e3_pow_act>>. One chromosome exceeded the nominal level for the activity score: chr6, with FDR_hat <<e3_chr6>>, though with a very wide interval. Under cell-type shift (E4) no violation was declared (the lower interval bound did not exceed 0.10 in any of <<n_elig_ct>> cell types), but power was at most <<e4_maxpow>>, so the result is uninformative about whether the guarantee holds there.

Holding out an entire screen was different (S2, secondary). Leaving out Gasperini2019, FDR_hat was <<s2_gasp_dist>> for the distance score (95% CI <<s2_gasp_dist_ci>>) and <<s2_gasp_act>> for the activity score (<<s2_gasp_act_ci>>), well above the nominal 0.10 (Figure 2). Recalibrating with non-hits from the target cell type (S1) did not restore control in HCT116 (FDR_hat <<s1_hct_dist>> and <<s1_hct_act>> for the two scores, over <<s1_hct_valid>> valid replicates; HCT116 has <<hct_clusters>> clusters), and for WTC11 the distance score gave <<s1_wtc_dist>>.

![Figure 2. Conformal selection at alpha = 0.10. Left: realized FDR per held-out chromosome with 95% cluster-bootstrap intervals. Centre: power per chromosome. Right: realized FDR when a whole screen is held out (secondary analysis).](../results/audit_guarantee/fig_guarantee.png)

The low power has a simple cause. With n0 calibration non-hits the smallest attainable p-value is 1/(n0 + 1), and Benjamini-Hochberg with m test pairs at level alpha selects k pairs only if p <= alpha k / m. If all selected pairs carry the smallest p-value, at least m / (alpha (n0 + 1)) test pairs must score above every calibration non-hit. In E2 (about <<n_cal_e2>> pairs each in calibration and test, with about <<n0_e2>> non-hits among the calibration pairs) this means at least <<kmin_e2>> test pairs. With a prevalence of a few percent and an AUROC mostly near 0.9 (Table 2), that rarely happens.

### 3.7 Corrections to the earlier release

The first release of this repository (tag v1.0) made claims that we withdraw or qualify.

1. *"Pre-registered."* The thresholds existed only as code comments in a single-commit repository, and the replication of the sequence-model evaluation was redesigned after the first probe failed. The word is withdrawn.
2. *Headline baseline.* The earlier release reported a distance-plus-ATAC model with precision at 2% of 0.40 and 0.605 on two test sets. In the same files the distance score alone reached <<v1_p_dist_chr19>> and <<v1_p_dist_k562>> (`results/diag_w7b.json`), and paired AP differences between the two were <<v1_d_chr19>> (95% CI <<v1_d_chr19_ci>>) and <<v1_d_k562>> (<<v1_d_k562_ci>>) (`results/gridsearch_results.json`). The earlier release therefore showed no detectable gain over distance, under its own label (`Significant`) and features (ENCODE ATAC peaks). The new result in Section 3.5 uses a different label and different features, so it does not contradict the earlier one; it cannot be decomposed into the contribution of each change.
3. *"K562 held-out panel."* The panel of <<v1_panel_n>> pairs with prevalence <<v1_panel_prev>> is the set of K562 rows of the benchmark's held-out file, which are different screens, not left-out chromosomes as one figure label stated.
4. *Sequence-model evaluation.* The reported change in test correlation from adding in-silico deletion scores of a pretrained sequence model, -0.275, is outside its own reported interval [-0.21, +0.13]; the value is typed in two figure scripts, the per-pair data are not in the repository, and the evaluation used a subset of about 300 pairs sampled to contain roughly half significant pairs, so its prevalence is not that of the benchmark. We did not repeat this evaluation, which requires the reference genome and model weights, and we withdraw the claim until it is re-run. A published assessment of such models reports that they largely miss distal enhancer effects [10].
5. *Robustness files.* Three result files (`robustness_ranker.json`, `robustness_twostage.json`, `robustness_covariates_conformal.json`) have no generating script in the repository. One reports AUROC of <<v1_s7_auc_a>> and <<v1_s7_auc_b>>, below chance, which suggests a sign error, and for one comparison the reported interval (0.121 to 0.252) excludes the difference recomputed from the reported AP values (0.051 in absolute value; ranker against backbone on the K562 panel). They should not be cited.
6. *Transfer figure.* The matrix of transfer correlations is built from values typed into the figure script, and the conformal-coverage statement under transfer has no committed output.

## 4. Discussion

*What is positive.* The activity features added to distance on every eligible chromosome, which is a replicable and plausible finding even if it is not new. The audit produced concrete numbers for four practices that are easy to fix: report the prevalence cap next to enrichment, resample clusters, report the matching constant predictor per dataset, and put power next to the error rate of any selection procedure.

*What is not.* Conformal selection with calibration sets of a few thousand pairs controls the FDR by being quiet, and it loses control when the screen changes. This should not be read as a failure of conformal selection in general: it follows from a calibration set that is small relative to the resolution needed (smallest p-value 1/(n0 + 1)), from dependence among pairs, and from a real distribution shift between screens. We did not evaluate approaches that use the data more efficiently, such as cross-fitting, or approaches that model the shift explicitly.

*Recommendations.* (i) Report prevalence and the enrichment cap beside any top-fraction metric. (ii) Resample connected clusters of the element-gene graph. (iii) Report constant-predictor baselines per dataset, not pooled. (iv) For any selection with an error guarantee, report power and the fraction of empty selections, and validate under the shift in which it will be used. (v) Write and timestamp the analysis plan before the analysis.

### 4.1 Limitations

The audit uses one benchmark. Eight chromosomes were eligible for LOCO, and the largest one (chr19) contributes 28% of the pairs. HCT116 has <<hct_clusters>> clusters and WTC11 has <<wtc_pos>> positives, so their intervals are wide and E4 is weakly informative. Hyper-parameters were fixed and one model class was used. No comparison with the published supervised model was made. The calibration set size limits conformal resolution (Section 3.6). The secondary analyses (S1 to S3) were pre-specified but sit outside the four confirmatory rules, and the spread of the FDP across E2 replicates does not measure uncertainty about the data, because the replicates reuse the same pairs. Labels are noisy: screens differ in power, and `Regulated` excludes real positive effects. Our literature search for prior use of conformal selection on CRISPRi benchmarks was limited to PubMed, which does not index statistics and machine-learning venues; it is not evidence that none exists.

## 5. Conclusions

On a public CRISPRi enhancer-gene benchmark, a distance-only score is a strong baseline that chromatin-activity features improve on consistently. Common evaluation choices, notably the top-fraction enrichment, the resampling unit and the constant predictor, can change conclusions. Conformal hit calling with FDR control is valid under exchangeability but, at these sample sizes, calls few hits and loses its guarantee when a whole screen is held out.

## 6. Data and code availability

Code, specification, results and this manuscript: <https://github.com/Gabriele-Bambini/siren>. The specification is `analysis/PREREGISTRATION.md` (commit `<<prereg_commit>>`); the analysis script is `analysis/run_audit_guarantee.py`; the machine-generated report is `results/audit_guarantee/REPORT.md`. The numbers in this manuscript are filled from `results/audit_guarantee/results.json` by `paper/build.py`. Data: `EngreitzLab/CRISPR_comparison`, commit `<<data_commit>>`; `training_K562` sha256 `<<sha_train>>`; `heldout_5_cell_types` sha256 `<<sha_held>>`. Benchmark tables remain under their original licences.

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

<<TBL_e3>>
