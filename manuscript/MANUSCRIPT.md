# Feature provenance and the choice of summary statistic, not cell-type biology, create the apparent specificity wall in CRISPRi enhancer–gene prediction

**Gabriele Bambini**
Università Commerciale Luigi Bocconi, Milan, Italy

*Target venue: Genome Biology (Method). Alternates: Nucleic Acids Research, Cell Genomics, Genome Research.*

---

## Abstract

Models that predict which enhancer perturbations change which gene are routinely
reported to collapse when applied to a cell type they were not trained on. We
show that this collapse is largely an artefact of two choices made at evaluation
time, and that correcting them turns the same model, on the same data, into a
usable cross-cell-type screening prioritiser.

Using the EPCrisprBenchmark CRISPRi panels (10,356 K562 training pairs and 4,378
held-out pairs across five cell types), we train a gradient-boosting model on
K562 alone under a leakage-safe chromosome split with 25 kb halo deconfliction,
and evaluate it on four unseen cell types and on an element-disjoint second K562
screen. First, **feature provenance**: scoring a pair with chromatin activity
measured in the training cell type rather than in the pair's own cell type costs
up to 2.5-fold in enrichment (Jurkat 5.4× → 2.1× at a 2% budget) and reproduces
the near-zero rank correlations usually read as transfer failure (HCT116
ρ = −0.008, WTC11 ρ = 0.033). With context-matched activity the same model
reaches 2.6–11.6-fold enrichment at a 2% screening budget in every unseen panel.
Second, **the summary statistic**: whole-panel Spearman ρ on |effect size| is
bounded by what a perfect significance oracle attains on that panel, and that
ceiling ranges from 0.22 to 0.79 across these panels. Expressed as a fraction of
its ceiling, out-of-context ranking quality (20–53%) is comparable to in-context
(42%) — raw ρ values are simply not comparable between cell types.

We then quantify what entering a new cell type actually costs. Ranking costs
nothing: in two of three panels large enough to test, up to 400 labelled target
pairs buy no improvement over the zero-shot K562 model that survives seed noise,
and a model trained on those pairs alone is far worse. Calibrated uncertainty does cost something, but little: a
split-conformal 90% interval calibrated on K562 covers between 76.5% and 95.8%
on new panels, and recalibrating on 50 element-disjoint target pairs restores
88.8–90.5% everywhere it can be measured.

We release the evaluation protocol — provenance ablation, ceiling-normalised ρ,
budget-relative enrichment, leakage-safe splits with halo deconfliction, and an
element-level paired bootstrap — as a small, dependency-light package that
reproduces every number in this paper from a clean clone.

---

## Key points

1. The widely reported collapse of cross-cell-type enhancer–gene prediction is
   reproduced here by feeding the model activity features from the *training*
   cell type — a provenance error, not a biological barrier.
2. Whole-panel Spearman ρ is not comparable across CRISPRi panels; report it
   relative to the attainable oracle ceiling, or not at all.
3. A three-line-of-code baseline (distance plus cell-type-matched chromatin
   activity) prioritises 2.6–11.6× better than random at a 2% screening budget in
   four unseen cell types, with no target labels.
4. Transferred point predictions are usable; transferred *uncertainty* is not —
   but 50 labelled target pairs repair it.

---

## 1. Introduction

CRISPRi screens that perturb candidate enhancers and read out gene expression are
the ground truth for enhancer–gene regulatory prediction [1–3], and they are
expensive.
A model that could nominate the few element–gene pairs worth assaying in a cell
type nobody has screened yet would change how these campaigns are designed [4,5]. The
obstacle, as usually reported, is that such models do not transfer: performance
measured in the training cell type does not survive the move to another.

We began from that position ourselves. In an earlier analysis of these same data
we reported a "specificity wall": a K562-trained gradient-boosting model reached
Spearman ρ = 0.18 on held-out K562 chromosomes but ρ = 0.014 on HCT116 and
ρ = 0.040 on WTC11, with cross-screen transfer at a ratio of 0.038. The figure
was clean, the splits were leakage-controlled, and the conclusion looked solid.

It was wrong in an instructive way. The evaluation had two features that, between
them, manufacture the wall:

- the model scored every panel using chromatin accessibility measured **in K562**,
  because that was the track we had downloaded — so for a WTC11 pair the model
  was reading K562 biology;
- performance was summarised by Spearman ρ computed over the whole panel, a
  statistic whose attainable maximum depends on the panel's hit prevalence and
  measurement power, both of which vary several-fold across these cell types.

This paper is the corrected analysis. We keep the leakage controls, change the
two evaluation choices, and find that the same model family transfers well
enough to be deployed. We then measure the real cost of a new cell type, which
turns out to be zero labelled pairs for ranking and about fifty for calibrated
error bars.

Our purpose is not to introduce a better predictor — on these panels the
chromatin-activity block does not significantly outperform element–TSS distance
alone, and we say so. It is to fix how such predictors are judged, because the
diagnosis "transfer is impossible" discourages exactly the deployment that the
data support.

---

## 2. Results

### 2.1 Setup

All experiments use the two CRISPRi tables released with the ENCODE
enhancer–gene benchmark [5] (distributed with `EngreitzLab/CRISPR_comparison`):
10,356 valid K562 training pairs and 4,378
valid held-out pairs spanning GM12878 (n = 68), HCT116 (n = 396), Jurkat
(n = 75), a second K562 screen (n = 1,918) and WTC11 (n = 1,921). Hit rates
range from 1.8% (WTC11) to 30.9% (GM12878) — a 17-fold spread that is itself
central to the argument.

Both tables ship, for each pair, the chromatin activity of the perturbed element
**measured in the cell type the pair was assayed in**: H3K27ac, DNase, CTCF,
H3K27me3 and H3K4me1 signal and genome-wide percentiles. The training panel is
split by chromosome (chr19 held out, ≥15% of pairs) with iterative 25 kb halo
deconfliction, so no training element lies within 25 kb of a test element. The
held-out panels share no perturbed element with the training panel, including
the second K562 screen.

The model is a five-seed LightGBM ensemble regressing |effect size| on log
element–TSS distance plus the 13-column activity block. It is trained on the
K562 training split only and never updated.

### 2.2 Feature provenance, not biology, produces the collapse

We score each evaluation panel four ways with the same trained model
(Figure 1, Figure 2):

| condition | activity features supplied at scoring time |
|---|---|
| **A** distance only | none |
| **B** context-matched | measured in the panel's own cell type (as shipped) |
| **C** scrambled | the panel's own values, permuted across its pairs (null) |
| **D** stale | copied from the distance-matched K562 training element |

Condition **D** reproduces the published collapse. Rank correlations fall to
ρ = −0.008 (HCT116) and ρ = 0.033 (WTC11), within noise of the ρ = 0.014 and
ρ = 0.040 we previously reported using K562 accessibility tracks. Enrichment at
a 2% budget drops from 5.4× to 2.1× in Jurkat, 11.6× to 7.2× in WTC11 and 7.1×
to 4.7× in the second K562 screen.

Condition **B** does not collapse. Every panel is enriched over random at a 2%
budget: K562 in-context 15.6×, second K562 screen 7.1×, WTC11 11.6×, Jurkat
5.4×, HCT116 5.0×, GM12878 2.6×. Normalised AUPRC (average precision divided by
the panel hit rate) is 2.3–10.2 against a random-ranking value of 1.

The gain from matched over stale provenance, with a paired bootstrap resampling
*elements* rather than pairs, is positive in all six panels and excludes zero in
three of them: K562 in-context +3.41 normalised AUPRC [95% CI +0.02, +8.44],
Jurkat +4.97 [+1.51, +14.47], second K562 screen +1.34 [+0.65, +2.20]; GM12878
+0.48 [−0.07, +1.27], HCT116 +0.55 [−0.73, +1.95], WTC11 +4.80 [−0.75, +14.62].
Against the scrambled null the gain excludes zero in four panels (largest:
K562 in-context +6.63 [+2.92, +11.99]; Jurkat +6.34 [+2.17, +17.38]),
establishing that the matched activity block carries element-specific
information in cell types the model never saw — not merely a shift in marginals.

**What we do not claim.** The activity block does not significantly beat
element–TSS distance alone on any panel (B − A: −0.69 to +1.32 normalised AUPRC,
every interval crossing zero). Distance remains a formidable baseline, as it has
been throughout this literature. The provenance effect is a statement about how
features must be supplied, not a claim of a better feature set.

### 2.3 Spearman ρ is not comparable across panels

A model that ranks element–gene pairs can at best recover the ordering carried by
the significance call; variation in |effect size| below that call is measurement
noise. The Spearman ρ of a **perfect significance oracle** against |effect size|
therefore bounds what any such model can reach on that panel. That ceiling is
0.23 (K562 in-context), 0.49 (second K562 screen), 0.79 (GM12878), 0.51
(HCT116), 0.50 (Jurkat) and 0.22 (WTC11) — a 3.6-fold spread driven by hit
prevalence and measurement power, not by model quality (Figure 1c).

Normalised by its ceiling, the model attains 42% in-context and 20–53%
out-of-context: 53% GM12878, 45% Jurkat, 22% second K562 screen, 22% WTC11, 20%
HCT116. In-context performance is not special. Restricting to pairs with ≥80%
power to detect a 25% effect does not rescue raw ρ: enrichment at a 2% budget is
unchanged or slightly higher (WTC11 12.2× on 1,919 of 1,921 pairs; HCT116 5.6× on
391 of 396) and the ceiling shifts by ≤0.03 in five of the six panels. It shifts
most in the second K562 screen, 0.49 → 0.38 on 1,842 of 1,918 pairs — which cuts
the same way, since that is panel composition and measurement power moving the
ceiling, not model quality.

The practical recommendation is narrow and testable: when comparing enhancer–gene
predictors across CRISPRi panels, report enrichment at a stated screening budget
and ρ as a fraction of the oracle ceiling. Raw ρ differences between panels are
uninterpretable.

### 2.4 Ranking in a new cell type needs no labels from it

For the three panels large enough to support an element-disjoint split
(HCT116, second K562 screen, WTC11) we added *n* ∈ {25, 50, 100, 200, 400}
labelled target pairs to the K562 training set (up-weighted 20×), and separately
trained on those *n* pairs alone, evaluating on held-out elements of the same
panel over 20 seeded draws (Figure 3a).

In the second K562 screen and in WTC11, target labels buy nothing. WTC11 stays
flat: 13.9 zero-shot against 13.3–15.0 with labels, a spread that straddles the
zero-shot value in both directions and is small beside a seed-to-seed SD of
7.7–9.3, so no mixed-in budget separates from zero-shot. The second K562 screen
is actively degraded (3.83 → 2.46 at n = 400, SD 0.7–0.8), where the added pairs
pull the model toward a locally idiosyncratic, smaller sample. Models trained on target labels alone reach only 2.3 (K562) and 5.6
(WTC11) against zero-shot 3.8 and 13.9.

HCT116 is the exception and the honest nuance: zero-shot 2.71 rises to 4.41 with
200 mixed-in pairs and 4.97 with 200 target-only pairs. HCT116 is also the panel
where zero-shot transfer is weakest, consistent with it being the most distant
context from K562 among those tested.

The deployment reading is that a screening campaign in a new cell type can be
prioritised before a single pair has been assayed in it, provided the chromatin
tracks for that cell type exist — which, for any cell type worth screening, they
do.

### 2.5 Transferred uncertainty is miscalibrated, and 50 pairs fix it

Point predictions transfer; their error bars do not. A split-conformal interval
calibrated on 2,072 held-out K562 pairs (q₉₀ = 0.066, nominal 90%) covers 89.8%
in-context but 76.5% on GM12878, 85.4% on HCT116, 89.3% on Jurkat, 88.9% on the
second K562 screen and 95.8% on WTC11 (Figure 3b) — under-covering where effects
are larger than K562 taught the model to expect and wasting width where they are
smaller.

Recalibrating the radius on labelled target pairs, with calibration and
evaluation pairs drawn from disjoint element sets and averaged over 50 seeded
draws, restores nominal coverage with very few pairs: at n = 50, 90.5%
(in-context), 90.0% (second K562 screen), 90.3% (HCT116) and 88.8% (WTC11); at
n = 25, 90.5% on Jurkat. GM12878 (n = 68 in total) cannot be split and is
reported uncorrected.

**A negative result worth recording.** Ranking pairs by seed-ensemble dispersion
and abstaining on the least confident does *not* generally reduce error. Risk is
flat in four panels (|Δ| ≤ 0.004 in mean absolute error between full coverage and
40% retention) and *rises* in HCT116, from 0.044 at full coverage to 0.058 at 40%
retention — there the low-dispersion pairs the rule retains are the ones the model
gets most wrong. Risk falls monotonically in exactly one panel, GM12878
(0.064 → 0.025), which is also the smallest: 40% retention leaves 28 pairs, so we
read it as consistent with noise rather than as a working signal. Ensemble
disagreement is not a usable confidence signal on these panels; conformal
recalibration is.

---

## 3. Discussion

The result that matters for practice is that a K562-trained model, given
chromatin features measured in the target cell type, nominates element–gene pairs
2.6–11.6× better than random in cell types it has never seen, with no target
labels and with honest error bars after fifty. The result that matters for the
field is why this was not already the consensus.

Both failure modes are easy to fall into and hard to see. Feature provenance
fails silently: the pipeline runs, the columns are populated, the model scores
every pair, and nothing announces that a WTC11 element has been described by K562
chromatin. Benchmarks that ship cell-type-matched features — as the one used here
does — remove the trap, but only for users who notice the columns are there. We
suggest that benchmark releases state the provenance requirement explicitly and
that papers report a provenance ablation (our conditions B and D) as a standard
control.

The claim is not that the field lacks cross-cell-type models — scE2G predicts
enhancer–gene regulation from single-cell accessibility in cell types it was not
trained on [6] — but that the evaluation convention around them can report a
working model as a broken one. A complementary failure is already documented on
the sequence side, where state-of-the-art models capture promoter determinants
but largely miss the causal effects of distal enhancers [7]; what we describe is
its evaluation-side analogue, and it is cheaper to fix.

The metric failure is subtler because Spearman ρ looks like a dimensionless,
comparable quantity. It is not: its attainable maximum on a CRISPRi panel is set
by how many pairs are true hits and how precisely effects were measured. Two
panels can differ 3.6-fold in ceiling, so a model that is equally good on both
will report ρ values that differ by the same factor and invite a biological
explanation for a measurement artefact. The oracle ceiling is trivial to compute
from data every benchmark already distributes.

Three limitations bound the claims. GM12878 (68 pairs) and Jurkat (75 pairs) are
too small for confident per-panel inference and we treat them as supporting
rather than primary. The activity block never significantly beats distance alone,
so our positive claim concerns deployability and evaluation, not predictive
novelty. And a single benchmark, however carefully assembled, is a single
benchmark: the provenance and ceiling effects are mechanistic and should recur
elsewhere, but we have not shown that they do.

What follows is a concrete protocol rather than a model: supply features measured
in the deployment context; report enrichment at a budget and ceiling-normalised
ρ; run a provenance ablation; keep splits leakage-safe with a halo; and spend
fifty assays on conformal recalibration before trusting an interval.

---

## 4. Methods

**Data.** `EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz` and
`EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz`, fetched at
run time from `EngreitzLab/CRISPR_comparison`. Pairs are kept where
`ValidConnection == TRUE` and `EffectSize` is non-missing. `Significant` (adjusted
p < 0.05) defines hits.

**Features.** `log_dist` = log₁₀(|distanceToTSS| + 1); activity block =
`H3K27ac_peak_overlap`, `H3K27ac.RPM`, `H3K27ac.percentile`,
`H3K27ac.RPM.expandedRegion`, `H3K27ac.expandedRegion.percentile`, `DHS.RPM`,
`DHS.percentile`, `CTCF_peak_overlap`, `CTCF.RPM`, `H3K27me3_peak_overlap`,
`H3K27me3.RPM`, `H3K4me1_peak_overlap`, `H3K4me1.RPM`. All are measured in the
cell type of the pair.

**Splits.** Chromosomes are moved to the test side largest-first until ≥15% of
pairs are held out (chr19), then training elements within 25 kb of any test
element are moved to the test side iteratively until
`src.utils.leakage.check_halo_overlap` reports no violation.

**Model.** LightGBM regression on |effect size|: 300 trees, learning rate 0.05,
31 leaves, `min_child_samples` 40; five seeds, predictions averaged. For
conformal experiments the same configuration regresses the signed effect.

**Provenance conditions.** *Scrambled*: the panel's activity rows are permuted
with a fixed seed. *Stale*: each evaluation pair receives the activity vector of
the K562 training element with the nearest `log_dist`, preserving the training
cell type's marginals and distance–activity coupling while carrying no
information about the evaluation element.

**Metrics.** Enrichment at budget *b* = precision among the top ⌈*b*·n⌉ ranked
pairs divided by the panel hit rate (floor of 10 ranked pairs). Normalised AUPRC
= average precision divided by the hit rate. Oracle ceiling = Spearman ρ between
the binary significance indicator and |effect size| on the same panel.

**Uncertainty.** Split conformal [8,9] at α = 0.10 on 25% of the training split
(2,072 pairs), using `src.evaluation.conformal.conformal_quantile`
(rank ⌈(n+1)(1−α)⌉). Local recalibration draws calibration pairs by element until
*n* pairs are reached, evaluating on the remaining elements; 50 seeded repeats.
Local recalibration is the simplest response to the shift; weighted conformal
methods that reweight calibration scores by a covariate-shift likelihood ratio
[10] are an alternative we do not pursue, because the shift between these panels
is in the response as much as in the covariates. Selective prediction [11] ranks
by across-seed standard deviation.

**Power restriction.** As a robustness check the matched condition is re-scored
on the subset with `PowerAtEffectSize25` ≥ 0.8, reported per panel under
`powered_subset` in `results/exp1_provenance_ceiling.json` (panels with fewer
than 20 powered pairs, or only one significance class among them, are skipped).

**Inference.** Paired bootstrap over 2,000 resamples of *elements* (not pairs),
reporting the median and the 2.5/97.5 percentiles of the difference.

---

## 5. Data and code availability

Everything in this manuscript is reproduced from a clean clone by:

```bash
pip install -r requirements.txt
python scripts/exp1_provenance_and_ceiling.py
python scripts/exp2_zeroshot_vs_fewshot.py
python scripts/exp3_conformal_under_shift.py
python scripts/make_figures.py
```

The two benchmark tables are downloaded automatically into `data/raw/`. Results
are written as JSON to `results/` and figures as PNG and PDF. Unit tests
(`pytest tests`) cover the leakage checks, split contracts, schemas and metrics;
`scripts/demo_synthetic.py` runs the full pipeline on synthetic data in ~20 s.

## 6. Figures

- **Figure 1** `results/fig1_metric_decides_conclusion.pdf` — one model, one set
  of panels, three summary statistics, three conclusions.
- **Figure 2** `results/fig2_provenance_forest.pdf` — paired-bootstrap effect of
  feature provenance, per panel.
- **Figure 3** `results/fig3_deployment_protocol.pdf` — labelled pairs needed for
  ranking (none) and for calibrated intervals (~50).

## 7. References

1. Fulco CP, Nasser J, Jones TR, Munson G, Bergman DT, Subramanian V, et al.
   Activity-by-contact model of enhancer–promoter regulation from thousands of
   CRISPR perturbations. *Nat Genet.* 2019;51(12):1664–1669.
   doi:10.1038/s41588-019-0538-0
2. Gasperini M, Hill AJ, McFaline-Figueroa JL, Martin B, Kim S, Zhang MD, et al.
   A genome-wide framework for mapping gene regulation via cellular genetic
   screens. *Cell.* 2019;176(1–2):377–390.e19. doi:10.1016/j.cell.2018.11.029
3. Schraivogel D, Gschwind AR, Milbank JH, Leonce DR, Jakob P, Mathur L, et al.
   Targeted Perturb-seq enables genome-scale genetic screens in single cells.
   *Nat Methods.* 2020;17(6):629–635. doi:10.1038/s41592-020-0837-5
4. Nasser J, Bergman DT, Fulco CP, Guckelberger P, Doughty BR, Patwardhan TA,
   et al. Genome-wide enhancer maps link risk variants to disease genes.
   *Nature.* 2021;593(7858):238–243. doi:10.1038/s41586-021-03446-x
5. Gschwind AR, Mualim KS, Karbalayghareh A, Sheth MU, Dey KK, Jagoda E, et al.
   An encyclopedia of human enhancer–gene regulatory interactions. *Nature.*
   2026;657(8130):179–190. doi:10.1038/s41586-026-10781-4
   *(Source of the EPCrisprBenchmark tables used here; the benchmarking code is
   distributed as `EngreitzLab/CRISPR_comparison`.)*
6. Sheth MU, Qiu W-L, Ma XR, Gschwind AR, Jagoda E, Tan AS, et al. Mapping
   enhancer–gene regulatory interactions from single-cell data. *Nat Genet.*
   2026;58(8):1941–1952. doi:10.1038/s41588-026-02695-8
7. Karollus A, Mauermeier T, Gagneur J. Current sequence-based models capture
   gene expression determinants in promoters but mostly ignore distal enhancers.
   *Genome Biol.* 2023;24(1):56. doi:10.1186/s13059-023-02899-9
8. Vovk V, Gammerman A, Shafer G. *Algorithmic Learning in a Random World.*
   New York: Springer; 2005.
9. Lei J, G'Sell M, Rinaldo A, Tibshirani RJ, Wasserman L. Distribution-free
   predictive inference for regression. *J Am Stat Assoc.*
   2018;113(523):1094–1111. doi:10.1080/01621459.2017.1307116
10. Tibshirani RJ, Barber RF, Candès EJ, Ramdas A. Conformal prediction under
    covariate shift. In: *Advances in Neural Information Processing Systems 32*
    (NeurIPS 2019). p. 2530–2540.
11. Geifman Y, El-Yaniv R. Selective classification for deep neural networks.
    In: *Advances in Neural Information Processing Systems 30* (NIPS 2017).
    p. 4878–4887.
