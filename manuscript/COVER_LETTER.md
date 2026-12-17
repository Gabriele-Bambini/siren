# Cover letter — Genome Biology

> **Before sending, fill the three bracketed placeholders below.** The
> corresponding-author email is deliberately left blank rather than filled in
> from the git configuration: this file is committed to a public repository.

---

[DATE]

To the Editors
*Genome Biology*

**Submission:** "Feature provenance and the choice of summary statistic, not
cell-type biology, create the apparent specificity wall in CRISPRi enhancer–gene
prediction"

**Article type:** Method

Dear Editors,

Please consider the enclosed manuscript for publication in *Genome Biology*.

Cross-cell-type prediction of enhancer–gene regulatory effects is widely
described as failing: a model trained in one cell type is reported to lose
nearly all of its ranking ability in another. We show that this conclusion is
largely manufactured by two choices made at evaluation time, and that correcting
them turns the same model, on the same benchmark, into a usable screening
prioritiser.

The first is **feature provenance**. Scoring a pair with chromatin activity
measured in the *training* cell type rather than in the pair's own cell type
reproduces exactly the near-zero rank correlations usually read as transfer
failure (HCT116 ρ = −0.008, WTC11 ρ = +0.033). With the cell-type-matched
features that the benchmark already ships, the same K562-trained model reaches
2.6–11.6-fold enrichment at a 2% screening budget in every unseen panel, with no
target labels. The second is **the summary statistic**. Whole-panel Spearman ρ on
|effect size| is bounded by what a perfect significance oracle attains on that
panel, and that ceiling ranges from 0.22 to 0.79 across these five panels.
Expressed as a fraction of its own ceiling, out-of-context ranking quality
(20–53%) is comparable to in-context (42%): raw ρ is simply not comparable
between cell types, and comparing it invites a biological explanation for a
measurement artefact.

We then quantify what entering a new cell type actually costs. Ranking costs
nothing — in two of the three panels large enough to test, up to 400 labelled
target pairs buy no improvement over the zero-shot model that survives seed
noise, and in one of the two they make it worse. Calibrated uncertainty costs about
fifty pairs: a split-conformal 90% interval calibrated on K562 covers 76.5–95.8%
on new panels, and recalibrating on 50 element-disjoint target pairs restores
88.8–90.5% everywhere it can be measured.

**Why *Genome Biology*.** The complementary failure is already documented in
your pages: Karollus, Mauermeier and Gagneur (*Genome Biol* 2023;24:56) showed
that state-of-the-art sequence models capture promoter determinants but largely
miss the causal effects of distal enhancers. What we report is the
evaluation-side analogue of that result — and, unlike the modelling gap, it is
fixable today, with no new data and no new architecture. The readership that
builds, benchmarks and consumes enhancer–gene predictors is the readership that
needs this, and the deliverable is a protocol plus a dependency-light package
rather than a claim about one model.

**Three things we want to state plainly rather than have a referee find.**

1. This manuscript corrects our own earlier analysis of these data. That
   analysis reported the "specificity wall" we now dismantle; it was never
   published, never peer-reviewed and carries no DOI — it existed only as a
   commit in the project repository, which still contains it, labelled as
   superseded, for provenance. Nothing in the published record requires
   correction.
2. **The chromatin-activity block does not significantly outperform element–TSS
   distance alone on these panels.** Every paired-bootstrap interval for that
   comparison crosses zero, and we report this prominently rather than in a
   supplement. Our positive claim concerns deployability and evaluation
   practice, not predictive novelty. A reader who concludes "then use distance
   plus matched activity, and stop building bigger models for this task" has
   read us correctly.
3. We report a clear negative result on uncertainty: ranking pairs by
   seed-ensemble dispersion and abstaining on the least confident does *not*
   generally reduce error — risk is flat in four panels and rises in HCT116, and
   the one panel where it falls is the smallest, where 40% retention leaves 28
   pairs and we decline to read it as signal. Ensemble
   disagreement is not a usable confidence signal here; conformal recalibration
   is.

We also note two limits on scope. GM12878 (68 pairs) and Jurkat (75 pairs) are
too small for confident per-panel inference and are treated as supporting rather
than primary. And a single benchmark is a single benchmark: the provenance and
ceiling effects are mechanistic and should recur elsewhere, but we have not
shown that they do.

**Reproducibility.** Every number and figure in the manuscript regenerates from
a clean clone with four commands; the two benchmark tables are fetched
automatically. The repository carries unit tests for the leakage checks, split
contracts and metrics, runs them in continuous integration on Python 3.9 and
3.13, and includes a ~20-second synthetic end-to-end check that needs no
network.

This manuscript is original, is not under consideration elsewhere, and has not
been published in whole or in part. There are no competing interests to
declare. I am the sole author.

For referees, the relevant expertise is CRISPRi enhancer–gene benchmarking,
cross-context evaluation of genomic predictors, and distribution-free
uncertainty quantification. I have not suggested specific individuals; please
let me know if you would like me to.

Thank you for your consideration.

Yours sincerely,

Gabriele Bambini
Università Commerciale Luigi Bocconi, Milan, Italy
[CORRESPONDING EMAIL]
