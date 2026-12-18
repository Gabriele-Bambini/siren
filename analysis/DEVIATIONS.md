# Deviations and clarifications from `PREREGISTRATION.md`

Frozen specification: commit `a7c90bd`. Entries below were decided **before the full run** and
before any benchmark outcome (per-chromosome, per-dataset or per-cell-type result) was read,
unless an entry says otherwise. The only data-dependent inputs used were row counts, column
names, cluster sizes and distance/label dtypes.

## Pre-run clarifications (no change to scenarios, scores, labels or decision rules)

1. **De-duplication** is done within cell type, key = (element, gene, `CellType`). The
   specification said "(element, gene) pairs"; the held-out file pools five cell types, and
   collapsing across them would delete legitimate pairs.
2. **`ValidConnection`** is matched case-insensitively (`"True"` in the files). All rows in both
   files are valid, so nothing is removed.
3. **E2.** Test sets are random 25% parts and differ across replicates, so the cluster bootstrap
   of `FDR_hat` (section 4) does not apply. E2 reports `FDR_hat` with the SD of the FDP across
   replicates, its 2.5-97.5 percentile range and the SE of the mean (which understates
   uncertainty because replicates reuse the same data). The decision rule uses the point
   estimate, as specified.
4. **Cluster bootstrap CIs** for `FDR_hat` are computed at `alpha = 0.10` only (E3, E4, S2);
   other `alpha` values are point estimates.
5. **S1 degenerate splits.** Cluster sizes show that several target cell types have very few
   clusters (HCT116: 5 clusters, largest 65% of pairs; GM12878 and Jurkat are worse and are
   not eligible). A 50/50 split by cluster can therefore leave one half empty. S1 replicates
   with an empty test half or no calibration null are skipped; the number of valid
   replicates is reported. The rule is not changed for any other scenario.
6. **Caveat for E4 on HCT116.** With 5 clusters the cluster bootstrap CI is very wide and
   lumpy. The violation rule (lower CI bound > 0.10) is therefore conservative there; this is
   stated in the report and the rule is left as specified.
7. **S2 halo.** The 25 kb halo rule is also applied relative to the held-out dataset's elements
   (the dataset shares loci with other datasets), consistent with the rule that every
   scenario with a held-out locus removes neighbouring training elements.
8. **Eligibility** is computed from counts of `Regulated` positives by the script itself and
   written to `results.json` before any scenario runs.

## Process disclosure

* A smoke run on the real data with `--reps 4 --boot 3 --boot_e1 4` was executed twice, only to
  find crashes. Its output went to a scratch directory and was **not read**. Two bugs of
  plumbing were fixed: scalar conversion of one-element arrays under NumPy 2, and the guard
  for empty S1 halves (item 5).
* Unit tests (`tests/test_conformal_selection.py`, `tests/test_halo_keep.py`) use synthetic data only.
  In `tests/test_conformal_selection.py` an initial power threshold (0.2 at 500 calibration nulls) failed;
  the cause is the resolution limit of conformal p-values (minimum p = 1/(n0+1)), checked
  analytically and by simulation, and the tests were rewritten to assert that property.

## Observation made after the freeze (descriptive, not a test)

* The 1,918 pairs of the K562 rows in the held-out file match the size of the "K562 held-out
  panel" quoted in the v1 README; the v1 figure labels it "held-out chroms". The held-out file
  holds different screens, not left-out chromosomes. Whether the v1 panel is that file is
  checked in the final report, not assumed.

## Post-run notes (after reading the results; no rule was changed)

* **Mechanical outcome vs. substance.** All four confirmatory decision rules are met on the
  pre-specified criteria (E1 ratio 1.20; E2 and E3 FDR_hat <= 0.10; E4 no violation). They are
  met largely because the procedure rarely selects anything at alpha = 0.10 (empty selections
  in 65-100% of replicates for most scenarios, power 0-6% in E2, median power 0.00-0.03 in E3).
  `FDP = 0` for an empty selection, so the FDR criterion is trivially satisfied by silence.
  The report therefore always prints power and the empty fraction next to FDR.
* **Violations that the rules do not capture.** E3: `S_act` on chr6 has FDR_hat 0.383
  (listed in the rule table, but the median rule passes). S2 (secondary): leaving out
  Gasperini2019 gives FDR_hat 0.239 (`S_dist`, CI 0.179-0.297) and 0.300 (`S_act`, CI 0.239-0.356).
  S1: recalibration with target nulls does not restore control in HCT116 (5 clusters).
* **v1 panel identity.** The K562 rows of the held-out file have n = 1,918 and a `Significant`
  prevalence of 0.0892, identical to the "K562 held-out panel" in the v1 results
  (`diag_w7b.json`: n = 1918, prev = 0.0892). The panel is a set of different screens, not
  left-out chromosomes, and the v1 figure label "held-out chroms" is wrong.
* **Label difference.** `Regulated` prevalence is 4.5% in K562 training; among `Significant`
  pairs the fraction with negative effect is 0.863 (training) but 0.429 in WTC11 and 0.387 in
  K562_DC_TAP, so the "all negative" constant predictor is not a stable baseline across screens.
