# SIREN

[![CI](https://github.com/Gabriele-Bambini/siren/actions/workflows/ci.yml/badge.svg)](https://github.com/Gabriele-Bambini/siren/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A pre-specified audit of evaluation practice, and of conformal hit calling, on the public
EPCrisprBenchmark CRISPRi enhancer-gene data (10,356 K562 pairs for training and
leave-one-chromosome-out validation; 4,378 held-out pairs from five cell types).

**Status: preprint draft, not peer reviewed.** The manuscript is
[`paper/manuscript.md`](paper/manuscript.md) (PDF: [`paper/manuscript.pdf`](paper/manuscript.pdf)).
The analysis plan was committed before the outcomes were read:
[`analysis/PREREGISTRATION.md`](analysis/PREREGISTRATION.md) (commit `a7c90bd`), with every
deviation logged in [`analysis/DEVIATIONS.md`](analysis/DEVIATIONS.md).

## What the data support

All numbers come from [`results/audit_guarantee/results.json`](results/audit_guarantee/results.json)
(machine-generated report: [`REPORT.md`](results/audit_guarantee/REPORT.md)).

**Positive findings**

- **Activity features add to distance.** Under leave-one-chromosome-out validation, average
  precision (AP) rises from 0.404 (distance only) to 0.518 (LightGBM on distance plus chromatin
  features): difference 0.113, cluster-bootstrap 95% CI [0.058, 0.178], positive on 8 of 8
  chromosomes. This agrees in direction with published supervised models; it is not a new claim.
- **Top-2% enrichment is capped by prevalence.** chr19 ranks first of 8 chromosomes on raw
  enrichment (21.7x) and seventh after dividing by the ceiling min(1/f, 1/prevalence) = 50 (0.43).
- **Resampling pairs understates uncertainty.** Resampling connected element-gene clusters
  instead of pairs widens the 95% interval of the AP difference by a factor of 1.20.
- **The majority class is not stable across screens.** The fraction of negative effects among
  significant pairs is 0.863 in the K562 training file but 0.387 and 0.429 in two DC-TAP screens.

**Mixed or negative findings, reported as such**

- **Conformal selection (Benjamini-Hochberg on conformal p-values) is valid but nearly silent.**
  All three pre-specified FDR rules were met at a nominal 0.10, but mainly because it rarely
  selects anything: power is 1.3% (distance) and 6.1% (activity) under random splits, and 88% and
  65% of replicates select nothing.
- **The guarantee does not survive a change of screen.** Holding out the Gasperini2019 screen gives
  a realized FDR of 0.239 (distance) and 0.300 (activity) at a nominal 0.10. One chromosome (chr6,
  activity score) reached 0.383 under chromosome shift, with a wide interval.

## Corrections to the first release (v1.0)

The first release of this repository made claims that are withdrawn or qualified. Details and
numbers are in Section 3.7 of the manuscript.

| Earlier claim | Status |
|---|---|
| "Pre-registered" evaluations | Withdrawn. The thresholds existed only as code comments in a single-commit repository. The first real pre-specification is `analysis/PREREGISTRATION.md`. |
| Distance + ATAC baseline, precision@2% = 0.40 (15.6x) on held-out chromosomes and 0.605 on the "K562 held-out panel" | The distance score alone reached 0.422 and 0.605 on the same files (`results/diag_w7b.json`). Paired AP differences against distance were +0.021 [-0.043, 0.078] and -0.005 [-0.044, 0.031]: no detectable gain. The "K562 panel" is the set of K562 rows of the benchmark's held-out file (different screens), not left-out chromosomes. |
| "Conformal coverage remains calibrated" under transfer | No committed output supports it. Withdrawn. |
| Cross-context transfer collapse (rho <= 0.04, ratio 0.038) | The matrix is built from values typed into a figure script. Not reproducible from the repository. Do not cite. |
| Enformer ISD delta-rho = -0.275 | Outside its own reported interval [-0.21, +0.13]; per-pair data are not in the repository; the evaluation used a 300-pair subset with roughly half positives. Withdrawn until re-run. |
| "Alternative formulations do not improve" | Three robustness files have no generating script; one reports AUROC below chance. Do not cite. |

The v1 result files are kept for transparency and are marked in
[`results/README.md`](results/README.md).

## Structure

- `analysis/`: the specification (`PREREGISTRATION.md`), deviation log (`DEVIATIONS.md`), the
  pipeline (`run_audit_guarantee.py`), report generator (`make_report.py`) and descriptive
  statistics (`descriptive_stats.py`).
- `paper/`: manuscript template (`manuscript.template.md`), builder that fills every number from
  the results files (`build.py`), figure script (`make_figures.py`), rendered manuscript.
- `src/evaluation/conformal_selection.py`: conformal p-values, Benjamini-Hochberg selection, FDP
  and power.
- `src/`, `scripts/`: the v1 code (data harmonization, halo split, baseline and graph models,
  Enformer interface, `hpc_*.py` experiment scripts). Kept for transparency; see the table above.
- `tests/`: unit tests, including synthetic validation of the conformal procedure (FDR close to
  theory under exchangeability, loss of control under a shifted calibration set, resolution limit).
- `results/`: `audit_guarantee/` holds the current results; the other files are v1 outputs.

## Usage

```bash
pip install -r requirements.txt
pytest tests
python scripts/demo_synthetic.py
```

Reproducing the audit requires the two benchmark files from
[`EngreitzLab/CRISPR_comparison`](https://github.com/EngreitzLab/CRISPR_comparison) at commit
`f28cc07ec250f4261e6ce135f9779e6fd250c3cd`, under `resources/crispr_data/`:

| File | sha256 |
|---|---|
| `EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz` | `9eddfe18f6797ba33db8ba7e75378cc6af6b79cbb83f62d470c6e0cefed79405` |
| `EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz` | `7783534a5ecd0a3b4bccb1923d60c0507536afb81dc0c886392667df4e5ffd38` |

```bash
python analysis/run_audit_guarantee.py --data <crispr_data dir> --out results/audit_guarantee
python analysis/make_report.py results/audit_guarantee
python analysis/descriptive_stats.py <crispr_data dir> results/audit_guarantee/cluster_stats.json
python paper/make_figures.py
python paper/build.py
```

The full run took about 13 minutes on a 4-core machine with the default 200 replicates.

## Limits

One benchmark; eight chromosomes were eligible for leave-one-chromosome-out validation and chr19
holds 28% of their pairs; HCT116 has 5 element-gene clusters and WTC11 15 positives; fixed
hyper-parameters and a single model class. The Enformer evaluation was not repeated.

## Citation

If you use this code, please cite the metadata in [`CITATION.cff`](CITATION.cff).

## License

MIT (`LICENSE`). Benchmark tables remain under their original licenses.
