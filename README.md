# SIREN

[![CI](https://github.com/Gabriele-Bambini/siren/actions/workflows/ci.yml/badge.svg)](https://github.com/Gabriele-Bambini/siren/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Leakage-safe evaluation of CRISPRi enhancer–gene effect prediction on the
EPCrisprBenchmark panels, and a protocol for deciding whether a predictor
transfers to a cell type it was never trained on.

## Headline

Cross-cell-type transfer of enhancer–gene prediction does **not** collapse. What
collapses is a particular way of measuring it. Two correctable choices — scoring
pairs with chromatin features measured in the *training* cell type, and
summarising performance with a whole-panel rank correlation — manufacture an
apparent "specificity wall". Fix both and a K562-trained gradient-boosting model
prioritises 2.6–11.6× better than random at a 2% screening budget in four unseen
cell types, with no labels from them.

| | |
|---|---|
| **Provenance** | Stale (training-cell-type) activity features reproduce the collapse: HCT116 ρ = −0.008, WTC11 ρ = 0.033. Context-matched features recover ρ = 0.105 and 0.047 and up to +4.97 normalised AUPRC (95% CI +1.51, +14.47 on Jurkat). |
| **Metric** | A perfect significance oracle reaches only ρ = 0.22–0.79 depending on the panel. As a fraction of that ceiling, out-of-context ranking (20–53%) matches in-context (42%). |
| **Cost of a new cell type** | Zero labelled pairs for ranking (up to 400 target labels never beat zero-shot in 2 of 3 panels); ~50 for calibrated 90% intervals (coverage 0.765–0.958 → 0.888–0.905). |

![One model, three summary statistics, three conclusions](results/fig1_metric_decides_conclusion.png)

## Reproduce

```bash
pip install -r requirements.txt
pytest tests
python scripts/exp1_provenance_and_ceiling.py
python scripts/exp2_zeroshot_vs_fewshot.py
python scripts/exp3_conformal_under_shift.py
python scripts/make_figures.py
```

The two benchmark tables are fetched automatically into `data/raw/` from
`EngreitzLab/CRISPR_comparison` (Gschwind et al., *Nature* 2026;657:179-190,
[doi:10.1038/s41586-026-10781-4](https://doi.org/10.1038/s41586-026-10781-4));
nothing else needs downloading. Each script
writes a JSON to `results/` and `make_figures.py` renders the three figures as
PNG and PDF. `python scripts/demo_synthetic.py` exercises the whole pipeline on
synthetic data in ~20 s with no network access.

## Experiments

| script | question | output |
|---|---|---|
| `exp1_provenance_and_ceiling.py` | Does transfer fail because of biology, feature provenance, or the statistic? | `results/exp1_provenance_ceiling.json` |
| `exp2_zeroshot_vs_fewshot.py` | How many labelled pairs does a new cell type cost for ranking? | `results/exp2_zeroshot_vs_fewshot.json` |
| `exp3_conformal_under_shift.py` | Do transferred prediction intervals still cover? | `results/exp3_conformal_under_shift.json` |
| `make_figures.py` | Publication figures 1–3 | `results/fig{1,2,3}_*.{png,pdf}` |

## Structure

- `src/benchmark/`: self-downloading loader, feature blocks, leakage-safe split,
  and the evaluation primitives (budget enrichment, normalised AUPRC, oracle
  ceiling) that replace raw ρ / AP as headline numbers.
- `src/`: data harmonization, splits with halo deconfliction, baseline and graph
  models, Enformer ISD interface, conformal calibration, metrics, prioritization.
- `scripts/exp*.py`, `scripts/make_figures.py`: the current analysis.
- `scripts/hpc_*.py`: the earlier HPC analysis (see *Superseded* below). These
  expect processed tables under `data/raw/` and a `REPO` path edited at the top.
- `tests/`: unit tests for leakage checks, split contracts, schemas, metrics.
- `manuscript/MANUSCRIPT.md`: the write-up, with every number traced to a result
  file.

## Superseded

An earlier version of this repository reported a "specificity wall": within-cell-type
ρ = 0.18 against ρ = 0.014 (HCT116) and ρ = 0.040 (WTC11) across cell types
(`results/fig_transfer_matrix.png`, `scripts/hpc_w7_multids.py`). That analysis
scored every cell type with **K562** ENCODE ATAC peaks and summarised with raw
whole-panel ρ. `exp1_provenance_and_ceiling.py` reproduces those values as its
stale-provenance control and shows what the matched-provenance scoring gives
instead. The older result files are kept for provenance, not as current claims.

Two conclusions from that earlier work still stand and are unaffected: the
pre-registered Enformer in-silico-deletion evaluation found no benefit
(Δρ = −0.275), and apparent sign concordance of 0.70 sat below the 0.967
majority-class baseline — a base-rate trap worth keeping in any evaluation suite
(`results/fig3_baserate_trap.png`).

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT (`LICENSE`). Benchmark tables remain under their original licenses; ENCODE
tracks are public domain.
