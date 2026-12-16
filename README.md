# SIREN

[![CI](https://github.com/Gabriele-Bambini/siren/actions/workflows/ci.yml/badge.svg)](https://github.com/Gabriele-Bambini/siren/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code and results for a leakage-safe benchmark of CRISPRi enhancer-gene effect prediction on EPCrisprBenchmark K562 (10,356 valid pairs).

## Summary of findings

- **Simple calibrated baseline**: a LightGBM regressor trained on element-TSS distance and K562 ATAC features with split-conformal intervals achieves precision@2% = 0.40 (15.6x enrichment) on held-out chromosomes in-context and 0.605 on the K562 held-out panel, with empirical coverage close to the 90% nominal target.
- **Cross-context transfer collapse**: cross-cell-type transfer drops to Spearman rho <= 0.04 and cross-screen transfer (Gasperini to EPCrisprBenchmark) drops to ratio 0.038, while conformal coverage remains calibrated.
- **Enformer ISD counterfactuals**: a pre-registered evaluation of Enformer in-silico deletion deltas yields delta-rho = -0.275 after correcting a base-rate artifact in sign agreement.
- **Alternative formulations**: learning-to-rank, two-stage classification-regression, uncertainty-penalized re-ranking, and hyperparameter search do not improve over the baseline.

![Cross-context transfer matrix of Spearman rho on |CRISPRi effect|](results/fig_transfer_matrix.png)

## Structure

- `src/`: data harmonization, leakage-safe chromosome splits with halo deconfliction, baseline and graph models, Enformer ISD interface, conformal calibration, and metrics.
- `scripts/`: experiment scripts (`hpc_*.py`) and a self-contained synthetic smoke test (`demo_synthetic.py`).
- `tests/`: unit tests for leakage checks, split contracts, schemas, and metrics.
- `results/`: summary JSONs and figures.

## Usage

```bash
pip install -r requirements.txt
pytest tests
python scripts/demo_synthetic.py
```

The `scripts/hpc_*.py` scripts expect processed benchmark and ENCODE tables under `data/raw/` (adjust the `REPO` path at the top of each script as needed).

## Citation

If you use this code, please cite the metadata in [`CITATION.cff`](CITATION.cff).

## License

MIT (`LICENSE`). Benchmark tables remain under their original licenses; ENCODE tracks are public domain.
