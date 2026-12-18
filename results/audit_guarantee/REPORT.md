# Audit and FDR-guarantee results (mechanical report)

Specification frozen at `a7c90bd`; R=200 replicates, B=1000 bootstrap draws. Label: `Regulated`. Nothing below was tuned.

## Decision rules (as fixed before the run)

| rule | S_dist | S_act |
|---|---|---|
| E1 cluster/pair CI-width ratio for dAP >= 1.10 | 1.20 -> True | (same quantity) |
| E2 FDR_hat <= 0.10 | True | True |
| E3 median FDR_hat over chromosomes <= 0.10 | 0.001 -> True | 0.014 -> True |
| E3 chromosomes above 0.10 | [] | ['chr6'] |
| E4 violations (CI lower bound > 0.10) | 0 of 3 | 0 of 3 |

**How to read the guarantee rules.** FDP is 0 when nothing is selected, so `FDR_hat <= alpha` is met trivially by a procedure that stays silent. Always read FDR together with power and the fraction of empty selections below.

## E1 / S3: does activity add to distance? (LOCO, pooled over eligible chromosomes)

AP(S_dist)=0.404, AP(S_act)=0.518, dAP=0.113; 95% CI pair bootstrap [0.062, 0.162] (width 0.100), cluster bootstrap [0.058, 0.178] (width 0.120); width ratio 1.20. Chromosomes with dAP>0: 1.00.

## D1: per-chromosome LOCO metrics

| chr | n | prevalence | AUROC dist | AUROC act | AP dist | AP act | P@2% dist | enrichment | ceiling | enrich/ceiling |
|---|---|---|---|---|---|---|---|---|---|---|
| chr1 | 826 | 0.050 | 0.927 | 0.918 | 0.632 | 0.679 | 0.882 | 17.8 | 20.1 | 0.88 |
| chr11 | 1401 | 0.047 | 0.921 | 0.963 | 0.448 | 0.619 | 0.517 | 11.0 | 21.2 | 0.52 |
| chr12 | 595 | 0.034 | 0.879 | 0.930 | 0.516 | 0.621 | 0.667 | 19.8 | 29.8 | 0.67 |
| chr19 | 2260 | 0.019 | 0.843 | 0.886 | 0.407 | 0.453 | 0.413 | 21.7 | 50.0 | 0.43 |
| chr3 | 802 | 0.025 | 0.920 | 0.893 | 0.260 | 0.420 | 0.294 | 11.8 | 40.1 | 0.29 |
| chr6 | 508 | 0.045 | 0.913 | 0.956 | 0.353 | 0.480 | 0.455 | 10.0 | 22.1 | 0.45 |
| chr8 | 793 | 0.038 | 0.752 | 0.915 | 0.292 | 0.511 | 0.438 | 11.6 | 26.4 | 0.44 |
| chrX | 965 | 0.038 | 0.927 | 0.949 | 0.510 | 0.700 | 0.550 | 14.3 | 26.1 | 0.55 |

## E2: exchangeable random splits

| score | alpha | FDR_hat | SD of FDP | power | mean selected | empty | FDR given non-empty |
|---|---|---|---|---|---|---|---|
| dist | 0.05 | 0.000 | 0.000 | 0.000 | 0.0 | 1.00 | NA |
| dist | 0.10 | 0.034 | 0.097 | 0.013 | 2.2 | 0.88 | 0.273 |
| dist | 0.20 | 0.153 | 0.163 | 0.080 | 14.8 | 0.47 | 0.292 |
| act | 0.05 | 0.013 | 0.053 | 0.010 | 1.5 | 0.94 | 0.211 |
| act | 0.10 | 0.070 | 0.118 | 0.061 | 9.6 | 0.65 | 0.201 |
| act | 0.20 | 0.187 | 0.146 | 0.209 | 36.3 | 0.21 | 0.238 |

## E3: chromosome shift

| held-out chr | n | pos | score | FDR_hat @0.10 [95% cluster CI] | power | mean selected | empty |
|---|---|---|---|---|---|---|---|
| chr1 | 826 | 41 | dist | 0.069 [0.000, 0.219] | 0.163 | 7.4 | 0.33 |
| chr1 | 826 | 41 | act | 0.044 [0.000, 0.153] | 0.136 | 6.2 | 0.34 |
| chr11 | 1401 | 66 | dist | 0.000 [0.000, 0.002] | 0.000 | 0.0 | 1.00 |
| chr11 | 1401 | 66 | act | 0.018 [0.000, 0.089] | 0.013 | 1.0 | 0.90 |
| chr12 | 595 | 20 | dist | 0.000 [0.000, 0.260] | 0.000 | 0.0 | 1.00 |
| chr12 | 595 | 20 | act | 0.010 [0.000, 0.084] | 0.077 | 1.6 | 0.65 |
| chr19 | 2260 | 43 | dist | 0.023 [0.000, 0.079] | 0.016 | 1.0 | 0.92 |
| chr19 | 2260 | 43 | act | 0.084 [0.005, 0.150] | 0.053 | 3.5 | 0.75 |
| chr3 | 802 | 20 | dist | 0.000 [0.000, 0.211] | 0.000 | 0.0 | 1.00 |
| chr3 | 802 | 20 | act | 0.002 [0.000, 0.535] | 0.001 | 0.0 | 0.99 |
| chr6 | 508 | 23 | dist | 0.029 [0.000, 0.747] | 0.003 | 0.1 | 0.94 |
| chr6 | 508 | 23 | act | 0.383 [0.000, 0.572] | 0.161 | 8.0 | 0.26 |
| chr8 | 793 | 30 | dist | 0.000 [0.000, 0.000] | 0.000 | 0.0 | 1.00 |
| chr8 | 793 | 30 | act | 0.002 [0.000, 0.037] | 0.002 | 0.1 | 0.98 |
| chrX | 965 | 37 | dist | 0.001 [0.000, 0.629] | 0.001 | 0.0 | 0.99 |
| chrX | 965 | 37 | act | 0.004 [0.000, 0.245] | 0.015 | 0.6 | 0.89 |

## E4: cell-type shift (K562 fit/calibration)

| target | n | pos | score | FDR_hat @0.10 [95% cluster CI] | power | mean selected | empty |
|---|---|---|---|---|---|---|---|
| HCT116 | 396 | 34 | dist | 0.030 [0.000, 0.077] | 0.018 | 0.7 | 0.80 |
| HCT116 | 396 | 34 | act | 0.118 [0.001, 0.455] | 0.020 | 1.0 | 0.65 |
| K562 | 1918 | 118 | dist | 0.000 [0.000, 0.024] | 0.000 | 0.0 | 1.00 |
| K562 | 1918 | 118 | act | 0.008 [0.001, 0.032] | 0.031 | 3.9 | 0.75 |
| WTC11 | 1921 | 15 | dist | 0.004 [0.000, 0.144] | 0.003 | 0.1 | 0.99 |
| WTC11 | 1921 | 15 | act | 0.000 [0.000, 0.002] | 0.000 | 0.0 | 1.00 |

## S1: recalibration with target nulls (alpha 0.10)

| target | score | FDR_hat | power | valid replicates |
|---|---|---|---|---|
| HCT116 | dist | 0.373 | 0.120 | 159 |
| HCT116 | act | 0.187 | 0.238 | 159 |
| K562 | dist | 0.005 | 0.002 | 200 |
| K562 | act | 0.061 | 0.154 | 200 |
| WTC11 | dist | 0.124 | 0.121 | 200 |
| WTC11 | act | 0.069 | 0.086 | 200 |

## S2: leave-one-dataset-out within K562

| held-out dataset | n | pos | score | FDR_hat @0.10 [95% cluster CI] | power | mean selected | empty |
|---|---|---|---|---|---|---|---|
| Gasperini2019 | 5299 | 360 | dist | 0.239 [0.179, 0.297] | 0.172 | 95.6 | 0.29 |
| Gasperini2019 | 5299 | 360 | act | 0.300 [0.239, 0.356] | 0.320 | 210.7 | 0.20 |
| Nasser2021 | 3751 | 88 | dist | 0.002 [0.000, 0.018] | 0.001 | 0.1 | 0.99 |
| Nasser2021 | 3751 | 88 | act | 0.031 [0.002, 0.106] | 0.033 | 3.7 | 0.85 |
| Schraivogel2020 | 1306 | 23 | dist | 0.000 [0.000, 0.000] | 0.000 | 0.0 | 1.00 |
| Schraivogel2020 | 1306 | 23 | act | 0.000 [0.000, 0.002] | 0.000 | 0.0 | 1.00 |

## D2 / D3: label counts and sign base rate

| group | n | Regulated | prev | Significant | prev | fraction negative among Significant |
|---|---|---|---|---|---|---|
| K562_train|ALL | 10356 | 471 | 0.045 | 546 | 0.053 | 0.863 |
| K562_train|CellType=K562 | 10356 | 471 | 0.045 | 546 | 0.053 | 0.863 |
| K562_train|Dataset=Gasperini2019 | 5299 | 360 | 0.068 | 402 | 0.076 | 0.896 |
| K562_train|Dataset=Nasser2021 | 3751 | 88 | 0.023 | 119 | 0.032 | 0.739 |
| K562_train|Dataset=Schraivogel2020 | 1306 | 23 | 0.018 | 25 | 0.019 | 0.920 |
| heldout|ALL | 4378 | 190 | 0.043 | 274 | 0.063 | 0.693 |
| heldout|CellType=GM12878 | 68 | 16 | 0.235 | 21 | 0.309 | 0.762 |
| heldout|CellType=HCT116 | 396 | 34 | 0.086 | 40 | 0.101 | 0.850 |
| heldout|CellType=Jurkat | 75 | 7 | 0.093 | 7 | 0.093 | 1.000 |
| heldout|CellType=K562 | 1918 | 118 | 0.062 | 171 | 0.089 | 0.690 |
| heldout|CellType=WTC11 | 1921 | 15 | 0.008 | 35 | 0.018 | 0.429 |
| heldout|Dataset=HCT116 | 396 | 34 | 0.086 | 40 | 0.101 | 0.850 |
| heldout|Dataset=K562_DC_TAP | 1252 | 12 | 0.010 | 31 | 0.025 | 0.387 |
| heldout|Dataset=Klann | 33 | 21 | 0.636 | 33 | 1.000 | 0.636 |
| heldout|Dataset=Morris | 184 | 35 | 0.190 | 51 | 0.277 | 0.686 |
| heldout|Dataset=Nasser2021 | 143 | 23 | 0.161 | 28 | 0.196 | 0.821 |
| heldout|Dataset=Reilly | 8 | 8 | 1.000 | 8 | 1.000 | 1.000 |
| heldout|Dataset=WTC11_DC_TAP | 1921 | 15 | 0.008 | 35 | 0.018 | 0.429 |
| heldout|Dataset=Xie | 441 | 42 | 0.095 | 48 | 0.109 | 0.875 |
