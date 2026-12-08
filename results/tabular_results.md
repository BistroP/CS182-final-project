# Tabular benchmark: SGD, Muon, Kaon, Freon

Benchmark: Gorishniy et al., arXiv 2604.15297 (plain MLP). Protocol per dataset and method:
100 Optuna trials, then the best config on 10 seeds. SGD uses their SGD search space. Muon, Kaon
and Freon are each tuned over their Muon search space; Kaon and Freon change only the spectral map.

## Test accuracy (%), mean ± sd over seeds
| dataset | SGD | Muon | Kaon | Freon | published SGD | published AdamW | published Muon |
|---|---|---|---|---|---|---|---|
| churn | 85.31 ± 0.30 | 85.75 ± 0.38 | 85.80 ± 0.32 | not run | 85.30 ± 0.24 | 85.91 ± 0.21 | 85.73 ± 0.21 |
| adult | 85.71 ± 0.13 | 85.73 ± 0.11 | 85.67 ± 0.14 | not run | 85.67 ± 0.13 | 85.42 ± 0.16 | 85.68 ± 0.07 |
| higgs-small | 71.31 ± 0.23 | 72.65 ± 0.16 | 72.79 ± 0.17 | 72.62 ± 0.20 | 71.37 ± 0.49 | 72.18 ± 0.15 | 72.75 ± 0.11 |
| otto | 80.02 ± 0.20 | 82.27 ± 0.17 | 82.28 ± 0.24 | not run | 79.88 ± 0.15 | 81.82 ± 0.23 | 82.36 ± 0.11 |

## Differences: SGD, Muon, Kaon (Welch t-test; Holm correction over these 12 tests)
| dataset | comparison | difference (points) | p | Holm p |
|---|---|---|---|---|
| churn | muon - sgd | +0.44 | 0.01 | 0.072 |
| churn | kaon - muon | +0.05 | 0.75 | 1 |
| churn | kaon - sgd | +0.49 | 0.0026 | 0.021 |
| adult | muon - sgd | +0.02 | 0.73 | 1 |
| adult | kaon - muon | -0.06 | 0.27 | 1 |
| adult | kaon - sgd | -0.04 | 0.46 | 1 |
| higgs-small | muon - sgd | +1.34 | 5.3e-11 | 4.8e-10 |
| higgs-small | kaon - muon | +0.14 | 0.086 | 0.51 |
| higgs-small | kaon - sgd | +1.47 | 9.8e-12 | 9.8e-11 |
| otto | muon - sgd | +2.25 | 1.5e-15 | 1.8e-14 |
| otto | kaon - muon | +0.01 | 0.88 | 1 |
| otto | kaon - sgd | +2.26 | 1.9e-14 | 2e-13 |

## Differences involving Freon (a separate family of tests) (Welch t-test; Holm correction over these 3 tests)
| dataset | comparison | difference (points) | p | Holm p |
|---|---|---|---|---|
| higgs-small | freon - muon | -0.03 | 0.68 | 0.68 |
| higgs-small | freon - kaon | -0.17 | 0.056 | 0.11 |
| higgs-small | freon - sgd | +1.30 | 7.7e-11 | 2.3e-10 |

## Limits
- Seeds vary training randomness on one fixed data split; the sd and tests do not cover resampling
  the data or repeating the 100-trial search.
- A difference that is not significant is not evidence that two methods are equivalent.
- Classification only, one architecture, four datasets. AdamW was not run here.
- Freon was run on higgs-small only. It uses c = 2/3 (not tuned), damping eps = 1e-8,
  and the paper's rational iteration with its range matched to that damping (3 steps, Cholesky
  inverse in the last two); see results/tabular_freon.md.
- The run was interrupted several times; tuning resumed from the saved checkpoint each time.
- Hardware recorded for the evaluation seeds: Tesla T4, PyTorch 2.7.1+cu126.
