# Cheaper Freon for the tabular benchmark (c = 2/3)

Implementation: `spectral/freon_rational.py` (Shumaylov et al., Algorithm 4: QDWH-style rational
iteration, block QR, 5 steps, float32). Test script: `tabular/pilot_freon_vm.py`. Raw numbers:
`tabular_freon_qdwh.json`. Colab T4, benchmark's locked environment.

## What the paper leaves open
Coefficient values (computed here; for c = 1/2 they equal textbook QDWH), how the cushion is
applied, and the damping `eps`. No official code was found.

## Cost
| | time per step vs Muon (adult, higgs, otto) | Freon units | all five methods |
|---|---|---|---|
| exact (float64 eigh) | 9.2x, 7.6x, 8.0x | 134 | 175 |
| QDWH (paper, float32) | 6.3x, 6.0x, 5.9x | 98 | 138 |

SGD + AdamW + Muon + Kaon: about 40 units. Estimates scale the authors' A100 times; rough.

## Agreement with exact Freon
- Synthetic matrices, condition number up to 1e4: within 0.1-2.6%.
- Real update matrices, input layers of higgs-small and otto: within 2%, no noise.
- Real hidden layers: typically 30-60% apart on higgs/otto/adult after the first step, and
  several times apart at step 1 (higgs 5.8x, otto ~5x).
- Adult: input layer 3.7-6x apart; second layer NaN at every snapshot.

Many of these matrices are nearly rank-deficient. Exact Freon also puts 10-70% of its update
into directions at float32 noise level on several layers, so "exact" is not a safe reference
there.

## The NaN
Captured Adult layer 1 at step 1: 864 x 864 with 165 zero rows, 46 zero columns, only 255
singular values above float32 noise. The normalisation needs <D, G> > 0; rounding makes it
negative, and a fractional power gives NaN (same on CPU and GPU).

Damping on that matrix (c = 2/3):

| eps | result | share of update in noise | distance from exact damped Freon | weight left on smallest real direction |
|---|---|---|---|---|
| 1e-12 (code default) | NaN | - | - | - |
| 1e-10 | finite | 28% | 0.55 | 87% |
| 1e-8 | finite | 0.1% | 0.03 | 12% |
| 1e-6 | finite | 0% | 0.01 | 0.6% |

eps is therefore a hyperparameter that changes which directions the optimizer uses. It has not
been chosen.

## Training runs (Muon's tuned settings, so these are checks, not comparisons)
- churn, 3 seeds: exact Freon 0.8577 mean, QDWH 0.8578.
- higgs-small, seed 0, QDWH: 0.7272 (best step 9840). Adult and otto were not trained to the end.

## Cheaper Freon used for the run (c = 2/3, eps = 1e-8)

Code: `freon_fast_map` in `spectral/freon_rational.py`. Same iteration as above, two changes:
- The coefficient schedule is built for the range that the damping actually leaves
  (smallest eigenvalue of G G^T + eps I is eps, so lam_min = eps = 1e-8) instead of the paper's
  range down to 1e-22. Three steps then reach a relative error of 1.4e-4 in y; the paper's range
  needs all five to reach 5e-3.
- The last two steps (gamma = 3.9 and 1.4) use a Cholesky inverse instead of the QR. The first step
  (gamma = 2e4) keeps the QR: forming I + gamma L L^T in float32 would swamp the small directions.

eps = 1e-8 is a choice, not the paper's: the smallest value of those tried that was clean on the
worst Adult matrix. c = 2/3 is fixed, not tuned.

Time per call, width = 992 / 864 / 512 (`tabular/bench_freon_gpu.py`, ms):
| | T4 | L4 |
|---|---|---|
| Newton-Schulz (Muon) | 10.2 / 6.6 / 2.8 | 0.75 / 0.66 / 0.67 |
| paper's 5 steps, QR | 68.1 / 51.0 / 25.1 | 40.6 / 32.9 / 15.5 |
| fast (3 steps, Cholesky) | 31.9 / 23.3 / 9.2 | 17.7 / 14.1 / 6.7 |
| exact float64 eigh | 88.3 / 65.4 / 23.7 | 52.4 / 38.5 / 16.8 |

Half of the remaining time is the two QRs (9.1 ms for the reduced QR, 7.5 ms for R only, at 992 on a T4).
An A100 was requested and never assigned.

Agreement with exact Freon *with the same damping* (float64 SVD), real update matrices from Muon-trained
snapshots at steps 1, 20, 100, 500, on an L4 (`results/freon_fast_pilot_L4/`):
- All 33 matrices finite, including Adult's (dead units: rank above 1e-6 as low as 255 of 864).
- Relative distance: fast 0.0004-0.024, paper's 5 steps 0.013-0.028. Fast is closer on every matrix.
- Synthetic spectra up to condition number 1e6: fast is no worse than the paper's 5 steps
  (`tests/test_freon_rational.py`).
- One full Higgs run with Muon's tuned settings: test 0.7256 (best step 6273); published Muon 0.7275.

Real time per training step on an L4 (ms): churn 4.0, adult 50.7, higgs-small 21.0, otto 41.5
(Muon: 2.8, 6.1, 3.9, 4.9). On a T4 (derived from the microbenchmark, not measured): adult about 79,
higgs-small 34, otto 73, i.e. 3.5x, 3.2x, 3.1x Muon, against 6.3x, 6.0x, 5.9x for the paper's version.

GPU choice: the L4 rate measured during the pilot was 2.73 units/hour against 1.24 for the T4, and
the L4 is only about 1.6x faster on Freon, so the T4 is cheaper.

Cost estimate on a T4 (their A100 times x measured slowdown x step-time ratio, as above): adult 21.5,
higgs-small 14.6, otto 16.5, churn 0.3 units; 53 for all four, 31 for higgs-small + otto. The same
method predicted 33.8 units for the finished SGD + Muon + Kaon run, which used about 37.5 excluding
about 6.5 lost to machine reclaims, so scale by about 1.1 and expect some loss to interruptions.
