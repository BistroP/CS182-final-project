# Tabular benchmark pilot (Colab T4)

Benchmark: Gorishniy et al., arXiv 2604.15297; code from yandex-research/tabular-dl-optimizers
(commit c34e331), run in its locked environment (Python 3.12.9, PyTorch 2.7.1).
Our code: `tabular/`. Raw numbers: `tabular_pilot.json`. Data: `data/external/` (not in git).

## Environment warning
On Colab's default PyTorch (2.14) their code picks PyTorch's built-in `torch.optim.Muon` instead
of their own, and fails. Use the locked environment.

## Reproduction of their published best configs
| run | ours | theirs | note |
|---|---|---|---|
| churn SGD, 5 seeds | 0.8529 | 0.8528 | same stopping step on all 5 |
| churn AdamW, 5 seeds | 0.8602 | 0.8594 | largest per-seed gap 0.0025 |
| churn Muon, 5 seeds | 0.8594 | 0.8573 | ours higher on all 5 |
| adult Muon, seed 0 | 0.8574 | 0.8570 | same stopping step (8466) |
| higgs-small Muon, seed 0 | 0.7243 | 0.7272 | **not reproduced yet**: stopped at 4305 vs 11070 steps; their 10-seed sd is 0.0010 |

Otto was timed but not reproduced. Why Muon differs more than SGD is not established.

## Freon and Kaon
Both run inside their pipeline (churn, one seed, with Muon's tuned settings:
Freon 2/3 0.854, Kaon 0.8555). This shows they work; it is not a comparison.

## Cost of the full protocol (100 trials + 10 seeds, 4 datasets), estimated
Time per training step relative to Muon: Kaon about 0.8-0.9x; exact Freon 1.3x on churn and
8-10x on the other three.

| method | T4 hours | compute units |
|---|---|---|
| SGD | 3 | 4 |
| AdamW | 5 | 7 |
| Muon | 13 | 16 |
| Kaon | 11 | 13 |
| Freon 2/3 (exact, float64) | 112 | 139 |
| **all five** | **145** | **180** |
| without Freon | 33 | 40 |

Balance after the pilot: 125.33 units. The estimate (`tabular/pilot_cost.py`) scales their
published A100 times; network size varies between trials and was fixed in the timing, so treat it
as rough.
