"""Project the cost of the full protocol from results/tabular_pilot.json.

    python tabular/pilot_cost.py     # needs the benchmark clone in data/external/code/

Estimate = their A100 tuning (100 trials) + evaluation (10 seeds) seconds
           x T4/A100 slowdown on that dataset
           x (method's time per step / Muon's), for Freon and Kaon.
Rough: trials sample many network sizes, but steps were timed at one size per dataset.
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/external/code/tabular-dl-optimizers/exp/mlp"
pilot = json.loads((ROOT / "results/tabular_pilot.json").read_text())
DATASETS = ("churn", "adult", "higgs-small", "otto")
UNITS_PER_HOUR = 1.24  # T4 rate reported by `colab usage`


def theirs(optim, dataset):
    return sum(json.loads((BENCH / optim / dataset / k / "report.json").read_text())["time"]
               for k in ("tuning", "evaluation"))


# slowdown from full Muon runs; time per step, so different stopping points do not matter
slow = {}
for d in ("churn", "adult", "higgs-small"):
    rows = [r for r in pilot["reproduction"] if (r["optim"], r["dataset"]) == ("muon", d)]
    epoch = {"churn": 25, "adult": 102, "higgs-small": 123}[d]
    per_step = lambda who: st.mean(r[f"{who}_time"] / (r[f"{who}_best_step"] + 16 * epoch) for r in rows)
    slow[d] = per_step("our") / per_step("their")
slow["otto"] = st.mean([slow["adult"], slow["higgs-small"]])  # not measured
ms = {(c["dataset"], c["method"]): c["ms_per_step"] for c in pilot["cost"]}
print("T4 slowdown vs their A100:", {d: round(v, 1) for d, v in slow.items()})
print(f"\n{'method':8s}" + "".join(f"{d:>13s}" for d in DATASETS) + f"{'T4 hours':>11s}{'units':>8s}")
total = {}
for method in ("sgd", "adamw", "muon", "kaon", "freon"):
    hours = []
    for d in DATASETS:
        base = theirs(method if method in ("sgd", "adamw") else "muon", d) * slow[d]
        if method in ("kaon", "freon"):
            base *= ms[d, "kaon" if method == "kaon" else "freon eigh"] / ms[d, "muon"]
        hours.append(base / 3600)
    total[method] = sum(hours)
    print(f"{method:8s}" + "".join(f"{h:12.1f}h" for h in hours) + f"{sum(hours):10.1f}h{sum(hours) * UNITS_PER_HOUR:8.0f}")
print(f"\nall five: {sum(total.values()):.0f} h, {sum(total.values()) * UNITS_PER_HOUR:.0f} units | "
      f"without Freon: {sum(v for k, v in total.items() if k != 'freon'):.0f} h, "
      f"{sum(v for k, v in total.items() if k != 'freon') * UNITS_PER_HOUR:.0f} units")
print("\nFreon time per step / Muon:", {d: round(ms[d, "freon eigh"] / ms[d, "muon"], 1) for d in DATASETS})
for o in ("sgd", "adamw", "muon"):
    r = [x for x in pilot["reproduction"] if (x["optim"], x["dataset"]) == (o, "churn")]
    print(f"churn {o:5s} ours {st.mean(x['ours'] for x in r):.4f} theirs {st.mean(x['theirs'] for x in r):.4f} "
          f"(same 5 seeds, largest gap {max(abs(x['ours'] - x['theirs']) for x in r):.4f})")
