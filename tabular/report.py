"""Write results/tabular_results.md from the saved evaluation seeds of a tabular run.

    python3 tabular/report.py            # SGD, Muon, Kaon from run "main"; Freon from run "freon" if present

Ours: results/tabular_runs/<name>/state/<dataset>/<method>/evaluation/seed*.json.
Published: the authors' per-seed test scores in their clone under data/external/code/.
Every dataset and method is listed; unfinished cells are marked, not dropped.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/external/code/tabular-dl-optimizers/exp/mlp"
DATASETS = ("churn", "adult", "higgs-small", "otto")
METHODS = ("sgd", "muon", "kaon", "freon")
RUN_OF = {"sgd": "main", "muon": "main", "kaon": "main", "freon": "freon"}
MAIN_COMPARISONS = (("muon", "sgd"), ("kaon", "muon"), ("kaon", "sgd"))
FREON_COMPARISONS = (("freon", "muon"), ("freon", "kaon"), ("freon", "sgd"))
SEEDS = 10


def ours(run: Path, dataset: str, method: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((run / dataset / method / "evaluation").glob("seed*.json"))]


def published(dataset: str, optim: str) -> list[float]:
    report = json.loads((BENCH / optim / dataset / "evaluation/report.json").read_text())
    return [100 * e["report"]["metrics"]["test"]["score"] for e in report["experiments"]]


def holm(p: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    adjusted, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def cell(x: list[float]) -> str:
    if not x:
        return "not run"
    spread = f" ± {st.stdev(x):.2f}" if len(x) > 1 else ""
    short = f" ({len(x)}/{SEEDS} seeds)" if len(x) < SEEDS else ""
    return f"{st.mean(x):.2f}{spread}{short}"


def tests(test: dict, comparisons) -> list[tuple]:
    found = []
    for d in DATASETS:
        for a, b in comparisons:
            x, y = test[d, a], test[d, b]
            if min(len(x), len(y)) > 1:
                p = float(stats.ttest_ind(x, y, equal_var=False).pvalue)
                found.append((d, a, b, st.mean(x) - st.mean(y), p, min(len(x), len(y)) < SEEDS))
    return found


def table(title: str, found: list[tuple]) -> list[str]:
    adjusted = holm([f[4] for f in found])
    out = ["", f"## {title} (Welch t-test; Holm correction over these {len(found)} tests)",
           "| dataset | comparison | difference (points) | p | Holm p |", "|---|---|---|---|---|"]
    for (d, a, b, diff, p, partial), q in zip(found, adjusted):
        out.append(f"| {d} | {a} - {b}{' (partial)' if partial else ''} | {diff:+.2f} | {p:.2g} | {q:.2g} |")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="main")
    ap.add_argument("--freon-name", default="freon")
    args = ap.parse_args()
    runs = {"main": args.name, "freon": args.freon_name}
    rows = {(d, m): ours(ROOT / "results/tabular_runs" / runs[RUN_OF[m]] / "state", d, m)
            for d in DATASETS for m in METHODS}
    test = {k: [100 * r["test"] for r in v] for k, v in rows.items()}
    complete = all(len(test[d, m]) >= SEEDS for d in DATASETS for m in METHODS[:3])
    freon_sets = [d for d in DATASETS if test[d, "freon"]]
    freon_partial = any(0 < len(test[d, "freon"]) < SEEDS for d in DATASETS)

    out = ["# Tabular benchmark: SGD, Muon, Kaon" + (", Freon" if freon_sets else ""), ""]
    if not complete or freon_partial:
        out += ["**Incomplete run: do not draw conclusions from the unfinished cells.**", ""]
    out += [
        "Benchmark: Gorishniy et al., arXiv 2604.15297 (plain MLP). Protocol per dataset and method:",
        "100 Optuna trials, then the best config on 10 seeds. SGD uses their SGD search space. Muon, Kaon",
        "and Freon are each tuned over their Muon search space; Kaon and Freon change only the spectral map.",
        "",
        "## Test accuracy (%), mean ± sd over seeds",
        "| dataset | SGD | Muon | Kaon | Freon | published SGD | published AdamW | published Muon |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d in DATASETS:
        line = [d, *(cell(test[d, m]) for m in METHODS), *(cell(published(d, o)) for o in ("sgd", "adamw", "muon"))]
        out.append("| " + " | ".join(line) + " |")

    out += table("Differences: SGD, Muon, Kaon", tests(test, MAIN_COMPARISONS))
    if freon_sets:
        out += table("Differences involving Freon (a separate family of tests)", tests(test, FREON_COMPARISONS))

    machines = sorted({f"{r['gpu']}, PyTorch {r['torch']}" for v in rows.values() for r in v})
    out += [
        "",
        "## Limits",
        "- Seeds vary training randomness on one fixed data split; the sd and tests do not cover resampling",
        "  the data or repeating the 100-trial search.",
        "- A difference that is not significant is not evidence that two methods are equivalent.",
        "- Classification only, one architecture, four datasets. AdamW was not run here.",
    ]
    if freon_sets:
        out += [
            f"- Freon was run on {', '.join(freon_sets)} only. It uses c = 2/3 (not tuned), damping eps = 1e-8,",
            "  and the paper's rational iteration with its range matched to that damping (3 steps, Cholesky",
            "  inverse in the last two); see results/tabular_freon.md.",
        ]
    else:
        out += ["- Freon was not run here."]
    out += [
        "- The run was interrupted several times; tuning resumed from the saved checkpoint each time.",
        f"- Hardware recorded for the evaluation seeds: {'; '.join(machines)}.",
    ]
    text = "\n".join(out) + "\n"
    (ROOT / "results/tabular_results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
