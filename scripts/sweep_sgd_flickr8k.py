
"""Reproducible SGD and Truncated SGD sweep on Flickr8k."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

OPTIMIZERS = ["sgd", "truncsgd"]
SEEDS = [42, 43, 44]

LR_GRID = [0.01, 0.03, 0.1, 0.3]
MOMENTUM_GRID = [0.90, 0.95, 0.99]


def tag(value):
    return str(value).replace(".", "p")


def run_experiment(args, optimizer, lr, momentum, seed):

    run_dir = (
        Path(args.out)
        / optimizer
        / f"lr_{tag(lr)}"
        / f"momentum_{tag(momentum)}"
        / f"seed_{seed}"
    )

    run_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, args.script,
        "--train", args.train,
        "--val", args.val,
        "--run-dir", str(run_dir),
        "--optimizer", optimizer,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(lr),
        "--bias-lr", str(args.bias_lr),
        "--momentum", str(momentum),
        "--weight-decay", "0",
        "--temperature", "0.07",
        "--seed", str(seed),
        "--trunc-frac", "0.05",
    ]

    signature = {
        "command": cmd,
        "git_commit": args.commit,
        "data_hashes": args.data_hashes,
    }

    metrics = run_dir / "metrics.csv"
    signature_path = run_dir / "sweep_config.json"

    # Resume only completed, identical experiments.
    if metrics.exists() and signature_path.exists():
        previous = json.loads(signature_path.read_text())

        with metrics.open() as f:
            rows = list(csv.DictReader(f))

        epochs = [int(row["epoch"]) for row in rows]

        if (
            previous == signature
            and epochs == list(range(1, args.epochs + 1))
        ):
            print(f"Skipping completed run: {run_dir}")
            return metrics

    signature_path.write_text(json.dumps(signature, indent=2))

    print(f"\nRunning: {run_dir}", flush=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd() + os.pathsep + env.get(
        "PYTHONPATH", ""
    )
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    with (run_dir / "stdout.log").open("w") as log:
        subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )

    return metrics


def best_score(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))

    return max(
        (float(row["i2t_r1"]) + float(row["t2i_r1"])) / 2
        for row in rows
    )


def evaluate_config(args, optimizer, lr, momentum):

    scores = []

    for seed in SEEDS:
        path = run_experiment(
            args, optimizer, lr, momentum, seed
        )
        scores.append(best_score(path))

    mean = sum(scores) / len(scores)

    print(
        f"{optimizer}: lr={lr}, "
        f"momentum={momentum}, "
        f"mean best R@1={mean:.4f}",
        flush=True,
    )

    return {
        "optimizer": optimizer,
        "lr": lr,
        "momentum": momentum,
        "seed_scores": scores,
        "mean_best_r1": mean,
    }


def main(args):

    args.commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()

    args.data_hashes = {
        split: hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest()
        for split, path in [
            ("train", args.train),
            ("val", args.val),
        ]
    }

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    all_results = []
    best_configs = {}

    for optimizer in OPTIMIZERS:

        # Stage 1: learning rate sweep
        lr_results = [
            evaluate_config(args, optimizer, lr, 0.95)
            for lr in LR_GRID
        ]

        best_lr = max(
            lr_results,
            key=lambda x: x["mean_best_r1"]
        )["lr"]

        # Stage 2: momentum sweep
        momentum_results = [
            evaluate_config(args, optimizer, best_lr, momentum)
            for momentum in MOMENTUM_GRID
            if momentum != 0.95
        ]

        results = lr_results + momentum_results
        all_results.extend(results)

        best_configs[optimizer] = max(
            results,
            key=lambda x: x["mean_best_r1"]
        )

        (output / "sweep_results.json").write_text(
            json.dumps(all_results, indent=2)
        )

        (output / "best_configs.json").write_text(
            json.dumps(best_configs, indent=2)
        )

    print(json.dumps(best_configs, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--script", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bias-lr", type=float, default=0.001)

    main(parser.parse_args())
