"""Runs on the Colab machine, from the benchmark's project root. Safe to kill and restart.

For every (dataset, method): the authors' tuning (their search space, Optuna study resumed
from its checkpoint after any trial), then the best config on fresh seeds, one file per seed.
SGD uses their SGD space. Muon, Kaon and Freon use their Muon space; Kaon and Freon swap only the map.
Everything lives in state/, which the driver copies back to the laptop.
"""
import copy
import json
import os
import sys
import tempfile
import time
import tomllib
import traceback
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import torch  # noqa: E402

import bin.ffn  # noqa: E402
import bin.tune  # noqa: E402
import lib.experiment  # noqa: E402
import lib.util  # noqa: E402
from spectral_adapter import use_map  # noqa: E402

STATE = Path("state").resolve()
SETTINGS = json.loads(Path("jobs.json").read_text())


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    os.replace(tmp, path)


def read_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def note(**kw) -> None:
    progress = read_json(STATE / "progress.json", {"failures": {}, "errors": []})
    progress.update(kw, updated=time.time())
    write_json(STATE / "progress.json", progress)


def tuning_config(dataset: str, method: str) -> dict:
    space = "sgd" if method == "sgd" else "muon"
    config = tomllib.loads(Path(f"exp/mlp/{space}/{dataset}/tuning/config.toml").read_text())
    for key in ("n_workers", "n_gpus_per_worker"):  # launcher options their tune.py rejects
        config.pop(key, None)
    if SETTINGS.get("trials"):
        config["n_trials"] = SETTINGS["trials"]
    return config


def run_job(dataset: str, method: str) -> None:
    if method == "freon":  # c = 2/3, damping eps = 1e-8, fewer steps (spectral/freon_rational.py)
        use_map("freon:2/3", impl="fast")
    else:  # SGD never calls the map
        use_map("kaon" if method == "kaon" else "muon")
    tuning = STATE / dataset / method / "tuning"
    if not tuning.exists():
        lib.experiment.create(tuning, config=tuning_config(dataset, method), parents=True)
    if not lib.experiment.is_done(tuning):
        note(job=f"{dataset}/{method}", stage="tuning")
        lib.experiment.run(bin.tune.main, None, tuning, resume=True)
    best = copy.deepcopy(lib.experiment.load_report(tuning)["best"]["config"])
    best.pop("seed", None)
    evaluation = STATE / dataset / method / "evaluation"
    evaluation.mkdir(exist_ok=True)
    for seed in range(SETTINGS["seeds"]):
        out = evaluation / f"seed{seed}.json"
        if out.exists():
            continue
        note(job=f"{dataset}/{method}", stage=f"evaluation seed {seed}")
        with tempfile.TemporaryDirectory() as tmp:
            exp = lib.experiment.create(f"{tmp}/run", config={"seed": seed, **copy.deepcopy(best)})
            report = lib.experiment.run(bin.ffn.main, None, exp)
        write_json(out, {"seed": seed, "test": report["metrics"]["test"]["score"],
                         "val": report["metrics"]["val"]["score"], "time": report["time"],
                         "best_step": report["best_step"], "config": best,
                         "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)})


def main() -> None:
    assert not hasattr(torch.optim, "Muon"), "wrong PyTorch: use the pinned environment"
    lib.util.init()
    STATE.mkdir(exist_ok=True)
    note()
    unfinished = False
    for dataset, method in SETTINGS["jobs"]:
        key = f"{dataset}/{method}"
        failures = read_json(STATE / "progress.json", {}).get("failures", {})
        if failures.get(key, 0) >= 2:
            continue
        try:
            run_job(dataset, method)
        except Exception as e:
            traceback.print_exc()
            progress = read_json(STATE / "progress.json", {})
            progress["failures"][key] = progress["failures"].get(key, 0) + 1
            progress["errors"].append(f"{key}: {type(e).__name__}: {e}"[:400])
            write_json(STATE / "progress.json", progress)
            unfinished = unfinished or progress["failures"][key] < 2
    if not unfinished:
        (STATE / "DONE").write_text("done\n")
        note(job=None, stage="done")


if __name__ == "__main__":
    main()
