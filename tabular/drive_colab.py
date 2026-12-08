"""Run the tabular experiment on a Colab T4 from this Mac, surviving dropped connections.

    caffeinate -is python3 tabular/drive_colab.py            # SGD, Muon, Kaon on 4 datasets
    caffeinate -is python3 tabular/drive_colab.py --name freon --methods freon --datasets higgs-small otto --gpu L4
    python3 tabular/drive_colab.py --status                  # what has been saved so far

Every few minutes the machine's state is copied to data/external/tabular_runs/<name>/ and the
JSON results to results/tabular_runs/<name>/. If the machine disappears, a new one is made and
resumed from the last copy. The session is stopped when the work is done, when --max-units
have been spent, or on Ctrl+C. Re-running the same command resumes.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/external/code/tabular-dl-optimizers"
DATA = ROOT / "data/external/tabm"
DATASETS = ("churn", "higgs-small", "otto", "adult")  # cheap first, then the informative ones
METHODS = ("sgd", "muon", "kaon")


LOG_FILE: Path | None = None


def log(*parts):
    line = " ".join([time.strftime("%m-%d %H:%M:%S"), *map(str, parts)])
    if LOG_FILE:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
    print(line, flush=True)


def colab(*args, timeout=900) -> str:
    r = subprocess.run(["colab", *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"colab {args[0]} failed: {(r.stdout + r.stderr)[-600:]}")
    return r.stdout


def balance() -> float:
    return float(re.search(r"balance:\s*([\d.]+)", colab("usage", timeout=120)).group(1))


class Run:
    def __init__(self, args):
        self.args = args
        self.session = f"tabular-{args.name}"
        self.local = ROOT / "data/external/tabular_runs" / args.name
        self.results = ROOT / "results/tabular_runs" / args.name
        self.local.mkdir(parents=True, exist_ok=True)
        self.snapshot = self.local / "snapshot.tar.gz"
        global LOG_FILE
        LOG_FILE = self.local / "driver.log"

    # ---------------------------------------------------------------- machine
    def bundle(self) -> Path:
        stage = self.local / "stage"
        shutil.rmtree(stage, ignore_errors=True)
        bench = stage / "bench"
        for name in ("bin", "lib", "vendor", "exp"):
            shutil.copytree(BENCH / name, bench / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pt", "*.npz"))
        for name in ("pyproject.toml", "uv.lock", "LICENSE"):
            shutil.copy(BENCH / name, bench / name)
        for dataset in self.args.datasets:
            shutil.copytree(DATA / dataset, bench / "data" / dataset)
        (bench / "spectral").mkdir()
        for name in ("__init__.py", "maps.py", "optim.py", "freon_rational.py"):
            shutil.copy(ROOT / "spectral" / name, bench / "spectral" / name)
        for name in ("spectral_adapter.py", "pilot_vm.py", "worker_vm.py"):
            shutil.copy(ROOT / "tabular" / name, bench / name)
        jobs = [(d, m) for d in self.args.datasets for m in self.args.methods]
        (bench / "jobs.json").write_text(json.dumps(
            {"jobs": jobs, "trials": self.args.trials, "seeds": self.args.seeds}))
        out = self.local / "bundle.tar.gz"
        with tarfile.open(out, "w:gz") as tar:
            tar.add(bench, arcname="bench")
        shutil.rmtree(stage)
        return out

    def exists(self) -> bool:
        return f"[{self.session}]" in colab("sessions", timeout=120)

    def start(self) -> None:
        log(f"creating a {self.args.gpu} session")
        colab("new", "-s", self.session, "--gpu", self.args.gpu, timeout=600)
        colab("upload", "-s", self.session, str(self.bundle()), "/content/bundle.tar.gz")
        if self.snapshot.exists():
            colab("upload", "-s", self.session, str(self.snapshot), "/content/restore.tar.gz")
        out = colab("exec", "-s", self.session, "-f", str(ROOT / "tabular/vm/setup.py"), "--timeout", "900")
        if "SETUP_OK" not in out:
            raise RuntimeError("setup failed: " + out[-2000:])
        log("machine ready", "(resumed from saved state)" if self.snapshot.exists() else "")

    def stop(self) -> None:
        try:
            colab("stop", "-s", self.session, timeout=300)
            log("session stopped")
        except Exception as e:
            log("COULD NOT STOP the session; run:  colab stop -s", self.session, "|", e)

    # ---------------------------------------------------------------- state
    def poll(self) -> dict:
        out = colab("exec", "-s", self.session, "-f", str(ROOT / "tabular/vm/poll.py"), "--timeout", "300")
        status = json.loads(out.split("STATUS ", 1)[1].splitlines()[0])
        if status["snapshot"]:
            new = self.local / "snapshot.new.tar.gz"
            colab("download", "-s", self.session, "/content/snapshot.tar.gz", str(new))
            with tarfile.open(new) as tar:  # fails here if the download is damaged
                members = tar.getmembers()
                self.results.mkdir(parents=True, exist_ok=True)
                tar.extractall(self.results, filter="data",
                               members=[m for m in members if m.name.endswith((".json", "DONE"))])
            if self.snapshot.exists():
                self.snapshot.replace(self.local / "snapshot.prev.tar.gz")
            new.replace(self.snapshot)
        return status

    # ---------------------------------------------------------------- loop
    def run(self) -> None:
        start_file = self.local / "start_balance.txt"
        if not start_file.exists():
            start_file.write_text(str(balance()))
        start, failures, polls = float(start_file.read_text()), 0, 0
        no_machine = 0
        try:
            while True:
                try:
                    if not self.exists():
                        try:
                            self.start()
                        except Exception as e:  # T4s are often unavailable for a while
                            no_machine += 1
                            log(f"no machine yet ({no_machine}/72):", str(e).strip().splitlines()[-1][-200:])
                            if self.exists():  # setup failed part way: do not leave it running
                                self.stop()
                            if no_machine >= 72:
                                log("giving up on getting a machine; saved state is kept")
                                return
                            time.sleep(min(300, self.args.poll))
                            continue
                        no_machine = 0
                    status = self.poll()
                    spent = start - balance()
                    failures, polls = 0, polls + 1
                    done = sum(v for v in status["trials"].values())
                    log(f"job={status['job']} {status['stage']} | trials done={done} eval seeds={status['seeds_done']}"
                        f" | units used {spent:.2f}/{self.args.max_units}")
                    for error in status["errors"]:
                        log("  worker error:", error)
                    if status["done"]:
                        log("ALL JOBS FINISHED")
                        return
                    if spent >= self.args.max_units:
                        log("unit limit reached; stopping (state is saved)")
                        return
                    if self.args.max_polls and polls >= self.args.max_polls:
                        log("poll limit reached; stopping (state is saved)")
                        return
                except Exception as e:
                    failures += 1
                    log(f"problem ({failures}/8):", str(e)[-700:])
                    if failures >= 8:
                        log("giving up; state up to the last good poll is saved")
                        return
                time.sleep(self.args.poll)
        finally:
            self.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="main")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--trials", type=int, default=None, help="override their 100 (tests only)")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--gpu", default="T4", help="T4, L4, A100, ...")
    ap.add_argument("--max-units", type=float, default=45.0)
    ap.add_argument("--poll", type=int, default=600)
    ap.add_argument("--max-polls", type=int, default=None)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    run = Run(args)
    if args.status:
        state = run.results / "state"
        progress = state / "progress.json"
        print(progress.read_text() if progress.exists() else "nothing saved yet")
        for report in sorted(state.glob("*/*/tuning/report.json")):
            r = json.loads(report.read_text())
            seeds = len(list(report.parents[1].glob("evaluation/seed*.json")))
            print(f"{report.parts[-4]:12s} {report.parts[-3]:5s} trials {r.get('n_completed_trials', 0):3d}  eval seeds {seeds}")
        return
    run.run()


if __name__ == "__main__":
    sys.exit(main())
