# Executed in the Colab kernel at every poll: (re)start the worker if it is not running,
# take a consistent snapshot of state/, and print one STATUS line.
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

bench, state = Path("/content/bench"), Path("/content/bench/state")
python = str(bench / ".venv/bin/python")


def worker_alive():
    try:
        pid = int(Path("/content/worker.pid").read_text())
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, ValueError, IndexError):
        return False


if not (state / "DONE").exists() and not worker_alive():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": str(bench), "PYTHONUNBUFFERED": "1"}
    process = subprocess.Popen([python, "worker_vm.py"], cwd=bench, env=env, start_new_session=True,
                               stdout=open("/content/worker.log", "a"), stderr=subprocess.STDOUT)
    Path("/content/worker.pid").write_text(str(process.pid))
    print("started worker")
    time.sleep(20)

# their files are not written atomically, so check the copy loads before keeping it
check = ("import json, pathlib, torch\n"
         "for p in pathlib.Path('/content/snap').rglob('checkpoint.pt'): torch.load(p, weights_only=False)\n"
         "for p in pathlib.Path('/content/snap').rglob('*.json'): json.loads(p.read_text())\n")
consistent = False
for _ in range(6):
    shutil.rmtree("/content/snap", ignore_errors=True)
    try:
        shutil.copytree(state, "/content/snap")
    except (OSError, shutil.Error):
        time.sleep(5)
        continue
    r = subprocess.run([python, "-c", check], cwd=bench, env={**os.environ, "PYTHONPATH": str(bench)})
    if r.returncode == 0:
        consistent = True
        break
    time.sleep(10)
if consistent:
    with tarfile.open("/content/snapshot.tar.gz", "w:gz") as tar:
        tar.add("/content/snap", arcname="state")

progress = json.loads((state / "progress.json").read_text()) if (state / "progress.json").exists() else {}
trials = {}
for report in state.glob("*/*/tuning/report.json"):
    try:
        trials[f"{report.parts[-4]}/{report.parts[-3]}"] = json.loads(report.read_text()).get("n_completed_trials", 0)
    except json.JSONDecodeError:
        pass
print("STATUS " + json.dumps({
    "done": (state / "DONE").exists(), "alive": worker_alive(), "snapshot": consistent,
    "job": progress.get("job"), "stage": progress.get("stage"), "errors": progress.get("errors", [])[-3:],
    "trials": trials, "seeds_done": len(list(state.glob("*/*/evaluation/seed*.json"))),
}), flush=True)
