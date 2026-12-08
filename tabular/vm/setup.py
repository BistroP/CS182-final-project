# Executed in the Colab kernel once per new machine: unpack, build the benchmark's locked
# environment, restore any earlier state, and prove that one training run works.
import os
import subprocess
import sys
import tarfile

tarfile.open("/content/bundle.tar.gz").extractall("/content", filter="data")
if os.path.exists("/content/restore.tar.gz"):
    tarfile.open("/content/restore.tar.gz").extractall("/content/bench", filter="data")
    print("restored earlier state")

env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": "/content/bench"}
env.pop("UV_CONSTRAINT", None)
env.pop("UV_BUILD_CONSTRAINT", None)


def sh(label, cmd):
    r = subprocess.run(cmd, cwd="/content/bench", capture_output=True, text=True, env=env)
    print(f"== {label}: exit {r.returncode}", flush=True)
    if r.returncode:
        print((r.stdout + r.stderr)[-3000:], flush=True)
    return r.returncode == 0


py = "/content/bench/.venv/bin/python"
ok = (sh("install uv", [sys.executable, "-m", "pip", "install", "-q", "uv==0.8.17"])
      and sh("locked environment", [sys.executable, "-m", "uv", "sync", "--frozen", "--no-dev",
                                    "--no-install-project", "--managed-python"])
      and sh("one-run check", [py, "-c", "import pilot_vm as P; P.lib.util.init(); P.reproduce('muon','churn',range(1))"]))
print("SETUP_OK" if ok else "SETUP_FAILED", flush=True)
