#!/bin/bash
# Real-pipeline check of the fast Freon on one Colab GPU type, then stop the machine (also on Ctrl+C or failure).
#   tabular/pilot_gpu.sh L4
set -u
GPU="${1:?GPU type: T4 or L4}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SESSION="freonpilot-$(echo "$GPU" | tr 'A-Z' 'a-z')"
STAGE="$(mktemp -d)"
BENCH="$ROOT/data/external/code/tabular-dl-optimizers"
OUT="$ROOT/results/freon_fast_pilot_$GPU"
mkdir -p "$OUT"
trap 'colab stop -s "$SESSION" >/dev/null 2>&1; rm -rf "$STAGE"; echo "stopped $SESSION"' EXIT
B="$STAGE/bench"
mkdir -p "$B/spectral"
for d in bin lib vendor exp; do rsync -a --exclude __pycache__ --exclude '*.pt' --exclude '*.npz' "$BENCH/$d" "$B/"; done
cp "$BENCH"/{pyproject.toml,uv.lock,LICENSE} "$B/"
for d in higgs-small otto adult churn; do mkdir -p "$B/data"; cp -R "$ROOT/data/external/tabm/$d" "$B/data/$d"; done
cp "$ROOT"/spectral/{__init__,maps,optim,freon_rational}.py "$B/spectral/"
cp "$ROOT"/tabular/{spectral_adapter,pilot_vm,pilot_freon_fast_vm}.py "$B/"
tar -C "$STAGE" -czf "$STAGE/bundle.tar.gz" bench
cat > "$STAGE/run.py" <<'PY'
import os, subprocess
env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": "/content/bench", "PYTHONUNBUFFERED": "1"}
p = subprocess.Popen(["/content/bench/.venv/bin/python", "pilot_freon_fast_vm.py"], cwd="/content/bench", env=env,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
print("EXIT", p.wait())
PY
colab new -s "$SESSION" --gpu "$GPU" || exit 1
colab usage 2>&1 | grep -i "rate\|balance"
colab upload -s "$SESSION" "$STAGE/bundle.tar.gz" /content/bundle.tar.gz || exit 1
colab exec -s "$SESSION" -f "$ROOT/tabular/vm/setup.py" --timeout 900 | tee "$OUT/setup.log" | tail -5
colab exec -s "$SESSION" -f "$STAGE/run.py" --timeout 900 | tee "$OUT/pilot.log"
colab download -s "$SESSION" /content/freon_fast_results.json "$OUT/freon_fast_results.json"
colab usage 2>&1 | grep -i "rate\|balance"
