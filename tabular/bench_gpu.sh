#!/bin/bash
# Time the spectral maps on one Colab GPU type, then stop the machine (also on Ctrl+C or failure).
#   tabular/bench_gpu.sh T4     (T4, L4, A100, H100, G4)
set -u
GPU="${1:?GPU type: T4, L4, A100, H100 or G4}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SESSION="bench-$(echo "$GPU" | tr 'A-Z' 'a-z')"
STAGE="$(mktemp -d)"
OUT="$ROOT/results/bench_freon_gpu_$GPU.txt"
trap 'colab stop -s "$SESSION" >/dev/null 2>&1; rm -rf "$STAGE"; echo "stopped $SESSION"' EXIT
mkdir -p "$STAGE/bench/spectral"
cp "$ROOT"/spectral/{__init__,maps,optim,freon_rational}.py "$STAGE/bench/spectral/"
cp "$ROOT/tabular/bench_freon_gpu.py" "$STAGE/bench/"
tar -C "$STAGE" -czf "$STAGE/b.tar.gz" bench
cat > "$STAGE/run.py" <<'PY'
import tarfile
tarfile.open("/content/b.tar.gz").extractall("/content", filter="data")
exec(open("/content/bench/bench_freon_gpu.py").read())
PY
colab new -s "$SESSION" --gpu "$GPU" || exit 1
colab upload -s "$SESSION" "$STAGE/b.tar.gz" /content/b.tar.gz || exit 1
colab exec -s "$SESSION" -f "$STAGE/run.py" --timeout 600 | tee "$OUT"
colab usage | head -3
