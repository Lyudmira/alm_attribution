#!/usr/bin/env bash
# Authorship attribution with authorial language models.
#
#   bash run.sh <data folder> [output folder]
#
# The data folder follows template/ (see README.md). On first run a virtual environment is created
# in .venv. Training takes long; run detached, e.g.  nohup bash run.sh data/x > x.log 2>&1 &
# Re-running with the same inputs resumes: finished models are skipped.
#
# Environment variables: PYTHON (default python3), VENV (default ./.venv),
#   TORCH_INDEX_URL (pip index for a specific torch build), ALLOW_CPU=1, FORCE=1 (rebuild after input changes),
#   TRAIN_WORKERS=N (train N models in parallel on one GPU; default 1)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ $# -lt 1 ] || [ ! -d "$1" ]; then
  echo "Usage: bash run.sh <data folder> [output folder]" >&2
  exit 1
fi
DATA="$(cd "$1" && pwd)"
OUT="${2:-$ROOT/output/$(basename "$DATA")}"
VENV="${VENV:-$ROOT/.venv}"
PYTHON="${PYTHON:-python3}"

log() { printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }

venv_python() {
  if [ -x "$VENV/bin/python" ]; then echo "$VENV/bin/python"; else echo "$VENV/Scripts/python.exe"; fi
}

if [ ! -x "$(venv_python)" ]; then
  log "Creating virtual environment in $VENV"
  "$PYTHON" -m venv "$VENV"
  "$(venv_python)" -m pip install --upgrade pip
  if [ -n "${TORCH_INDEX_URL:-}" ]; then
    "$(venv_python)" -m pip install torch --index-url "$TORCH_INDEX_URL"
  fi
  "$(venv_python)" -m pip install -r "$ROOT/requirements.txt"
fi
PYBIN="$(venv_python)"
run() { local step="$1"; shift; "$PYBIN" -X utf8 "$ROOT/src/$step.py" "$@"; }

log "Checking GPU"
if ! "$PYBIN" -c 'import sys, torch; ok = torch.cuda.is_available(); print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if ok else "none"); sys.exit(0 if ok else 1)'; then
  if [ "${ALLOW_CPU:-0}" != 1 ]; then
    echo "PyTorch sees no CUDA GPU. Fix the torch install, or set ALLOW_CPU=1 (very slow)." >&2
    exit 1
  fi
fi

mkdir -p "$OUT"
log "1/3 Preparing texts from $DATA"
run prepare "$DATA" "$OUT/work"
log "2/3 Training author models"
run train "$OUT/work"
log "3/3 Attributing test texts"
run attribute "$OUT/work" "$OUT/results"
log "Done: $OUT/results/report.txt"
