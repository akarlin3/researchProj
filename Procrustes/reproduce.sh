#!/usr/bin/env bash
# One-command deterministic reproduction for Project Procrustes (seed = 20261111).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-/home/antigravity/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

cd "$ROOT"

echo "== [1/4] Generating deterministic benchmark metrics (seed=20261111) =="
"$PY" scripts/run_all.py

echo "== [2/4] Rendering vector figures =="
"$PY" scripts/make_figures.py

echo "== [3/4] Running consistency gate & compiling manuscript =="
bash paper/build.sh

echo "== [4/4] Running pytest suite =="
"$PY" -m pytest

echo "PROCRUSTES REPRODUCE: GREEN"
