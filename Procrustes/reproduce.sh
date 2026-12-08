#!/usr/bin/env bash
# One-command deterministic data & analysis reproduction for Project Procrustes (seed = 20261111).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

cd "$ROOT"

echo "== [1/2] Generating deterministic benchmark metrics (seed=20261111) =="
"$PY" scripts/run_all.py

echo "== [2/2] Running pytest suite =="
PYTHONPATH="$ROOT" "$PY" -m pytest -q

echo "PROCRUSTES REPRODUCE: GREEN"
