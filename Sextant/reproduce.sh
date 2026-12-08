#!/usr/bin/env bash
# One-command re-run of the Sextant boundary-railing data analysis.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

echo "== 1. fetch OSIPI & TCGA-LIHC open data (CC-BY-4.0 / CC BY 3.0) =="
"$PY" "$HERE/scripts/fetch_osipi.py"
"$PY" "$HERE/scripts/fetch_tcga_lihc.py"

echo "== 2. boundary-railing analysis (simultaneous + segmented, seed 20260613) =="
"$PY" "$HERE/scripts/run_railing.py"

echo "== 2b. truth-controlled robustness battery =="
"$PY" "$HERE/scripts/run_misspecification_isolation.py"
"$PY" "$HERE/scripts/run_phantom_recovery.py"
"$PY" "$HERE/scripts/run_model_criticism.py"

echo "== 3. tests =="
PYTHONPATH="$HERE/sextant-core:$HERE/sextant-core/src" "$PY" -m pytest -q "$HERE/sextant-core/tests"

echo "== done =="
