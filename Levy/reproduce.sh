#!/usr/bin/env bash
# End-to-end deterministic reproduction harness for Project Levy.
# Usage:
#   bash Levy/reproduce.sh             # Run pytest suite, consistency gate, and compile levy.pdf
#   REGENERATE=1 bash Levy/reproduce.sh  # Also re-run full N=5,000 Monte Carlo study (seed=20261111)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

if [ "${REGENERATE:-0}" = "1" ]; then
  echo "######## [1/4] Running full N=5,000 Monte Carlo experiments (seed=20261111) ########"
  PYTHONPATH="$HERE" "$PY" -m levy.experiments
fi

echo "######## [2/4] Running pytest Levy/tests/ ########"
PYTHONPATH="$HERE" "$PY" -m pytest "$HERE/tests"

echo "######## [3/4] Running manuscript consistency gate ########"
"$PY" "$HERE/paper/consistency.py"

echo "######## [4/4] Compiling Levy/paper/levy.pdf ########"
PYTHON="$PY" bash "$HERE/paper/build.sh"

echo "================ Project Levy: ALL GATES GREEN ================"
