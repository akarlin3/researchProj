#!/usr/bin/env bash
# End-to-end deterministic data & analysis reproduction harness for Project Levy.
# Usage:
#   bash Levy/reproduce.sh               # Run pytest suites (tests + levy-core/tests)
#   REGENERATE=1 bash Levy/reproduce.sh  # Also re-run full N=5,000 Monte Carlo + in-vivo study (seed=20261111)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

if [ "${REGENERATE:-0}" = "1" ]; then
  echo "######## [1/3] Running full N=5,000 Monte Carlo + In-Vivo study (seed=20261111) ########"
  PYTHONPATH="$HERE" "$PY" -m levy.experiments
fi

echo "######## [2/3] Running pytest Levy/tests/ ########"
PYTHONPATH="$HERE" "$PY" -m pytest -q "$HERE/tests"

echo "######## [3/3] Running pytest Levy/levy-core/tests/ ########"
PYTHONPATH="$HERE/levy-core" "$PY" -m pytest -q "$HERE/levy-core/tests"

echo "================ Project Levy: ALL TESTS GREEN ================"
