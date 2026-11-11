#!/usr/bin/env bash
# End-to-end deterministic reproduction harness for Project Levy.
# Usage:
#   bash Levy/reproduce.sh               # Run pytest suite, consistency & citation gates, and compile levy.pdf
#   REGENERATE=1 bash Levy/reproduce.sh  # Also re-run full N=5,000 Monte Carlo + in-vivo study (seed=20261111)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "/home/antigravity/.venv/bin/python" ]; then
  PY="/home/antigravity/.venv/bin/python"
else
  PY="python3"
fi

if [ "${REGENERATE:-0}" = "1" ]; then
  echo "######## [1/5] Running full N=5,000 Monte Carlo + In-Vivo study (seed=20261111) ########"
  PYTHONPATH="$HERE" "$PY" -m levy.experiments
fi

echo "######## [2/5] Running pytest Levy/tests/ ########"
PYTHONPATH="$HERE" "$PY" -m pytest "$HERE/tests"

echo "######## [3/5] Running manuscript consistency gate ########"
"$PY" "$HERE/paper/consistency.py"

echo "######## [4/5] Running bibliography & citation gate ########"
"$PY" "$HERE/paper/verify_citations.py"

echo "######## [5/5] Compiling Levy/paper/levy.pdf ########"
PYTHON="$PY" bash "$HERE/paper/build.sh"

echo "================ Project Levy: ALL GATES GREEN ================"
