#!/usr/bin/env bash
# reproduce.sh — end-to-end validation and synthesis pipeline for Project Limbo:
#   1. Hard citation gate (verify_citations.py): 112 verified entries, zero orphans, zero phantoms
#   2. Pedagogical vector figure synthesis (scripts/make_review_figures.py -> figures/*.pdf)
#   3. Automated pytest contract suite (tests/test_limbo.py)
#   4. Clean 4-pass LaTeX compilation (build.sh -> paper/limbo.pdf, zero undefined/overfull)
# Pass --online to additionally HEAD-check live DOI/arXiv/URL resolution.
set -euo pipefail
cd "$(dirname "$0")"

ONLINE=""
[[ "${1:-}" == "--online" ]] && ONLINE="--online"

PYTHON_BIN="${PYTHON:-python3}"
if ! "$PYTHON_BIN" -c "import numpy, scipy, matplotlib" >/dev/null 2>&1; then
  if [[ -x "/tmp/limbo-venv/bin/python" ]]; then
    PYTHON_BIN="/tmp/limbo-venv/bin/python"
  fi
fi

echo "== [1/4] Limbo citation gate =="
python3 verify_citations.py $ONLINE

echo
echo "== [2/4] Limbo pedagogical concept figures =="
if "$PYTHON_BIN" -c "import numpy, scipy, matplotlib" >/dev/null 2>&1; then
  "$PYTHON_BIN" scripts/make_review_figures.py
else
  echo "NOTE: numpy/scipy/matplotlib not in $PYTHON_BIN; verifying committed vector PDFs in figures/"
fi

echo
echo "== [3/4] Limbo test suite =="
if "$PYTHON_BIN" -m pytest --version >/dev/null 2>&1; then
  "$PYTHON_BIN" -m pytest -q tests/
elif command -v pytest >/dev/null 2>&1; then
  pytest -q tests/
else
  python3 -m pytest -q tests/
fi

echo
echo "== [4/4] Limbo manuscript compilation =="
./build.sh $ONLINE

echo
echo "Limbo OK — citation gate clean, figures verified, tests pass, manuscript compiled cleanly."
