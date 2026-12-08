#!/usr/bin/env bash
# reproduce.sh — end-to-end deterministic computational reproduction for Limbo:
#   1. Deterministic PRISMA screening & 3D evidence-gap matrix (scripts/build_evidence_matrix.py)
#   2. Automated pytest verification suite (tests/)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON:-python3}"

echo "== [1/2] PRISMA screening & 3D evidence-gap matrix =="
"$PYTHON_BIN" scripts/build_evidence_matrix.py

echo
echo "== [2/2] Limbo test suite =="
if "$PYTHON_BIN" -m pytest --version >/dev/null 2>&1; then
  "$PYTHON_BIN" -m pytest -q -o addopts= tests/
elif command -v pytest >/dev/null 2>&1; then
  pytest -q -o addopts= tests/
else
  python3 -m pytest -q -o addopts= tests/
fi

echo
echo "Limbo OK — evidence-gap matrix verified and tests pass."
