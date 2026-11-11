#!/usr/bin/env bash
# Build Project Procrustes manuscript:
#   1. Run consistency.py (regenerates numbers.tex from results/procrustes_results.json + verifies 100% parity)
#   2. Verify citations and standalone scope isolation
#   3. Compile procrustes.tex -> procrustes.pdf via pdflatex + bibtex
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

PY="${PYTHON:-/home/antigravity/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

echo "== [1/3] Running consistency gate (numbers.tex + parity invariants) =="
"$PY" "$HERE/consistency.py"

echo "== [2/3] Verifying citations & scope isolation =="
"$PY" "$HERE/verify_citations.py"

echo "== [3/3] Compiling procrustes.tex -> procrustes.pdf =="
cd "$HERE"
pdflatex -interaction=nonstopmode -halt-on-error procrustes.tex >/dev/null
bibtex procrustes >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error procrustes.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error procrustes.tex >/dev/null

echo "BUILD GREEN: $HERE/procrustes.pdf"
