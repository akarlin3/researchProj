#!/usr/bin/env bash
# Build Project Levy manuscript: run consistency gate against results/levy_metrics.json, then compile levy.pdf.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

echo "== Running consistency gate =="
"$PY" "$HERE/consistency.py"

cd "$HERE"
if command -v pdflatex >/dev/null 2>&1; then
  echo "== Compiling levy.tex with pdflatex (x2) =="
  pdflatex -interaction=nonstopmode -halt-on-error levy.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error levy.tex >/dev/null
  rm -f levy.aux levy.log levy.out
  echo "Built $HERE/levy.pdf"
elif command -v tectonic >/dev/null 2>&1; then
  echo "== Compiling levy.tex with tectonic =="
  tectonic levy.tex
  rm -f levy.aux levy.log levy.out
  echo "Built $HERE/levy.pdf"
else
  echo "FATAL: Neither pdflatex nor tectonic found on PATH" >&2
  exit 1
fi
