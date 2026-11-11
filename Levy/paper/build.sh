#!/usr/bin/env bash
# Build Project Levy manuscript: run consistency & citation gates, then compile levy.pdf with BibTeX.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "/home/antigravity/.venv/bin/python" ]; then
  PY="/home/antigravity/.venv/bin/python"
else
  PY="python3"
fi

echo "== Running consistency gate =="
"$PY" "$HERE/consistency.py"

echo "== Running bibliography & citation gate =="
"$PY" "$HERE/verify_citations.py"

cd "$HERE"
if command -v pdflatex >/dev/null 2>&1; then
  echo "== Compiling levy.tex with pdflatex + bibtex =="
  rm -f levy.aux levy.bbl levy.blg levy.log levy.out
  pdflatex -interaction=nonstopmode -halt-on-error levy.tex >/dev/null
  bibtex levy >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error levy.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error levy.tex >/dev/null
  rm -f levy.aux levy.bbl levy.blg levy.log levy.out
  echo "Built $HERE/levy.pdf"
elif command -v tectonic >/dev/null 2>&1; then
  echo "== Compiling levy.tex with tectonic =="
  tectonic levy.tex
  rm -f levy.aux levy.bbl levy.blg levy.log levy.out
  echo "Built $HERE/levy.pdf"
else
  echo "FATAL: Neither pdflatex nor tectonic found on PATH" >&2
  exit 1
fi
