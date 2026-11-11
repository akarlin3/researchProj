#!/usr/bin/env bash
# Build the Project Forge manuscript & cover letter: run the traceability gate, regenerate figures, then compile.
#
#   1. python consistency.py          regenerate numbers.tex from results/forge_benchmark.json + verify
#   2. python -m forge.make_figures   regenerate figures/*.pdf (fig1..fig4)
#   3. pdflatex forge.tex (x2)        compile to paper/forge.pdf
#   4. pdflatex cover_letter.tex      compile to paper/cover_letter.pdf
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORGE_ROOT="$(dirname "$HERE")"

if [ -x "/home/antigravity/.venv/bin/python" ]; then
  PY="/home/antigravity/.venv/bin/python"
elif [ -n "${PYTHON:-}" ] && [ -x "${PYTHON}" ]; then
  PY="${PYTHON}"
else
  PY="python3"
fi

echo "== consistency gate (numbers trace to results/forge_benchmark.json) =="
"$PY" "$HERE/consistency.py"

echo "== figures (regenerate vector PDFs in figures/) =="
PYTHONPATH="$FORGE_ROOT:${PYTHONPATH:-}" "$PY" -m forge.make_figures

cd "$HERE"
if command -v pdflatex >/dev/null 2>&1; then
  echo "== compiling forge.tex with pdflatex (x2) =="
  pdflatex -interaction=nonstopmode -halt-on-error forge.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error forge.tex >/dev/null
  echo "built paper/forge.pdf"
  if [ -f "cover_letter.tex" ]; then
    echo "== compiling cover_letter.tex with pdflatex =="
    pdflatex -interaction=nonstopmode -halt-on-error cover_letter.tex >/dev/null
    echo "built paper/cover_letter.pdf"
  fi
elif command -v tectonic >/dev/null 2>&1; then
  echo "== compiling forge.tex with tectonic =="
  tectonic forge.tex
  echo "built paper/forge.pdf"
  if [ -f "cover_letter.tex" ]; then
    tectonic cover_letter.tex
    echo "built paper/cover_letter.pdf"
  fi
else
  echo "== no LaTeX engine found; skipping PDF compile =="
  exit 1
fi
