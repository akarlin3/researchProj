#!/usr/bin/env bash
# build.sh — compile Limbo/paper/limbo.tex -> Limbo/paper/limbo.pdf,
# gated on verify_citations.py and audited for zero undefined citations / overfull boxes.
# Pass --online to also HEAD-check that every DOI/arXiv/URL resolves live.
set -euo pipefail
cd "$(dirname "$0")"

ONLINE=""
[[ "${1:-}" == "--online" ]] && ONLINE="--online"

echo "== Limbo citation gate (build precondition) =="
python3 verify_citations.py $ONLINE

echo
echo "== Compiling paper/limbo.tex (pdflatex -> bibtex -> pdflatex -> pdflatex) =="
if command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then
  (
    cd paper
    pdflatex -interaction=nonstopmode -halt-on-error limbo.tex >/dev/null
    bibtex limbo
    pdflatex -interaction=nonstopmode -halt-on-error limbo.tex >/dev/null
    pdflatex -interaction=nonstopmode -halt-on-error limbo.tex >/dev/null
  )
  if grep -iE "Citation .* undefined|Reference .* undefined|There were undefined|(Overfull|Underfull) \\\\[hv]box" paper/limbo.log; then
    echo "ERROR: Undefined citations/references or Overfull/Underfull boxes detected in paper/limbo.log" >&2
    exit 1
  fi
  if [[ -f paper/cover_letter.tex ]]; then
    echo "== Compiling paper/cover_letter.tex -> paper/cover_letter.pdf =="
    (
      cd paper
      pdflatex -interaction=nonstopmode -halt-on-error cover_letter.tex >/dev/null
      pdflatex -interaction=nonstopmode -halt-on-error cover_letter.tex >/dev/null
    )
    if grep -iE "Citation .* undefined|Reference .* undefined|There were undefined|(Overfull|Underfull) \\\\[hv]box" paper/cover_letter.log; then
      echo "ERROR: Undefined references or Overfull/Underfull boxes detected in paper/cover_letter.log" >&2
      exit 1
    fi
  fi
elif command -v tectonic >/dev/null 2>&1; then
  (cd paper && tectonic limbo.tex && [[ ! -f cover_letter.tex ]] || tectonic cover_letter.tex)
else
  echo "ERROR: neither pdflatex+bibtex nor tectonic found to compile paper/limbo.tex" >&2
  exit 1
fi

echo "Built clean: $(pwd)/paper/limbo.pdf and $(pwd)/paper/cover_letter.pdf"
