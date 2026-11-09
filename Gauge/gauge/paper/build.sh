#!/usr/bin/env bash
# Build the Gauge MRM resubmission package (MRM-26-27626) and run the GATE 3 consistency check.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

echo "[1/5] GATE 3 consistency check (numbers trace to gated CP printouts)"
python consistency.py

compile_tex_bib() {
    local base="$1"
    if command -v tectonic >/dev/null 2>&1; then
        tectonic "${base}.tex"
    else
        pdflatex -interaction=nonstopmode -halt-on-error "${base}.tex" >/dev/null
        bibtex "${base}" >/dev/null
        pdflatex -interaction=nonstopmode -halt-on-error "${base}.tex" >/dev/null
        pdflatex -interaction=nonstopmode -halt-on-error "${base}.tex" >/dev/null
    fi
}

compile_tex_nobib() {
    local base="$1"
    if command -v tectonic >/dev/null 2>&1; then
        tectonic "${base}.tex"
    else
        pdflatex -interaction=nonstopmode -halt-on-error "${base}.tex" >/dev/null
        pdflatex -interaction=nonstopmode -halt-on-error "${base}.tex" >/dev/null
    fi
}

echo "[2/5] compiling main manuscript -> gauge_main_MRM.pdf"
compile_tex_bib gauge_v3_revised
cp -f gauge_v3_revised.pdf gauge_main_MRM.pdf
cp -f gauge_v3_revised.pdf gauge_v3_revised_R2.pdf
cp -f gauge_v3_revised.tex gauge_v3_revised_FIXED.tex

echo "[3/5] compiling standalone Supporting Information -> gauge_supporting_information.pdf"
compile_tex_nobib gauge_supporting_information

echo "[4/5] compiling response to reviewers -> response_to_reviewers.pdf"
compile_tex_nobib response_to_reviewers
cp -f response_to_reviewers.pdf Gauge_MRM_response_to_reviewers.pdf

echo "[5/5] compiling resubmission cover letter -> cover_letter_resubmission.pdf"
cp -f cover_letter_resubmission.tex Gauge_MRM_cover_letter.tex
compile_tex_nobib cover_letter_resubmission
cp -f cover_letter_resubmission.pdf Gauge_MRM_cover_letter.pdf

echo "built:"
echo "  - $HERE/gauge_main_MRM.pdf"
echo "  - $HERE/gauge_supporting_information.pdf"
echo "  - $HERE/response_to_reviewers.pdf"
echo "  - $HERE/cover_letter_resubmission.pdf"
