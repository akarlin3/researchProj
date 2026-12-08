"""Tests for the Project Limbo taxonomy artifacts and computational scripts."""
from __future__ import annotations

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_taxonomy_doc_exists_and_names_the_axis():
    taxo = (ROOT / "TAXONOMY.md").read_text(encoding="utf-8").lower()
    for token in ("trust", "value of information", "action"):
        assert token in taxo, f"TAXONOMY.md does not name the survey axis term: {token!r}"


def test_reporting_checklist_items_present_in_taxonomy():
    taxo = (ROOT / "TAXONOMY.md").read_text(encoding="utf-8")
    for idx in range(1, 9):
        assert f"C{idx}." in taxo, f"TAXONOMY.md missing checklist item C{idx}"


def test_reproducible_scripts_exist():
    for rel in (
        "scripts/build_evidence_matrix.py",
        "scripts/make_review_figures.py",
        "scripts/make_evidence_gap_figure.py",
    ):
        path = ROOT / rel
        assert path.is_file() and path.stat().st_size > 1_000, f"missing script: {path}"


def test_assumptions_and_survey_exist():
    assumptions = (ROOT / "ASSUMPTIONS.md").read_text(encoding="utf-8").lower()
    assert "augur" in assumptions and "distinct" in assumptions
    survey = (ROOT / "SURVEY.md").read_text(encoding="utf-8")
    assert len(survey) > 1_000
