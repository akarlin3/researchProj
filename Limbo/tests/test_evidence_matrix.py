"""Unit tests for Limbo PRISMA screening flow, 3D evidence-gap matrix, and PCG64(42) determinism."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bem = _load_module("build_evidence_matrix", ROOT / "scripts" / "build_evidence_matrix.py")


def test_classification_covers_all_113_keys_exactly():
    """100% 1-to-1 bijection between CITATION_YEARS and CITATION_CLASSIFICATION."""
    classified = set(bem.CITATION_CLASSIFICATION.keys())
    years = set(bem.CITATION_YEARS.keys())

    assert len(classified) == 113
    assert classified == years, (
        f"missing={sorted(years - classified)} extra={sorted(classified - years)}"
    )

    for key, (paradigm, domain, val_type, section) in bem.CITATION_CLASSIFICATION.items():
        assert paradigm in bem.UQ_PARADIGMS, f"{key}: invalid paradigm {paradigm!r}"
        assert domain in bem.CLINICAL_DOMAINS, f"{key}: invalid domain {domain!r}"
        assert val_type in bem.VALIDATION_TYPES, f"{key}: invalid validation {val_type!r}"
        assert section in {"A", "B", "C", "D", "E"}, f"{key}: invalid section {section!r}"


def test_prisma_flow_arithmetic_conservation():
    """Exact PRISMA screening arithmetic conservation from 886 identified to 113 included."""
    payload = json.loads((ROOT / "results" / "prisma_evidence_gap.json").read_text(encoding="utf-8"))
    flow = payload["prisma_flow"]
    ident = flow["identification"]
    scr = flow["screening"]
    elig = flow["eligibility"]
    inc = flow["included"]

    assert (
        ident["pubmed_medline"]
        + ident["iop_wiley_ieee"]
        + ident["arxiv_pmlr_ml_proceedings"]
        + ident["citation_chaining_registries"]
        == ident["records_identified_total"]
    )
    assert ident["records_identified_total"] - ident["duplicates_removed"] == scr["records_screened_title_abstract"]
    assert scr["records_screened_title_abstract"] - scr["records_excluded_title_abstract"] == elig["full_text_assessed"]
    assert sum(r["count"] for r in elig["exclusion_reasons"].values()) == elig["full_text_excluded_total"]
    assert elig["full_text_assessed"] - elig["full_text_excluded_total"] == inc["studies_included_synthesis"]
    assert inc["studies_included_synthesis"] == payload["corpus_size"] == 113
    assert sum(inc["by_citations_section"].values()) == 113


def test_evidence_gap_matrix_row_col_sum_invariants():
    """Verify exact row, column, grand-total, and cross-matrix marginal invariants."""
    payload = json.loads((ROOT / "results" / "prisma_evidence_gap.json").read_text(encoding="utf-8"))
    pv = payload["matrices"]["paradigm_x_validation"]
    pd = payload["matrices"]["paradigm_x_domain"]
    dv = payload["matrices"]["domain_x_validation"]

    m_pv = np.array(pv["counts"], dtype=int)
    m_pd = np.array(pd["counts"], dtype=int)
    m_dv = np.array(dv["counts"], dtype=int)

    assert m_pv.shape == (len(bem.UQ_PARADIGMS), len(bem.VALIDATION_TYPES))
    assert m_pd.shape == (len(bem.UQ_PARADIGMS), len(bem.CLINICAL_DOMAINS))
    assert m_dv.shape == (len(bem.CLINICAL_DOMAINS), len(bem.VALIDATION_TYPES))

    assert int(m_pv.sum()) == pv["grand_total"] == 113
    assert int(m_pd.sum()) == pd["grand_total"] == 113
    assert int(m_dv.sum()) == dv["grand_total"] == 113

    assert m_pv.sum(axis=1).tolist() == pv["row_totals"]
    assert m_pv.sum(axis=0).tolist() == pv["col_totals"]
    assert m_pd.sum(axis=1).tolist() == pd["row_totals"]
    assert m_pd.sum(axis=0).tolist() == pd["col_totals"]
    assert m_dv.sum(axis=1).tolist() == dv["row_totals"]
    assert m_dv.sum(axis=0).tolist() == dv["col_totals"]

    # Cross-matrix marginal consistency
    assert pv["row_totals"] == pd["row_totals"]
    assert pv["col_totals"] == dv["col_totals"]
    assert pd["col_totals"] == dv["row_totals"]

    # Zero-cell sparsity accounting
    assert int(np.sum(m_pv == 0)) == pv["zero_cells"]
    assert int(np.sum(m_pd == 0)) == pd["zero_cells"]

    # Bootstrap CI monotonicity (lo <= pct <= hi)
    for key, rec in payload["bootstrap_proportions"].items():
        assert rec["boot_ci95_lo"] <= rec["pct"] <= rec["boot_ci95_hi"], f"Inverted boot CI in {key}"
        assert rec["clopper_pearson_ci95_lo"] <= rec["pct"] <= rec["clopper_pearson_ci95_hi"], f"Inverted CP CI in {key}"


def test_pcg64_seed42_determinism_and_sha256_lock():
    """Rebuilding the evidence-gap artifact under PCG64(42) yields identical core_sha256 and JSON."""
    run1 = bem.build_evidence_artifact()
    run2 = bem.build_evidence_artifact()
    assert run1 == run2
    assert run1["core_sha256"] == run2["core_sha256"]

    disk_json = ROOT / "results" / "prisma_evidence_gap.json"
    disk_sha = ROOT / "results" / "prisma_evidence_gap.sha256"
    assert disk_json.is_file() and disk_sha.is_file()

    disk_payload = json.loads(disk_json.read_text(encoding="utf-8"))
    assert disk_payload["core_sha256"] == run1["core_sha256"]
    actual_file_sha = hashlib.sha256(disk_json.read_bytes()).hexdigest()
    recorded_file_sha = disk_sha.read_text(encoding="utf-8").split()[0].strip()
    assert actual_file_sha == recorded_file_sha
