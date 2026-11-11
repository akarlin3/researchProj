"""Tests for the Project Limbo topical review, citation gate, figures, and manuscript architecture."""
import hashlib
import importlib.util
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location("verify_citations", ROOT / "verify_citations.py")
vc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vc)

BIB_PATH = ROOT / "paper" / "refs.bib"
TEX_PATH = ROOT / "paper" / "limbo.tex"
PDF_PATH = ROOT / "paper" / "limbo.pdf"

BIB = vc.parse_bib(BIB_PATH.read_text())
LEDGER = vc.parse_ledger((ROOT / "CITATIONS.md").read_text())


def test_gate_passes_offline():
    """The hard gate exits 0: zero unverifiable entries and zero phantom citations."""
    assert vc.main([]) == 0


def test_every_entry_has_resolvable_identifier():
    """GATE 1+3: every bib entry has a well-formed doi / arXiv / url."""
    bad = []
    for key, fields in BIB.items():
        ident = vc.identifier_of(fields)
        if ident is None or not vc.id_well_formed(*ident):
            bad.append(key)
    assert not bad, f"entries without a resolvable identifier: {bad}"


def test_bib_and_ledger_keys_match():
    """GATE 2: no orphan citations on either side."""
    assert set(BIB) == set(LEDGER), (
        f"bib-only={set(BIB) - set(LEDGER)}  ledger-only={set(LEDGER) - set(BIB)}"
    )


def test_every_claim_nonempty():
    assert all(claim.strip() for claim in LEDGER.values())


def test_no_duplicate_citekeys():
    """A duplicated @key would silently overwrite; guard against it."""
    raw = BIB_PATH.read_text()
    keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", raw)
    dupes = {k for k in keys if keys.count(k) > 1}
    assert not dupes, f"duplicate citekeys: {dupes}"


def test_taxonomy_buckets_all_represented():
    """Core taxonomy pillars across qMRI physics, UQ paradigms, benchmarks, and RT are represented."""
    representatives = {
        "classical-fisher-crlb": "alexander2008",
        "bayesian-qmri": "gustafsson2018",
        "amortized-dl-sbi": "hermans2022",
        "conformal-prediction": "angelopoulos2021",
        "estimation-uq-ivim": "casali2025",
        "biomarker-reliability": "sun2019",
        "open-benchmarks-osipi": "vanhoudt2024osipi",
        "value-of-information": "vickers2006",
        "robust-rt-propagation": "unkelbach2018",
        "adaptive-rt-mrlinac": "raaymakers2017",
    }
    missing = {bucket: key for bucket, key in representatives.items() if key not in BIB}
    assert not missing, f"taxonomy buckets missing a representative entry: {missing}"


def test_citation_base_is_comprehensive():
    """Authoritative topical review carries >= 100 verified primary references."""
    assert len(BIB) >= 100, f"only {len(BIB)} verified entries; expected >= 100"


def test_taxonomy_doc_exists_and_names_the_axis():
    taxo = (ROOT / "TAXONOMY.md").read_text().lower()
    for token in ("trust", "value of information", "action"):
        assert token in taxo, f"TAXONOMY.md does not name the survey axis term: {token!r}"


def test_manuscript_and_survey_citations_all_resolve():
    """GATE 5: every \\cite{} key in SURVEY.md and paper/limbo.tex resolves in paper/refs.bib."""
    for path in (ROOT / "SURVEY.md", TEX_PATH):
        assert path.exists(), f"missing prose artifact: {path}"
        cited = set()
        for m in re.finditer(r"\\cite[a-zA-Z*]*\{([^}]*)\}", path.read_text()):
            cited.update(k.strip() for k in m.group(1).split(",") if k.strip())
        assert cited, f"{path.name} cites nothing"
        phantom = cited - set(BIB)
        assert not phantom, f"phantom citations in {path.name}: {phantom}"

    tex_cited = set()
    for m in re.finditer(r"\\cite[a-zA-Z*]*\{([^}]*)\}", TEX_PATH.read_text()):
        tex_cited.update(k.strip() for k in m.group(1).split(",") if k.strip())
    assert len(tex_cited) >= 95, f"expected comprehensive literature synthesis in limbo.tex, got {len(tex_cited)}"


def test_manuscript_six_section_architecture_and_checklist():
    """Verify six-section topical review structure, two synthesis tables, and 8-point checklist."""
    tex = TEX_PATH.read_text()
    sections = re.findall(r"\\section\{([^}]+)\}", tex)
    assert len(sections) == 6, f"expected 6 top-level sections, found {len(sections)}: {sections}"
    assert "\\label{tab:paradigms}" in tex
    assert "\\label{tab:benchmarks}" in tex
    for idx in range(1, 9):
        assert f"C{idx}." in tex, f"missing reporting checklist item C{idx}"


def test_figures_and_compiled_pdf_exist_and_are_valid():
    """Verify figure generation script, three vector concept PDFs, and compiled manuscript PDF."""
    assert (ROOT / "scripts" / "make_review_figures.py").exists()
    expected_figs = (
        "fig1_uq_taxonomy_pipeline.pdf",
        "fig2_paradigm_comparison.pdf",
        "fig3_rt_propagation.pdf",
    )
    tex = TEX_PATH.read_text()
    for fname in expected_figs:
        fpath = ROOT / "figures" / fname
        assert fpath.exists(), f"missing vector figure: {fpath}"
        assert fpath.stat().st_size > 5_000, f"figure unexpectedly small: {fpath}"
        assert fpath.read_bytes()[:5] == b"%PDF-", f"invalid PDF header in {fpath}"
        assert fname in tex, f"figure {fname} not included in paper/limbo.tex"

    assert PDF_PATH.exists(), "compiled paper/limbo.pdf missing"
    assert PDF_PATH.stat().st_size > 100_000, "compiled paper/limbo.pdf unexpectedly small"
    assert PDF_PATH.read_bytes()[:5] == b"%PDF-", "invalid PDF header in paper/limbo.pdf"


def test_vendored_iop_assets_integrity():
    """Verify unmodified LPPL iopjournal.cls and orcid.pdf provenance hashes in paper/."""
    cls_sha = hashlib.sha256((ROOT / "paper" / "iopjournal.cls").read_bytes()).hexdigest()
    orcid_sha = hashlib.sha256((ROOT / "paper" / "orcid.pdf").read_bytes()).hexdigest()
    assert cls_sha == "0fa5404542b8ba606b9c63a55cd818733cf259cb93ea34198a4bdd8d665f4b94"
    assert orcid_sha == "7276a964b7439d1a69b55f63568a0f4f2126874712d3850d242dde3e2394047f"


def test_distinctness_from_augur_is_stated():
    """CP0 distinctness must remain documented in ASSUMPTIONS.md."""
    assumptions = (ROOT / "ASSUMPTIONS.md").read_text().lower()
    assert "augur" in assumptions and "distinct" in assumptions
