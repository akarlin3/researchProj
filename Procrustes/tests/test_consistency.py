"""End-to-end artifact, consistency-gate, citation, and scope-isolation tests."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_TOKENS = ("ivim", "gauge", "sextant", "lebihan", "casali", "osipi")


def test_required_artifacts_exist_and_nonempty() -> None:
    expected = [
        ROOT / "procrustes" / "data" / "nmr_cpmg_benchmark.npz",
        ROOT / "results" / "procrustes_results.json",
        ROOT / "figures" / "fig1_aliasing_mechanism.pdf",
        ROOT / "figures" / "fig2_coverage_vs_epsilon.pdf",
        ROOT / "figures" / "fig3_residual_diagnostic.pdf",
        ROOT / "figures" / "fig4_physical_benchmark.pdf",
        ROOT / "paper" / "figures" / "fig1_aliasing_mechanism.pdf",
        ROOT / "paper" / "figures" / "fig2_coverage_vs_epsilon.pdf",
        ROOT / "paper" / "figures" / "fig3_residual_diagnostic.pdf",
        ROOT / "paper" / "figures" / "fig4_physical_benchmark.pdf",
        ROOT / "paper" / "procrustes.tex",
        ROOT / "paper" / "numbers.tex",
        ROOT / "paper" / "procrustes.pdf",
    ]
    for path in expected:
        assert path.exists(), f"Missing artifact: {path}"
        assert path.stat().st_size > 512, f"Artifact unexpectedly small/empty: {path}"


def test_manuscript_consistency_gate_passes() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT / "paper" / "consistency.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"consistency.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "CONSISTENCY GATE: PASS" in res.stdout


def test_citation_verification_gate_passes() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT / "paper" / "verify_citations.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"verify_citations.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "CITATION GATE: PASS" in res.stdout


def test_zero_sibling_or_domain_overlap_across_project() -> None:
    scan_exts = {".py", ".md", ".tex", ".bib", ".json", ".toml", ".sh"}
    skip_files = {
        Path(__file__).resolve(),
        (ROOT / "paper" / "consistency.py").resolve(),
        (ROOT / "paper" / "verify_citations.py").resolve(),
    }
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in scan_exts:
            continue
        if path.resolve() in skip_files or ".egg-info" in str(path) or "__pycache__" in str(path):
            continue
        text = path.read_text(errors="ignore")
        for tok in FORBIDDEN_TOKENS:
            assert not re.search(rf"\b{tok}\b", text, re.I), (
                f"Forbidden overlap token {tok!r} found in {path.relative_to(ROOT)}"
            )
