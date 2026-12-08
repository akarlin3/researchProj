"""End-to-end artifact and scope-isolation tests for Procrustes."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_TOKENS = ("ivim", "gauge", "sextant", "lebihan", "casali", "osipi")


def test_required_artifacts_exist_and_nonempty() -> None:
    expected = [
        ROOT / "procrustes" / "data" / "nmr_cpmg_benchmark.npz",
        ROOT / "results" / "procrustes_results.json",
    ]
    for path in expected:
        assert path.exists(), f"Missing artifact: {path}"
        assert path.stat().st_size > 512, f"Artifact unexpectedly small/empty: {path}"


def test_zero_sibling_or_domain_overlap_across_project() -> None:
    scan_exts = {".py", ".md", ".json", ".toml", ".sh"}
    skip_files = {Path(__file__).resolve()}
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
