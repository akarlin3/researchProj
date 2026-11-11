"""Tests for deterministic experiment execution, generated artifacts, and clean-room independence."""
from __future__ import annotations

import ast
import json
from pathlib import Path

from levy import experiments

LEVY_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {"sextant", "sextant_core", "gauge", "datum", "caliper", "vernier", "ouroboros"}


def test_strict_independence_from_sibling_packages():
    """Verify no module in Levy/levy or Levy/tests imports IVIM or sibling packages."""
    py_files = list((LEVY_ROOT / "levy").glob("*.py")) + list((LEVY_ROOT / "tests").glob("*.py"))
    assert len(py_files) >= 8
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_IMPORTS, f"Forbidden import {node.module} in {py_file}"


def test_deterministic_mini_driver(tmp_path: Path):
    """Verify run_all_experiments is strictly deterministic across repeated invocations."""
    out1 = tmp_path / "m1.json"
    out2 = tmp_path / "m2.json"
    fig_dir = tmp_path / "figs"

    r1 = experiments.run_all_experiments(
        seed=20261111, n_realizations=30, output_json=out1, figures_dir=fig_dir, max_workers=1
    )
    r2 = experiments.run_all_experiments(
        seed=20261111, n_realizations=30, output_json=out2, figures_dir=fig_dir, max_workers=1
    )

    assert r1["experiment1"]["mc_snr_schedule_sweep"] == r2["experiment1"]["mc_snr_schedule_sweep"]
    assert r1["experiment2"]["mc_gaussian_separation"] == r2["experiment2"]["mc_gaussian_separation"]
    assert r1["experiment3"]["cells"] == r2["experiment3"]["cells"]
    for pdf_name in (
        "fig1_fim_collinearity.pdf",
        "fig2_alpha_railing.pdf",
        "fig3_conformal_recovery.pdf",
    ):
        assert (fig_dir / pdf_name).exists()
        assert (fig_dir / pdf_name).stat().st_size > 1000


def test_full_results_json_and_figures_present():
    """Verify full N=5,000 results file and figures match required study specifications."""
    metrics_path = LEVY_ROOT / "results" / "levy_metrics.json"
    assert metrics_path.exists(), "levy_metrics.json missing; run python -m levy.experiments"
    data = json.loads(metrics_path.read_text())

    meta = data["metadata"]
    assert meta["seed"] == 20261111
    assert meta["n_realizations"] == 5000
    assert meta["snr_sweep"] == [10, 20, 30, 50, 100]

    for pdf_name in (
        "fig1_fim_collinearity.pdf",
        "fig2_alpha_railing.pdf",
        "fig3_conformal_recovery.pdf",
    ):
        pdf_path = LEVY_ROOT / "figures" / pdf_name
        assert pdf_path.exists(), f"Missing figure {pdf_name}"
        assert pdf_path.read_bytes()[:4] == b"%PDF"
