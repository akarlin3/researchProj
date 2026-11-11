"""Tests for deterministic experiment execution, in-vivo subsampling, generated artifacts, and clean-room independence."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from levy import experiments, invivo

LEVY_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {"sextant", "sextant_core", "gauge", "datum", "caliper", "vernier", "ouroboros"}
REQUIRED_PDFS = (
    "fig1_fim_collinearity.pdf",
    "fig2_alpha_railing.pdf",
    "fig3_conformal_recovery.pdf",
    "fig4_invivo_highb_transition.pdf",
)


def test_strict_independence_from_sibling_packages():
    """Verify no module in Levy/levy, Levy/tests, or Levy/paper imports IVIM or sibling packages."""
    py_files = (
        list((LEVY_ROOT / "levy").glob("*.py"))
        + list((LEVY_ROOT / "tests").glob("*.py"))
        + list((LEVY_ROOT / "paper").glob("*.py"))
    )
    assert len(py_files) >= 10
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


def test_invivo_slice_and_subsampling_invariants():
    """Verify CFIN multi-shell slice loader, noise floors, and deterministic Experiment 4 invariants."""
    sl = invivo.load_cfin_slice()
    assert sl["shells"].tolist() == [float(b) for b in range(0, 3200, 200)]
    assert int(np.sum(sl["brain_mask"])) >= 2500
    assert int(np.sum(sl["wm_mask"])) >= 500
    assert int(np.sum(sl["gm_mask"])) >= 500
    assert int(np.sum(sl["csf_mask"])) >= 100
    assert 1.0 < sl["sigma_bg"] < sl["sigma_vent"] < 15.0

    e4_a = invivo.run_experiment4(np.random.SeedSequence([20261111, 4]), n_cqr_samples=240)
    e4_b = invivo.run_experiment4(np.random.SeedSequence([20261111, 4]), n_cqr_samples=240)
    assert e4_a["models"]["ctrw_3p"]["highb_3000"]["wm"] == e4_b["models"]["ctrw_3p"]["highb_3000"]["wm"]

    for mkey in ("ctrw_4p", "ctrw_3p", "kww"):
        clin_rail = e4_a["models"][mkey]["clinical_1000"]["all_brain"]["railing_total_rate"]
        high_rail = e4_a["models"][mkey]["highb_3000"]["all_brain"]["railing_total_rate"]
        assert high_rail < 0.55 * clin_rail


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
    assert r1["experiment4"]["models"] == r2["experiment4"]["models"]
    for pdf_name in REQUIRED_PDFS:
        assert (fig_dir / pdf_name).exists()
        assert (fig_dir / pdf_name).stat().st_size > 1000


def test_full_results_json_figures_and_manuscript_gates():
    """Verify full N=5,000 + in-vivo results, all 4 figures, consistency gate, and citation gate."""
    metrics_path = LEVY_ROOT / "results" / "levy_metrics.json"
    assert metrics_path.exists(), "levy_metrics.json missing; run python -m levy.experiments"
    data = json.loads(metrics_path.read_text())

    meta = data["metadata"]
    assert meta["seed"] == 20261111
    assert meta["n_realizations"] == 5000
    assert meta["snr_sweep"] == [10, 20, 30, 50, 100]
    assert "experiment4" in data

    for pdf_name in REQUIRED_PDFS:
        pdf_path = LEVY_ROOT / "figures" / pdf_name
        assert pdf_path.exists(), f"Missing figure {pdf_name}"
        assert pdf_path.read_bytes()[:4] == b"%PDF"

    proc_cons = subprocess.run(
        [sys.executable, str(LEVY_ROOT / "paper" / "consistency.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_cons.returncode == 0, f"consistency.py failed:\n{proc_cons.stdout}\n{proc_cons.stderr}"

    proc_cit = subprocess.run(
        [sys.executable, str(LEVY_ROOT / "paper" / "verify_citations.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_cit.returncode == 0, f"verify_citations.py failed:\n{proc_cit.stdout}\n{proc_cit.stderr}"
