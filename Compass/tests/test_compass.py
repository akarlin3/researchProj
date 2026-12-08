"""Deterministic v1.0.0 verification suite for Compass."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import pytest

from compass.benchmark import DEFAULT_SEED, run_compass_benchmark, verify_consistency
from compass.cli import main as cli_main
from compass.data_loader import load_ivim_protocols, verify_cache_integrity
from compass.designer import (
    AdaptiveMeasurementDesigner,
    rician_fisher_attenuation,
)
from compass.forward import PARAM_LOWER, PARAM_UPPER, ivim_jacobian, ivim_signal, simulate_rician_signal

ROOT = Path(__file__).resolve().parent.parent


def test_cache_integrity_and_schema() -> None:
    manifest = verify_cache_integrity()
    assert manifest["data_source"] in ("public_cached", "synthetic_fallback")
    protocols = load_ivim_protocols()
    assert set(protocols["tissue_priors"].keys()) == {"liver", "pancreas", "kidney", "tumor"}
    assert len(protocols["schedules"]["osipi_clinical_8b"]) == 8
    assert len(protocols["schedules"]["osipi_clinical_16b"]) == 16


def test_rician_fisher_attenuation_monotone_with_snr() -> None:
    sig = np.array([0.05, 0.25, 1.0])
    eff = rician_fisher_attenuation(sig, sigma=0.10)
    assert eff[0] < eff[1] < eff[2]
    assert 0.0 < eff[0] < 0.30 and eff[2] > 0.95


def test_analytic_jacobian_matches_finite_differences() -> None:
    b = np.array([0.0, 15.0, 50.0, 150.0, 400.0, 900.0])
    theta = np.array([1.0, 0.22, 1.1e-3, 2.8e-2])
    jac = ivim_jacobian(b, theta)
    eps = np.array([1e-6, 1e-6, 1e-7, 1e-6])
    fd = np.zeros_like(jac)
    for k in range(4):
        step = np.zeros(4)
        step[k] = eps[k]
        fd[:, k] = (ivim_signal(b, theta + step) - ivim_signal(b, theta - step)) / (2.0 * eps[k])
    np.testing.assert_allclose(jac, fd, rtol=1e-5, atol=1e-7)


def test_designer_respects_budget_bounds_and_adapts_by_tissue() -> None:
    protocols = load_ivim_protocols()
    pool = np.asarray(protocols["schedules"]["candidate_pool"], dtype=np.float64)
    designer = AdaptiveMeasurementDesigner(total_budget=8, candidate_bvalues=pool, barrier_weight=0.35)
    rng_l = np.random.default_rng(np.random.PCG64(11))
    rng_t = np.random.default_rng(np.random.PCG64(11))
    liver_b, tumor_b = [], []
    for _ in range(12):
        r_l = designer.run_adaptive_voxel(np.array([1.0, 0.25, 1.1e-3, 0.050]), snr=40.0, rng=rng_l)
        r_t = designer.run_adaptive_voxel(np.array([1.0, 0.12, 0.9e-3, 0.009]), snr=40.0, rng=rng_t)
        assert r_l.b_values.shape == (8,)
        assert np.all(r_l.theta_hat >= PARAM_LOWER - 1e-9) and np.all(r_l.theta_hat <= PARAM_UPPER + 1e-9)
        liver_b.extend(r_l.b_values[len(designer.pilot_bvalues) :].tolist())
        tumor_b.extend(r_t.b_values[len(designer.pilot_bvalues) :].tolist())
    assert float(np.median(tumor_b)) > float(np.median(liver_b))


def test_cli_entry_point(capsys) -> None:
    rc = cli_main(["--tissue", "liver", "--budget", "8", "--snr", "40", "--seed", "20261205"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tissue"] == "liver"
    assert payload["rician_aware"] is True
    assert len(payload["b_values"]) == 8


def test_cli_help(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["--help"])
    assert excinfo.value.code == 0
    help_text = capsys.readouterr().out
    for flag in (
        "--next-b",
        "--history-csv",
        "--history-json",
        "--candidates",
        "--candidates-json",
        "--prior-bounds-json",
        "--barrier-weight",
        "--rician-aware",
        "--gaussian-only",
        "--format",
        "--out",
    ):
        assert flag in help_text


def test_cli_next_b_step_by_step_csv_and_json(tmp_path: Path, capsys) -> None:
    theta_true = np.array([1.0, 0.12, 9.0e-4, 1.0e-2], dtype=np.float64)
    rng = np.random.default_rng(np.random.PCG64(777))
    b_hist = [0.0, 25.0, 120.0, 600.0]
    y_hist = simulate_rician_signal(np.asarray(b_hist), theta_true, snr=40.0, rng=rng).tolist()

    csv_path = tmp_path / "history.csv"
    json_path = tmp_path / "history.json"
    out_json = tmp_path / "step.json"
    out_csv = tmp_path / "step.csv"

    # Run 3 sequential scanner steps alternating CSV and JSON I/O
    for step in range(3):
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["b", "y"])
            for bv, yv in zip(b_hist, y_hist):
                w.writerow([bv, yv])

        json_path.write_text(
            json.dumps([{"b": bv, "y": yv} for bv, yv in zip(b_hist, y_hist)], indent=2),
            encoding="utf-8",
        )

        # Call via CSV history -> JSON output file
        rc1 = cli_main(
            [
                "--next-b",
                "--history-csv",
                str(csv_path),
                "--snr",
                "40",
                "--format",
                "json",
                "--out",
                str(out_json),
            ]
        )
        assert rc1 == 0
        rec_j = json.loads(out_json.read_text(encoding="utf-8"))

        # Call via JSON history -> CSV output file and verify identical recommendation
        rc2 = cli_main(
            [
                "--next-b",
                "--history-json",
                str(json_path),
                "--snr",
                "40",
                "--format",
                "csv",
                "--out",
                str(out_csv),
            ]
        )
        assert rc2 == 0
        with out_csv.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 1
        rec_c = rows[0]

        assert rec_j["n_observations"] == len(b_hist)
        assert float(rec_c["next_b"]) == pytest.approx(rec_j["next_b"], abs=1e-6)
        assert rec_j["expected_dstar_rel_crlb"] <= rec_j["current_dstar_rel_crlb"] + 1e-6
        for key in ("S0", "f", "D", "D_star"):
            assert np.isfinite(rec_j["posterior_mean"][key]) and rec_j["posterior_mean"][key] > 0.0
            assert np.isfinite(rec_j["posterior_std"][key]) and rec_j["posterior_std"][key] > 0.0

        # Simulate acquiring the recommended next_b and append to history
        b_next = float(rec_j["next_b"])
        y_next = float(simulate_rician_signal(np.array([b_next]), theta_true, snr=40.0, rng=rng)[0])
        b_hist.append(b_next)
        y_hist.append(y_next)

    assert len(b_hist) == 7
    # Consume any stdout cleanly
    _ = capsys.readouterr()


def test_cli_next_b_custom_candidates_prior_bounds_and_modes(tmp_path: Path, capsys) -> None:
    hist_json = tmp_path / "hist_dict.json"
    hist_json.write_text(
        json.dumps({"b": [0.0, 20.0, 100.0, 500.0], "y": [1.0, 0.89, 0.72, 0.45]}),
        encoding="utf-8",
    )
    cand_grid = [0.0, 12.0, 35.0, 85.0, 180.0, 450.0, 900.0]
    cand_json = tmp_path / "candidates.json"
    cand_json.write_text(json.dumps({"candidates": cand_grid}), encoding="utf-8")

    prior_json = tmp_path / "priors.json"
    prior_json.write_text(
        json.dumps({"f_range": [0.06, 0.18], "d_range": [0.0006, 0.0014], "d_star_range": [0.005, 0.020]}),
        encoding="utf-8",
    )

    rc_csv_cand = cli_main(
        [
            "--next-b",
            "--history-json",
            str(hist_json),
            "--candidates",
            ",".join(str(x) for x in cand_grid),
            "--prior-bounds-json",
            str(prior_json),
            "--snr",
            "15",
            "--barrier-weight",
            "0.5",
            "--rician-aware",
        ]
    )
    assert rc_csv_cand == 0
    out_ric = json.loads(capsys.readouterr().out)
    assert out_ric["next_b"] in cand_grid
    assert out_ric["rician_aware"] is True
    assert out_ric["barrier_weight"] == pytest.approx(0.5)
    assert 0.06 <= out_ric["posterior_mean"]["f"] <= 0.18
    assert 0.005 <= out_ric["posterior_mean"]["D_star"] <= 0.020

    rc_json_cand = cli_main(
        [
            "--next-b",
            "--history-json",
            str(hist_json),
            "--candidates-json",
            str(cand_json),
            "--prior-bounds-json",
            str(prior_json),
            "--snr",
            "15",
            "--gaussian-only",
        ]
    )
    assert rc_json_cand == 0
    out_gau = json.loads(capsys.readouterr().out)
    assert out_gau["next_b"] in cand_grid
    assert out_gau["rician_aware"] is False


def test_deterministic_mini_sweep_and_consistency_gate() -> None:
    r1 = run_compass_benchmark(seed=DEFAULT_SEED, n_per_tissue=3, snr_grid=(15, 40), budget_grid=(8, 16))
    r2 = run_compass_benchmark(seed=DEFAULT_SEED, n_per_tissue=3, snr_grid=(15, 40), budget_grid=(8, 16))
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    assert "compass_rician" in r1["budget_pareto"]["k_08"]
    assert "compass_gaussian_naive" in r1["budget_pareto"]["k_08"]
    assert "snr_15" in r1["rician_ablation"]["by_snr"]

    # Verify committed full benchmark artifacts + cache SHA-256 + JSON/Markdown parity
    gate = verify_consistency()
    assert gate["status"] == "PASS"
    assert gate["checked_submodularity_rows"] == 8


def test_submodularity_diminishing_returns_and_monotonicity() -> None:
    from compass.designer import pilot_schedule_for_budget
    from compass.submodularity import (
        d_optimality_objective,
        rician_fisher_vectors,
        verify_submodularity_inequality,
    )

    protocols = load_ivim_protocols()
    cand16 = np.asarray(protocols["schedules"]["osipi_clinical_16b"], dtype=np.float64)
    pilot4 = pilot_schedule_for_budget(8)
    theta = np.array([1.0, 0.14, 9.5e-4, 1.2e-2], dtype=np.float64)
    sigma = 1.0 / 25.0
    u_c = rician_fisher_vectors(cand16, theta, sigma, rician_aware=True)
    u_p = rician_fisher_vectors(pilot4, theta, sigma, rician_aware=True)

    eye4 = 1e-4 * np.eye(4, dtype=np.float64)
    pilot_base = eye4 + u_p.T @ u_p

    for base in (eye4, pilot_base):
        assert d_optimality_objective(u_c, [], base) == pytest.approx(0.0, abs=1e-12)
        f_a = d_optimality_objective(u_c, [0, 4, 10], base)
        f_b = d_optimality_objective(u_c, [0, 4, 10, 14], base)
        assert f_b >= f_a >= 0.0
        check = verify_submodularity_inequality(u_c, base, n_trials=250, seed=42)
        assert check["max_violation"] <= 1e-11
        assert check["min_diminishing_gap"] >= -1e-11


def test_exhaustive_k_subset_optimality_and_curvature_bounds() -> None:
    from compass.designer import pilot_schedule_for_budget
    from compass.submodularity import (
        NEMHAUSER_WOLSEY_FLOOR,
        compute_total_curvature,
        curvature_lower_bound,
        exhaustive_d_optimal_subset,
        greedy_d_optimal_subset,
        rician_fisher_vectors,
    )

    protocols = load_ivim_protocols()
    cand16 = np.asarray(protocols["schedules"]["osipi_clinical_16b"], dtype=np.float64)
    pilot4 = pilot_schedule_for_budget(8)
    eye4 = 1e-4 * np.eye(4, dtype=np.float64)

    test_thetas = [
        np.array([1.0, 0.24, 1.15e-3, 0.050], dtype=np.float64),  # liver
        np.array([1.0, 0.11, 0.90e-3, 0.010], dtype=np.float64),  # tumor
    ]
    for theta in test_thetas:
        for snr in (15.0, 40.0):
            sigma = float(theta[0]) / snr
            u_c = rician_fisher_vectors(cand16, theta, sigma, rician_aware=True)
            u_p = rician_fisher_vectors(pilot4, theta, sigma, rician_aware=True)
            pilot_base = eye4 + u_p.T @ u_p

            c_cold = compute_total_curvature(u_c, eye4)
            c_pilot = compute_total_curvature(u_c, pilot_base)
            # Pilot anchor strictly lowers total curvature and raises the Conforti-Cornuejols bound
            assert c_pilot["total_curvature"] < c_cold["total_curvature"] < 1.0
            assert c_pilot["cc_bound"] > c_cold["cc_bound"] >= NEMHAUSER_WOLSEY_FLOOR
            assert c_cold["total_curvature"] <= c_cold["spectral_curvature_bound"] + 1e-12
            assert c_pilot["total_curvature"] <= c_pilot["spectral_curvature_bound"] + 1e-12

            for base, c_info in ((eye4, c_cold), (pilot_base, c_pilot)):
                _, _, g_hist = greedy_d_optimal_subset(u_c, 8, base, record_steps=(4, 6, 8))
                for k in (4, 6, 8):
                    _, v_opt = exhaustive_d_optimal_subset(u_c, k, base)
                    ratio = g_hist[k] / v_opt
                    fk_bound = curvature_lower_bound(c_info["total_curvature"], budget_k=k)
                    assert ratio <= 1.0 + 1e-9
                    assert ratio + 1e-9 >= fk_bound >= c_info["cc_bound"] >= NEMHAUSER_WOLSEY_FLOOR


def test_submodularity_benchmark_determinism_and_bayesian_preservation() -> None:
    from compass.submodularity import NEMHAUSER_WOLSEY_FLOOR, run_submodularity_tightness_benchmark

    protocols = load_ivim_protocols()
    s1 = run_submodularity_tightness_benchmark(
        protocols, seed=42, n_per_tissue=2, snr_grid=(15, 40), k_grid=(4, 6, 8), n_boot=200
    )
    s2 = run_submodularity_tightness_benchmark(
        protocols, seed=42, n_per_tissue=2, snr_grid=(15, 40), k_grid=(4, 6, 8), n_boot=200
    )
    assert json.dumps(s1, sort_keys=True) == json.dumps(s2, sort_keys=True)
    assert s1["headline"]["total_bound_violations"] == 0
    assert s1["headline"]["rician_lmax_le_gaussian_all"] is True
    for rname in ("cold_start", "pilot_anchored"):
        b40 = s1["bayesian_multitissue"][rname]["snr_40"]
        assert b40["cc_bound"] >= NEMHAUSER_WOLSEY_FLOOR
        for k_key in ("k_04", "k_06", "k_08"):
            assert b40["by_k"][k_key]["approx_ratio"] >= b40["cc_bound"]
