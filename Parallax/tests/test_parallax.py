"""Tests for Parallax: determinism, R1-R3 refutations, CP2 sweep, and SHA-256 results integrity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parallax.crlb_aliasing import compute_fisher_and_aliasing, run_parallax_benchmark  # noqa: E402
from parallax.obs_sim import DEFAULT_SEED, generate_astrophysical_batch  # noqa: E402
from scripts.run_cp2 import compute_payload_sha256, _evaluate_cell_fast  # noqa: E402


def test_determinism_and_pcg64() -> None:
    b1 = generate_astrophysical_batch(seed=DEFAULT_SEED, n_targets=32)
    b2 = generate_astrophysical_batch(seed=DEFAULT_SEED, n_targets=32)
    b3 = generate_astrophysical_batch(seed=DEFAULT_SEED + 3, n_targets=32)

    assert b1.rng_name == "PCG64"
    np.testing.assert_allclose(b1.obs_noisy, b2.obs_noisy, rtol=0.0, atol=0.0)
    assert not np.allclose(b1.obs_noisy, b3.obs_noisy)


def test_crlb_scaling_and_aliasing_separation() -> None:
    theta = np.array([2.5, 4.6, 5.8, 1.2], dtype=float)
    sigma_lo = np.array([0.20, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04], dtype=float)
    sigma_hi = sigma_lo / 3.0

    _, std_lo, alias_zero = compute_fisher_and_aliasing(theta, sigma_lo, misspec_eps=0.0)
    _, std_hi, alias_mis = compute_fisher_and_aliasing(theta, sigma_hi, misspec_eps=0.28)

    np.testing.assert_allclose(std_lo / std_hi, 3.0, rtol=1e-6)
    np.testing.assert_allclose(alias_zero, 0.0, atol=1e-12)
    assert np.linalg.norm(alias_mis) > 0.05


def test_r1_r2_r3_refutation_protocol() -> None:
    cp1 = json.loads((ROOT / "results" / "cp1_summary.json").read_text(encoding="utf-8"))
    m = cp1["metrics"]
    checks = cp1["refutation_checks"]

    # R1: Well-specified CRLB 4x shrink & nominal 90% coverage in [0.84, 0.96]
    assert abs(m["crlb_snr_shrink_ratio"] - 4.0) < 0.25
    assert 0.84 <= m["clean_high_cov90_av"] <= 0.96
    assert checks["R1_well_specified_achieves_nominal_crlb_coverage"] is True

    # R2: Tangent-space projection aliasing matches empirical WLS bias within 0.06 mag
    assert abs(m["misspec_empirical_bias_av"]) > 0.08
    assert abs(m["misspec_empirical_bias_av"] - m["misspec_analytic_bias_av"]) < 0.06
    assert checks["R2_tangent_aliasing_matches_empirical_wls_bias"] is True

    # R3: High SNR worsens coverage by >= 0.15 and drops below 0.35 under misspecification
    assert m["misspec_high_cov90_av"] < m["misspec_low_cov90_av"] - 0.15
    assert m["misspec_high_cov90_av"] < 0.35
    assert checks["R3_high_snr_amplifies_misspecification_undercoverage"] is True

    # Verify live recomputation matches disk summary
    recomputed = run_parallax_benchmark(seed=DEFAULT_SEED)
    assert recomputed["metrics"] == m


def test_cp2_sweep_determinism_and_integrity() -> None:
    cp2_path = ROOT / "results" / "cp2_sweep.json"
    assert cp2_path.is_file()
    cp2 = json.loads(cp2_path.read_text(encoding="utf-8"))
    assert cp2["seed"] == 42
    assert cp2["rng"] == "PCG64"
    assert cp2["headline"]["n_grid_cells"] == 30
    assert len(cp2["cells"]) == 30
    assert cp2["payload_sha256"] == compute_payload_sha256(cp2)

    # Deterministically recompute one corner cell and verify exact match
    last_cell = cp2["cells"][-1]
    b = generate_astrophysical_batch(
        seed=int(last_cell["cell_seed"]),
        n_targets=cp2["parameters"]["n_targets_per_cell"],
        snr_scale=float(last_cell["snr_scale"]),
        misspec_eps=float(last_cell["misspec_eps"]),
    )
    re_eval = _evaluate_cell_fast(b)
    assert re_eval["empirical_av_bias"] == last_cell["empirical_av_bias"]
    assert re_eval["coverage_90_av"] == last_cell["coverage_90_av"]


def test_results_checksums_and_ungated_state() -> None:
    for rel_json in (
        "results/cp1_summary.json",
        "results/cp2_sweep.json",
        "results/empirical_summary.json",
    ):
        jp = ROOT / rel_json
        sidecar = jp.with_suffix(jp.suffix + ".sha256")
        assert sidecar.is_file(), f"Missing sidecar {sidecar}"
        recorded_hex = sidecar.read_text(encoding="utf-8").strip().split()[0]
        assert recorded_hex == hashlib.sha256(jp.read_bytes()).hexdigest()

    disk_summary = json.loads((ROOT / "results" / "cp1_summary.json").read_text(encoding="utf-8"))
    core = {k: v for k, v in disk_summary.items() if k != "payload_sha256"}
    expected_sha = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    assert disk_summary["payload_sha256"] == expected_sha

    assert not (ROOT / "release_gate.py").exists()
    assert not (ROOT / "release_config.json").exists()


def _emp_sha(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k != "payload_sha256"}
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def test_cached_gaia_snapshot_schema_and_checksum() -> None:
    from parallax.data_loader import COLUMNS, MANIFEST_PATH, PER_STRATUM, SNAPSHOT_PATH, load_benchmark, sha256_file

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["dataset"] == "esa-gaia:dr3/gaia_source+bailer-jones2021"
    assert sha256_file(SNAPSHOT_PATH) == manifest["snapshot_sha256"]
    assert SNAPSHOT_PATH.name == "gaia_dr3_sample.csv" and SNAPSHOT_PATH.stat().st_size < 2_000_000
    assert SNAPSHOT_PATH.read_text(encoding="utf-8").splitlines()[0] == ",".join(COLUMNS)
    assert all(q["endpoint"] for q in manifest["fields"])
    rows, prov = load_benchmark()
    assert prov["data_source"] == "public_benchmark_cached"
    assert len(rows) == manifest["n_rows"] and len({r["source_id"] for r in rows}) == len(rows)
    bounds = {"low": (-np.inf, 5.0), "medium": (5.0, 20.0), "high": (20.0, np.inf)}
    for name, (lo, hi) in bounds.items():
        band = [r for r in rows if r["snr_stratum"] == name]
        assert 0 < len(band) <= PER_STRATUM
        assert all(lo <= r["parallax_over_error"] < hi for r in band)
    for r in rows:
        assert r["parallax_error"] > 0 and r["ag_gspphot"] >= 0 and r["r_med_geo"] > 0
        np.testing.assert_allclose(r["parallax_over_error"], r["parallax"] / r["parallax_error"], rtol=0.02, atol=0.02)


def test_bootstrap_coverage_metric_recovers_nominal_at_high_snr() -> None:
    from parallax.empirical import bootstrap_naive_coverage, spearman

    r_true = np.full(400, 100.0)  # 10 mas
    cov_hi, neg_hi, _ = bootstrap_naive_coverage(r_true, np.full(400, 0.1))  # f = 100
    cov_lo, neg_lo, _ = bootstrap_naive_coverage(r_true, np.full(400, 5.0))  # f = 2
    assert abs(cov_hi.mean() - 0.90) < 0.01 and neg_hi.mean() == 0.0
    assert cov_lo.mean() < 0.85 and neg_lo.mean() > 0.0
    x = np.arange(10.0)
    assert abs(spearman(x, x ** 3) - 1.0) < 1e-12 and abs(spearman(x, -x) + 1.0) < 1e-12


def test_empirical_summary_metrics_and_provenance() -> None:
    emp = json.loads((ROOT / "results" / "empirical_summary.json").read_text(encoding="utf-8"))
    assert emp["payload_sha256"] == _emp_sha(emp)
    assert emp["data_source"] in {"public_benchmark_cached", "public_benchmark_live"}
    hl = emp["headline"]
    assert hl["n_sources"] == hl["n_low"] + hl["n_medium"] + hl["n_high"]
    assert hl["n_ci_boot"] == 2000
    # Noise-limited failure is cured by precision ...
    assert hl["bootcov_low"] < hl["bootcov_medium"] and abs(hl["bootcov_high"] - 0.90) < 0.03
    assert hl["invbias_low"] > hl["invbias_high"] and hl["off20_low"] > hl["off20_high"]
    # ... while extinction aliasing grows with SNR
    assert hl["alias_low"] < hl["alias_medium"] < hl["alias_high"]
    assert hl["extcov_low"] > hl["extcov_medium"] > hl["extcov_high"]

    # B=2,000 bootstrap 95% CIs strictly bracket point estimates across strata
    for s in ("low", "medium", "high"):
        st = emp["strata"][s]
        for key, ci_key in (
            ("inv_parallax_median_rel_bias", "inv_parallax_median_rel_bias_ci95"),
            ("crlb_bj_width_ratio_median", "crlb_bj_width_ratio_median_ci95"),
            ("boot_naive_cov90", "boot_naive_cov90_ci95"),
            ("alias_ratio_median", "alias_ratio_median_ci95"),
            ("extinction_ignoring_cov90", "extinction_ignoring_cov90_ci95"),
            ("paired_cov_gap_naive_minus_ext", "paired_cov_gap_ci95"),
        ):
            lo, hi = st[ci_key]
            assert lo <= st[key] <= hi, f"CI {ci_key} failed to bracket {key} in stratum {s}"

    # Formal hypothesis tests are decisive and well-formed
    tests = emp["tests"]
    assert tests["n_ci_boot"] == 2000 and tests["n_perm"] == 2000
    for s in ("low", "medium", "high"):
        ws = tests["within_stratum"][s]
        assert ws["wilcoxon_inv_vs_bj_log_dist"]["p_value"] < 1e-10
        assert ws["wilcoxon_crlb_vs_bj_width"]["p_value"] < 1e-10
        assert ws["wilcoxon_paired_cov_gap"]["p_value"] < 1e-10
    cs = tests["cross_stratum_high_vs_low"]
    assert cs["extinction_ignoring_cov_drop"]["lrt_p_value"] < 1e-100
    assert cs["extinction_ignoring_cov_drop"]["perm_p_value"] <= 0.001
    assert cs["distance_error_inflation"]["brown_forsythe_p_value"] < 1e-100
    assert cs["distance_error_inflation"]["log_err_var_ratio_low_over_high"] > 1000.0
    assert cs["alias_ratio_inflation"]["ratio_high_over_low"] > 20.0
    assert cs["crlb_width_ratio_inflation"]["ratio_low_over_high"] > 1.3
    # Sightline field decomposition shows Taurus & Bulge collapse at high SNR
    fbs = emp["fields_by_stratum"]
    assert fbs["ngp"]["high"]["extinction_ignoring_cov90"] > 0.5
    assert fbs["taurus"]["high"]["extinction_ignoring_cov90"] < 0.05
    assert fbs["bulge"]["high"]["extinction_ignoring_cov90"] < 0.15
