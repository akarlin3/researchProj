"""Unit, physics, refutation (R1-R3), determinism, and artifact verification suite for Tracer."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tracer.aif_aliasing import evaluate_scenario, fit_extended_tofts, run_cp1_study
from tracer.cp2_sweep import (
    _fast_conv_and_dkep,
    compute_jacobian_and_crlb,
    compute_theorem_decomposition,
    fast_extended_tofts_concentration,
    run_cp2_study,
)
from tracer.pk_forward import (
    PKParams,
    extended_tofts_concentration,
    parker_population_aif,
    simulate_dce_curve,
)


def test_determinism_pcg64() -> None:
    s1 = run_cp1_study(n_trials=12, seed=42)
    s2 = run_cp1_study(n_trials=12, seed=42)
    assert s1 == s2
    assert s1["payload_sha256"] == s2["payload_sha256"]


def test_cp2_determinism_pcg64() -> None:
    c1 = run_cp2_study(seed=42, n_trials_primary=6, n_trials_grid=4, n_boot=100)
    c2 = run_cp2_study(seed=42, n_trials_primary=6, n_trials_grid=4, n_boot=100)
    assert c1 == c2
    assert c1["payload_sha256"] == c2["payload_sha256"]

    # Verify embedded SHA-256 matches canonical body
    body = {k: v for k, v in c1.items() if k != "payload_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == c1["payload_sha256"]


def test_fast_convolution_matches_pk_forward_machine_precision() -> None:
    t_s = np.arange(0.0, 300.5, 1.0, dtype=np.float64)
    cp = parker_population_aif(t_s, bat_s=15.0)
    params = PKParams(ktrans_per_min=0.25, ve=0.30, vp=0.03)
    ref = extended_tofts_concentration(t_s, cp, params)
    fast = fast_extended_tofts_concentration(t_s, cp, params.ktrans_per_min, params.ve, params.vp)
    assert float(np.max(np.abs(ref - fast))) < 1e-13


def test_analytical_jacobian_matches_finite_difference() -> None:
    t_s = np.arange(0.0, 300.5, 2.0, dtype=np.float64)
    cp = parker_population_aif(t_s, bat_s=15.0)
    params = PKParams(ktrans_per_min=0.25, ve=0.30, vp=0.03)
    j_fd, _ = compute_jacobian_and_crlb(t_s, cp, params, noise_sd=0.015, fit_vp=True)
    conv, dconv = _fast_conv_and_dkep(2.0 / 60.0, cp, params.ktrans_per_min / params.ve)
    j_an = np.column_stack(
        [
            conv + (params.ktrans_per_min / params.ve) * dconv,
            -((params.ktrans_per_min**2) / (params.ve**2)) * dconv,
            cp,
        ]
    )
    assert float(np.max(np.abs(j_an - j_fd))) < 1e-8


def test_exact_recovery_matched_aif_fine_dt() -> None:
    """Pre-registered Refutation Gate R1: Exact noiseless recovery under matched Parker AIF at dt=1s."""
    true_p = PKParams(ktrans_per_min=0.25, ve=0.30, vp=0.03)
    t_samp, ct_clean, _ = simulate_dce_curve(
        dt_s=1.0,
        params=true_p,
        duration_s=300.0,
        bat_s=15.0,
        dispersion_tau_s=0.0,
        noise_sd=0.0,
    )
    cp_assumed = parker_population_aif(t_samp, bat_s=15.0)
    est = fit_extended_tofts(t_samp, ct_clean, cp_assumed)

    assert abs(est.ktrans_per_min - true_p.ktrans_per_min) < 1e-3
    assert abs(est.ve - true_p.ve) < 1e-3
    assert abs(est.vp - true_p.vp) < 1e-3


def test_r2_and_r3_structural_bias_growth_and_dominance() -> None:
    """Pre-registered Refutation Gates R2 & R3: Bias growth and >50% structural MSE share."""
    rng_base = np.random.default_rng(np.random.PCG64(42))
    rng_bat = np.random.default_rng(np.random.PCG64(42))
    rng_disp = np.random.default_rng(np.random.PCG64(42))
    true_p = PKParams(ktrans_per_min=0.25, ve=0.30, vp=0.03)

    matched = evaluate_scenario(
        "matched", dt_s=1.0, true_params=true_p, rng=rng_base, n_trials=20
    )
    bat_miss = evaluate_scenario(
        "bat_miss",
        dt_s=2.0,
        true_params=true_p,
        rng=rng_bat,
        bat_true_s=20.0,
        bat_assumed_s=15.0,
        n_trials=20,
    )
    disp_miss = evaluate_scenario(
        "disp_miss",
        dt_s=2.0,
        true_params=true_p,
        rng=rng_disp,
        bat_true_s=18.0,
        bat_assumed_s=15.0,
        dispersion_tau_s=6.0,
        n_trials=20,
    )

    # R2: substantial |Ktrans| bias growth over matched baseline
    assert abs(bat_miss.ktrans_bias_pct) > abs(matched.ktrans_bias_pct) + 5.0
    assert abs(disp_miss.ktrans_bias_pct) > abs(matched.ktrans_bias_pct) + 4.0

    # R3: structural squared bias dominates (>50% share of total MSE)
    assert bat_miss.structural_mse_share_pct > 50.0
    assert disp_miss.structural_mse_share_pct > 50.0


def test_theorem_snr90_crossover_exactness() -> None:
    """Verify Theorem 1: evaluating structural share at sigma_n = sigma_{n,90}^* yields exactly 90%."""
    true_p = PKParams(ktrans_per_min=0.25, ve=0.30, vp=0.03)
    t_samp, ct_true, _ = simulate_dce_curve(
        dt_s=2.0, params=true_p, duration_s=300.0, bat_s=20.0, dispersion_tau_s=0.0
    )
    cp_assumed = parker_population_aif(t_samp, bat_s=15.0)
    thm0 = compute_theorem_decomposition(
        t_samp, ct_true, cp_assumed, true_p, noise_sd=0.015, fit_vp=True
    )
    sig90 = thm0["theorem_sigma90_nl_mm"]
    assert sig90 > 0.05
    thm_at_crossover = compute_theorem_decomposition(
        t_samp, ct_true, cp_assumed, true_p, noise_sd=sig90, fit_vp=True
    )
    assert abs(thm_at_crossover["theorem_nl_struct_share_pct"] - 90.0) < 0.05


def test_cached_benchmark_snapshot_schema_and_sha256() -> None:
    """Validate offline public benchmark cache integrity, schema, and < 2 MB footprint."""
    from tracer.data_loader import DEFAULT_CACHE_DIR, load_benchmark_snapshot, verify_cache_integrity

    manifest, sha = verify_cache_integrity(DEFAULT_CACHE_DIR)
    assert manifest["data_source"] == "public_benchmark_cached"
    assert manifest["cache_sha256"] == sha
    assert manifest["cache_bytes"] < 2 * 1024 * 1024

    snap = load_benchmark_snapshot(DEFAULT_CACHE_DIR)
    assert snap.cache_sha256 == sha
    assert len(snap.clinical_patients) == 4
    total_rois = 0
    for pat in snap.clinical_patients:
        assert pat.t_s.shape == (25,)
        assert pat.cp_vasc_mm.shape == (25,)
        assert pat.ct_rois_mm.shape == (8, 25)
        assert float(pat.cp_vasc_mm.max()) > 1.5
        total_rois += pat.ct_rois_mm.shape[0]
    assert total_rois == 32

    assert snap.qiba_dro.t_s.shape == (661,)
    assert snap.qiba_dro.cp_mm.shape == (661,)
    assert snap.qiba_dro.ct_patches_mm.shape == (30, 661)
    assert snap.qiba_dro.ktrans_true_per_min.shape == (30,)
    assert snap.qiba_dro.ve_true.shape == (30,)


def test_empirical_summary_integrity_and_aliasing_predictions() -> None:
    """Validate CP2b results/empirical_summary.json SHA-256 and key aliasing predictions."""
    emp_path = ROOT / "results" / "empirical_summary.json"
    assert emp_path.exists()
    emp = json.loads(emp_path.read_text(encoding="utf-8"))
    assert emp["data_source"] == "public_benchmark_cached"

    body = {k: v for k, v in emp.items() if k != "payload_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == emp["payload_sha256"]

    hl = emp["headline"]
    # TCIA QIN-BREAST: opposite-signed Parker-AIF shift between Extended and Standard Tofts
    assert hl["qin_n_patients"] == 4
    assert hl["qin_n_rois"] == 32
    assert hl["qin_et_parker_k_signed_med"] > 5.0
    assert hl["qin_st_parker_k_signed_med"] < -20.0
    assert hl["qin_et_dec2_k_abs_med"] > 5.0
    assert hl["qin_et_dec4_k_abs_med"] > 10.0

    # Zenodo QIBA v10 DRO: <= 2% error for dt <= 5s, sharp aliasing growth at 10s-15s and Parker AIF
    assert hl["qiba_n_patches"] == 30
    assert hl["qiba_native_k_abs_med"] < 2.0
    assert hl["qiba_dt5_k_abs_med"] < 2.5
    assert hl["qiba_dt10_k_abs_med"] > hl["qiba_dt5_k_abs_med"] * 3.0
    assert hl["qiba_dt15_k_abs_med"] > 15.0
    assert hl["qiba_parker0p5_k_abs_med"] > 15.0
    assert hl["qiba_parker10_k_abs_med"] > 40.0
