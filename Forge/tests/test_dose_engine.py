"""Unit tests for Forge analytical pencil-beam & MC dose kernels, LQ/OER TCP, and LKB NTCP."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np

from forge.dose_engine import (
    DoseEngineConfig,
    ForgeDoseEngine,
    IMRTBeamConfig,
    IMRTFluenceOptimizer,
    analytical_pencil_beam_dose,
    build_baseline_soc_field,
    build_imrt_dose_influence_matrix,
    compute_dvh,
    compute_dvh_metrics,
    compute_lkb_ntcp,
    compute_tcp,
    deliver_prescribed_dose,
    monte_carlo_dose_kernel,
)
from forge.phantom import PhantomConfig, generate_anatomical_concave_dro, generate_tumor_dro


def test_monte_carlo_converges_to_analytical_pencil_beam():
    dro = generate_tumor_dro(PhantomConfig(seed=20261111))
    fluence = np.where(dro.tumor_mask, 66.0, 12.0)
    d_an = analytical_pencil_beam_dose(fluence, dx_mm=1.0, sigma_dose_mm=2.0)

    d_mc_low = monte_carlo_dose_kernel(fluence, dx_mm=1.0, sigma_dose_mm=2.0, n_histories=25_000, seed=11)
    d_mc_high = monte_carlo_dose_kernel(fluence, dx_mm=1.0, sigma_dose_mm=2.0, n_histories=400_000, seed=11)

    err_low = np.sqrt(np.mean((d_mc_low[dro.tumor_mask] - d_an[dro.tumor_mask]) ** 2))
    err_high = np.sqrt(np.mean((d_mc_high[dro.tumor_mask] - d_an[dro.tumor_mask]) ** 2))
    # 16x more histories -> ~4x lower RMSE (O(N^{-1/2}) Monte Carlo scaling)
    assert err_high < 0.32 * err_low
    assert err_high / np.mean(d_an[dro.tumor_mask]) < 0.08


def test_integral_dose_conservation_across_penumbras():
    dro = generate_tumor_dro(PhantomConfig(seed=20261111))
    cfg = DoseEngineConfig(dose_ref_gy=66.0)
    base = build_baseline_soc_field(dro, cfg)

    rng = np.random.default_rng(101)
    w_rand = rng.uniform(52.0, 82.0, size=dro.cfg.shape_img)
    for sd in (1.5, 3.0, 6.0):
        d_deliv = deliver_prescribed_dose(w_rand, dro, cfg, sigma_dose_mm=sd, base_soc_dose=base)
        assert np.isclose(float(np.mean(d_deliv[dro.tumor_mask])), cfg.dose_ref_gy, atol=1e-9)


def test_lq_tcp_and_lkb_ntcp_monotonicity():
    dro = generate_tumor_dro(PhantomConfig(seed=20261111))
    cfg = DoseEngineConfig()

    d_low = np.full(dro.cfg.shape_dose, 56.0)
    d_mid = np.full(dro.cfg.shape_dose, 66.0)
    d_high = np.full(dro.cfg.shape_dose, 76.0)

    tcp_low = compute_tcp(d_low, dro, cfg)
    tcp_mid = compute_tcp(d_mid, dro, cfg)
    tcp_high = compute_tcp(d_high, dro, cfg)

    assert 0.0 < tcp_low["tcp_total"] < tcp_mid["tcp_total"] < tcp_high["tcp_total"] < 1.0
    # Under uniform dose, hypoxic core TCP is strictly worse than normoxic rim per-voxel survival
    assert tcp_mid["tcp_hypoxic"] < tcp_mid["tcp_normoxic"]

    ntcp_low = compute_lkb_ntcp(d_low, dro.oar_mask, cfg)["ntcp"]
    ntcp_mid = compute_lkb_ntcp(d_mid, dro.oar_mask, cfg)["ntcp"]
    ntcp_high = compute_lkb_ntcp(d_high, dro.oar_mask, cfg)["ntcp"]
    assert 0.0 <= ntcp_low < ntcp_mid < ntcp_high <= 1.0


def test_dvh_and_matrix_interface_adapter():
    dro = generate_tumor_dro(PhantomConfig(seed=20261111))
    cfg = DoseEngineConfig()
    base = build_baseline_soc_field(dro, cfg)
    bins = np.linspace(40.0, 80.0, 41)
    dvh = compute_dvh(base, dro.tumor_mask, bins)
    assert np.all(np.diff(dvh) <= 1e-12)
    assert dvh[0] == 100.0 and dvh[-1] == 0.0

    m = compute_dvh_metrics(base, dro, cfg)
    assert m["d98_gy"] <= m["d95_gy"] <= m["d50_gy"] <= m["d2_gy"]

    # Matrix drop-in contract check
    engine = ForgeDoseEngine(sigma_dose_mm=2.0, voxel_size_mm=2.5)
    assert engine.provisional is False
    mock_cfg = SimpleNamespace(
        nx=16, ny=16, dose_baseline=50.0, dose_boost=10.0, dose_spare_cut=2.0, dose_min=0.0, dose_max=70.0
    )
    cur_dose = np.full(256, 50.0)
    action = np.zeros(256, dtype=int)
    action[100:140] = 1  # TREAT
    out = engine.replan(cur_dose, action, state=None, cfg=mock_cfg)
    assert out["dose"].shape == (256,)
    assert np.allclose(out["delta"], out["dose"] - cur_dose)
    assert float(np.max(out["dose"])) > 50.0


def test_imrt_dose_influence_matrix_and_1p5t_luminal_ere():
    dro = generate_anatomical_concave_dro(PhantomConfig(seed=20261111))
    dcfg = DoseEngineConfig(sigma_dose_mm=1.5, b_field_tesla=1.5)
    bcfg = IMRTBeamConfig()

    d_dep_0t, meta0 = build_imrt_dose_influence_matrix(dro, sigma_dose_mm=1.5, b_field_tesla=0.0, beam_cfg=bcfg)
    d_dep_15t, meta15 = build_imrt_dose_influence_matrix(dro, sigma_dose_mm=1.5, b_field_tesla=1.5, beam_cfg=bcfg)

    assert meta15["n_beams"] == 9
    assert d_dep_15t.shape == (dro.labels.size, meta15["n_bixels"])
    assert np.all(d_dep_0t >= 0.0) and np.all(d_dep_15t >= 0.0)
    # Zero dose deposited inside pure gas-filled lumen
    assert np.allclose(d_dep_15t[dro.lumen_mask.ravel()], 0.0)

    opt0 = IMRTFluenceOptimizer(dro, d_dep_0t, dose_ref_gy=dcfg.dose_ref_gy)
    w_unif = np.full(dro.cfg.shape_img, dcfg.dose_ref_gy)
    dose_0t, psi_0t = opt0.optimize_fluence(w_unif, oar_hinge_gy=51.0, oar_weight=2.8, n_iter=120)
    assert np.all(psi_0t >= 0.0)
    assert np.isclose(float(np.mean(dose_0t[dro.tumor_mask])), dcfg.dose_ref_gy, atol=1e-8)

    # Re-evaluating identical fluence in 1.5 T field produces luminal ERE mucosal hotspot > 10%
    dose_15t = (d_dep_15t @ psi_0t).reshape(dro.cfg.shape_dose)
    dose_15t *= dcfg.dose_ref_gy / float(np.mean(dose_15t[dro.tumor_mask]))
    ratio_oar = (dose_15t[dro.oar_mask] - dose_0t[dro.oar_mask]) / np.maximum(dose_0t[dro.oar_mask], 1.0)
    assert float(np.max(ratio_oar)) > 0.10
    assert compute_lkb_ntcp(dose_15t, dro.oar_mask, dcfg)["ntcp"] > compute_lkb_ntcp(dose_0t, dro.oar_mask, dcfg)["ntcp"]
