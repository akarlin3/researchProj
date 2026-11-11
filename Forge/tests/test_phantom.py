"""Unit tests for Forge synthetic tumor DRO, IVIM forward physics, and split-conformal UQ."""
from __future__ import annotations

import numpy as np

from forge.phantom import (
    HYPOXIC_CORE,
    LUMEN_AIR,
    NORMOXIC_TUMOR,
    OAR,
    PhantomConfig,
    SplitConformalCalibrator,
    add_rician_noise,
    fit_ivim_parameters,
    generate_anatomical_concave_dro,
    generate_tumor_dro,
    ivim_biexp,
    ivim_dispersion_gamma,
    ivim_stretched,
    simulate_ivim_acquisition,
)


def test_2d_dro_deterministic_and_biophysical_gradients():
    cfg = PhantomConfig(seed=20261111)
    dro1 = generate_tumor_dro(cfg)
    dro2 = generate_tumor_dro(cfg)

    assert np.array_equal(dro1.labels, dro2.labels)
    assert np.allclose(dro1.f_true, dro2.f_true)
    assert np.allclose(dro1.po2_mmhg_true, dro2.po2_mmhg_true)

    assert np.any(dro1.labels == HYPOXIC_CORE)
    assert np.any(dro1.labels == NORMOXIC_TUMOR)
    assert np.any(dro1.labels == OAR)
    assert not np.any(dro1.tumor_mask & dro1.oar_mask)

    # Hypoxic core must have substantially lower perfusion and pO2 than normoxic rim
    assert float(np.mean(dro1.f_true[dro1.hypoxic_core_mask])) < 0.08
    assert float(np.mean(dro1.f_true[dro1.normoxic_rim_mask])) > 0.14
    assert float(np.mean(dro1.po2_mmhg_true[dro1.hypoxic_core_mask])) < 4.5
    assert float(np.mean(dro1.po2_mmhg_true[dro1.normoxic_rim_mask])) > 12.0
    # Higher cellularity in core than normoxic rim
    assert float(np.mean(dro1.cellularity_true[dro1.hypoxic_core_mask])) > float(
        np.mean(dro1.cellularity_true[dro1.normoxic_rim_mask])
    )


def test_3d_volumetric_dro_generation():
    cfg3d = PhantomConfig(shape_dose=(18, 36, 36), dx_dose_mm=1.5, upsample_factor=3, seed=20261111)
    dro3d = generate_tumor_dro(cfg3d)
    assert dro3d.labels.shape == (18, 36, 36)
    assert dro3d.f_img_true.shape == (6, 12, 12)
    assert dro3d.clean_signal_img.shape == (6, 12, 12, len(cfg3d.bvals))
    assert int(np.sum(dro3d.tumor_mask)) > 200
    assert int(np.sum(dro3d.hypoxic_core_mask)) > 15
    assert int(np.sum(dro3d.oar_mask)) > 20


def test_lattice_signal_continuity_limits():
    bvals = np.array([0.0, 20.0, 50.0, 100.0, 250.0, 600.0])
    f = np.array([0.12])
    D = np.array([1.1e-3])
    Ds = np.array([15.0e-3])

    s_bi = ivim_biexp(bvals, D, Ds, f)
    s_st = ivim_stretched(bvals, D, Ds, f, beta_stretch=1.0)
    s_gm = ivim_dispersion_gamma(bvals, D, Ds, f, k_shape=1e7)

    assert np.allclose(s_bi, s_st, atol=1e-12)
    assert np.allclose(s_bi, s_gm, atol=1e-6)
    assert np.isclose(s_bi[0, 0], 1.0)
    assert np.all(np.diff(s_bi[0]) < 0.0)


def test_rician_noise_and_split_conformal_coverage():
    dro = generate_tumor_dro(PhantomConfig(seed=20261111))
    cal = SplitConformalCalibrator.fit(dro, snr=20.0, alpha=0.10, n_cal_scans=120, cal_seed=4242)

    rng = np.random.default_rng(20261111 + 99)
    cov_f_list = []
    cov_D_list = []
    tum = dro.tumor_mask_img
    for _ in range(40):
        sig = simulate_ivim_acquisition(dro, snr=20.0, rng=rng)
        assert np.all(sig >= 0.0)
        fd = fit_ivim_parameters(sig, bvals=dro.cfg.bvals, b_split=dro.cfg.b_split)
        iv = cal.predict_intervals(fd)
        cov_f_list.append(
            np.mean((dro.f_img_true[tum] >= iv["f_lo"][tum]) & (dro.f_img_true[tum] <= iv["f_hi"][tum]))
        )
        cov_D_list.append(
            np.mean((dro.D_img_true[tum] >= iv["D_lo"][tum]) & (dro.D_img_true[tum] <= iv["D_hi"][tum]))
        )

    # Split-conformal nominal 90% coverage should hold within finite-sample tolerance
    assert 0.85 <= float(np.mean(cov_f_list)) <= 0.96
    assert 0.85 <= float(np.mean(cov_D_list)) <= 0.96

    # Rician floor check at S_clean = 0 (snr = 20 -> sigma = 0.05)
    zero_sig = np.zeros((2000,))
    noisy_zero = add_rician_noise(zero_sig, snr=20.0, rng=np.random.default_rng(7), s0=1.0)
    expected_rayleigh_mean = 0.05 * np.sqrt(np.pi / 2.0)
    assert abs(float(np.mean(noisy_zero)) - expected_rayleigh_mean) < 0.004


def test_anatomical_concave_dro_topology_and_lumen():
    cfg = PhantomConfig(seed=20261111)
    dro = generate_anatomical_concave_dro(cfg)
    dro_dup = generate_anatomical_concave_dro(cfg)

    assert np.array_equal(dro.labels, dro_dup.labels)
    assert dro.lumen_mask is not None and np.any(dro.lumen_mask)
    assert np.array_equal(dro.labels == LUMEN_AIR, dro.lumen_mask)
    assert not np.any(dro.tumor_mask & dro.oar_mask)
    assert not np.any(dro.tumor_mask & dro.lumen_mask)
    assert not np.any(dro.oar_mask & dro.lumen_mask)
    assert np.all(dro.cellularity_true[dro.lumen_mask] == 0.0)
    pure_lum_img = np.mean(dro.lumen_mask.reshape(24, 3, 24, 3), axis=(1, 3)) > 0.99
    assert np.all(dro.clean_signal_img[pure_lum_img] <= 0.025)

    # Verify non-convexity: midpoint between bilateral posterolateral GTV horns lies inside OAR/lumen
    ty, tx = np.nonzero(dro.tumor_mask)
    y_low = int(np.percentile(ty, 12))
    xs_at_low = tx[ty == y_low]
    assert xs_at_low.size >= 4
    x_mid = int(round(0.5 * (xs_at_low.min() + xs_at_low.max())))
    assert not dro.tumor_mask[y_low, x_mid]
    assert dro.oar_mask[y_low, x_mid] or dro.lumen_mask[y_low, x_mid]
