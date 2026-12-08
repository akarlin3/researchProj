"""Deterministic tests for multi-dimensional aliasing and residual-orthogonality recalibration triggers."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from procrustes.dgp import DGPConfig, forward_jacobian, generate_dataset
from procrustes.methods import fit_two_compartment_nlls
from procrustes.multidim import (
    RecalibrationTriggerConfig,
    default_2d_sensor_grid,
    evaluate_recalibration_trigger,
    forward_jacobian_2d_relaxometry,
    forward_model_2d_relaxometry,
    multidim_tangent_residual_decomposition,
    rice_noise_std_2d,
    spatial_portmanteau_2d,
    true_signal_2d_three_component,
)
from procrustes.theory import tangent_residual_decomposition


def test_2d_relaxometry_analytical_jacobian_matches_finite_differences() -> None:
    t1, t2 = default_2d_sensor_grid(10, 12)
    theta = np.array([0.55, 0.35, 0.40, 3.80, 4.50], dtype=float)
    jac_ana = forward_jacobian_2d_relaxometry(theta, t1, t2)

    eps = 1e-6
    jac_fd = np.empty_like(jac_ana)
    for k in range(theta.size):
        step = np.zeros_like(theta)
        step[k] = eps
        jac_fd[:, k] = (
            forward_model_2d_relaxometry(theta + step, t1, t2)
            - forward_model_2d_relaxometry(theta - step, t1, t2)
        ) / (2.0 * eps)

    np.testing.assert_allclose(jac_ana, jac_fd, rtol=1e-6, atol=1e-7)


def test_multidim_tangent_residual_pythagoras_and_small_epsilon_parity() -> None:
    t1, t2 = default_2d_sensor_grid(12, 12)
    theta_0 = np.array([0.58, 0.32, 0.42, 3.60, 4.90], dtype=float)
    bounds = (np.array([0.05, 0.05, 0.05, 0.8, 0.8]), np.array([0.95, 2.5, 2.5, 15.0, 15.0]))

    mu_small = true_signal_2d_three_component(theta_0, t1, t2, epsilon=0.005)
    decomp = multidim_tangent_residual_decomposition(
        theta_0,
        mu_small,
        forward_fn=lambda th: forward_model_2d_relaxometry(th, t1, t2),
        jacobian_fn=lambda th: forward_jacobian_2d_relaxometry(th, t1, t2),
        sigma0=0.0045,
        bounds=bounds,
        compute_exact_projection=True,
    )

    assert decomp.n_obs == 144 and decomp.n_params == 5
    # Exact Pythagorean orthogonality
    assert abs(float(np.dot(decomp.tangent_part, decomp.residual_part))) < 1e-12
    lhs = float(np.dot(decomp.delta_mu, decomp.delta_mu))
    rhs = float(np.dot(decomp.tangent_part, decomp.tangent_part) + np.dot(decomp.residual_part, decomp.residual_part))
    assert abs(lhs - rhs) < 1e-12
    assert np.linalg.norm(decomp.linear_bias) <= decomp.stealth_bias_bound + 1e-10
    assert decomp.exact_bias is not None
    rel_err = np.linalg.norm(decomp.exact_bias - decomp.linear_bias) / np.linalg.norm(decomp.exact_bias)
    assert rel_err < 0.03
    assert decomp.par_vector > 0.0
    assert np.all(decomp.par_per_coord >= 0.0)


def test_2d_acquisition_rotates_discrepancy_out_of_tangent_space_vs_1d() -> None:
    t1, t2 = default_2d_sensor_grid(12, 12)
    theta_2d = np.array([0.56, 0.34, 0.34, 4.60, 4.60], dtype=float)
    # Cross-correlated 3rd mode: fast on axis 1, slow on axis 2
    r3_pair = (3.40, 0.45)

    mu_2d = true_signal_2d_three_component(theta_2d, t1, t2, epsilon=0.20, r3_pair=r3_pair)
    d2 = multidim_tangent_residual_decomposition(
        theta_2d,
        mu_2d,
        forward_fn=lambda th: forward_model_2d_relaxometry(th, t1, t2),
        jacobian_fn=lambda th: forward_jacobian_2d_relaxometry(th, t1, t2),
        compute_exact_projection=False,
    )

    # Compare against 1D marginal slice along t2 (t1 = 0) with identical mode weights and rates
    theta_1d = np.array([0.56, 0.34, 4.60], dtype=float)
    f0_1d = theta_1d[0] * np.exp(-theta_1d[1] * t2) + (1.0 - theta_1d[0]) * np.exp(-theta_1d[2] * t2)
    mu_1d = 0.80 * f0_1d + 0.20 * np.exp(-r3_pair[1] * t2)
    d1 = tangent_residual_decomposition(theta_1d, mu_1d, t2)

    # 2D correlation grid strictly lowers tangent stealth fraction (more discrepancy visible in residual space)
    assert d2.tangent_energy_fraction < d1.tangent_energy_fraction - 0.05
    assert d2.residual_norm > 0.01


def test_2d_rice_noise_and_spatial_portmanteau_scale_invariance() -> None:
    rng = np.random.default_rng(20261111)
    sigma_true = 0.008
    noise = rng.normal(0.0, sigma_true, size=(120, 12, 12))

    est_1x = rice_noise_std_2d(noise)
    est_3x = rice_noise_std_2d(3.0 * noise)
    assert abs(float(np.mean(est_1x)) - sigma_true) / sigma_true < 0.04
    np.testing.assert_allclose(est_3x, 3.0 * est_1x, rtol=1e-12, atol=1e-12)

    q_1x = spatial_portmanteau_2d(noise)
    q_5x = spatial_portmanteau_2d(5.0 * noise)
    np.testing.assert_allclose(q_1x, q_5x, rtol=1e-12, atol=1e-12)


def _simulate_2d_residuals(
    n_samples: int,
    epsilon: float,
    sigma: float,
    heterogeneous: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 2-component 2D model on noisy 10x10 correlation grids and return residuals and Jacobians."""
    rng = np.random.default_rng(seed)
    t1, t2 = default_2d_sensor_grid(10, 10)
    m_cnt = t1.size * t2.size
    bounds = (np.array([0.05, 0.05, 0.05, 0.8, 0.8]), np.array([0.95, 2.5, 2.5, 15.0, 15.0]))
    residuals = np.empty((n_samples, m_cnt), dtype=float)
    jacobians = np.empty((n_samples, m_cnt, 5), dtype=float)

    for i in range(n_samples):
        th0 = np.array(
            [
                rng.uniform(0.42, 0.68),
                rng.uniform(0.25, 0.45),
                rng.uniform(0.28, 0.48),
                rng.uniform(3.2, 5.2),
                rng.uniform(3.5, 5.5),
            ],
            dtype=float,
        )
        eps_i = epsilon * (2.0 * rng.uniform(0.0, 1.0) ** 2) if heterogeneous else epsilon
        mu = true_signal_2d_three_component(th0, t1, t2, epsilon=eps_i, r3_pair=(3.2, 0.42))
        y = mu + rng.normal(0.0, sigma, size=m_cnt)
        fit = least_squares(
            lambda th: forward_model_2d_relaxometry(th, t1, t2) - y,
            th0,
            jac=lambda th: forward_jacobian_2d_relaxometry(th, t1, t2),
            bounds=bounds,
            ftol=1e-8,
            xtol=1e-8,
            max_nfev=80,
        )
        residuals[i] = y - forward_model_2d_relaxometry(fit.x, t1, t2)
        jacobians[i] = forward_jacobian_2d_relaxometry(fit.x, t1, t2)
    return residuals, jacobians


def test_2d_recalibration_trigger_triage_and_determinism() -> None:
    sigma0 = 0.005
    ref_e, ref_j = _simulate_2d_residuals(50, epsilon=0.0, sigma=sigma0, heterogeneous=False, seed=20261111)
    cfg = RecalibrationTriggerConfig(n_permutations=150, seed=20261111)

    # 1. Pure 2.5x white-noise stress (epsilon = 0) -> TRUST_SYNTHETIC (no false model expansion!)
    wn_e, wn_j = _simulate_2d_residuals(50, epsilon=0.0, sigma=2.5 * sigma0, heterogeneous=False, seed=20261112)
    dec_wn = evaluate_recalibration_trigger(wn_e, wn_j, ref_e, ref_j, grid_shape=(10, 10), config=cfg)
    assert dec_wn.action == "TRUST_SYNTHETIC", f"Unexpected action under white-noise stress: {dec_wn}"
    assert not dec_wn.mmd_result.rejected
    assert 2.2 < dec_wn.noise_scale_ratio < 2.8

    # 2. Moderate heterogeneous structural perturbation -> MONDRIAN_STRATIFY
    mod_e, mod_j = _simulate_2d_residuals(50, epsilon=0.03, sigma=sigma0, heterogeneous=True, seed=20261113)
    dec_mod = evaluate_recalibration_trigger(mod_e, mod_j, ref_e, ref_j, grid_shape=(10, 10), config=cfg)
    assert dec_mod.action == "MONDRIAN_STRATIFY", f"Unexpected action under moderate misfit: {dec_mod}"
    assert dec_mod.mmd_result.rejected

    # 3. Severe structural perturbation -> EXPAND_FORWARD_MODEL
    sev_e, sev_j = _simulate_2d_residuals(50, epsilon=0.28, sigma=sigma0, heterogeneous=False, seed=20261114)
    dec_sev_a = evaluate_recalibration_trigger(sev_e, sev_j, ref_e, ref_j, grid_shape=(10, 10), config=cfg)
    dec_sev_b = evaluate_recalibration_trigger(sev_e, sev_j, ref_e, ref_j, grid_shape=(10, 10), config=cfg)
    assert dec_sev_a.action == "EXPAND_FORWARD_MODEL", f"Unexpected action under severe misfit: {dec_sev_a}"
    assert dec_sev_a.mmd_result.rejected
    assert dec_sev_a.misfit_variance_ratio >= cfg.severe_misfit_var_ratio
    assert dec_sev_a == dec_sev_b


def test_1d_recalibration_trigger_white_noise_vs_structural_misfit() -> None:
    rng = np.random.default_rng(20261111)
    sigma0 = 0.0045
    ref_ds = generate_dataset(80, DGPConfig(family="three_compartment", epsilon=0.0, sigma0=sigma0), rng)
    ref_fit = fit_two_compartment_nlls(ref_ds.y, ref_ds.t)
    ref_j = np.array([forward_jacobian(th, ref_ds.t) for th in ref_fit.theta_hat])

    # 2.5x white-noise stress on 1D model -> TRUST_SYNTHETIC
    wn_ds = generate_dataset(80, DGPConfig(family="three_compartment", epsilon=0.0, sigma0=2.5 * sigma0), rng)
    wn_fit = fit_two_compartment_nlls(wn_ds.y, wn_ds.t)
    wn_j = np.array([forward_jacobian(th, wn_ds.t) for th in wn_fit.theta_hat])

    cfg = RecalibrationTriggerConfig(n_permutations=150, seed=20261111)
    dec_wn = evaluate_recalibration_trigger(wn_fit.residuals, wn_j, ref_fit.residuals, ref_j, grid_shape=None, config=cfg)
    assert dec_wn.action == "TRUST_SYNTHETIC"
    assert 2.2 < dec_wn.noise_scale_ratio < 2.8

    # Severe 3-compartment misfit -> MONDRIAN_STRATIFY or EXPAND_FORWARD_MODEL (never TRUST_SYNTHETIC)
    mis_ds = generate_dataset(80, DGPConfig(family="three_compartment", epsilon=0.30, sigma0=sigma0), rng)
    mis_fit = fit_two_compartment_nlls(mis_ds.y, mis_ds.t)
    mis_j = np.array([forward_jacobian(th, mis_ds.t) for th in mis_fit.theta_hat])
    dec_mis = evaluate_recalibration_trigger(mis_fit.residuals, mis_j, ref_fit.residuals, ref_j, grid_shape=None, config=cfg)
    assert dec_mis.action in ("MONDRIAN_STRATIFY", "EXPAND_FORWARD_MODEL")
    assert dec_mis.mmd_result.rejected
