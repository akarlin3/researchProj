"""Unit tests for procrustes.theory: tangent-residual orthogonality, PAR, and MSE decomposition."""

from __future__ import annotations

import numpy as np

from procrustes.dgp import DGPConfig, default_sensor_grid, generate_dataset, true_mean_signal
from procrustes.methods import fit_two_compartment_nlls
from procrustes.theory import (
    analytical_error_decomposition,
    tangent_residual_decomposition,
)


def test_tangent_residual_pythagorean_orthogonality() -> None:
    t = default_sensor_grid(64, 0.01, 12.0)
    theta_0 = np.array([0.56, 0.34, 4.60], dtype=float)
    mu = true_mean_signal(theta_0, t, family="three_compartment", eps_local=0.20)
    decomp = tangent_residual_decomposition(theta_0, mu, t)

    inner = float(np.dot(decomp.tangent_part, decomp.residual_part))
    assert abs(inner) < 1e-12

    lhs = float(np.dot(decomp.delta_mu, decomp.delta_mu))
    rhs = float(np.dot(decomp.tangent_part, decomp.tangent_part) + np.dot(decomp.residual_part, decomp.residual_part))
    assert abs(lhs - rhs) < 1e-12
    assert 0.85 < decomp.tangent_energy_fraction < 1.0
    assert np.linalg.norm(decomp.linear_bias) <= decomp.stealth_bias_bound + 1e-10


def test_first_order_linear_bias_matches_nonlinear_projection_at_small_epsilon() -> None:
    t = default_sensor_grid(64, 0.01, 12.0)
    theta_0 = np.array([0.58, 0.36, 4.80], dtype=float)
    mu_small = true_mean_signal(theta_0, t, family="power_law_tail", eps_local=0.005)
    decomp = tangent_residual_decomposition(theta_0, mu_small, t)
    rel_err = np.linalg.norm(decomp.exact_bias - decomp.linear_bias) / np.linalg.norm(decomp.exact_bias)
    assert rel_err < 0.02


def test_analytical_decomposition_at_zero_and_positive_epsilon() -> None:
    s0 = analytical_error_decomposition(DGPConfig(family="three_compartment", epsilon=0.0), n_quad=200)
    assert abs(s0.par_total) < 1e-9
    assert abs(s0.mean_sq_bias) < 1e-14
    assert abs(s0.predicted_synthetic_coverage - 0.90) < 1e-4
    assert abs(s0.predicted_width_inflation - 1.0) < 1e-4

    s_pos = analytical_error_decomposition(DGPConfig(family="three_compartment", epsilon=0.20), n_quad=200)
    assert s_pos.par_total > 20.0
    assert s_pos.predicted_synthetic_coverage < 0.35
    assert s_pos.predicted_width_inflation > 5.0
    assert s_pos.predicted_tercile_coverage[0] > 0.95
    assert s_pos.predicted_tercile_coverage[2] < 0.80


def test_empirical_mse_tracks_theoretical_bias_plus_variance() -> None:
    rng = np.random.default_rng(20261111)
    cfg = DGPConfig(family="power_law_tail", epsilon=0.15, sigma0=0.0045)
    th_sum = analytical_error_decomposition(cfg, n_quad=300, seed=20261111)
    ds = generate_dataset(300, cfg, rng)
    fit = fit_two_compartment_nlls(ds.y, ds.t)
    emp_mse = float(np.mean((fit.theta_hat[:, 1] - ds.theta_true[:, 1]) ** 2))
    rel_diff = abs(emp_mse - th_sum.total_analytical_mse) / th_sum.total_analytical_mse
    assert rel_diff < 0.20
