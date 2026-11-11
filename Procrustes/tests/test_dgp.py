"""Unit tests for procrustes.dgp: forward operators, derivatives, and controlled misspecification."""

from __future__ import annotations

import numpy as np
import pytest

from procrustes.dgp import (
    DGPConfig,
    default_sensor_grid,
    forward_hessian,
    forward_jacobian,
    forward_model,
    generate_dataset,
    generate_oracle_pseudo_labels,
    heterogeneity_profile,
    noise_covariance,
)


@pytest.mark.parametrize("family", ["three_compartment", "power_law_tail", "correlated_noise"])
def test_zero_epsilon_reduces_to_exact_two_compartment(family: str) -> None:
    rng = np.random.default_rng(20261111)
    cfg = DGPConfig(family=family, epsilon=0.0, sigma0=0.0045)  # type: ignore[arg-type]
    ds = generate_dataset(64, cfg, rng)
    np.testing.assert_allclose(ds.mu_true, ds.mu_assumed, rtol=0.0, atol=1e-14)
    cov0 = noise_covariance(ds.t, cfg.sigma0, cfg.family, eps_local=0.0)
    np.testing.assert_allclose(cov0, (cfg.sigma0 ** 2) * np.eye(len(ds.t)), rtol=0.0, atol=1e-16)


def test_jacobian_and_hessian_match_finite_differences() -> None:
    t = default_sensor_grid(32, 0.01, 10.0)
    theta = np.array([0.58, 0.37, 4.90], dtype=float)
    j_ana = forward_jacobian(theta, t)
    h_ana = forward_hessian(theta, t)

    eps = 1e-6
    j_fd = np.zeros_like(j_ana)
    for k in range(3):
        step = np.zeros(3)
        step[k] = eps
        j_fd[:, k] = (forward_model(theta + step, t) - forward_model(theta - step, t)) / (2.0 * eps)
    np.testing.assert_allclose(j_ana, j_fd, rtol=1e-6, atol=1e-8)

    h_fd = np.zeros_like(h_ana)
    for k in range(3):
        step = np.zeros(3)
        step[k] = eps
        h_fd[:, :, k] = (forward_jacobian(theta + step, t) - forward_jacobian(theta - step, t)) / (2.0 * eps)
    np.testing.assert_allclose(h_ana, h_fd, rtol=1e-5, atol=1e-7)


def test_heterogeneity_profile_unit_mean() -> None:
    z_grid = np.linspace(0.0, 1.0, 20001)
    g = heterogeneity_profile(z_grid, heterogeneous=True)
    integral = float(np.trapezoid(g, z_grid))
    assert abs(integral - 1.0) < 1e-6
    assert g[0] == 0.0
    assert abs(g[-1] - 3.0) < 1e-12


@pytest.mark.parametrize("family", ["three_compartment", "power_law_tail", "correlated_noise"])
def test_high_snr_oracle_projection_recovers_primary_rate(family: str) -> None:
    rng = np.random.default_rng(20261111)
    cfg = DGPConfig(family=family, epsilon=0.20, sigma0=0.0045)  # type: ignore[arg-type]
    ds = generate_dataset(30, cfg, rng)
    pseudo = generate_oracle_pseudo_labels(ds, rng)
    rmse_r1 = float(np.sqrt(np.mean((pseudo[:, 1] - ds.theta_true[:, 1]) ** 2)))
    assert rmse_r1 < 0.0025, f"Oracle projection r1 RMSE too large on {family}: {rmse_r1:.5f}"
