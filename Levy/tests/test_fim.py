"""Unit tests for Jacobians, Rician/Gaussian FIM, CRLB, and Taylor collinearity in levy.fim."""
from __future__ import annotations

import numpy as np
import pytest

from levy import fim, forward


@pytest.mark.parametrize("alpha", [0.25, 0.65, 0.92, 1.0])
@pytest.mark.parametrize("ctrw_method", ["exact", "pade"])
def test_analytical_matches_autodiff_jacobian_ctrw(alpha: float, ctrw_method: str):
    b = forward.ALL_SCHEDULES["highb_3000"]
    theta4 = np.array([0.85e-3, alpha, 0.80, 1.15])
    J_an = fim.jacobian_analytical(b, theta4, signal_model="ctrw", ctrw_method=ctrw_method)
    J_ad = fim.jacobian_autodiff(b, theta4, signal_model="ctrw", ctrw_method=ctrw_method)
    np.testing.assert_allclose(J_an, J_ad, rtol=1e-9, atol=1e-10)

    # 3-parameter fixed-beta slice
    J3_an = fim.jacobian_analytical(
        b, theta4, signal_model="ctrw", ctrw_method=ctrw_method, fixed_beta=1.0
    )
    J3_ad = fim.jacobian_autodiff(
        b, theta4, signal_model="ctrw", ctrw_method=ctrw_method, fixed_beta=1.0
    )
    np.testing.assert_allclose(J3_an, J3_ad, rtol=1e-9, atol=1e-10)


def test_analytical_matches_autodiff_and_fd_kww():
    b = forward.ALL_SCHEDULES["highb_4000"]
    theta = np.array([0.75e-3, 0.68, 1.0])
    J_an = fim.jacobian_analytical(b, theta, signal_model="kww")
    J_ad = fim.jacobian_autodiff(b, theta, signal_model="kww")
    np.testing.assert_allclose(J_an, J_ad, rtol=1e-12, atol=1e-12)

    # Cross-check against central finite differences
    eps = np.array([1e-8, 1e-6, 1e-6])
    J_fd = np.empty_like(J_an)
    for k in range(3):
        tp = theta.copy(); tp[k] += eps[k]
        tm = theta.copy(); tm[k] -= eps[k]
        J_fd[:, k] = (forward.kww_signal_theta(b, tp) - forward.kww_signal_theta(b, tm)) / (2 * eps[k])
    np.testing.assert_allclose(J_an, J_fd, rtol=1e-6, atol=1e-7)


def test_rician_fim_limits_and_loewner_ordering():
    # f(0) == 0 and f(inf) -> 1
    assert float(fim.rician_info_factor(0.0)) == pytest.approx(0.0, abs=1e-15)
    assert float(fim.rician_info_factor(150.0)) == pytest.approx(1.0, abs=1e-3)

    b = forward.ALL_SCHEDULES["highb_3000"]
    theta = [0.8e-3, 0.75, 0.85, 1.0]
    I_ric = fim.fisher_information_matrix(b, theta, snr=15.0, noise_model="rician")
    I_gau = fim.fisher_information_matrix(b, theta, snr=15.0, noise_model="gaussian")

    # I_gaussian - I_rician must be positive semidefinite
    eigvals = np.linalg.eigvalsh(I_gau - I_ric)
    assert np.all(eigvals >= -1e-10)

    # At very high SNR, Rician CRLB converges to Gaussian CRLB
    c_ric_hi = fim.compute_crlb(b, theta, snr=500.0, noise_model="rician").crlb_alpha
    c_gau_hi = fim.compute_crlb(b, theta, snr=500.0, noise_model="gaussian").crlb_alpha
    assert c_ric_hi == pytest.approx(c_gau_hi, rel=2e-3)


def test_low_b_taylor_collinearity_and_crlb_support_overflow():
    b_clin = forward.ALL_SCHEDULES["clinical_800"]
    theta = [0.8e-3, 0.75, 0.85, 1.0]

    t_diag = fim.taylor_collinearity_analysis(b_clin, theta)
    t_high = fim.taylor_collinearity_analysis(forward.ALL_SCHEDULES["highb_3000"], theta)
    assert t_diag["first_order_cosine_alpha_D"] == pytest.approx(1.0, abs=1e-12)
    assert t_diag["first_order_rank_tol_1e12"] == 3
    assert t_diag["max_abs_taylor2_error"] < 0.10
    assert t_diag["max_abs_taylor2_error"] < 0.10 * t_high["max_abs_taylor2_error"]

    crlb_clin = fim.compute_crlb(b_clin, theta, snr=30.0, noise_model="rician", signal_model="ctrw")
    assert crlb_clin.exceeds_alpha_support is True
    assert crlb_clin.crlb_alpha > 0.90
    assert abs(crlb_clin.rho_alpha_beta) > 0.90


def test_phase_boundary_solver_hits_exact_target():
    b = forward.ALL_SCHEDULES["highb_3000"]
    theta = [0.8e-3, 0.75, 1.0]
    snr_star = fim.solve_snr_for_target_crlb(
        b, theta, target_se=0.05, noise_model="rician", signal_model="ctrw", fixed_beta=1.0
    )
    achieved = fim.compute_crlb(
        b, theta, snr=snr_star, noise_model="rician", signal_model="ctrw", fixed_beta=1.0
    ).crlb_alpha
    assert achieved == pytest.approx(0.05, abs=1e-4)
