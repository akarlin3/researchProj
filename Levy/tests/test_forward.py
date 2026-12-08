"""Unit tests for anomalous diffusion forward models and Rician noise in levy.forward."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate, special

from levy import forward


def test_stretched_exponential_identities():
    b = np.array([0.0, 200.0, 800.0, 3000.0])
    D = 0.9e-3
    S0 = 1.25

    # alpha = 1 reduces exactly to Gaussian mono-exponential decay
    S_gauss = forward.stretched_exponential_signal(b, D, alpha=1.0, S0=S0)
    np.testing.assert_allclose(S_gauss, S0 * np.exp(-b * D), rtol=1e-14, atol=1e-14)

    # S(0) == S0 and strictly decreasing for b > 0
    S_sub = forward.stretched_exponential_signal(b, D, alpha=0.65, S0=S0)
    assert S_sub[0] == pytest.approx(S0, abs=1e-15)
    assert np.all(np.diff(S_sub) < 0.0)


def test_mittag_leffler_exact_closed_forms_and_series():
    z = np.array([0.0, 0.02, 0.15, 0.5, 1.2, 3.5, 8.0])

    # alpha = 1.0: E_1(-z) = exp(-z)
    np.testing.assert_allclose(
        forward.mittag_leffler_neg(z, 1.0, method="exact"),
        np.exp(-z),
        rtol=1e-13,
        atol=1e-13,
    )

    # alpha = 0.5: E_{1/2}(-z) = exp(z^2) erfc(z) = erfcx(z)
    np.testing.assert_allclose(
        forward.mittag_leffler_neg(z, 0.5, method="exact"),
        special.erfcx(z),
        rtol=1e-11,
        atol=1e-11,
    )

    # Agreement with Maclaurin series at small/moderate z across alpha in [0.15, 0.98]
    z_small = np.array([0.0, 0.05, 0.25, 0.65])
    for alpha in (0.15, 0.35, 0.60, 0.85, 0.98):
        ex = forward.mittag_leffler_neg(z_small, alpha, method="exact")
        sr = forward.mittag_leffler_neg(z_small, alpha, method="series", series_terms=110)
        np.testing.assert_allclose(ex, sr, rtol=1e-7, atol=1e-7)


def test_mittag_leffler_pade_positivity_and_asymptotics():
    z = np.linspace(0.0, 15.0, 60)
    for alpha in (0.1, 0.3, 0.5, 0.75, 0.95, 1.0):
        r_val = forward.mittag_leffler_pade(z, alpha)
        assert r_val[0] == pytest.approx(1.0, abs=1e-15)
        assert np.all(r_val > 0.0)
        assert np.all(np.diff(r_val) < 0.0)

    # Verify asymptotic power law z * R_{1,2}(z; alpha) -> 1 / Gamma(1 - alpha) as z -> inf
    alpha = 0.65
    z_huge = 1e6
    asymp = z_huge * forward.mittag_leffler_pade(z_huge, alpha)
    assert asymp == pytest.approx(float(special.rgamma(1.0 - alpha)), rel=1e-4)


def test_ctrw_reduces_to_kww_at_alpha_one():
    b = forward.ALL_SCHEDULES["highb_3000"]
    D = 0.8e-3
    beta = 0.72
    S0 = 1.1
    S_ctrw = forward.ctrw_signal(b, D, alpha=1.0, beta=beta, S0=S0, method="exact")
    S_kww = forward.stretched_exponential_signal(b, D, alpha=beta, S0=S0)
    np.testing.assert_allclose(S_ctrw, S_kww, rtol=1e-13, atol=1e-13)


def test_rician_noise_statistics_and_density_normalization():
    rng = np.random.default_rng(20261111)
    S0 = 1.0
    snr = 20.0
    sigma = forward.sigma_from_snr(S0, snr)
    assert sigma == pytest.approx(0.05)

    nu = 0.12
    samples = forward.add_rician_noise(np.full(40000, nu), snr=snr, S0=S0, rng=rng)
    theo_mean = float(forward.rician_mean(nu, sigma))
    assert float(np.mean(samples)) == pytest.approx(theo_mean, abs=1.5e-3)

    # Verify rician_logpdf integrates to 1
    integral, _ = integrate.quad(
        lambda m: float(np.exp(forward.rician_logpdf(m, nu, sigma))), 0.0, 1.0
    )
    assert integral == pytest.approx(1.0, abs=1e-6)
