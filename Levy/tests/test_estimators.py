"""Unit tests for bounded NLLS, Padé, Log-Linear estimators, railing, and Conformal/CQR."""
from __future__ import annotations

import numpy as np
import pytest

from levy import estimators, forward


def test_boundary_railing_detection():
    alphas = np.array([0.1000, 0.1005, 0.55, 0.9995, 1.0000])
    betas = np.array([0.50, 0.1002, 0.80, 0.40, 0.9998])
    rep = estimators.detect_boundary_railing(alphas, betas)
    assert rep.alpha_lower_rate == pytest.approx(2.0 / 5.0)
    assert rep.alpha_upper_rate == pytest.approx(2.0 / 5.0)
    assert rep.alpha_total_rate == pytest.approx(4.0 / 5.0)
    assert rep.beta_total_rate == pytest.approx(2.0 / 5.0)
    assert rep.any_railed_rate == pytest.approx(4.0 / 5.0)


def test_noiseless_parameter_recovery_nlls_pade_loglinear():
    b = forward.ALL_SCHEDULES["highb_3000"]

    # KWW exact recovery by both NLLS and log-linear
    S_kww = forward.stretched_exponential_signal(b, 0.85e-3, 0.72, 1.1)
    fit_ll = estimators.fit_log_linear(b, S_kww)
    fit_kww = estimators.fit_nlls(b, S_kww, signal_model="kww")
    assert fit_ll.alpha_hat == pytest.approx(0.72, abs=1e-4)
    assert fit_kww.alpha_hat == pytest.approx(0.72, abs=1e-5)
    assert fit_kww.D_hat == pytest.approx(0.85e-3, rel=1e-4)
    assert fit_kww.railed_alpha is False

    # CTRW 3p recovery
    S_ctrw = forward.ctrw_signal(b, 0.80e-3, 0.68, 1.0, 1.0, method="exact")
    fit_c = estimators.fit_nlls(b, S_ctrw, signal_model="ctrw", fixed_beta=1.0)
    assert fit_c.alpha_hat == pytest.approx(0.68, abs=1e-3)
    assert fit_c.D_hat == pytest.approx(0.80e-3, rel=2e-3)
    assert fit_c.railed_alpha is False

    # Padé estimator recovers exact Padé-generated curve
    S_pade = forward.ctrw_signal(b, 0.80e-3, 0.65, 1.0, 1.0, method="pade")
    fit_p = estimators.fit_pade(b, S_pade, fixed_beta=1.0)
    assert fit_p.alpha_hat == pytest.approx(0.65, abs=1e-3)


def test_clinical_schedule_induces_more_railing_than_highb():
    rng = np.random.default_rng(20261111)
    n = 300
    b_clin = forward.ALL_SCHEDULES["clinical_800"]
    b_high = forward.ALL_SCHEDULES["highb_3000"]

    S_clin = forward.ctrw_signal(b_clin, 0.8e-3, 0.75, 1.0, 1.0)
    S_high = forward.ctrw_signal(b_high, 0.8e-3, 0.75, 1.0, 1.0)

    M_clin = forward.add_rician_noise(np.tile(S_clin, (n, 1)), snr=25.0, rng=rng)
    M_high = forward.add_rician_noise(np.tile(S_high, (n, 1)), snr=25.0, rng=rng)

    r_clin = estimators.fit_nlls_batch(b_clin, M_clin, signal_model="ctrw", fixed_beta=1.0)
    r_high = estimators.fit_nlls_batch(b_high, M_high, signal_model="ctrw", fixed_beta=1.0)

    assert r_clin.railing.alpha_total_rate > r_high.railing.alpha_total_rate + 0.15
    assert np.std(r_clin.alpha_hat) > np.std(r_high.alpha_hat)


def test_split_conformal_and_cqr_finite_sample_coverage():
    rng = np.random.default_rng(20261111 + 7)
    b = forward.ALL_SCHEDULES["highb_3000"]
    delta = 0.10

    def _draw(m: int):
        a = rng.uniform(0.3, 1.0, size=m)
        D = rng.uniform(0.7e-3, 0.9e-3, size=m)
        S = forward.stretched_exponential_signal(b[None, :], D[:, None], a[:, None], 1.0)
        M = forward.add_rician_noise(S, snr=25.0, rng=rng)
        fit = estimators.fit_nlls_batch(b, M, signal_model="kww")
        return a, M, fit

    a_tr, M_tr, fit_tr = _draw(500)
    a_cal, M_cal, fit_cal = _draw(500)
    a_te, M_te, fit_te = _draw(800)

    sc_lo, sc_hi, _ = estimators.split_conformal_alpha(
        fit_cal.alpha_hat, a_cal, fit_te.alpha_hat, delta=delta
    )
    cqr_mod = estimators.fit_cqr_alpha(
        b, M_tr, fit_tr, a_tr, M_cal, fit_cal, a_cal, delta=delta
    )
    cqr_lo, cqr_hi = cqr_mod.predict_intervals(b, M_te, fit_te)

    sc_stats = estimators.evaluate_intervals(sc_lo, sc_hi, a_te, delta=delta)
    cqr_stats = estimators.evaluate_intervals(cqr_lo, cqr_hi, a_te, delta=delta)

    assert np.all(sc_lo >= 0.1) and np.all(sc_hi <= 1.0)
    assert np.all(cqr_lo >= 0.1) and np.all(cqr_hi <= 1.0)
    assert sc_stats["coverage"] >= 0.86
    assert cqr_stats["coverage"] >= 0.86
