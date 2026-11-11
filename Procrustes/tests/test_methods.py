"""Unit tests for procrustes.methods: four UQ paradigms under well-specified and misspecified regimes."""

from __future__ import annotations

import numpy as np

from procrustes.dgp import DGPConfig, generate_dataset
from procrustes.methods import (
    AmortizedMDNMethod,
    CQRMethod,
    LaplaceCRLBMethod,
    SplitConformalMethod,
    conformal_quantile,
    fit_two_compartment_nlls,
)


def test_conformal_quantile_finite_sample_order_statistic() -> None:
    scores = np.arange(1, 101, dtype=float)
    q = conformal_quantile(scores, alpha=0.10)
    # ceil((100 + 1) * 0.90) = ceil(90.9) = 91
    assert q == 91.0


def test_all_methods_calibrated_at_epsilon_zero_and_collapse_under_misspecification() -> None:
    rng = np.random.default_rng(20261111)
    cfg0 = DGPConfig(family="three_compartment", epsilon=0.0, sigma0=0.0045)
    train = generate_dataset(500, cfg0, rng)
    cal = generate_dataset(300, cfg0, rng)
    test0 = generate_dataset(300, cfg0, rng)

    fit_tr = fit_two_compartment_nlls(train.y, train.t)
    fit_cal = fit_two_compartment_nlls(cal.y, cal.t)
    fit_t0 = fit_two_compartment_nlls(test0.y, test0.t)
    truth0 = test0.theta_true[:, 1]

    m_lap = LaplaceCRLBMethod()
    m_mdn = AmortizedMDNMethod(seed=20261111, max_iter=60).fit(train, precomputed_fit=fit_tr)
    m_scp = SplitConformalMethod("syn_scp").calibrate(cal, precomputed_fit=fit_cal)
    m_cqr = CQRMethod("syn_cqr", seed=20261111).fit_base_quantiles(train, fit_tr).calibrate(cal, precomputed_fit=fit_cal)

    for method_pred in (
        m_lap.predict(test0.y, test0.t, precomputed_fit=fit_t0),
        m_mdn.predict(test0.y, test0.t, precomputed_fit=fit_t0),
        m_scp.predict(test0.y, test0.t, precomputed_fit=fit_t0),
        m_cqr.predict(test0.y, test0.t, precomputed_fit=fit_t0),
    ):
        cov = method_pred.coverage(truth0)
        assert 0.82 <= cov <= 0.96, f"{method_pred.method} failed baseline calibration: {cov:.3f}"

    # Under structural misspecification (epsilon = 0.25), synthetic-calibrated coverage collapses
    cfg_mis = DGPConfig(family="three_compartment", epsilon=0.25, sigma0=0.0045)
    test_mis = generate_dataset(250, cfg_mis, rng)
    fit_mis = fit_two_compartment_nlls(test_mis.y, test_mis.t)
    truth_mis = test_mis.theta_true[:, 1]

    assert m_scp.predict(test_mis.y, test_mis.t, precomputed_fit=fit_mis).coverage(truth_mis) < 0.35
    assert m_cqr.predict(test_mis.y, test_mis.t, precomputed_fit=fit_mis).coverage(truth_mis) < 0.35

    # Oracle calibration restores marginal coverage via width inflation while losing high-z conditional coverage
    cal_or = generate_dataset(200, cfg_mis, rng)
    fit_cal_or = fit_two_compartment_nlls(cal_or.y, cal_or.t)
    or_scp = SplitConformalMethod("oracle_scp")
    or_scp.calibrate_with_oracle(cal_or, rng, precomputed_fit=fit_cal_or)
    pred_or = or_scp.predict(test_mis.y, test_mis.t, precomputed_fit=fit_mis)

    assert 0.83 <= pred_or.coverage(truth_mis) <= 0.96
    assert np.median(pred_or.width) > 5.0 * np.median(m_scp.predict(test0.y, test0.t, precomputed_fit=fit_t0).width)

    mask = pred_or.covered_mask(truth_mis)
    low_z_cov = float(np.mean(mask[test_mis.z < 0.33]))
    high_z_cov = float(np.mean(mask[test_mis.z > 0.67]))
    assert low_z_cov - high_z_cov > 0.15
