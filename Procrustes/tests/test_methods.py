"""Unit tests for procrustes.methods: four UQ paradigms under well-specified and misspecified regimes."""

from __future__ import annotations

import numpy as np

from procrustes.dgp import DGPConfig, generate_dataset
from procrustes.methods import (
    AmortizedMDNMethod,
    CQRMethod,
    LaplaceCRLBMethod,
    MondrianOracleConformal,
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
    m_mond0 = MondrianOracleConformal("mond_0", n_bins=3).calibrate(cal, precomputed_fit=fit_cal)

    for method_pred in (
        m_lap.predict(test0.y, test0.t, precomputed_fit=fit_t0),
        m_mdn.predict(test0.y, test0.t, precomputed_fit=fit_t0),
        m_scp.predict(test0.y, test0.t, precomputed_fit=fit_t0),
        m_cqr.predict(test0.y, test0.t, precomputed_fit=fit_t0),
        m_mond0.predict(test0.y, test0.t, precomputed_fit=fit_t0),
    ):
        cov = method_pred.coverage(truth0)
        assert 0.82 <= cov <= 0.96, f"{method_pred.method} failed baseline calibration: {cov:.3f}"

    # Under structural misspecification (epsilon = 0.25), synthetic-calibrated coverage collapses
    cfg_mis = DGPConfig(family="three_compartment", epsilon=0.25, sigma0=0.0045)
    test_mis = generate_dataset(300, cfg_mis, rng)
    fit_mis = fit_two_compartment_nlls(test_mis.y, test_mis.t)
    truth_mis = test_mis.theta_true[:, 1]

    assert m_scp.predict(test_mis.y, test_mis.t, precomputed_fit=fit_mis).coverage(truth_mis) < 0.35
    assert m_cqr.predict(test_mis.y, test_mis.t, precomputed_fit=fit_mis).coverage(truth_mis) < 0.35

    # Oracle calibration restores marginal coverage via width inflation while losing high-z conditional coverage
    cal_or = generate_dataset(300, cfg_mis, rng)
    fit_cal_or = fit_two_compartment_nlls(cal_or.y, cal_or.t)
    or_scp = SplitConformalMethod("oracle_scp")
    pseudo_theta = or_scp.calibrate_with_oracle(cal_or, rng, precomputed_fit=fit_cal_or)
    pred_or = or_scp.predict(test_mis.y, test_mis.t, precomputed_fit=fit_mis)

    assert 0.83 <= pred_or.coverage(truth_mis) <= 0.96
    base_w = float(np.median(m_scp.predict(test0.y, test0.t, precomputed_fit=fit_t0).width))
    assert np.median(pred_or.width) > 5.0 * base_w

    cuts = np.quantile(test_mis.z, [1.0 / 3.0, 2.0 / 3.0])
    bins = np.digitize(test_mis.z, cuts)
    mask_or = pred_or.covered_mask(truth_mis)
    gap_or = abs(float(np.mean(mask_or[bins == 0]) - np.mean(mask_or[bins == 2])))
    assert gap_or > 0.15

    # Q_LB-stratified Mondrian Oracle Conformal slashes clean-T1 width and narrows |Delta_cond|
    mond_or = MondrianOracleConformal("mondrian_oracle", n_bins=3).calibrate(
        cal_or, labels=pseudo_theta, precomputed_fit=fit_cal_or
    )
    pred_mond = mond_or.predict(test_mis.y, test_mis.t, precomputed_fit=fit_mis)
    assert 0.83 <= pred_mond.coverage(truth_mis) <= 0.96

    t1_w_or = float(np.median(pred_or.width[bins == 0]))
    t1_w_mond = float(np.median(pred_mond.width[bins == 0]))
    assert t1_w_mond < 0.25 * t1_w_or, f"Expected >4x clean-T1 width reduction, got {t1_w_mond:.4f} vs {t1_w_or:.4f}"

    mask_mond = pred_mond.covered_mask(truth_mis)
    gap_mond = abs(float(np.mean(mask_mond[bins == 0]) - np.mean(mask_mond[bins == 2])))
    assert gap_mond < gap_or

