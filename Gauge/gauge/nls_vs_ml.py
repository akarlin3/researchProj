"""Empirical coverage-sharpness tradeoff & NLLS-vs-ML estimator bias audit (16 seeds).

Two tightly linked R2 investigations:

1. **Coverage-sharpness tradeoff** (``results/coverage_sharpness_tradeoff.*``):
   Proves empirically over 16 seeds on single-echo data that achieving nominal
   ``90%`` ground-truth parameter-conditional coverage inside the high-D* tercile
   (``D* in [70, 100] x 10^-3 mm^2/s``) *is* possible -- via tightened global
   scaling, asymmetric upper-tail expansion, or label-free response-dependent
   conformal calibration (Mondrian-in-Y test inversion) -- but only by inflating
   prediction interval widths to a clinically uninformative fraction of the
   physical ``[10, 100] x 10^-3 mm^2/s`` D* domain.

2. **Estimator-dependence bias & coverage audit** (``results/nls_vs_ml_bias_report.txt``,
   ``results/nls_vs_ml_multiseed.json``):
   Side-by-side 16-seed comparison across true-D* terciles and 10 x 10^-3 bins for:
   - Two-step segmented NLLS (clinical standard; wide [3,300] and phys [10,100] boxes)
   - Simultaneous constrained NLLS (wide [3,300] and phys [10,100] boxes)
     both uncalibrated Gauss-Newton Wald 90% CIs and split-conformal intervals
   - Gradient-boosted Quantile Regression (raw QR vs CQR)
   - Deep-ensemble MDN (raw-MDN vs conformalized-MDN)
   Quantifying signed bias, RMSE, MAE, boundary-railing rates, upper/lower miss
   asymmetry, and high-D* conditional coverage on both 22-b and 11-b clinical protocols.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import pickle
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from gauge.baselines import MDNDeepEnsemble, quantiles_from_samples
from gauge.cohort import (
    DEFAULT_SEED,
    DEFAULT_SNR_GRID,
    DSTAR_RANGE,
    generate_cohort,
)
from gauge.conditional_attack import DSTAR, _regime_from_true
from gauge.conformal import conformal_quantile, cqr, split_conformal
from gauge.estimators import (
    fit_segmented_nlls_batch,
    fit_simultaneous_nlls_fast,
)
from gauge.multiseed import seed_list
from gauge.robustness import CLINICAL_B, _draw_params, _draw_snr, _simulate

_RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"
)

ALPHA = 0.10
Z_90 = 1.6448536269514722  # Phi^{-1}(0.95) for 90% asymptotic Wald CI
PHYS_BOX = (10.0, 100.0)   # in 1e-3 mm^2/s
WIDE_BOX = (3.0, 300.0)    # default _LB/_UB in estimators.py
DOMAIN_SPAN_E3 = (DSTAR_RANGE[1] - DSTAR_RANGE[0]) * 1e3  # 90.0 x 10^-3 mm^2/s


def _clip_to_domain(lo_e3, hi_e3):
    lo_c = np.clip(lo_e3, PHYS_BOX[0], PHYS_BOX[1])
    hi_c = np.clip(hi_e3, PHYS_BOX[0], PHYS_BOX[1])
    w_clip = np.maximum(hi_c - lo_c, 0.0)
    return lo_c, hi_c, w_clip


def _load_or_build_ml_bases(seed):
    """Load cached seed predictions or deterministically compute Cohort + HGB + MDN."""
    seed = int(seed)
    cache_path = os.path.join(_RESULTS_DIR, f"predictions_seed{seed}.pkl")
    cohort = generate_cohort(4000, 2000, 3000, seed=seed)
    b = np.asarray(cohort.b, dtype=float)
    ql, qh = ALPHA / 2.0, 1.0 - ALPHA / 2.0

    if os.path.exists(cache_path):
        with open(cache_path, "rb") as fh:
            R = pickle.load(fh)
        cal_true = R["cal_true"][:, DSTAR]
        test_true = R["test_true"][:, DSTAR]
        cal_snr = R["cal_snr"]
        test_snr = R["test_snr"]
        hgb_cal_lo = R[f"hgb_cal_{DSTAR}_{ql:.4f}"]
        hgb_cal_hi = R[f"hgb_cal_{DSTAR}_{qh:.4f}"]
        hgb_te_lo = R[f"hgb_test_{DSTAR}_{ql:.4f}"]
        hgb_te_hi = R[f"hgb_test_{DSTAR}_{qh:.4f}"]
        mdn_cal_lo = R[f"MDN-DeepEnsemble_cal_lo_{ALPHA}"][:, DSTAR]
        mdn_cal_hi = R[f"MDN-DeepEnsemble_cal_hi_{ALPHA}"][:, DSTAR]
        mdn_te_lo = R[f"MDN-DeepEnsemble_test_lo_{ALPHA}"][:, DSTAR]
        mdn_te_hi = R[f"MDN-DeepEnsemble_test_hi_{ALPHA}"][:, DSTAR]
        mdn_te_mean = R["MDN-DeepEnsemble_test_mean"][:, DSTAR]
    else:
        import torch
        torch.use_deterministic_algorithms(True, warn_only=True)
        Xtr, Ytr = cohort.signals["train"], cohort.params["train"]
        Xca, Yca = cohort.signals["cal"], cohort.params["cal"]
        Xte, Yte = cohort.signals["test"], cohort.params["test"]
        cal_true = Yca[:, DSTAR]
        test_true = Yte[:, DSTAR]
        cal_snr = cohort.snr["cal"]
        test_snr = cohort.snr["test"]

        m_lo = HistGradientBoostingRegressor(
            loss="quantile", quantile=ql, max_iter=200,
            learning_rate=0.08, max_leaf_nodes=31, random_state=0
        ).fit(Xtr, Ytr[:, DSTAR])
        m_hi = HistGradientBoostingRegressor(
            loss="quantile", quantile=qh, max_iter=200,
            learning_rate=0.08, max_leaf_nodes=31, random_state=0
        ).fit(Xtr, Ytr[:, DSTAR])
        hgb_cal_lo, hgb_cal_hi = m_lo.predict(Xca), m_hi.predict(Xca)
        hgb_te_lo, hgb_te_hi = m_lo.predict(Xte), m_hi.predict(Xte)

        _, mdn_s, _ = (int(s.generate_state(1)[0])
                       for s in np.random.SeedSequence(seed).spawn(3))
        mdn = MDNDeepEnsemble(n_members=5, n_comp=2, seed=mdn_s).fit(Xtr, Ytr)
        samp_ca = mdn.predict_samples(Xca, rng=np.random.default_rng(seed + 7))
        samp_te = mdn.predict_samples(Xte, rng=np.random.default_rng(seed + 7))
        mdn_ca_l, mdn_ca_h = quantiles_from_samples(samp_ca, ALPHA)
        mdn_te_l, mdn_te_h = quantiles_from_samples(samp_te, ALPHA)
        mdn_cal_lo, mdn_cal_hi = mdn_ca_l[:, DSTAR], mdn_ca_h[:, DSTAR]
        mdn_te_lo, mdn_te_hi = mdn_te_l[:, DSTAR], mdn_te_h[:, DSTAR]
        mdn_te_mean = samp_te.mean(axis=2)[:, DSTAR]

    m_med = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.50, max_iter=200,
        learning_rate=0.08, max_leaf_nodes=31, random_state=0
    ).fit(cohort.signals["train"], cohort.params["train"][:, DSTAR])
    hgb_te_med = m_med.predict(cohort.signals["test"])

    return {
        "b": b,
        "sig_cal": cohort.signals["cal"],
        "sig_test": cohort.signals["test"],
        "cal_true": cal_true,
        "test_true": test_true,
        "cal_snr": cal_snr,
        "test_snr": test_snr,
        "hgb_cal_lo": hgb_cal_lo,
        "hgb_cal_hi": hgb_cal_hi,
        "hgb_te_lo": hgb_te_lo,
        "hgb_te_hi": hgb_te_hi,
        "hgb_te_med": hgb_te_med,
        "mdn_cal_lo": mdn_cal_lo,
        "mdn_cal_hi": mdn_cal_hi,
        "mdn_te_lo": mdn_te_lo,
        "mdn_te_hi": mdn_te_hi,
        "mdn_te_mean": mdn_te_mean,
    }


def _evaluate_tradeoff_family(cal_lo, cal_hi, cal_true, test_lo, test_hi, test_true,
                              hi_mask_cal, hi_mask_te, alpha=ALPHA):
    """Evaluate 5 coverage-sharpness regimes for one base interval predictor (in 1e-3)."""
    y_cal = cal_true * 1e3
    y_te = test_true * 1e3
    clo, chi = cal_lo * 1e3, cal_hi * 1e3
    tlo, thi = test_lo * 1e3, test_hi * 1e3

    def _stats(lo_v, hi_v, extra=None):
        mcov = float(np.mean((y_te >= lo_v) & (y_te <= hi_v)))
        hcov = float(np.mean((y_te[hi_mask_te] >= lo_v[hi_mask_te]) &
                             (y_te[hi_mask_te] <= hi_v[hi_mask_te])))
        w_raw = np.maximum(hi_v - lo_v, 0.0)
        _, _, w_clip = _clip_to_domain(lo_v, hi_v)
        d = {
            "marg_cov": mcov,
            "hi_cov": hcov,
            "mean_w_raw": float(np.mean(w_raw)),
            "med_w_raw": float(np.median(w_raw)),
            "pct_domain_raw": float(100.0 * np.mean(w_raw) / DOMAIN_SPAN_E3),
            "mean_w_clip": float(np.mean(w_clip)),
            "med_w_clip": float(np.median(w_clip)),
            "pct_domain_clip": float(100.0 * np.mean(w_clip) / DOMAIN_SPAN_E3),
            "hi_mean_w_clip": float(np.mean(w_clip[hi_mask_te])),
            "hi_pct_domain_clip": float(100.0 * np.mean(w_clip[hi_mask_te]) / DOMAIN_SPAN_E3),
        }
        if extra:
            d.update(extra)
        return d

    res = {}

    # 1. Standard marginal CQR
    l_std, h_std, _ = cqr(clo, chi, y_cal, tlo, thi, alpha)
    res["standard_marginal"] = _stats(l_std, h_std)

    # 2. Symmetric multiplicative inflation on calibrated intervals to hit 90% in hi-D*
    cal_std_lo, cal_std_hi, _ = cqr(clo, chi, y_cal, clo, chi, alpha)
    m_cal = 0.5 * (cal_std_lo + cal_std_hi)
    h_cal = np.maximum(0.5 * (cal_std_hi - cal_std_lo), 0.5)
    m_te = 0.5 * (l_std + h_std)
    h_te = np.maximum(0.5 * (h_std - l_std), 0.5)
    sym_ratios_cal = np.abs(y_cal[hi_mask_cal] - m_cal[hi_mask_cal]) / h_cal[hi_mask_cal]
    c_sym = max(1.0, float(conformal_quantile(sym_ratios_cal, alpha)))
    res["symmetric_inflation"] = _stats(
        m_te - c_sym * h_te, m_te + c_sym * h_te, extra={"scale_factor": c_sym}
    )

    # 3. Asymmetric upper-tail expansion [lo, hi + delta_hi] calibrated to hit 90% hi-D*
    miss_lo_rate = float(np.mean(y_cal[hi_mask_cal] < cal_std_lo[hi_mask_cal]))
    rem_alpha = max(alpha - miss_lo_rate, 0.005)
    upper_exc = np.maximum(y_cal[hi_mask_cal] - cal_std_hi[hi_mask_cal], 0.0)
    delta_hi = max(0.0, float(conformal_quantile(upper_exc, rem_alpha)))
    res["asymmetric_upper_tail"] = _stats(
        l_std, h_std + delta_hi, extra={"delta_hi_e3": delta_hi}
    )

    # 4. Global tightened nominal alpha_eff so marginal CQR alone clears 90% hi-D*
    scores_cal = np.maximum(clo - y_cal, y_cal - chi)
    hi_scores_cal = scores_cal[hi_mask_cal]
    q_hi_target = float(conformal_quantile(hi_scores_cal, alpha))
    alpha_eff = float(np.mean(scores_cal > q_hi_target))
    res["global_level_tightening"] = _stats(
        tlo - q_hi_target, thi + q_hi_target,
        extra={"alpha_eff": alpha_eff, "q_shift_e3": q_hi_target},
    )

    # 5. Label-free response-dependent conformal (Mondrian-in-Y test inversion, K=6 bins)
    K = 6
    bin_edges = np.linspace(PHYS_BOX[0], PHYS_BOX[1], K + 1)
    q_bins = np.zeros(K, dtype=float)
    for k in range(K):
        if k < K - 1:
            bm = (y_cal >= bin_edges[k]) & (y_cal < bin_edges[k + 1])
        else:
            bm = (y_cal >= bin_edges[k]) & (y_cal <= bin_edges[k + 1])
        q_bins[k] = conformal_quantile(scores_cal[bm], alpha)

    total_meas = np.zeros(len(y_te), dtype=float)
    hull_lo = np.full(len(y_te), np.inf)
    hull_hi = np.full(len(y_te), -np.inf)
    covered = np.zeros(len(y_te), dtype=bool)
    te_bins = np.clip(np.digitize(y_te, bin_edges[1:-1]), 0, K - 1)
    for k in range(K):
        blk_lo = np.maximum(bin_edges[k], tlo - q_bins[k])
        blk_hi = np.minimum(bin_edges[k + 1], thi + q_bins[k])
        nonempty = blk_hi > blk_lo
        total_meas += np.where(nonempty, blk_hi - blk_lo, 0.0)
        hull_lo = np.where(nonempty & (blk_lo < hull_lo), blk_lo, hull_lo)
        hull_hi = np.where(nonempty & (blk_hi > hull_hi), blk_hi, hull_hi)
        in_k = te_bins == k
        covered[in_k] = (y_te[in_k] >= blk_lo[in_k]) & (y_te[in_k] <= blk_hi[in_k])

    hull_w = np.where(np.isfinite(hull_lo), hull_hi - hull_lo, 0.0)
    res["response_dependent_mondrianY"] = {
        "marg_cov": float(np.mean(covered)),
        "hi_cov": float(np.mean(covered[hi_mask_te])),
        "mean_w_raw": float(np.mean(total_meas)),
        "med_w_raw": float(np.median(total_meas)),
        "pct_domain_raw": float(100.0 * np.mean(total_meas) / DOMAIN_SPAN_E3),
        "mean_w_clip": float(np.mean(total_meas)),
        "med_w_clip": float(np.median(total_meas)),
        "pct_domain_clip": float(100.0 * np.mean(total_meas) / DOMAIN_SPAN_E3),
        "mean_w_hull": float(np.mean(hull_w)),
        "pct_domain_hull": float(100.0 * np.mean(hull_w) / DOMAIN_SPAN_E3),
        "disconnected_pct": float(100.0 * np.mean(hull_w > total_meas + 1e-6)),
        "hi_mean_w_clip": float(np.mean(total_meas[hi_mask_te])),
        "hi_pct_domain_clip": float(100.0 * np.mean(total_meas[hi_mask_te]) / DOMAIN_SPAN_E3),
        "q_bin_max_e3": float(np.max(q_bins)),
    }

    return res


def _estimator_metrics(est_dstar, lo, hi, true_dstar, regime, bounds_e3=None):
    """Compute signed bias, RMSE, MAE, railing rates, miss asymmetry, and tercile coverage."""
    est_e3 = np.asarray(est_dstar, dtype=float) * 1e3
    true_e3 = np.asarray(true_dstar, dtype=float) * 1e3
    lo_e3 = np.asarray(lo, dtype=float) * 1e3
    hi_e3 = np.asarray(hi, dtype=float) * 1e3
    err = est_e3 - true_e3

    w_e3 = np.maximum(hi_e3 - lo_e3, 0.0)
    cov_vec = (true_e3 >= lo_e3) & (true_e3 <= hi_e3)
    miss_hi = true_e3 > hi_e3
    miss_lo = true_e3 < lo_e3

    out = {
        "overall": {
            "bias": float(np.mean(err)),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "marg_cov": float(np.mean(cov_vec)),
            "mean_w": float(np.mean(w_e3)),
            "miss_above_hi": float(np.mean(miss_hi)),
            "miss_below_lo": float(np.mean(miss_lo)),
        },
        "terciles": {},
        "bins": {},
    }

    if bounds_e3 is not None:
        bl, bh = float(bounds_e3[0]), float(bounds_e3[1])
        tol = 0.01 * (bh - bl)
        out["overall"]["rail_lo_pct"] = float(100.0 * np.mean(est_e3 <= bl + tol))
        out["overall"]["rail_hi_pct"] = float(100.0 * np.mean(est_e3 >= bh - tol))
    else:
        out["overall"]["rail_lo_pct"] = 0.0
        out["overall"]["rail_hi_pct"] = 0.0

    for rg, tname in ((0, "lo"), (1, "mid"), (2, "hi")):
        m = regime == rg
        tot_miss = float(np.mean(~cov_vec[m]))
        m_above = float(np.mean(miss_hi[m]))
        m_below = float(np.mean(miss_lo[m]))
        td = {
            "bias": float(np.mean(err[m])),
            "mae": float(np.mean(np.abs(err[m]))),
            "rmse": float(np.sqrt(np.mean(err[m] ** 2))),
            "cov": float(np.mean(cov_vec[m])),
            "mean_w": float(np.mean(w_e3[m])),
            "miss_above_hi": m_above,
            "miss_below_lo": m_below,
            "upper_miss_share": float(m_above / tot_miss) if tot_miss > 1e-12 else 0.0,
        }
        if bounds_e3 is not None:
            bl, bh = float(bounds_e3[0]), float(bounds_e3[1])
            tol = 0.01 * (bh - bl)
            td["rail_lo_pct"] = float(100.0 * np.mean(est_e3[m] <= bl + tol))
            td["rail_hi_pct"] = float(100.0 * np.mean(est_e3[m] >= bh - tol))
        else:
            td["rail_lo_pct"] = 0.0
            td["rail_hi_pct"] = 0.0
        out["terciles"][tname] = td

    edges = np.linspace(10.0, 100.0, 10)
    for k in range(9):
        if k < 8:
            m = (true_e3 >= edges[k]) & (true_e3 < edges[k + 1])
        else:
            m = (true_e3 >= edges[k]) & (true_e3 <= edges[k + 1])
        bname = f"[{int(edges[k])},{int(edges[k+1])}]"
        if np.any(m):
            out["bins"][bname] = {
                "bias": float(np.mean(err[m])),
                "rmse": float(np.sqrt(np.mean(err[m] ** 2))),
                "cov": float(np.mean(cov_vec[m])),
                "miss_above_hi": float(np.mean(miss_hi[m])),
                "miss_below_lo": float(np.mean(miss_lo[m])),
            }
    return out


def evaluate_seed_nls_vs_ml_and_tradeoff(seed):
    """Run both Tradeoff (Part A) and NLLS-vs-ML Audit (Part B) for one seed."""
    seed = int(seed)
    base = _load_or_build_ml_bases(seed)
    b = base["b"]
    cal_sig, test_sig = base["sig_cal"], base["sig_test"]
    cal_true, test_true = base["cal_true"], base["test_true"]

    regime_te, _ = _regime_from_true(test_true)
    hi_mask_cal = (cal_true * 1e3) >= 70.0
    hi_mask_te = regime_te == 2

    # --- Companion clinical 11-b protocol check ----------------------------
    rng11 = np.random.default_rng(seed + 7100)
    tr11_p = _draw_params(2500, rng11)
    tr11_s = _simulate(CLINICAL_B, tr11_p, _draw_snr(2500, rng11, DEFAULT_SNR_GRID), rng11)
    ca11_p = _draw_params(2000, rng11)
    ca11_s = _simulate(CLINICAL_B, ca11_p, _draw_snr(2000, rng11, DEFAULT_SNR_GRID), rng11)
    te11_p = _draw_params(2500, rng11)
    te11_s = _simulate(CLINICAL_B, te11_p, _draw_snr(2500, rng11, DEFAULT_SNR_GRID), rng11)
    te11_reg, _ = _regime_from_true(te11_p[:, DSTAR])
    hi_mask_cal11 = (ca11_p[:, DSTAR] * 1e3) >= 70.0
    hi_mask_te11 = te11_reg == 2

    ql, qh = ALPHA / 2.0, 1.0 - ALPHA / 2.0
    h11_lo = HistGradientBoostingRegressor(
        loss="quantile", quantile=ql, max_iter=200, learning_rate=0.08,
        max_leaf_nodes=31, random_state=0
    ).fit(tr11_s, tr11_p[:, DSTAR])
    h11_md = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.50, max_iter=200, learning_rate=0.08,
        max_leaf_nodes=31, random_state=0
    ).fit(tr11_s, tr11_p[:, DSTAR])
    h11_hi = HistGradientBoostingRegressor(
        loss="quantile", quantile=qh, max_iter=200, learning_rate=0.08,
        max_leaf_nodes=31, random_state=0
    ).fit(tr11_s, tr11_p[:, DSTAR])
    h11_cal_lo, h11_cal_hi = h11_lo.predict(ca11_s), h11_hi.predict(ca11_s)
    h11_te_lo, h11_te_hi = h11_lo.predict(te11_s), h11_hi.predict(te11_s)

    # --- Part A: Empirical coverage-sharpness inflation (22-b + 11-b) ------
    tradeoff = {
        "CQR": _evaluate_tradeoff_family(
            base["hgb_cal_lo"], base["hgb_cal_hi"], cal_true,
            base["hgb_te_lo"], base["hgb_te_hi"], test_true,
            hi_mask_cal, hi_mask_te,
        ),
        "conformalized-MDN": _evaluate_tradeoff_family(
            base["mdn_cal_lo"], base["mdn_cal_hi"], cal_true,
            base["mdn_te_lo"], base["mdn_te_hi"], test_true,
            hi_mask_cal, hi_mask_te,
        ),
        "CQR_11b": _evaluate_tradeoff_family(
            h11_cal_lo, h11_cal_hi, ca11_p[:, DSTAR],
            h11_te_lo, h11_te_hi, te11_p[:, DSTAR],
            hi_mask_cal11, hi_mask_te11,
        ),
    }

    # --- Part B: Vectorized Segmented + Simultaneous NLLS vs ML (22-b) -----
    seg_phys_ca, _ = fit_segmented_nlls_batch(cal_sig, b, dstar_bounds=PHYS_BOX, return_se=True)
    seg_phys_te, seg_phys_se = fit_segmented_nlls_batch(test_sig, b, dstar_bounds=PHYS_BOX, return_se=True)

    seg_wide_ca, _ = fit_segmented_nlls_batch(cal_sig, b, dstar_bounds=WIDE_BOX, return_se=True)
    seg_wide_te, seg_wide_se = fit_segmented_nlls_batch(test_sig, b, dstar_bounds=WIDE_BOX, return_se=True)

    sim_phys_ca, _ = fit_simultaneous_nlls_fast(cal_sig, b, dstar_bounds=PHYS_BOX, return_se=True)
    sim_phys_te, sim_phys_se = fit_simultaneous_nlls_fast(test_sig, b, dstar_bounds=PHYS_BOX, return_se=True)

    sim_wide_ca, _ = fit_simultaneous_nlls_fast(cal_sig, b, dstar_bounds=WIDE_BOX, return_se=True)
    sim_wide_te, sim_wide_se = fit_simultaneous_nlls_fast(test_sig, b, dstar_bounds=WIDE_BOX, return_se=True)

    estimators = {}

    def _add_nlls_pair(label, pt_ca, pt_te, se_te, bounds_e3):
        lo_w = pt_te - Z_90 * np.nan_to_num(se_te, nan=0.0)
        hi_w = pt_te + Z_90 * np.nan_to_num(se_te, nan=0.0)
        estimators[f"{label} (Wald)"] = _estimator_metrics(
            pt_te, lo_w, hi_w, test_true, regime_te, bounds_e3=bounds_e3
        )
        lo_sp, hi_sp, _ = split_conformal(pt_ca, cal_true, pt_te, ALPHA)
        estimators[f"{label} (Split-Conf)"] = _estimator_metrics(
            pt_te, lo_sp, hi_sp, test_true, regime_te, bounds_e3=bounds_e3
        )

    _add_nlls_pair("Seg-NLLS [10,100]", seg_phys_ca[:, 1], seg_phys_te[:, 1], seg_phys_se[:, 1], PHYS_BOX)
    _add_nlls_pair("Seg-NLLS [3,300]", seg_wide_ca[:, 1], seg_wide_te[:, 1], seg_wide_se[:, 1], WIDE_BOX)
    _add_nlls_pair("Sim-NLLS [10,100]", sim_phys_ca[:, 1], sim_phys_te[:, 1], sim_phys_se[:, 1], PHYS_BOX)
    _add_nlls_pair("Sim-NLLS [3,300]", sim_wide_ca[:, 1], sim_wide_te[:, 1], sim_wide_se[:, 1], WIDE_BOX)

    estimators["QR (raw HGB)"] = _estimator_metrics(
        base["hgb_te_med"], base["hgb_te_lo"], base["hgb_te_hi"], test_true, regime_te
    )
    cqr_lo, cqr_hi, _ = cqr(
        base["hgb_cal_lo"], base["hgb_cal_hi"], cal_true,
        base["hgb_te_lo"], base["hgb_te_hi"], ALPHA,
    )
    estimators["CQR (conformalized HGB)"] = _estimator_metrics(
        base["hgb_te_med"], cqr_lo, cqr_hi, test_true, regime_te
    )
    estimators["raw-MDN (ensemble)"] = _estimator_metrics(
        base["mdn_te_mean"], base["mdn_te_lo"], base["mdn_te_hi"], test_true, regime_te
    )
    mdn_lo, mdn_hi, _ = cqr(
        base["mdn_cal_lo"], base["mdn_cal_hi"], cal_true,
        base["mdn_te_lo"], base["mdn_te_hi"], ALPHA,
    )
    estimators["conformalized-MDN"] = _estimator_metrics(
        base["mdn_te_mean"], mdn_lo, mdn_hi, test_true, regime_te
    )

    # Clinical 11-b estimators
    seg11_ca, _ = fit_segmented_nlls_batch(ca11_s, CLINICAL_B, dstar_bounds=PHYS_BOX, return_se=True)
    seg11_te, _ = fit_segmented_nlls_batch(te11_s, CLINICAL_B, dstar_bounds=PHYS_BOX, return_se=True)
    sim11_ca, _ = fit_simultaneous_nlls_fast(ca11_s, CLINICAL_B, dstar_bounds=PHYS_BOX, return_se=True)
    sim11_te, _ = fit_simultaneous_nlls_fast(te11_s, CLINICAL_B, dstar_bounds=PHYS_BOX, return_se=True)

    seg11_l, seg11_h, _ = split_conformal(seg11_ca[:, 1], ca11_p[:, DSTAR], seg11_te[:, 1], ALPHA)
    sim11_l, sim11_h, _ = split_conformal(sim11_ca[:, 1], ca11_p[:, DSTAR], sim11_te[:, 1], ALPHA)
    cqr11_l, cqr11_h, _ = cqr(
        h11_cal_lo, h11_cal_hi, ca11_p[:, DSTAR], h11_te_lo, h11_te_hi, ALPHA,
    )
    clinical_11b = {
        "Seg-NLLS [10,100] (Split-Conf)": _estimator_metrics(seg11_te[:, 1], seg11_l, seg11_h, te11_p[:, DSTAR], te11_reg, bounds_e3=PHYS_BOX),
        "Sim-NLLS [10,100] (Split-Conf)": _estimator_metrics(sim11_te[:, 1], sim11_l, sim11_h, te11_p[:, DSTAR], te11_reg, bounds_e3=PHYS_BOX),
        "CQR (conformalized HGB)": _estimator_metrics(h11_md.predict(te11_s), cqr11_l, cqr11_h, te11_p[:, DSTAR], te11_reg),
    }

    return {
        "seed": seed,
        "tradeoff": tradeoff,
        "estimators_22b": estimators,
        "estimators_11b": clinical_11b,
    }


def _agg_nested(records, extractor, nn_derived=False):
    seed0_rec = next((r for r in records if r["seed"] == DEFAULT_SEED), records[0])
    s0_val = extractor(seed0_rec)
    if isinstance(s0_val, dict):
        return {k: _agg_nested(records, lambda r, k=k: extractor(r)[k], nn_derived=nn_derived) for k in s0_val}
    vals = np.asarray([float(extractor(r)) for r in records], dtype=float)
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    lo5, hi95 = (float(np.percentile(vals, 5)), float(np.percentile(vals, 95)))
    return {
        "point": mean,
        "mean": mean,
        "sd": sd,
        "lo5": lo5,
        "hi95": hi95,
        "seed0": float(s0_val),
        "n_seeds": int(vals.size),
        "nn_derived": bool(nn_derived),
    }


def _write_tradeoff_report(agg, txt_path):
    L = []
    w = L.append
    w("=" * 118)
    w("EMPIRICAL COVERAGE-SHARPNESS TRADEOFF & RESPONSE-DEPENDENT CONFORMAL DEMO (16 SEEDS)")
    w("=" * 118)
    w(f"Single-echo cohorts | n_seeds = {agg['n_seeds']} | physical D* domain = [10, 100] x 10^-3 mm^2/s (span = 90.0)")
    w("All inflation factors & Mondrian-in-Y quantiles fitted strictly on calibration slice; evaluated on held-out test split.")
    for fam, title in (
        ("CQR", "CQR (22-b standard cohort)"),
        ("conformalized-MDN", "conformalized-MDN (22-b standard cohort)"),
        ("CQR_11b", "CQR (11-b clinical protocol)"),
    ):
        w("")
        w("-" * 118)
        w(f"BASE PREDICTOR: {title}")
        w("-" * 118)
        w(
            f"{'Strategy':<32} | {'MargCov':>11} | {'Hi-D*Cov':>11} | "
            f"{'ClipWidth':>11} | {'%DomainClip':>11} | {'RawWidth':>11} | {'%DomainRaw':>11}"
        )
        w("-" * 118)
        for strat, d in agg["tradeoff"][fam].items():
            def fm(k, dp=3):
                return f"{d[k]['mean']:.{dp}f}+/-{d[k]['sd']:.{dp}f}"

            w(
                f"{strat:<32} | {fm('marg_cov'):>11} | {fm('hi_cov'):>11} | "
                f"{fm('mean_w_clip', 1):>11} | {fm('pct_domain_clip', 1):>10}% | "
                f"{fm('mean_w_raw', 1):>11} | {fm('pct_domain_raw', 1):>10}%"
            )
        rd = agg["tradeoff"][fam]["response_dependent_mondrianY"]
        w(
            f"  [Response-dependent Mondrian-in-Y: convex-hull width = {rd['mean_w_hull']['mean']:.1f}+/-{rd['mean_w_hull']['sd']:.1f} "
            f"({rd['pct_domain_hull']['mean']:.1f}% of domain); disconnected sets = {rd['disconnected_pct']['mean']:.1f}%; "
            f"top-bin q = {rd['q_bin_max_e3']['mean']:.1f}]"
        )
    with open(txt_path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def _write_bias_report(agg, txt_path):
    L = []
    w = L.append
    w("=" * 124)
    w("ESTIMATOR-DEPENDENCE AUDIT: TWO-STEP SEGMENTED NLLS & SIMULTANEOUS NLLS VS. LEARNING-BASED ESTIMATORS (16 SEEDS)")
    w("=" * 124)
    w(f"n_seeds = {agg['n_seeds']} | Units: D* bias, RMSE, MAE, mean width in 10^-3 mm^2/s | Terciles: lo [10,40), mid [40,70), hi [70,100]")

    for block_name, key in (
        ("PRIMARY 22-b PROTOCOL", "estimators_22b"),
        ("CLINICAL 11-b PROTOCOL", "estimators_11b"),
    ):
        w("")
        w("-" * 124)
        w(f"{block_name} -- SUMMARY (OVERALL & HIGH-D* TERCILE [70, 100])")
        w("-" * 124)
        w(
            f"{'Estimator':<30} | {'AllBias':>10} | {'AllRMSE':>9} | {'MargCov':>9} | "
            f"{'HiBias':>11} | {'HiRMSE':>9} | {'HiCov':>9} | {'HiW':>9} | {'HiUpMiss%':>9} | {'Rail% (lo/hi)':>14}"
        )
        w("-" * 124)
        for ename, d in agg[key].items():
            ov, hi = d["overall"], d["terciles"]["hi"]
            w(
                f"{ename:<30} | {ov['bias']['mean']:+10.2f} | {ov['rmse']['mean']:9.2f} | "
                f"{ov['marg_cov']['mean']:9.3f} | {hi['bias']['mean']:+11.2f} | "
                f"{hi['rmse']['mean']:9.2f} | {hi['cov']['mean']:9.3f} | "
                f"{hi['mean_w']['mean']:9.1f} | {100*hi['upper_miss_share']['mean']:8.1f}% | "
                f"{hi['rail_lo_pct']['mean']:5.1f}% / {hi['rail_hi_pct']['mean']:4.1f}%"
            )

        w("")
        w(f"{block_name} -- TERCILE BIAS & COVERAGE DECOMPOSITION (lo [10,40) / mid [40,70) / hi [70,100])")
        w("-" * 124)
        w(f"{'Estimator':<30} | {'Lo Bias / Cov':>18} | {'Mid Bias / Cov':>18} | {'Hi Bias / Cov':>18}")
        w("-" * 124)
        for ename, d in agg[key].items():
            lo_t, mid_t, hi_t = d["terciles"]["lo"], d["terciles"]["mid"], d["terciles"]["hi"]
            w(
                f"{ename:<30} | "
                f"{lo_t['bias']['mean']:+6.2f} / {lo_t['cov']['mean']:.3f}      | "
                f"{mid_t['bias']['mean']:+6.2f} / {mid_t['cov']['mean']:.3f}      | "
                f"{hi_t['bias']['mean']:+6.2f} / {hi_t['cov']['mean']:.3f}"
            )

    w("")
    w("-" * 124)
    w("FINE 10x10^-3 BIN PROFILE (22-b): Seg-NLLS [10,100] Split vs Sim-NLLS [10,100] Split vs CQR vs Conformalized-MDN")
    w("-" * 124)
    w(
        f"{'D* bin':<10} | {'Seg-NLLS Bias/Cov':>18} | {'Sim-NLLS Bias/Cov':>18} | "
        f"{'CQR Bias/Cov':>16} | {'MDN Bias/Cov':>16}"
    )
    w("-" * 124)
    e22 = agg["estimators_22b"]
    for bname in e22["CQR (conformalized HGB)"]["bins"]:
        b_seg = e22["Seg-NLLS [10,100] (Split-Conf)"]["bins"][bname]
        b_sim = e22["Sim-NLLS [10,100] (Split-Conf)"]["bins"][bname]
        b_cqr = e22["CQR (conformalized HGB)"]["bins"][bname]
        b_mdn = e22["conformalized-MDN"]["bins"][bname]
        w(
            f"{bname:<10} | "
            f"{b_seg['bias']['mean']:+6.2f} / {b_seg['cov']['mean']:.3f}     | "
            f"{b_sim['bias']['mean']:+6.2f} / {b_sim['cov']['mean']:.3f}     | "
            f"{b_cqr['bias']['mean']:+6.2f} / {b_cqr['cov']['mean']:.3f}   | "
            f"{b_mdn['bias']['mean']:+6.2f} / {b_mdn['cov']['mean']:.3f}"
        )

    with open(txt_path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def _flatten_to_multiseed_items(agg):
    """Flatten key tradeoff and nls_vs_ml items for results/multiseed.json."""
    items = {}
    for fam in ("CQR", "conformalized-MDN", "CQR_11b"):
        is_nn = fam == "conformalized-MDN"
        for strat, sdict in agg["tradeoff"][fam].items():
            for mk, mv in sdict.items():
                if isinstance(mv, dict) and "mean" in mv:
                    mv_copy = dict(mv)
                    mv_copy["nn_derived"] = is_nn
                    mv_copy["point_kind"] = "across-seed mean (E)"
                    items[f"tradeoff/{fam}/{strat}/{mk}"] = mv_copy
    for proto, pkey in (("22b", "estimators_22b"), ("11b", "estimators_11b")):
        for ename, edict in agg[pkey].items():
            is_nn = "MDN" in ename
            for mk, mv in edict["overall"].items():
                mc = dict(mv); mc["nn_derived"] = is_nn; mc["point_kind"] = "across-seed mean (E)"
                items[f"nls_vs_ml/{proto}/{ename}/overall/{mk}"] = mc
            for rg, tdict in edict["terciles"].items():
                for mk, mv in tdict.items():
                    mc = dict(mv); mc["nn_derived"] = is_nn; mc["point_kind"] = "across-seed mean (E)"
                    items[f"nls_vs_ml/{proto}/{ename}/tercile_{rg}/{mk}"] = mc
    return items


def run(n_seeds=16, max_workers=4, verbose=True):
    t0 = time.time()
    seeds = seed_list(n_seeds)
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            records = list(ex.map(evaluate_seed_nls_vs_ml_and_tradeoff, seeds))
    else:
        records = [evaluate_seed_nls_vs_ml_and_tradeoff(s) for s in seeds]

    agg = {
        "n_seeds": len(records),
        "seeds": [r["seed"] for r in records],
        "alpha": float(ALPHA),
        "domain_span_e3": float(DOMAIN_SPAN_E3),
        "tradeoff": {
            "CQR": _agg_nested(records, lambda r: r["tradeoff"]["CQR"], nn_derived=False),
            "conformalized-MDN": _agg_nested(records, lambda r: r["tradeoff"]["conformalized-MDN"], nn_derived=True),
            "CQR_11b": _agg_nested(records, lambda r: r["tradeoff"]["CQR_11b"], nn_derived=False),
        },
        "estimators_22b": {
            k: _agg_nested(records, lambda r, k=k: r["estimators_22b"][k], nn_derived=("MDN" in k))
            for k in records[0]["estimators_22b"]
        },
        "estimators_11b": _agg_nested(records, lambda r: r["estimators_11b"], nn_derived=False),
    }

    os.makedirs(_RESULTS_DIR, exist_ok=True)
    tr_json = os.path.join(_RESULTS_DIR, "coverage_sharpness_tradeoff.json")
    tr_txt = os.path.join(_RESULTS_DIR, "coverage_sharpness_tradeoff.txt")
    bi_json = os.path.join(_RESULTS_DIR, "nls_vs_ml_multiseed.json")
    bi_txt = os.path.join(_RESULTS_DIR, "nls_vs_ml_bias_report.txt")

    with open(tr_json, "w") as fh:
        json.dump({"n_seeds": agg["n_seeds"], "domain_span_e3": agg["domain_span_e3"], "tradeoff": agg["tradeoff"]}, fh, indent=2)
    with open(bi_json, "w") as fh:
        json.dump(agg, fh, indent=2)
    _write_tradeoff_report(agg, tr_txt)
    _write_bias_report(agg, bi_txt)

    ms_path = os.path.join(_RESULTS_DIR, "multiseed.json")
    if os.path.exists(ms_path):
        with open(ms_path) as fh:
            ms = json.load(fh)
        ms["items"].update(_flatten_to_multiseed_items(agg))
        with open(ms_path, "w") as fh:
            json.dump(ms, fh, indent=2)

    if verbose:
        print(
            f"[nls_vs_ml] completed {n_seeds} seeds in {time.time() - t0:.1f}s -> "
            f"{tr_txt} + {bi_txt}"
        )
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    run(n_seeds=args.n_seeds, max_workers=args.workers)
    return 0


if __name__ == "__main__":
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raise SystemExit(main())
