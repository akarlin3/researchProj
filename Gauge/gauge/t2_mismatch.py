"""Multi-echo compartmental T2 misspecification sensitivity sweep (16 seeds).

Evaluates the robustness of 2D multi-echo (b, TE) IVIM conformal inference
when the reconstruction / CQR pipeline keeps the nominal compartmental
relaxation times fixed at ``(T2_tissue=50 ms, T2_blood=150 ms)`` while true
simulated voxel relaxation times deviate via:
  1. Independent systematic tissue T2 mismatch (-30%, -20%, -10%, +10%, +20%, +30%),
  2. Independent systematic blood T2 mismatch (-30%, -20%, -10%, +10%, +20%, +30%),
  3. Joint converging, diverging, and co-shifted compartmental T2 shifts, and
  4. Physiologically realistic random per-voxel compartmental T2 variability
     (lognormal draws around nominal with CV = 15% and CV = 25%).

Also evaluates a within-cohort recalibration control (where calibration comes
from the perturbed T2 population while VarPro still assumes fixed nominal T2)
to isolate conformal exchangeability drift from structural model bias.

Outputs
-------
* ``results/multiecho_t2_mismatch.json`` (full 16-seed summary)
* ``results/multiecho_t2_mismatch_report.txt`` (human-readable tables)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from gauge.cohort import DEFAULT_SEED, DEFAULT_SNR_GRID
from gauge.conditional_attack import _regime_from_true, conditional_coverage
from gauge.conformal import cqr, empirical_coverage, interval_width
from gauge.forward import (
    DEFAULT_T2_BLOOD,
    DEFAULT_T2_TISSUE,
    DEFAULT_TE_GRID_2,
    DEFAULT_TE_GRID_3,
    ivim_reference_signal_2d,
    ivim_signal_2d,
)
from gauge.robustness import (
    ALPHA,
    CLINICAL_B,
    N_CAL,
    N_TEST,
    _build_2d_cqr_features,
    _calibrate,
    _draw_params,
    _draw_snr,
    _simulate_2d,
)
from gauge.multiseed import seed_list

_RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"
)

# 19 deterministic physiological perturbation scenarios around (50 ms, 150 ms)
SCENARIOS = [
    ("nominal (0%, 0%)", "fixed", 1.00, 1.00, 0.00),
    ("tissue -30%", "fixed", 0.70, 1.00, 0.00),
    ("tissue -20%", "fixed", 0.80, 1.00, 0.00),
    ("tissue -10%", "fixed", 0.90, 1.00, 0.00),
    ("tissue +10%", "fixed", 1.10, 1.00, 0.00),
    ("tissue +20%", "fixed", 1.20, 1.00, 0.00),
    ("tissue +30%", "fixed", 1.30, 1.00, 0.00),
    ("blood -30%", "fixed", 1.00, 0.70, 0.00),
    ("blood -20%", "fixed", 1.00, 0.80, 0.00),
    ("blood -10%", "fixed", 1.00, 0.90, 0.00),
    ("blood +10%", "fixed", 1.00, 1.10, 0.00),
    ("blood +20%", "fixed", 1.00, 1.20, 0.00),
    ("blood +30%", "fixed", 1.00, 1.30, 0.00),
    ("joint converging (+20% tis, -20% bld)", "fixed", 1.20, 0.80, 0.00),
    ("joint diverging (-20% tis, +20% bld)", "fixed", 0.80, 1.20, 0.00),
    ("joint co-shift (-20%, -20%)", "fixed", 0.80, 0.80, 0.00),
    ("joint co-shift (+20%, +20%)", "fixed", 1.20, 1.20, 0.00),
    ("voxel random T2 (CV=15%)", "random", 1.00, 1.00, 0.15),
    ("voxel random T2 (CV=25%)", "random", 1.00, 1.00, 0.25),
]

RECAL_SUBSET = {
    "nominal (0%, 0%)",
    "tissue +30%",
    "blood -30%",
    "joint converging (+20% tis, -20% bld)",
    "voxel random T2 (CV=25%)",
}


def _sample_true_t2(n, kind, tis_mult, bld_mult, cv, z_tis, z_bld):
    """Return true compartmental T2 arrays (in ms) for N voxels."""
    base_t = DEFAULT_T2_TISSUE * float(tis_mult)
    base_b = DEFAULT_T2_BLOOD * float(bld_mult)
    if kind == "fixed" or cv <= 0.0:
        return np.full(n, base_t, dtype=float), np.full(n, base_b, dtype=float)
    s_ln = np.sqrt(np.log(1.0 + float(cv) ** 2))
    mu_ln_t = np.log(base_t) - 0.5 * s_ln ** 2
    mu_ln_b = np.log(base_b) - 0.5 * s_ln ** 2
    t2_t = np.clip(np.exp(mu_ln_t + s_ln * z_tis[:n]), 15.0, 250.0)
    t2_b = np.clip(np.exp(mu_ln_b + s_ln * z_bld[:n]), 40.0, 450.0)
    return t2_t, t2_b


def _simulate_paired_2d(b_flat, te_flat, params, snr, t2_t, t2_b, z_re, z_im):
    """Simulate 2D signals using paired noise realizations across scenarios."""
    D, Dstar, f = params[:, 0], params[:, 1], params[:, 2]
    clean = ivim_signal_2d(
        b_flat[None, :],
        te_flat[None, :],
        D[:, None],
        Dstar[:, None],
        f[:, None],
        S0=1.0,
        T2_tissue=t2_t[:, None],
        T2_blood=t2_b[:, None],
    )
    s_ref = ivim_reference_signal_2d(
        np.min(te_flat), f, S0=1.0, T2_tissue=t2_t, T2_blood=t2_b
    )
    sigma = (s_ref / snr)[:, None]
    return np.sqrt((clean + sigma * z_re) ** 2 + (sigma * z_im) ** 2)


def _fit_cqr_models(train_feat, train_target, seed, alpha=ALPHA):
    """Fit HGB quantile triplet (lower, median, upper) for one parameter."""
    kw = dict(max_iter=200, max_depth=5, learning_rate=0.06, min_samples_leaf=25)
    m_lo = HistGradientBoostingRegressor(
        loss="quantile", quantile=alpha / 2.0, random_state=seed + 101, **kw
    ).fit(train_feat, train_target)
    m_med = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.50, random_state=seed + 151, **kw
    ).fit(train_feat, train_target)
    m_hi = HistGradientBoostingRegressor(
        loss="quantile", quantile=1.0 - alpha / 2.0, random_state=seed + 202, **kw
    ).fit(train_feat, train_target)
    return m_lo, m_med, m_hi


def _score_metrics(
    lo_cqr_ds,
    hi_cqr_ds,
    med_cqr_ds,
    lo_nlls_ds,
    hi_nlls_ds,
    nlls_ds,
    lo_cqr_f,
    hi_cqr_f,
    med_cqr_f,
    nlls_f,
    nlls_D,
    test_params,
    test_snr,
    snr_levels,
):
    """Compute scalar evaluation dictionary (D/D* in 1e-3 mm^2/s, f dimensionless)."""
    d_true = test_params[:, 0]
    ds_true = test_params[:, 1]
    f_true = test_params[:, 2]
    regime, _ = _regime_from_true(ds_true)
    hi_mask = regime == 2

    cc_cqr = conditional_coverage(
        lo_cqr_ds, hi_cqr_ds, ds_true, regime, test_snr, snr_levels
    )
    cc_nlls = conditional_coverage(
        lo_nlls_ds, hi_nlls_ds, ds_true, regime, test_snr, snr_levels
    )
    w_cqr = interval_width(lo_cqr_ds, hi_cqr_ds) * 1e3
    w_nlls = interval_width(lo_nlls_ds, hi_nlls_ds) * 1e3
    wf_cqr = interval_width(lo_cqr_f, hi_cqr_f)

    err_cqr_ds = (med_cqr_ds - ds_true) * 1e3
    err_nlls_ds = (nlls_ds - ds_true) * 1e3
    err_cqr_f = med_cqr_f - f_true
    err_nlls_f = nlls_f - f_true
    err_nlls_D = (nlls_D - d_true) * 1e3

    return {
        # Primary CQR D* metrics
        "cqr_marg_cov": float(empirical_coverage(lo_cqr_ds, hi_cqr_ds, ds_true)),
        "cqr_hi_cov": float(cc_cqr["hi_marg"]),
        "cqr_hi_worst_cov": float(cc_cqr["hi_worst"]),
        "cqr_mean_width": float(np.mean(w_cqr)),
        "cqr_med_width": float(np.median(w_cqr)),
        "cqr_hi_mean_width": float(np.mean(w_cqr[hi_mask])),
        "cqr_mae_dstar": float(np.mean(np.abs(err_cqr_ds))),
        "cqr_rmse_dstar": float(np.sqrt(np.mean(err_cqr_ds ** 2))),
        "cqr_bias_dstar": float(np.mean(err_cqr_ds)),
        "cqr_hi_mae_dstar": float(np.mean(np.abs(err_cqr_ds[hi_mask]))),
        "cqr_hi_rmse_dstar": float(np.sqrt(np.mean(err_cqr_ds[hi_mask] ** 2))),
        "cqr_hi_bias_dstar": float(np.mean(err_cqr_ds[hi_mask])),
        # 2D VarPro-NLLS split-conformal D* metrics
        "nlls_marg_cov": float(empirical_coverage(lo_nlls_ds, hi_nlls_ds, ds_true)),
        "nlls_hi_cov": float(cc_nlls["hi_marg"]),
        "nlls_hi_worst_cov": float(cc_nlls["hi_worst"]),
        "nlls_mean_width": float(np.mean(w_nlls)),
        "nlls_mae_dstar": float(np.mean(np.abs(err_nlls_ds))),
        "nlls_rmse_dstar": float(np.sqrt(np.mean(err_nlls_ds ** 2))),
        "nlls_bias_dstar": float(np.mean(err_nlls_ds)),
        # Perfusion fraction f & D sensitivity (compartmental T2 weighting target)
        "cqr_f_marg_cov": float(empirical_coverage(lo_cqr_f, hi_cqr_f, f_true)),
        "cqr_f_mean_width": float(np.mean(wf_cqr)),
        "cqr_f_mae": float(np.mean(np.abs(err_cqr_f))),
        "cqr_f_rmse": float(np.sqrt(np.mean(err_cqr_f ** 2))),
        "cqr_f_bias": float(np.mean(err_cqr_f)),
        "nlls_f_mae": float(np.mean(np.abs(err_nlls_f))),
        "nlls_f_rmse": float(np.sqrt(np.mean(err_nlls_f ** 2))),
        "nlls_f_bias": float(np.mean(err_nlls_f)),
        "nlls_d_mae": float(np.mean(np.abs(err_nlls_D))),
        "nlls_d_rmse": float(np.sqrt(np.mean(err_nlls_D ** 2))),
    }


def evaluate_seed_t2_mismatch(seed, include_recal=True):
    """Run all T2-mismatch scenarios for both 2-echo and 3-echo 2D acquisitions."""
    seed = int(seed)
    snr_levels = sorted(set(int(s) for s in DEFAULT_SNR_GRID))
    out = {"seed": seed, "schemes": {}, "recal": {}}

    schemes = {
        "joint-(b,TE) (22: 11bx2TE)": np.asarray(DEFAULT_TE_GRID_2, dtype=float),
        "joint-(b,TE) (33: 11bx3TE)": np.asarray(DEFAULT_TE_GRID_3, dtype=float),
    }

    for sname, te_grid in schemes.items():
        b_flat = np.tile(CLINICAL_B, len(te_grid))
        te_flat = np.repeat(te_grid, len(CLINICAL_B))

        # Nominal training & calibration pipeline (fixed assumed T2 = 50, 150 ms)
        rng = np.random.default_rng(seed + 900)
        rng_ex = np.random.default_rng(seed + 905)
        cal_params = _draw_params(N_CAL, rng)
        cal_snr = _draw_snr(N_CAL, rng, DEFAULT_SNR_GRID)
        cal_sig = _simulate_2d(
            b_flat,
            te_flat,
            cal_params,
            cal_snr,
            rng,
            T2_tissue=DEFAULT_T2_TISSUE,
            T2_blood=DEFAULT_T2_BLOOD,
            rng_extra=rng_ex,
        )

        rng_tr = np.random.default_rng(seed + 950)
        rng_tr_ex = np.random.default_rng(seed + 955)
        train_params = _draw_params(2500, rng_tr)
        train_snr = _draw_snr(2500, rng_tr, DEFAULT_SNR_GRID)
        train_sig = _simulate_2d(
            b_flat,
            te_flat,
            train_params,
            train_snr,
            rng_tr,
            T2_tissue=DEFAULT_T2_TISSUE,
            T2_blood=DEFAULT_T2_BLOOD,
            rng_extra=rng_tr_ex,
        )

        _, train_feat = _build_2d_cqr_features(
            train_sig, b_flat, te_flat, DEFAULT_T2_TISSUE, DEFAULT_T2_BLOOD
        )
        cal_theta, cal_feat = _build_2d_cqr_features(
            cal_sig, b_flat, te_flat, DEFAULT_T2_TISSUE, DEFAULT_T2_BLOOD
        )
        q_nlls_nom = _calibrate(cal_theta, cal_params)

        m_ds = _fit_cqr_models(train_feat, train_params[:, 1], seed=seed, alpha=ALPHA)
        m_f = _fit_cqr_models(train_feat, train_params[:, 2], seed=seed + 50, alpha=ALPHA)

        cal_lo_ds, cal_hi_ds = m_ds[0].predict(cal_feat), m_ds[2].predict(cal_feat)
        cal_lo_f, cal_hi_f = m_f[0].predict(cal_feat), m_f[2].predict(cal_feat)

        # Paired held-out test ground-truth parameters + standard normal noise draws
        rng_te = np.random.default_rng(seed + 4200 + len(b_flat))
        test_params = _draw_params(N_TEST, rng_te)
        test_snr = _draw_snr(N_TEST, rng_te, DEFAULT_SNR_GRID)
        z_re = rng_te.normal(0.0, 1.0, size=(N_TEST, len(b_flat)))
        z_im = rng_te.normal(0.0, 1.0, size=(N_TEST, len(b_flat)))
        z_tis = rng_te.normal(0.0, 1.0, size=N_TEST + N_CAL)
        z_bld = rng_te.normal(0.0, 1.0, size=N_TEST + N_CAL)

        # Calibration noise draws for within-cohort recalibration sensitivity check
        z_re_cal = rng_te.normal(0.0, 1.0, size=(N_CAL, len(b_flat)))
        z_im_cal = rng_te.normal(0.0, 1.0, size=(N_CAL, len(b_flat)))

        scheme_rows = {}
        recal_rows = {}
        for label, kind, t_mult, b_mult, cv in SCENARIOS:
            t2_t, t2_b = _sample_true_t2(N_TEST, kind, t_mult, b_mult, cv, z_tis, z_bld)
            test_sig = _simulate_paired_2d(
                b_flat, te_flat, test_params, test_snr, t2_t, t2_b, z_re, z_im
            )
            # Fixed nominal T2 assumed during reconstruction and feature extraction
            test_theta, test_feat = _build_2d_cqr_features(
                test_sig, b_flat, te_flat, DEFAULT_T2_TISSUE, DEFAULT_T2_BLOOD
            )

            te_lo_ds = m_ds[0].predict(test_feat)
            te_med_ds = m_ds[1].predict(test_feat)
            te_hi_ds = m_ds[2].predict(test_feat)
            lo_cqr_ds, hi_cqr_ds, _ = cqr(
                cal_lo_ds, cal_hi_ds, cal_params[:, 1], te_lo_ds, te_hi_ds, ALPHA
            )

            te_lo_f = m_f[0].predict(test_feat)
            te_med_f = m_f[1].predict(test_feat)
            te_hi_f = m_f[2].predict(test_feat)
            lo_cqr_f, hi_cqr_f, _ = cqr(
                cal_lo_f, cal_hi_f, cal_params[:, 2], te_lo_f, te_hi_f, ALPHA
            )

            lo_nlls_ds = test_theta[:, 1] - q_nlls_nom[1]
            hi_nlls_ds = test_theta[:, 1] + q_nlls_nom[1]

            scheme_rows[label] = _score_metrics(
                lo_cqr_ds,
                hi_cqr_ds,
                te_med_ds,
                lo_nlls_ds,
                hi_nlls_ds,
                test_theta[:, 1],
                lo_cqr_f,
                hi_cqr_f,
                te_med_f,
                test_theta[:, 2],
                test_theta[:, 0],
                test_params,
                test_snr,
                snr_levels,
            )

            if include_recal and sname == "joint-(b,TE) (33: 11bx3TE)" and label in RECAL_SUBSET:
                cal_t2_t, cal_t2_b = _sample_true_t2(
                    N_CAL, kind, t_mult, b_mult, cv, z_tis[N_TEST:], z_bld[N_TEST:]
                )
                cal_sig_rc = _simulate_paired_2d(
                    b_flat, te_flat, cal_params, cal_snr, cal_t2_t, cal_t2_b, z_re_cal, z_im_cal
                )
                cal_th_rc, cal_ft_rc = _build_2d_cqr_features(
                    cal_sig_rc, b_flat, te_flat, DEFAULT_T2_TISSUE, DEFAULT_T2_BLOOD
                )
                q_nlls_rc = _calibrate(cal_th_rc, cal_params)
                lo_cqr_ds_rc, hi_cqr_ds_rc, _ = cqr(
                    m_ds[0].predict(cal_ft_rc),
                    m_ds[2].predict(cal_ft_rc),
                    cal_params[:, 1],
                    te_lo_ds,
                    te_hi_ds,
                    ALPHA,
                )
                lo_cqr_f_rc, hi_cqr_f_rc, _ = cqr(
                    m_f[0].predict(cal_ft_rc),
                    m_f[2].predict(cal_ft_rc),
                    cal_params[:, 2],
                    te_lo_f,
                    te_hi_f,
                    ALPHA,
                )
                recal_rows[label] = _score_metrics(
                    lo_cqr_ds_rc,
                    hi_cqr_ds_rc,
                    te_med_ds,
                    test_theta[:, 1] - q_nlls_rc[1],
                    test_theta[:, 1] + q_nlls_rc[1],
                    test_theta[:, 1],
                    lo_cqr_f_rc,
                    hi_cqr_f_rc,
                    te_med_f,
                    test_theta[:, 2],
                    test_theta[:, 0],
                    test_params,
                    test_snr,
                    snr_levels,
                )

        out["schemes"][sname] = scheme_rows
        if recal_rows:
            out["recal"][sname] = recal_rows

    return out


def _agg(vals, seed0_val):
    arr = np.asarray(vals, dtype=float)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    lo5, hi95 = (float(np.percentile(arr, 5)), float(np.percentile(arr, 95)))
    return {
        "point": mean,
        "mean": mean,
        "sd": sd,
        "lo5": lo5,
        "hi95": hi95,
        "seed0": float(seed0_val),
        "n_seeds": int(arr.size),
    }


def _aggregate_records(records):
    seed0_rec = next((r for r in records if r["seed"] == DEFAULT_SEED), records[0])
    agg = {
        "n_seeds": len(records),
        "seeds": [r["seed"] for r in records],
        "nominal_T2_tissue_ms": float(DEFAULT_T2_TISSUE),
        "nominal_T2_blood_ms": float(DEFAULT_T2_BLOOD),
        "alpha": float(ALPHA),
        "scenarios": [
            {
                "label": lbl,
                "kind": knd,
                "tissue_mult": tm,
                "blood_mult": bm,
                "cv": cv,
                "true_T2_tissue_ms": round(DEFAULT_T2_TISSUE * tm, 2),
                "true_T2_blood_ms": round(DEFAULT_T2_BLOOD * bm, 2),
            }
            for lbl, knd, tm, bm, cv in SCENARIOS
        ],
        "schemes": {},
        "recal": {},
    }
    for sname in seed0_rec["schemes"]:
        agg["schemes"][sname] = {}
        for label, _, _, _, _ in SCENARIOS:
            mkeys = list(seed0_rec["schemes"][sname][label].keys())
            agg["schemes"][sname][label] = {
                mk: _agg(
                    [r["schemes"][sname][label][mk] for r in records],
                    seed0_rec["schemes"][sname][label][mk],
                )
                for mk in mkeys
            }
    for sname in seed0_rec["recal"]:
        agg["recal"][sname] = {}
        for label in seed0_rec["recal"][sname]:
            mkeys = list(seed0_rec["recal"][sname][label].keys())
            agg["recal"][sname][label] = {
                mk: _agg(
                    [r["recal"][sname][label][mk] for r in records],
                    seed0_rec["recal"][sname][label][mk],
                )
                for mk in mkeys
            }
    return agg


def _write_report(agg, path):
    L = []
    w = L.append
    w("=" * 116)
    w("MULTI-ECHO COMPARTMENTAL T2 MISSPECIFICATION SENSITIVITY SWEEP (16 SEEDS)")
    w("=" * 116)
    w(
        f"Assumed fixed model/cal T2: T2_tissue = {agg['nominal_T2_tissue_ms']:.1f} ms, "
        f"T2_blood = {agg['nominal_T2_blood_ms']:.1f} ms | n_seeds = {agg['n_seeds']} | alpha = {agg['alpha']:.2f}"
    )
    w("Units: D* and widths in 1e-3 mm^2/s; f dimensionless; values = 16-seed mean +/- SD.")

    for sname in agg["schemes"]:
        w("")
        w("-" * 116)
        w(f"SCHEME: {sname} (Deployed Nominal Calibration -> Perturbed Test T2)")
        w("-" * 116)
        w(
            f"{'Scenario':<38} | {'MargCov':>11} | {'Hi-D*Cov':>11} | "
            f"{'MeanW(D*)':>11} | {'MAE(D*)':>11} | {'RMSE(D*)':>11} | "
            f"{'f-Cov':>11} | {'f-Bias':>12}"
        )
        w("-" * 116)
        rows = agg["schemes"][sname]
        for label, _, _, _, _ in SCENARIOS:
            r = rows[label]
            def fmt(k, dp=3):
                return f"{r[k]['mean']:.{dp}f}+/-{r[k]['sd']:.{dp}f}"

            def sfmt(k, dp=3):
                return f"{r[k]['mean']:+.{dp}f}+/-{r[k]['sd']:.{dp}f}"

            w(
                f"{label:<38} | {fmt('cqr_marg_cov'):>11} | {fmt('cqr_hi_cov'):>11} | "
                f"{fmt('cqr_mean_width', 1):>11} | {fmt('cqr_mae_dstar', 1):>11} | "
                f"{fmt('cqr_rmse_dstar', 1):>11} | {fmt('cqr_f_marg_cov'):>11} | "
                f"{sfmt('cqr_f_bias', 3):>12}"
            )

    if agg["recal"]:
        for sname, rows in agg["recal"].items():
            w("")
            w("-" * 116)
            w(f"WITHIN-COHORT RECALIBRATED CONTROL (Perturbed Cal+Test T2, VarPro Still Fixed at Nominal 50/150 ms): {sname}")
            w("-" * 116)
            w(
                f"{'Scenario':<38} | {'MargCov':>11} | {'Hi-D*Cov':>11} | "
                f"{'MeanW(D*)':>11} | {'RMSE(D*)':>11} | {'f-Cov':>11} | {'f-Bias':>12}"
            )
            w("-" * 116)
            for label in rows:
                r = rows[label]
                def fmt(k, dp=3):
                    return f"{r[k]['mean']:.{dp}f}+/-{r[k]['sd']:.{dp}f}"

                def sfmt(k, dp=3):
                    return f"{r[k]['mean']:+.{dp}f}+/-{r[k]['sd']:.{dp}f}"

                w(
                    f"{label:<38} | {fmt('cqr_marg_cov'):>11} | {fmt('cqr_hi_cov'):>11} | "
                    f"{fmt('cqr_mean_width', 1):>11} | {fmt('cqr_rmse_dstar', 1):>11} | "
                    f"{fmt('cqr_f_marg_cov'):>11} | {sfmt('cqr_f_bias', 3):>12}"
                )

    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def run(n_seeds=16, max_workers=4, verbose=True):
    t0 = time.time()
    seeds = seed_list(n_seeds)
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            records = list(ex.map(evaluate_seed_t2_mismatch, seeds))
    else:
        records = [evaluate_seed_t2_mismatch(s) for s in seeds]
    agg = _aggregate_records(records)
    os.makedirs(_RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(_RESULTS_DIR, "multiecho_t2_mismatch.json")
    txt_path = os.path.join(_RESULTS_DIR, "multiecho_t2_mismatch_report.txt")
    with open(json_path, "w") as fh:
        json.dump(agg, fh, indent=2)
    _write_report(agg, txt_path)
    if verbose:
        print(
            f"[t2_mismatch] completed {n_seeds} seeds in {time.time() - t0:.1f}s -> "
            f"{json_path} + {txt_path}"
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
