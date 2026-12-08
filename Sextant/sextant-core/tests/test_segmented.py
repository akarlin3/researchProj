from __future__ import annotations

import numpy as np

from sextant.segmented import (
    bootstrap_railing_ci,
    classify_railing,
    fit_segmented_cohort,
    fit_segmented_voxel,
    summarize_df_context,
)


def test_fit_segmented_voxel_recovers_clean_biexp():
    bvals = np.array([0, 10, 20, 30, 50, 70, 100, 150, 200, 300, 400, 600], dtype=np.float64)
    d_true = 1.2e-3
    dstar_true = 1.8e-2
    f_true = 0.25
    signal = 1000.0 * ((1.0 - f_true) * np.exp(-bvals * d_true) + f_true * np.exp(-bvals * dstar_true))

    d_hat, dstar_hat, f_hat = fit_segmented_voxel(bvals, signal, b_thresh=200.0)
    assert np.isclose(d_hat, d_true, rtol=0.05)
    assert np.isclose(f_hat, f_true, atol=0.02)
    assert np.isclose(dstar_hat, dstar_true, rtol=0.15)


def test_fit_segmented_cohort_and_railing_summary():
    rng = np.random.default_rng(20260613)
    bvals = np.array([0, 50, 500, 800], dtype=np.float64)
    n_vox = 30
    d_true = 1.1e-3
    f_true = 0.02  # Low f induces railing
    dstar_true = 2.0e-2
    clean = (1.0 - f_true) * np.exp(-bvals * d_true) + f_true * np.exp(-bvals * dstar_true)
    signals = np.clip(clean[None, :] + rng.normal(0.0, 0.05, size=(n_vox, bvals.size)), 1e-6, None)

    d_arr, dstar_arr, f_arr = fit_segmented_cohort(bvals, signals, b_thresh=200.0)
    assert d_arr.shape == (n_vox,)
    assert dstar_arr.shape == (n_vox,)
    assert f_arr.shape == (n_vox,)

    rail_info = classify_railing(dstar_arr)
    pct, ci_lo, ci_hi = bootstrap_railing_ci(rail_info["railed_mask"], n_boot=500, seed=20260613)
    assert 0.0 <= ci_lo <= pct <= ci_hi <= 100.0

    ctx = summarize_df_context(d_arr, f_arr, rail_info["railed_mask"])
    assert set(ctx.keys()) == {"all", "railed", "interior"}
    assert set(ctx["all"].keys()) == {"D_1e3", "f_pct"}
    assert ctx["all"]["D_1e3"]["q25"] <= ctx["all"]["D_1e3"]["median"] <= ctx["all"]["D_1e3"]["q75"]
