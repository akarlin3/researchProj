"""Deterministic CP2 sweep, Standard vs. Extended-Tofts comparison, SNR ablation, and statistical inference."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter
from scipy.stats import wilcoxon

from .aif_aliasing import compute_payload_sha256
from .pk_forward import (
    PKParams,
    extended_tofts_concentration,
    parker_population_aif,
    simulate_dce_curve,
)


def fast_extended_tofts_concentration(
    t_s: np.ndarray,
    cp: np.ndarray,
    ktrans: float,
    ve: float,
    vp: float,
) -> np.ndarray:
    """Exact piecewise-linear recursive integration via IIR filter (machine-precision match to pk_forward)."""
    t_min = np.asarray(t_s, dtype=np.float64) / 60.0
    cp_arr = np.asarray(cp, dtype=np.float64)
    ve_safe = max(float(ve), 1e-6)
    kep = float(ktrans) / ve_safe

    if len(t_min) < 2:
        return float(vp) * cp_arr

    diffs = np.diff(t_min)
    if float(np.max(np.abs(diffs - diffs[0]))) > 1e-12:
        return extended_tofts_concentration(
            t_s, cp_arr, PKParams(float(ktrans), float(ve), float(vp))
        )

    dt = float(diffs[0])
    x = kep * dt
    e_neg = float(np.exp(-x))
    if x < 1e-5:
        w0 = 0.5 * dt
        w1 = 0.5 * dt
    else:
        w1 = (x - 1.0 + e_neg) / (kep * x)
        w0 = (1.0 - e_neg) / kep - w1

    integ = np.empty_like(cp_arr)
    integ[0] = 0.0
    integ[1:] = w0 * cp_arr[:-1] + w1 * cp_arr[1:]
    conv = lfilter([1.0], [1.0, -e_neg], integ)
    return float(vp) * cp_arr + float(ktrans) * conv


def _fast_conv_and_dkep(
    dt_min: float,
    cp_arr: np.ndarray,
    kep: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact piecewise-linear convolution and its exact derivative d(conv)/d(kep)."""
    x = kep * dt_min
    e_neg = float(np.exp(-x))
    if x < 1e-4:
        # High-order Taylor series for numerical stability near kep * dt -> 0
        w0 = dt_min * (0.5 - x / 3.0 + (x * x) / 8.0 - (x**3) / 30.0)
        w1 = dt_min * (0.5 - x / 6.0 + (x * x) / 24.0 - (x**3) / 120.0)
        dw0 = (dt_min**2) * (-1.0 / 3.0 + x / 4.0 - (x * x) / 10.0)
        dw1 = (dt_min**2) * (-1.0 / 6.0 + x / 12.0 - (x * x) / 40.0)
    else:
        inv_kep = 1.0 / kep
        w1 = (x - 1.0 + e_neg) / (kep * x)
        w0 = (1.0 - e_neg) * inv_kep - w1
        # Exact derivatives with respect to kep (dx/dkep = dt_min)
        # w1 = dt_min * (x - 1 + e^-x) / x^2
        # dw1/dx = dt_min * (2 - x - (x + 2) * e^-x) / x^3
        dw1 = (dt_min**2) * (2.0 - x - (x + 2.0) * e_neg) / (x**3)
        # d[(1 - e^-x)/kep]/dkep = dt_min^2 * ((x + 1)*e^-x - 1) / x^2
        d_total = (dt_min**2) * ((x + 1.0) * e_neg - 1.0) / (x**2)
        dw0 = d_total - dw1

    integ = np.empty_like(cp_arr)
    integ[0] = 0.0
    integ[1:] = w0 * cp_arr[:-1] + w1 * cp_arr[1:]
    conv = lfilter([1.0], [1.0, -e_neg], integ)

    d_integ = np.empty_like(cp_arr)
    d_integ[0] = 0.0
    d_integ[1:] = -dt_min * e_neg * conv[:-1] + dw0 * cp_arr[:-1] + dw1 * cp_arr[1:]
    dconv = lfilter([1.0], [1.0, -e_neg], d_integ)
    return conv, dconv


def fit_extended_tofts_fast(
    t_s: np.ndarray,
    ct_obs: np.ndarray,
    cp_assumed: np.ndarray,
    x0: tuple[float, float, float] = (0.20, 0.25, 0.02),
) -> PKParams:
    """Bounded trust-region NLS estimator for 3-parameter Extended-Tofts model with exact Jacobian."""
    dt_min = float(t_s[1] - t_s[0]) / 60.0
    cp_arr = np.asarray(cp_assumed, dtype=np.float64)

    def resid(theta: np.ndarray) -> np.ndarray:
        ktrans, ve, vp = float(theta[0]), float(theta[1]), float(theta[2])
        return fast_extended_tofts_concentration(t_s, cp_arr, ktrans, ve, vp) - ct_obs

    def jac(theta: np.ndarray) -> np.ndarray:
        ktrans, ve = float(theta[0]), max(float(theta[1]), 1e-6)
        kep = ktrans / ve
        conv, dconv = _fast_conv_and_dkep(dt_min, cp_arr, kep)
        out = np.empty((len(cp_arr), 3), dtype=np.float64)
        out[:, 0] = conv + (ktrans / ve) * dconv
        out[:, 1] = -((ktrans * ktrans) / (ve * ve)) * dconv
        out[:, 2] = cp_arr
        return out

    res = least_squares(
        resid,
        x0=np.array(x0, dtype=np.float64),
        jac=jac,
        bounds=([1e-4, 0.02, 0.0], [2.5, 0.95, 0.35]),
        method="trf",
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
        max_nfev=120,
    )
    return PKParams(
        ktrans_per_min=float(res.x[0]),
        ve=float(res.x[1]),
        vp=float(res.x[2]),
    )


def fit_standard_tofts_fast(
    t_s: np.ndarray,
    ct_obs: np.ndarray,
    cp_assumed: np.ndarray,
    x0: tuple[float, float] = (0.20, 0.25),
) -> PKParams:
    """Bounded trust-region NLS estimator for 2-parameter Standard Tofts model (vp = 0 fixed)."""
    dt_min = float(t_s[1] - t_s[0]) / 60.0
    cp_arr = np.asarray(cp_assumed, dtype=np.float64)

    def resid(theta: np.ndarray) -> np.ndarray:
        ktrans, ve = float(theta[0]), float(theta[1])
        return fast_extended_tofts_concentration(t_s, cp_arr, ktrans, ve, 0.0) - ct_obs

    def jac(theta: np.ndarray) -> np.ndarray:
        ktrans, ve = float(theta[0]), max(float(theta[1]), 1e-6)
        kep = ktrans / ve
        conv, dconv = _fast_conv_and_dkep(dt_min, cp_arr, kep)
        out = np.empty((len(cp_arr), 2), dtype=np.float64)
        out[:, 0] = conv + (ktrans / ve) * dconv
        out[:, 1] = -((ktrans * ktrans) / (ve * ve)) * dconv
        return out

    res = least_squares(
        resid,
        x0=np.array(x0, dtype=np.float64),
        jac=jac,
        bounds=([1e-4, 0.02], [2.5, 0.95]),
        method="trf",
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
        max_nfev=120,
    )
    return PKParams(
        ktrans_per_min=float(res.x[0]),
        ve=float(res.x[1]),
        vp=0.0,
    )


def compute_jacobian_and_crlb(
    t_s: np.ndarray,
    cp_assumed: np.ndarray,
    params: PKParams,
    noise_sd: float,
    fit_vp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute parameter Jacobian J and Fisher-CRLB covariance sigma^2 (J^T J)^{-1}."""
    n_params = 3 if fit_vp else 2
    eps = 1e-5
    base = np.array(
        [params.ktrans_per_min, params.ve, params.vp if fit_vp else 0.0],
        dtype=np.float64,
    )
    jac = np.empty((len(t_s), n_params), dtype=np.float64)

    for j in range(n_params):
        p_plus = base.copy()
        p_minus = base.copy()
        p_plus[j] += eps
        p_minus[j] = max(1e-6, p_minus[j] - eps)
        step = float(p_plus[j] - p_minus[j])
        c_plus = fast_extended_tofts_concentration(
            t_s, cp_assumed, float(p_plus[0]), float(p_plus[1]), float(p_plus[2])
        )
        c_minus = fast_extended_tofts_concentration(
            t_s, cp_assumed, float(p_minus[0]), float(p_minus[1]), float(p_minus[2])
        )
        jac[:, j] = (c_plus - c_minus) / step

    jtj_inv = np.linalg.inv(jac.T @ jac)
    crlb_cov = (noise_sd**2) * jtj_inv
    return jac, crlb_cov


def compute_theorem_decomposition(
    t_s: np.ndarray,
    ct_true: np.ndarray,
    cp_assumed: np.ndarray,
    params: PKParams,
    noise_sd: float,
    fit_vp: bool = True,
) -> dict[str, float]:
    """Compute first-order structural-aliasing bias and exact 90% dominance SNR threshold.

    From Theorem 1 (Pharmacokinetic Structural-Aliasing MSE Decomposition):
      delta_theta^(1) = (J^T J)^{-1} J^T (C_t^true - C_t^nom(theta_0))
      CRLB_j(sigma_n) = sigma_n^2 * V_j,  where V_j = [(J^T J)^{-1}]_{jj}
      Structural share >= 90%  <=>  sigma_n <= sigma_{n,90}^* = |delta_theta_j| / (3 sqrt(V_j))
                               <=>  SNR >= SNR_{90}^* = 3 * C_{t,max} * sqrt(V_j) / |delta_theta_j|.
    """
    jac, crlb_cov = compute_jacobian_and_crlb(
        t_s, cp_assumed, params, noise_sd=noise_sd, fit_vp=fit_vp
    )
    ct_nom = fast_extended_tofts_concentration(
        t_s, cp_assumed, params.ktrans_per_min, params.ve, params.vp if fit_vp else 0.0
    )
    delta_c = ct_true - ct_nom
    jtj_inv = crlb_cov / (noise_sd**2)
    dtheta_lin = jtj_inv @ (jac.T @ delta_c)

    if fit_vp:
        nl_fit = fit_extended_tofts_fast(t_s, ct_true, cp_assumed)
    else:
        nl_fit = fit_standard_tofts_fast(t_s, ct_true, cp_assumed)
    nl_k_bias = nl_fit.ktrans_per_min - params.ktrans_per_min
    nl_ve_bias = nl_fit.ve - params.ve

    v_k = float(jtj_inv[0, 0])
    crlb_k_sd = float(np.sqrt(crlb_cov[0, 0]))
    lin_k_bias = float(dtheta_lin[0])
    lin_ve_bias = float(dtheta_lin[1])

    ct_peak = float(np.max(ct_true))
    abs_bias_nl = abs(nl_k_bias)
    abs_bias_lin = abs(lin_k_bias)

    sigma90_lin = abs_bias_lin / (3.0 * np.sqrt(v_k)) if abs_bias_lin > 1e-12 else 0.0
    sigma90_nl = abs_bias_nl / (3.0 * np.sqrt(v_k)) if abs_bias_nl > 1e-12 else 0.0
    snr90_nl = ct_peak / sigma90_nl if sigma90_nl > 1e-12 else float("inf")
    struct_share_lin = 100.0 * (lin_k_bias**2) / max(lin_k_bias**2 + crlb_cov[0, 0], 1e-15)
    struct_share_nl = 100.0 * (nl_k_bias**2) / max(nl_k_bias**2 + crlb_cov[0, 0], 1e-15)

    return {
        "ct_peak_mm": round(ct_peak, 5),
        "crlb_ktrans_sd": round(crlb_k_sd, 5),
        "theorem_lin_ktrans_bias": round(lin_k_bias, 5),
        "theorem_lin_ktrans_bias_pct": round(100.0 * lin_k_bias / params.ktrans_per_min, 2),
        "theorem_lin_ve_bias_pct": round(100.0 * lin_ve_bias / params.ve, 2),
        "theorem_nl_ktrans_bias": round(nl_k_bias, 5),
        "theorem_nl_ktrans_bias_pct": round(100.0 * nl_k_bias / params.ktrans_per_min, 2),
        "theorem_nl_ve_bias_pct": round(100.0 * nl_ve_bias / params.ve, 2),
        "theorem_lin_struct_share_pct": round(struct_share_lin, 2),
        "theorem_nl_struct_share_pct": round(struct_share_nl, 2),
        "theorem_sigma90_lin_mm": round(sigma90_lin, 5),
        "theorem_sigma90_nl_mm": round(sigma90_nl, 5),
        "theorem_snr90_nl": round(snr90_nl, 2) if np.isfinite(snr90_nl) else 9999.99,
    }


def bootstrap_mean_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Deterministic percentile bootstrap 95% CI for the mean of 1D samples."""
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(np.random.PCG64(seed))
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return float(np.mean(arr)), lo, hi


def paired_comparison_stats(
    target_err: np.ndarray,
    baseline_err: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired difference mean, bootstrap 95% CI, and two-sided Wilcoxon signed-rank test."""
    a = np.asarray(target_err, dtype=np.float64)
    b = np.asarray(baseline_err, dtype=np.float64)
    diff = a - b
    mean_diff, ci_lo, ci_hi = bootstrap_mean_ci(diff, n_boot=n_boot, seed=seed)
    mean_a, a_lo, a_hi = bootstrap_mean_ci(a, n_boot=n_boot, seed=seed + 1)
    mean_b, b_lo, b_hi = bootstrap_mean_ci(b, n_boot=n_boot, seed=seed + 2)

    if float(np.max(np.abs(diff))) < 1e-15:
        w_stat, w_p = 0.0, 1.0
    else:
        w_res = wilcoxon(a, b, alternative="two-sided")
        w_stat = float(w_res.statistic)
        w_p = float(w_res.pvalue)

    return {
        "target_mean": round(mean_a, 2),
        "target_ci95_lo": round(a_lo, 2),
        "target_ci95_hi": round(a_hi, 2),
        "baseline_mean": round(mean_b, 2),
        "baseline_ci95_lo": round(b_lo, 2),
        "baseline_ci95_hi": round(b_hi, 2),
        "paired_diff_mean": round(mean_diff, 2),
        "paired_diff_ci95_lo": round(ci_lo, 2),
        "paired_diff_ci95_hi": round(ci_hi, 2),
        "wilcoxon_stat": round(w_stat, 2),
        "wilcoxon_p": float(f"{w_p:.4e}"),
    }


def _run_trial_batch(
    dt_s: float,
    true_params: PKParams,
    bat_true_s: float,
    bat_assumed_s: float,
    dispersion_tau_s: float,
    noise_sd: float,
    n_trials: int,
    rng: np.random.Generator,
    fit_vp: bool = True,
    duration_s: float = 300.0,
    noise_matrix: np.ndarray | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Run n_trials fits for a single configuration and return summary + raw trial estimates."""
    t_samp, ct_clean, _ = simulate_dce_curve(
        dt_s=dt_s,
        params=true_params,
        duration_s=duration_s,
        bat_s=bat_true_s,
        dispersion_tau_s=dispersion_tau_s,
        noise_sd=0.0,
    )
    cp_assumed = parker_population_aif(t_samp, bat_s=bat_assumed_s)
    _, crlb_cov = compute_jacobian_and_crlb(
        t_samp, cp_assumed, true_params, noise_sd=noise_sd, fit_vp=fit_vp
    )
    crlb_k_sd = float(np.sqrt(crlb_cov[0, 0]))
    crlb_ve_sd = float(np.sqrt(crlb_cov[1, 1]))
    theorem = compute_theorem_decomposition(
        t_samp, ct_clean, cp_assumed, true_params, noise_sd=noise_sd, fit_vp=fit_vp
    )

    if noise_matrix is None:
        noise_mat = rng.normal(0.0, noise_sd, size=(n_trials, len(t_samp)))
    else:
        noise_mat = noise_matrix

    est_k = np.empty(n_trials, dtype=np.float64)
    est_ve = np.empty(n_trials, dtype=np.float64)
    est_vp = np.empty(n_trials, dtype=np.float64)
    for i in range(n_trials):
        ct_noisy = ct_clean + noise_mat[i]
        if fit_vp:
            fit = fit_extended_tofts_fast(t_samp, ct_noisy, cp_assumed)
        else:
            fit = fit_standard_tofts_fast(t_samp, ct_noisy, cp_assumed)
        est_k[i] = fit.ktrans_per_min
        est_ve[i] = fit.ve
        est_vp[i] = fit.vp

    k_bias = float(np.mean(est_k) - true_params.ktrans_per_min)
    k_var = float(np.var(est_k, ddof=1))
    k_sd = float(np.sqrt(k_var))
    k_mse = k_bias**2 + k_var
    k_rmse = float(np.sqrt(k_mse))
    struct_share = 100.0 * (k_bias**2) / max(k_mse, 1e-15)
    crlb_var_share = 100.0 * (crlb_k_sd**2) / max(k_bias**2 + crlb_k_sd**2, 1e-15)

    ve_bias = float(np.mean(est_ve) - true_params.ve)
    ve_var = float(np.var(est_ve, ddof=1))
    ve_rmse = float(np.sqrt(ve_bias**2 + ve_var))
    vp_mean = float(np.mean(est_vp))
    vp_bias = vp_mean - (true_params.vp if fit_vp else 0.0)

    k_pct_err = 100.0 * (est_k - true_params.ktrans_per_min) / true_params.ktrans_per_min
    ve_pct_err = 100.0 * (est_ve - true_params.ve) / true_params.ve
    k_mean_pct, k_ci_lo, k_ci_hi = bootstrap_mean_ci(k_pct_err, n_boot=2000, seed=42)
    ve_mean_pct, ve_ci_lo, ve_ci_hi = bootstrap_mean_ci(ve_pct_err, n_boot=2000, seed=42)

    ct_peak = float(np.max(ct_clean))
    summary = {
        "dt_s": float(dt_s),
        "bat_offset_s": float(bat_true_s - bat_assumed_s),
        "dispersion_tau_s": float(dispersion_tau_s),
        "noise_sd": float(noise_sd),
        "peak_snr": round(ct_peak / noise_sd, 2),
        "crlb_ktrans_sd": round(crlb_k_sd, 5),
        "crlb_ve_sd": round(crlb_ve_sd, 5),
        "ktrans_bias": round(k_bias, 5),
        "ktrans_bias_pct": round(k_mean_pct, 2),
        "ktrans_bias_abs_pct": round(abs(k_mean_pct), 2),
        "ktrans_bias_pct_ci95_lo": round(k_ci_lo, 2),
        "ktrans_bias_pct_ci95_hi": round(k_ci_hi, 2),
        "ktrans_noise_sd": round(k_sd, 5),
        "ktrans_rmse": round(k_rmse, 5),
        "structural_mse_share_pct": round(struct_share, 2),
        "crlb_var_share_pct": round(crlb_var_share, 2),
        "ve_bias_pct": round(ve_mean_pct, 2),
        "ve_bias_abs_pct": round(abs(ve_mean_pct), 2),
        "ve_bias_pct_ci95_lo": round(ve_ci_lo, 2),
        "ve_bias_pct_ci95_hi": round(ve_ci_hi, 2),
        "ve_rmse": round(ve_rmse, 5),
        "vp_mean": round(vp_mean, 5),
        "vp_bias": round(vp_bias, 5),
        "theorem_lin_ktrans_bias_pct": theorem["theorem_lin_ktrans_bias_pct"],
        "theorem_nl_ktrans_bias_pct": theorem["theorem_nl_ktrans_bias_pct"],
        "theorem_nl_struct_share_pct": theorem["theorem_nl_struct_share_pct"],
        "theorem_sigma90_nl_mm": theorem["theorem_sigma90_nl_mm"],
        "theorem_snr90_nl": theorem["theorem_snr90_nl"],
    }
    return summary, est_k, est_ve, est_vp


def run_cp2_study(
    seed: int = 42,
    n_trials_primary: int = 40,
    n_trials_grid: int = 16,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run comprehensive deterministic CP2 sweep for Tracer."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    et_params = PKParams(ktrans_per_min=0.25, ve=0.30, vp=0.03)
    st_params = PKParams(ktrans_per_min=0.25, ve=0.30, vp=0.0)
    base_noise_sd = 0.015
    bat_assumed = 15.0

    dt_grid = [1.0, 2.0, 5.0, 10.0, 15.0]
    bat_grid = [0.0, 2.0, 4.0, 6.0]
    disp_grid = [0.0, 3.0, 6.0, 9.0]
    snr_grid = [0.005, 0.015, 0.030, 0.050]

    # 1. 2D Grid A: dt x BAT delay (tau_d = 0)
    grid_dt_x_bat: list[dict[str, float]] = []
    for dt_s in dt_grid:
        for bat_off in bat_grid:
            summary, _, _, _ = _run_trial_batch(
                dt_s=dt_s,
                true_params=et_params,
                bat_true_s=bat_assumed + bat_off,
                bat_assumed_s=bat_assumed,
                dispersion_tau_s=0.0,
                noise_sd=base_noise_sd,
                n_trials=n_trials_grid,
                rng=rng,
                fit_vp=True,
            )
            grid_dt_x_bat.append(summary)

    # 2. 2D Grid B: dt x Vascular Dispersion (bat_offset = 0)
    grid_dt_x_dispersion: list[dict[str, float]] = []
    for dt_s in dt_grid:
        for tau_d in disp_grid:
            summary, _, _, _ = _run_trial_batch(
                dt_s=dt_s,
                true_params=et_params,
                bat_true_s=bat_assumed,
                bat_assumed_s=bat_assumed,
                dispersion_tau_s=tau_d,
                noise_sd=base_noise_sd,
                n_trials=n_trials_grid,
                rng=rng,
                fit_vp=True,
            )
            grid_dt_x_dispersion.append(summary)

    # 3. 2D Grid C: BAT delay x Vascular Dispersion at clinical dt = 2 s
    grid_bat_x_dispersion_dt2: list[dict[str, float]] = []
    for bat_off in bat_grid:
        for tau_d in disp_grid:
            summary, _, _, _ = _run_trial_batch(
                dt_s=2.0,
                true_params=et_params,
                bat_true_s=bat_assumed + bat_off,
                bat_assumed_s=bat_assumed,
                dispersion_tau_s=tau_d,
                noise_sd=base_noise_sd,
                n_trials=n_trials_grid,
                rng=rng,
                fit_vp=True,
            )
            grid_bat_x_dispersion_dt2.append(summary)

    # 4. Standard Tofts (vp = 0) vs Extended Tofts (vp = 0.03) across dt (n_trials_primary = 40)
    model_comparison_by_dt: dict[str, dict[str, Any]] = {}
    for dt_s in dt_grid:
        dt_key = f"dt_{int(dt_s)}s"
        n_timepoints = len(np.arange(0.0, 300.0 + 0.5 * dt_s, dt_s, dtype=np.float64))
        shared_noise = rng.normal(0.0, base_noise_sd, size=(n_trials_primary, n_timepoints))

        st_match, st_m_k, _, _ = _run_trial_batch(
            dt_s=dt_s,
            true_params=st_params,
            bat_true_s=bat_assumed,
            bat_assumed_s=bat_assumed,
            dispersion_tau_s=0.0,
            noise_sd=base_noise_sd,
            n_trials=n_trials_primary,
            rng=rng,
            fit_vp=False,
            noise_matrix=shared_noise,
        )
        st_mis, st_mis_k, st_mis_ve, _ = _run_trial_batch(
            dt_s=dt_s,
            true_params=st_params,
            bat_true_s=bat_assumed + 3.0,
            bat_assumed_s=bat_assumed,
            dispersion_tau_s=6.0,
            noise_sd=base_noise_sd,
            n_trials=n_trials_primary,
            rng=rng,
            fit_vp=False,
            noise_matrix=shared_noise,
        )
        et_match, et_m_k, _, _ = _run_trial_batch(
            dt_s=dt_s,
            true_params=et_params,
            bat_true_s=bat_assumed,
            bat_assumed_s=bat_assumed,
            dispersion_tau_s=0.0,
            noise_sd=base_noise_sd,
            n_trials=n_trials_primary,
            rng=rng,
            fit_vp=True,
            noise_matrix=shared_noise,
        )
        et_mis, et_mis_k, et_mis_ve, _ = _run_trial_batch(
            dt_s=dt_s,
            true_params=et_params,
            bat_true_s=bat_assumed + 3.0,
            bat_assumed_s=bat_assumed,
            dispersion_tau_s=6.0,
            noise_sd=base_noise_sd,
            n_trials=n_trials_primary,
            rng=rng,
            fit_vp=True,
            noise_matrix=shared_noise,
        )

        st_m_k_abs = 100.0 * np.abs(st_m_k - st_params.ktrans_per_min) / st_params.ktrans_per_min
        et_m_k_abs = 100.0 * np.abs(et_m_k - et_params.ktrans_per_min) / et_params.ktrans_per_min
        st_mis_k_abs = 100.0 * np.abs(st_mis_k - st_params.ktrans_per_min) / st_params.ktrans_per_min
        et_mis_k_abs = 100.0 * np.abs(et_mis_k - et_params.ktrans_per_min) / et_params.ktrans_per_min
        st_mis_ve_abs = 100.0 * np.abs(st_mis_ve - st_params.ve) / st_params.ve
        et_mis_ve_abs = 100.0 * np.abs(et_mis_ve - et_params.ve) / et_params.ve

        model_comparison_by_dt[dt_key] = {
            "dt_s": dt_s,
            "standard_matched": st_match,
            "standard_misspecified": st_mis,
            "extended_matched": et_match,
            "extended_misspecified": et_mis,
            "paired_st_vs_et_misspecified_ktrans_abs_pct": paired_comparison_stats(
                st_mis_k_abs, et_mis_k_abs, n_boot=n_boot, seed=seed
            ),
            "paired_et_vs_st_misspecified_ve_abs_pct": paired_comparison_stats(
                et_mis_ve_abs, st_mis_ve_abs, n_boot=n_boot, seed=seed
            ),
            "paired_st_vs_et_matched_ktrans_abs_pct": paired_comparison_stats(
                st_m_k_abs, et_m_k_abs, n_boot=n_boot, seed=seed
            ),
        }

    # 5. Primary benchmark batch (n_trials_primary = 40) for formal Wilcoxon + paired bootstrap CIs
    primary_specs = {
        "matched_1s": (1.0, 15.0, 0.0),
        "undersampled_10s": (10.0, 15.0, 0.0),
        "undersampled_15s": (15.0, 15.0, 0.0),
        "bat_delay_5s": (2.0, 20.0, 0.0),
        "dispersed_aif": (2.0, 18.0, 6.0),
    }
    primary_summaries: dict[str, dict[str, float]] = {}
    primary_k_abs_err: dict[str, np.ndarray] = {}
    primary_ve_abs_err: dict[str, np.ndarray] = {}
    for name, (dt_s, bat_true, tau_d) in primary_specs.items():
        summary, est_k, est_ve, _ = _run_trial_batch(
            dt_s=dt_s,
            true_params=et_params,
            bat_true_s=bat_true,
            bat_assumed_s=bat_assumed,
            dispersion_tau_s=tau_d,
            noise_sd=base_noise_sd,
            n_trials=n_trials_primary,
            rng=rng,
            fit_vp=True,
        )
        primary_summaries[name] = summary
        primary_k_abs_err[name] = (
            100.0 * np.abs(est_k - et_params.ktrans_per_min) / et_params.ktrans_per_min
        )
        primary_ve_abs_err[name] = 100.0 * np.abs(est_ve - et_params.ve) / et_params.ve

    primary_comparisons = {
        "bat_delay_5s_vs_matched_ktrans_abs_pct": paired_comparison_stats(
            primary_k_abs_err["bat_delay_5s"],
            primary_k_abs_err["matched_1s"],
            n_boot=n_boot,
            seed=seed,
        ),
        "dispersed_aif_vs_matched_ktrans_abs_pct": paired_comparison_stats(
            primary_k_abs_err["dispersed_aif"],
            primary_k_abs_err["matched_1s"],
            n_boot=n_boot,
            seed=seed,
        ),
        "dispersed_aif_vs_matched_ve_abs_pct": paired_comparison_stats(
            primary_ve_abs_err["dispersed_aif"],
            primary_ve_abs_err["matched_1s"],
            n_boot=n_boot,
            seed=seed,
        ),
        "undersampled_10s_vs_matched_ktrans_abs_pct": paired_comparison_stats(
            primary_k_abs_err["undersampled_10s"],
            primary_k_abs_err["matched_1s"],
            n_boot=n_boot,
            seed=seed,
        ),
        "undersampled_15s_vs_matched_ktrans_abs_pct": paired_comparison_stats(
            primary_k_abs_err["undersampled_15s"],
            primary_k_abs_err["matched_1s"],
            n_boot=n_boot,
            seed=seed,
        ),
        "undersampled_15s_vs_matched_ve_abs_pct": paired_comparison_stats(
            primary_ve_abs_err["undersampled_15s"],
            primary_ve_abs_err["matched_1s"],
            n_boot=n_boot,
            seed=seed,
        ),
        "standard_vs_extended_dt2_misspecified_ktrans_abs_pct": model_comparison_by_dt[
            "dt_2s"
        ]["paired_st_vs_et_misspecified_ktrans_abs_pct"],
        "extended_vs_standard_dt2_misspecified_ve_abs_pct": model_comparison_by_dt[
            "dt_2s"
        ]["paired_et_vs_st_misspecified_ve_abs_pct"],
        "standard_vs_extended_dt10_misspecified_ktrans_abs_pct": model_comparison_by_dt[
            "dt_10s"
        ]["paired_st_vs_et_misspecified_ktrans_abs_pct"],
        "standard_vs_extended_dt15_matched_ktrans_abs_pct": model_comparison_by_dt[
            "dt_15s"
        ]["paired_st_vs_et_matched_ktrans_abs_pct"],
    }

    # 6. SNR Ablation across sigma_n in {0.005, 0.015, 0.030, 0.050} mM (reusing exact primary sigma=0.015)
    snr_ablation: dict[str, dict[str, dict[str, float]]] = {}
    snr_regimes = {
        "matched_1s": (1.0, 15.0, 0.0),
        "undersampled_10s": (10.0, 15.0, 0.0),
        "bat_delay_5s": (2.0, 20.0, 0.0),
        "dispersed_aif": (2.0, 18.0, 6.0),
    }
    for r_name, (dt_s, bat_true, tau_d) in snr_regimes.items():
        snr_ablation[r_name] = {}
        for sig in snr_grid:
            sig_key = f"sigma_{int(round(sig * 1000)):03d}"
            if abs(sig - base_noise_sd) < 1e-12:
                snr_ablation[r_name][sig_key] = primary_summaries[r_name]
                continue
            summary, _, _, _ = _run_trial_batch(
                dt_s=dt_s,
                true_params=et_params,
                bat_true_s=bat_true,
                bat_assumed_s=bat_assumed,
                dispersion_tau_s=tau_d,
                noise_sd=sig,
                n_trials=n_trials_primary,
                rng=rng,
                fit_vp=True,
            )
            snr_ablation[r_name][sig_key] = summary

    # Extract cleanly rounded headline metrics for exact LaTeX macro parity
    max_bat_cell = max(grid_dt_x_bat, key=lambda c: c["ktrans_bias_abs_pct"])
    max_disp_cell = max(grid_dt_x_dispersion, key=lambda c: c["ktrans_bias_abs_pct"])
    max_joint_cell = max(grid_bat_x_dispersion_dt2, key=lambda c: c["ktrans_bias_abs_pct"])

    dt2_bat2 = next(
        c for c in grid_dt_x_bat if c["dt_s"] == 2.0 and c["bat_offset_s"] == 2.0
    )
    dt2_disp3 = next(
        c for c in grid_dt_x_dispersion if c["dt_s"] == 2.0 and c["dispersion_tau_s"] == 3.0
    )
    dt2_bat6_disp9 = next(
        c
        for c in grid_bat_x_dispersion_dt2
        if c["bat_offset_s"] == 6.0 and c["dispersion_tau_s"] == 9.0
    )

    headline = {
        "n_trials_primary": int(n_trials_primary),
        "n_trials_grid": int(n_trials_grid),
        "n_boot": int(n_boot),
        "grid_dt_bat_cells": len(grid_dt_x_bat),
        "grid_dt_disp_cells": len(grid_dt_x_dispersion),
        "grid_joint_cells": len(grid_bat_x_dispersion_dt2),
        # First-order theorem validation
        "thm_bat2_lin_bias_pct": dt2_bat2["theorem_lin_ktrans_bias_pct"],
        "thm_bat2_emp_bias_pct": dt2_bat2["ktrans_bias_pct"],
        "thm_disp3_lin_bias_pct": dt2_disp3["theorem_lin_ktrans_bias_pct"],
        "thm_disp3_emp_bias_pct": dt2_disp3["ktrans_bias_pct"],
        # Exact 90% structural dominance SNR crossover thresholds
        "thm_bat5_sigma90_mm": primary_summaries["bat_delay_5s"]["theorem_sigma90_nl_mm"],
        "thm_bat5_snr90": primary_summaries["bat_delay_5s"]["theorem_snr90_nl"],
        "thm_disp_sigma90_mm": primary_summaries["dispersed_aif"]["theorem_sigma90_nl_mm"],
        "thm_disp_snr90": primary_summaries["dispersed_aif"]["theorem_snr90_nl"],
        "thm_under10_sigma90_mm": primary_summaries["undersampled_10s"]["theorem_sigma90_nl_mm"],
        "thm_under10_snr90": primary_summaries["undersampled_10s"]["theorem_snr90_nl"],
        # Peak 2D grid biases
        "grid_bat_max_bias_pct": max_bat_cell["ktrans_bias_abs_pct"],
        "grid_bat_max_dt_s": int(max_bat_cell["dt_s"]),
        "grid_bat_max_offset_s": int(max_bat_cell["bat_offset_s"]),
        "grid_disp_max_bias_pct": max_disp_cell["ktrans_bias_abs_pct"],
        "grid_disp_max_dt_s": int(max_disp_cell["dt_s"]),
        "grid_disp_max_tau_s": int(max_disp_cell["dispersion_tau_s"]),
        "grid_joint_max_bias_pct": max_joint_cell["ktrans_bias_abs_pct"],
        "grid_joint_bat6_disp9_ve_bias_pct": dt2_bat6_disp9["ve_bias_abs_pct"],
        # Primary paired comparisons (means, 95% CIs)
        "cmp_bat5_diff_pct": primary_comparisons["bat_delay_5s_vs_matched_ktrans_abs_pct"]["paired_diff_mean"],
        "cmp_bat5_ci_lo": primary_comparisons["bat_delay_5s_vs_matched_ktrans_abs_pct"]["paired_diff_ci95_lo"],
        "cmp_bat5_ci_hi": primary_comparisons["bat_delay_5s_vs_matched_ktrans_abs_pct"]["paired_diff_ci95_hi"],
        "cmp_disp_k_diff_pct": primary_comparisons["dispersed_aif_vs_matched_ktrans_abs_pct"]["paired_diff_mean"],
        "cmp_disp_k_ci_lo": primary_comparisons["dispersed_aif_vs_matched_ktrans_abs_pct"]["paired_diff_ci95_lo"],
        "cmp_disp_k_ci_hi": primary_comparisons["dispersed_aif_vs_matched_ktrans_abs_pct"]["paired_diff_ci95_hi"],
        "cmp_disp_ve_diff_pct": primary_comparisons["dispersed_aif_vs_matched_ve_abs_pct"]["paired_diff_mean"],
        "cmp_disp_ve_ci_lo": primary_comparisons["dispersed_aif_vs_matched_ve_abs_pct"]["paired_diff_ci95_lo"],
        "cmp_disp_ve_ci_hi": primary_comparisons["dispersed_aif_vs_matched_ve_abs_pct"]["paired_diff_ci95_hi"],
        "cmp_under10_diff_pct": primary_comparisons["undersampled_10s_vs_matched_ktrans_abs_pct"]["paired_diff_mean"],
        "cmp_under10_ci_lo": primary_comparisons["undersampled_10s_vs_matched_ktrans_abs_pct"]["paired_diff_ci95_lo"],
        "cmp_under10_ci_hi": primary_comparisons["undersampled_10s_vs_matched_ktrans_abs_pct"]["paired_diff_ci95_hi"],
        "cmp_under15_k_diff_pct": primary_comparisons["undersampled_15s_vs_matched_ktrans_abs_pct"]["paired_diff_mean"],
        "cmp_under15_k_ci_lo": primary_comparisons["undersampled_15s_vs_matched_ktrans_abs_pct"]["paired_diff_ci95_lo"],
        "cmp_under15_k_ci_hi": primary_comparisons["undersampled_15s_vs_matched_ktrans_abs_pct"]["paired_diff_ci95_hi"],
        "cmp_under15_ve_diff_pct": primary_comparisons["undersampled_15s_vs_matched_ve_abs_pct"]["paired_diff_mean"],
        "cmp_under15_ve_ci_lo": primary_comparisons["undersampled_15s_vs_matched_ve_abs_pct"]["paired_diff_ci95_lo"],
        "cmp_under15_ve_ci_hi": primary_comparisons["undersampled_15s_vs_matched_ve_abs_pct"]["paired_diff_ci95_hi"],
        # Standard vs Extended Tofts key numbers
        "st_dt15_matched_k_bias_pct": model_comparison_by_dt["dt_15s"]["standard_matched"]["ktrans_bias_pct"],
        "et_dt15_matched_k_bias_pct": model_comparison_by_dt["dt_15s"]["extended_matched"]["ktrans_bias_pct"],
        "et_dt15_matched_vp_mean": model_comparison_by_dt["dt_15s"]["extended_matched"]["vp_mean"],
        "et_dt15_matched_ve_bias_pct": model_comparison_by_dt["dt_15s"]["extended_matched"]["ve_bias_pct"],
        "st_dt2_mis_k_bias_pct": model_comparison_by_dt["dt_2s"]["standard_misspecified"]["ktrans_bias_pct"],
        "et_dt2_mis_k_bias_pct": model_comparison_by_dt["dt_2s"]["extended_misspecified"]["ktrans_bias_pct"],
        "st_dt2_mis_ve_bias_pct": model_comparison_by_dt["dt_2s"]["standard_misspecified"]["ve_bias_pct"],
        "et_dt2_mis_ve_bias_pct": model_comparison_by_dt["dt_2s"]["extended_misspecified"]["ve_bias_pct"],
        "et_dt2_mis_vp_mean": model_comparison_by_dt["dt_2s"]["extended_misspecified"]["vp_mean"],
        "st_dt10_mis_k_bias_pct": model_comparison_by_dt["dt_10s"]["standard_misspecified"]["ktrans_bias_pct"],
        "et_dt10_mis_k_bias_pct": model_comparison_by_dt["dt_10s"]["extended_misspecified"]["ktrans_bias_pct"],
        "cmp_st_vs_et_dt2_k_diff_pct": primary_comparisons["standard_vs_extended_dt2_misspecified_ktrans_abs_pct"]["paired_diff_mean"],
        "cmp_st_vs_et_dt2_k_ci_lo": primary_comparisons["standard_vs_extended_dt2_misspecified_ktrans_abs_pct"]["paired_diff_ci95_lo"],
        "cmp_st_vs_et_dt2_k_ci_hi": primary_comparisons["standard_vs_extended_dt2_misspecified_ktrans_abs_pct"]["paired_diff_ci95_hi"],
        "cmp_et_vs_st_dt2_ve_diff_pct": primary_comparisons["extended_vs_standard_dt2_misspecified_ve_abs_pct"]["paired_diff_mean"],
        "cmp_et_vs_st_dt2_ve_ci_lo": primary_comparisons["extended_vs_standard_dt2_misspecified_ve_abs_pct"]["paired_diff_ci95_lo"],
        "cmp_et_vs_st_dt2_ve_ci_hi": primary_comparisons["extended_vs_standard_dt2_misspecified_ve_abs_pct"]["paired_diff_ci95_hi"],
        "cmp_st_vs_et_dt15_matched_diff_pct": primary_comparisons["standard_vs_extended_dt15_matched_ktrans_abs_pct"]["paired_diff_mean"],
        "cmp_st_vs_et_dt15_matched_ci_lo": primary_comparisons["standard_vs_extended_dt15_matched_ktrans_abs_pct"]["paired_diff_ci95_lo"],
        "cmp_st_vs_et_dt15_matched_ci_hi": primary_comparisons["standard_vs_extended_dt15_matched_ktrans_abs_pct"]["paired_diff_ci95_hi"],
        # SNR ablation highlights (high SNR sigma=0.005 vs low SNR sigma=0.050)
        "snr_high_matched_rmse": snr_ablation["matched_1s"]["sigma_005"]["ktrans_rmse"],
        "snr_high_matched_struct_pct": snr_ablation["matched_1s"]["sigma_005"]["structural_mse_share_pct"],
        "snr_high_bat5_rmse": snr_ablation["bat_delay_5s"]["sigma_005"]["ktrans_rmse"],
        "snr_high_bat5_struct_pct": snr_ablation["bat_delay_5s"]["sigma_005"]["structural_mse_share_pct"],
        "snr_low_bat5_rmse": snr_ablation["bat_delay_5s"]["sigma_050"]["ktrans_rmse"],
        "snr_low_bat5_struct_pct": snr_ablation["bat_delay_5s"]["sigma_050"]["structural_mse_share_pct"],
        "snr_high_disp_rmse": snr_ablation["dispersed_aif"]["sigma_005"]["ktrans_rmse"],
        "snr_high_disp_struct_pct": snr_ablation["dispersed_aif"]["sigma_005"]["structural_mse_share_pct"],
        "snr_mid_disp_struct_pct": snr_ablation["dispersed_aif"]["sigma_030"]["structural_mse_share_pct"],
        "snr_low_disp_rmse": snr_ablation["dispersed_aif"]["sigma_050"]["ktrans_rmse"],
        "snr_low_disp_struct_pct": snr_ablation["dispersed_aif"]["sigma_050"]["structural_mse_share_pct"],
        "snr_high_under10_rmse": snr_ablation["undersampled_10s"]["sigma_005"]["ktrans_rmse"],
        "snr_high_under10_struct_pct": snr_ablation["undersampled_10s"]["sigma_005"]["structural_mse_share_pct"],
        "snr_low_under10_struct_pct": snr_ablation["undersampled_10s"]["sigma_050"]["structural_mse_share_pct"],
    }

    payload: dict[str, Any] = {
        "metadata": {
            "project": "Tracer",
            "seed": int(seed),
            "true_ktrans": et_params.ktrans_per_min,
            "true_ve": et_params.ve,
            "true_vp_extended": et_params.vp,
            "true_vp_standard": st_params.vp,
            "base_noise_sd": base_noise_sd,
            "n_trials_primary": int(n_trials_primary),
            "n_trials_grid": int(n_trials_grid),
            "n_boot": int(n_boot),
            "dt_grid_s": dt_grid,
            "bat_grid_s": bat_grid,
            "dispersion_grid_s": disp_grid,
            "snr_noise_grid_mm": snr_grid,
        },
        "headline": headline,
        "primary_summaries": primary_summaries,
        "primary_comparisons": primary_comparisons,
        "grid_dt_x_bat": grid_dt_x_bat,
        "grid_dt_x_dispersion": grid_dt_x_dispersion,
        "grid_bat_x_dispersion_dt2": grid_bat_x_dispersion_dt2,
        "model_comparison_by_dt": model_comparison_by_dt,
        "snr_ablation": snr_ablation,
    }
    digest = compute_payload_sha256(payload)
    return {**payload, "payload_sha256": digest}
