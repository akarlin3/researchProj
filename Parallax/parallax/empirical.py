"""CP2b empirical validation of the Parallax CRLB / extinction-aliasing claims on real Gaia DR3 astrometry.

For a stratified Gaia DR3 sample (parallax_over_error bands <5, 5-20, >20) with GSP-Phot extinctions and
Bailer-Jones et al. (2021) geometric distances we measure, per SNR stratum:

1. Empirical inverse-parallax distance bias against the prior-regularised geometric distance r_med_geo,
   paired log-distance bias, and parallax zero-point proxy (1000/r_med_geo - plx).
2. Parametric-bootstrap coverage of the naive delta-method 90% distance interval r = 1/plx +/- 1.645 r sigma/plx,
   using each star's *real* parallax_error and r_med_geo as truth (PCG64(42), B=200 draws per star).
3. CRLB vs. empirical/posterior distance uncertainty scaling: ratio of naive delta-method 1-sigma width
   sigma_{r,CRLB} = (1000/plx)/f to Bailer-Jones geometric posterior half-width sigma_{r,BJ} = (r_hi - r_lo)/2.
4. Extinction aliasing: the ratio A_G / sigma_mu of GSP-Phot extinction to the distance-modulus error
   sigma_mu = (5/ln 10) / f, and the coverage of an extinction-ignoring 90% distance-modulus interval
   (A_G <= 1.645 sigma_mu), the real-data analogue of the CP1 misspecified-A_V coverage collapse.
5. Spearman rank correlation of A_G with BP-RP colour (the reddening/intrinsic-colour degeneracy proxy).
6. Paired & stratified bootstrap 95% confidence intervals (B=2,000, PCG64(42)) and formal nonparametric
   hypothesis tests (Wilcoxon signed-rank, two-sample permutation, Kolmogorov-Smirnov, likelihood-ratio G-test,
   and Brown-Forsythe / log-error variance-ratio tests) across SNR strata, sky fields, and RUWE subgroups.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy import stats

Z90 = 1.6448536269514722
SIGMA_MU_COEF = 5.0 / np.log(10.0)
N_BOOT = 200
N_CI_BOOT = 2000
SEED = 42
STRATA = ("low", "medium", "high")
FIELDS = ("ngp", "taurus", "bulge")
F_BIN_EDGES = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 35.0, 60.0, 120.0, 400.0)


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=float)
    ranks[order] = np.arange(x.size, dtype=float)
    # average ties
    xs = x[order]
    i = 0
    while i < xs.size:
        j = i
        while j + 1 < xs.size and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return float("nan")
    rx, ry = _rankdata(x), _rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def _arrays(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    keys = (
        "parallax",
        "parallax_error",
        "parallax_over_error",
        "phot_g_mean_mag",
        "ag_gspphot",
        "bp_rp",
        "r_med_geo",
        "r_lo_geo",
        "r_hi_geo",
        "ruwe",
    )
    out = {k: np.array([r[k] for r in rows], dtype=float) for k in keys}
    out["stratum"] = np.array([r["snr_stratum"] for r in rows])
    out["field"] = np.array([r["field"] for r in rows])
    return out


def bootstrap_naive_coverage(
    r_true: np.ndarray,
    sigma: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-star coverage of the naive 90% delta-method distance interval, fraction of non-positive draws, and
    median relative distance bias of r_hat = 1/plx* among positive draws."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    plx_true = 1000.0 / r_true
    draws = plx_true[:, None] + sigma[:, None] * rng.standard_normal((r_true.size, n_boot))
    pos = draws > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        r_hat = np.where(pos, 1000.0 / draws, np.nan)
        half = Z90 * r_hat * sigma[:, None] / draws
        covered = pos & (np.abs(r_hat - r_true[:, None]) <= half)
        rel = r_hat / r_true[:, None] - 1.0
    cov = covered.mean(axis=1)
    neg = 1.0 - pos.mean(axis=1)
    med_rel = np.array([np.nanmedian(row) if np.isfinite(row).any() else np.nan for row in rel])
    return cov, neg, med_rel


def _boot_ci_1d(
    x: np.ndarray,
    stat_kind: str,
    rng: np.random.Generator,
    n_boot: int = N_CI_BOOT,
    batch_size: int = 500,
) -> tuple[float, float]:
    """Vectorized percentile 95% bootstrap CI for mean or median of 1D finite array x."""
    xf = x[np.isfinite(x)]
    n = xf.size
    if n < 2:
        val = float(xf[0]) if n == 1 else 0.0
        return val, val
    boots = np.empty(n_boot, dtype=float)
    pos = 0
    while pos < n_boot:
        b = min(batch_size, n_boot - pos)
        idx = rng.integers(0, n, size=(b, n))
        samp = xf[idx]
        if stat_kind == "mean":
            boots[pos : pos + b] = np.mean(samp, axis=1)
        elif stat_kind == "median":
            boots[pos : pos + b] = np.median(samp, axis=1)
        elif stat_kind == "var":
            boots[pos : pos + b] = np.var(samp, axis=1, ddof=1)
        else:
            raise ValueError(f"Unsupported stat_kind: {stat_kind}")
        pos += b
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def _boot_ci_spearman(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_CI_BOOT,
) -> tuple[float, float]:
    """Paired bootstrap 95% CI for Spearman rank correlation."""
    fin = np.isfinite(x) & np.isfinite(y)
    xf, yf = x[fin], y[fin]
    n = xf.size
    if n < 4:
        return 0.0, 0.0
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = spearman(xf[idx], yf[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def _boot_two_sample_ci(
    x: np.ndarray,
    y: np.ndarray,
    stat_kind: str,
    mode: str,
    rng: np.random.Generator,
    n_boot: int = N_CI_BOOT,
    batch_size: int = 500,
) -> tuple[float, float]:
    """Stratified two-sample bootstrap 95% CI for stat(x) - stat(y) or stat(x) / stat(y)."""
    xf = x[np.isfinite(x)]
    yf = y[np.isfinite(y)]
    nx, ny = xf.size, yf.size
    boots = np.empty(n_boot, dtype=float)
    pos = 0
    while pos < n_boot:
        b = min(batch_size, n_boot - pos)
        sx = xf[rng.integers(0, nx, size=(b, nx))]
        sy = yf[rng.integers(0, ny, size=(b, ny))]
        if stat_kind == "mean":
            vx, vy = np.mean(sx, axis=1), np.mean(sy, axis=1)
        elif stat_kind == "median":
            vx, vy = np.median(sx, axis=1), np.median(sy, axis=1)
        elif stat_kind == "var":
            vx, vy = np.var(sx, axis=1, ddof=1), np.var(sy, axis=1, ddof=1)
        else:
            raise ValueError(f"Unsupported stat_kind: {stat_kind}")
        if mode == "diff":
            boots[pos : pos + b] = vx - vy
        elif mode == "ratio":
            boots[pos : pos + b] = vx / np.maximum(vy, 1e-12)
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        pos += b
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def _perm_test_two_sample(
    x: np.ndarray,
    y: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    n_perm: int = N_CI_BOOT,
) -> dict[str, float]:
    """Two-sided permutation test for stat_fn(x) - stat_fn(y) with Phipson-Smyth (1+k)/(B+1) p-value."""
    xf = x[np.isfinite(x)]
    yf = y[np.isfinite(y)]
    obs = float(stat_fn(xf) - stat_fn(yf))
    pooled = np.concatenate([xf, yf])
    nx = xf.size
    exceed = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        diff = float(stat_fn(perm[:nx]) - stat_fn(perm[nx:]))
        if abs(diff) >= abs(obs) - 1e-15:
            exceed += 1
    p_val = float((exceed + 1) / (n_perm + 1))
    return {"obs_diff": obs, "n_perm": int(n_perm), "n_exceed": int(exceed), "p_value": p_val}


def _safe_wilcoxon(diff: np.ndarray) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test on finite paired differences."""
    df = diff[np.isfinite(diff)]
    nz = df[df != 0.0]
    res = stats.wilcoxon(nz, alternative="two-sided", method="approx")
    stat_val = float(res.statistic)
    p_val = float(res.pvalue)
    # Exact z-score attribute exists in scipy >= 1.9 for method="approx"
    z_val = float(getattr(res, "zstatistic", float("nan")))
    if not np.isfinite(z_val):
        n_nz = float(nz.size)
        mu = n_nz * (n_nz + 1.0) / 4.0
        sd = np.sqrt(n_nz * (n_nz + 1.0) * (2.0 * n_nz + 1.0) / 24.0)
        z_val = float((stat_val - mu) / max(sd, 1e-12))
    return {
        "n_nonzero": int(nz.size),
        "statistic": stat_val,
        "z_stat": z_val,
        "p_value": p_val,
    }


def _stratum_metrics(
    a: dict[str, np.ndarray],
    mask: np.ndarray,
    cov: np.ndarray,
    neg: np.ndarray,
    brel: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    f = a["parallax_over_error"][mask]
    plx = a["parallax"][mask]
    rgeo = a["r_med_geo"][mask]
    rlo = a["r_lo_geo"][mask]
    rhi = a["r_hi_geo"][mask]
    ag = a["ag_gspphot"][mask]
    bprp = a["bp_rp"][mask]
    gmag = a["phot_g_mean_mag"][mask]
    pos = plx > 0
    r_inv = 1000.0 / plx[pos]
    inv_rel = r_inv / rgeo[pos] - 1.0
    inv_abs_rel = np.abs(inv_rel)
    log_dist_diff = np.log(r_inv) - np.log(rgeo[pos])
    sig_r_crlb = r_inv / f[pos]
    sig_r_bj = 0.5 * (rhi[pos] - rlo[pos])
    valid_w = np.isfinite(sig_r_crlb) & np.isfinite(sig_r_bj) & (sig_r_bj > 0) & (sig_r_crlb > 0)
    width_ratio = sig_r_crlb[valid_w] / sig_r_bj[valid_w]
    dplx_zp = 1000.0 / rgeo - plx

    sigma_mu = SIGMA_MU_COEF / np.abs(f)
    alias = ag / sigma_mu
    ext_hit = (ag <= Z90 * sigma_mu).astype(float)
    cov_m = cov[mask]
    paired_cov_gap = cov_m - ext_hit
    fin = np.isfinite(bprp)

    # B = 2,000 bootstrap 95% CIs (PCG64)
    inv_bias_ci = _boot_ci_1d(inv_rel, "median", rng)
    inv_abs_ci = _boot_ci_1d(inv_abs_rel, "median", rng)
    off20_arr = (inv_abs_rel > 0.2).astype(float)
    off20_ci = _boot_ci_1d(off20_arr, "mean", rng)
    bootcov_ci = _boot_ci_1d(cov_m, "mean", rng)
    alias_ci = _boot_ci_1d(alias, "median", rng)
    extcov_ci = _boot_ci_1d(ext_hit, "mean", rng)
    width_ratio_ci = _boot_ci_1d(width_ratio, "median", rng)
    dplx_ci = _boot_ci_1d(dplx_zp, "median", rng)
    paired_gap_ci = _boot_ci_1d(paired_cov_gap, "mean", rng)
    rho_ci = _boot_ci_spearman(ag[fin], bprp[fin], rng)

    return {
        "n": int(mask.sum()),
        "n_pos": int(pos.sum()),
        "median_f": float(np.median(f)),
        "median_gmag": float(np.nanmedian(gmag)),
        "median_r_geo_pc": float(np.median(rgeo)),
        "frac_nonpositive_parallax": float(np.mean(~pos)),
        "inv_parallax_median_rel_bias": float(np.median(inv_rel)),
        "inv_parallax_median_rel_bias_ci95": [inv_bias_ci[0], inv_bias_ci[1]],
        "inv_parallax_abs_rel_err_median": float(np.median(inv_abs_rel)),
        "inv_parallax_abs_rel_err_median_ci95": [inv_abs_ci[0], inv_abs_ci[1]],
        "inv_parallax_log_diff_median": float(np.median(log_dist_diff)),
        "inv_parallax_log_diff_var": float(np.var(log_dist_diff, ddof=1)),
        "inv_parallax_frac_off20": float(np.mean(off20_arr)),
        "inv_parallax_frac_off20_ci95": [off20_ci[0], off20_ci[1]],
        "dplx_zp_median_mas": float(np.median(dplx_zp)),
        "dplx_zp_median_mas_ci95": [dplx_ci[0], dplx_ci[1]],
        "crlb_bj_width_ratio_median": float(np.median(width_ratio)),
        "crlb_bj_width_ratio_median_ci95": [width_ratio_ci[0], width_ratio_ci[1]],
        "boot_naive_cov90": float(np.mean(cov_m)),
        "boot_naive_cov90_ci95": [bootcov_ci[0], bootcov_ci[1]],
        "boot_nonpositive_frac": float(np.mean(neg[mask])),
        "boot_median_rel_bias": float(np.nanmedian(brel[mask])),
        "median_ag": float(np.median(ag)),
        "median_sigma_mu": float(np.median(sigma_mu)),
        "alias_ratio_median": float(np.median(alias)),
        "alias_ratio_median_ci95": [alias_ci[0], alias_ci[1]],
        "alias_frac_gt1": float(np.mean(alias > 1.0)),
        "extinction_ignoring_cov90": float(np.mean(ext_hit)),
        "extinction_ignoring_cov90_ci95": [extcov_ci[0], extcov_ci[1]],
        "paired_cov_gap_naive_minus_ext": float(np.mean(paired_cov_gap)),
        "paired_cov_gap_ci95": [paired_gap_ci[0], paired_gap_ci[1]],
        "ag_bprp_spearman": spearman(ag[fin], bprp[fin]),
        "ag_bprp_spearman_ci95": [rho_ci[0], rho_ci[1]],
        "frac_ruwe_gt_1p4": float(np.mean(a["ruwe"][mask] > 1.4)),
    }


def _compute_hypothesis_tests(
    a: dict[str, np.ndarray],
    cov: np.ndarray,
    strata: dict[str, dict[str, Any]],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Formal nonparametric hypothesis tests and paired/stratified bootstrap 95% CIs (B=2,000, PCG64(42))."""
    f_all = a["parallax_over_error"]
    plx_all = a["parallax"]
    rgeo_all = a["r_med_geo"]
    rlo_all = a["r_lo_geo"]
    rhi_all = a["r_hi_geo"]
    ag_all = a["ag_gspphot"]
    ruwe_all = a["ruwe"]
    sigma_mu_all = SIGMA_MU_COEF / np.abs(f_all)
    alias_all = ag_all / sigma_mu_all
    ext_hit_all = (ag_all <= Z90 * sigma_mu_all).astype(float)

    within_stratum: dict[str, Any] = {}
    per_stratum_arrays: dict[str, dict[str, np.ndarray]] = {}
    for s in STRATA:
        m = a["stratum"] == s
        pos = m & (plx_all > 0)
        r_inv = 1000.0 / plx_all[pos]
        r_geo = rgeo_all[pos]
        log_diff = np.log(r_inv) - np.log(r_geo)
        abs_rel = np.abs(r_inv / r_geo - 1.0)
        sig_crlb = r_inv / f_all[pos]
        sig_bj = 0.5 * (rhi_all[pos] - rlo_all[pos])
        valid_w = np.isfinite(sig_crlb) & np.isfinite(sig_bj) & (sig_bj > 0) & (sig_crlb > 0)
        w_ratio = sig_crlb[valid_w] / sig_bj[valid_w]
        log_w_ratio = np.log(w_ratio)
        cov_gap = cov[m] - ext_hit_all[m]

        per_stratum_arrays[s] = {
            "log_diff": log_diff,
            "abs_rel": abs_rel,
            "w_ratio": w_ratio,
            "cov": cov[m],
            "ext_hit": ext_hit_all[m],
            "alias": alias_all[m],
        }

        within_stratum[s] = {
            "wilcoxon_inv_vs_bj_log_dist": {
                "median_log_diff": float(np.median(log_diff)),
                "ci95": list(_boot_ci_1d(log_diff, "median", rng)),
                **_safe_wilcoxon(log_diff),
            },
            "wilcoxon_crlb_vs_bj_width": {
                "median_ratio": float(strata[s]["crlb_bj_width_ratio_median"]),
                "ci95": list(strata[s]["crlb_bj_width_ratio_median_ci95"]),
                **_safe_wilcoxon(log_w_ratio),
            },
            "wilcoxon_paired_cov_gap": {
                "mean_gap": float(strata[s]["paired_cov_gap_naive_minus_ext"]),
                "ci95": list(strata[s]["paired_cov_gap_ci95"]),
                **_safe_wilcoxon(cov_gap),
            },
        }

    lo = per_stratum_arrays["low"]
    hi = per_stratum_arrays["high"]

    # 1. Extinction-ignoring 90% coverage drop (low - high): bootstrap CI + permutation + G-test (LRT)
    ext_drop_obs = float(np.mean(lo["ext_hit"]) - np.mean(hi["ext_hit"]))
    ext_drop_ci = _boot_two_sample_ci(lo["ext_hit"], hi["ext_hit"], "mean", "diff", rng)
    ext_drop_perm = _perm_test_two_sample(lo["ext_hit"], hi["ext_hit"], np.mean, rng)
    ct_ext = np.array(
        [
            [int(np.sum(lo["ext_hit"])), int(lo["ext_hit"].size - np.sum(lo["ext_hit"]))],
            [int(np.sum(hi["ext_hit"])), int(hi["ext_hit"].size - np.sum(hi["ext_hit"]))],
        ],
        dtype=float,
    )
    g_ext = stats.chi2_contingency(ct_ext, lambda_="log-likelihood", correction=False)

    # 2. Naive distance 90% coverage recovery (high - low): bootstrap CI + permutation + KS test
    cov_gain_obs = float(np.mean(hi["cov"]) - np.mean(lo["cov"]))
    cov_gain_ci = _boot_two_sample_ci(hi["cov"], lo["cov"], "mean", "diff", rng)
    cov_gain_perm = _perm_test_two_sample(hi["cov"], lo["cov"], np.mean, rng)
    ks_cov = stats.ks_2samp(hi["cov"], lo["cov"])

    # 3. Extinction aliasing ratio inflation (high / low): bootstrap CI + permutation + KS test
    alias_ratio_obs = float(np.median(hi["alias"]) / np.median(lo["alias"]))
    alias_ratio_ci = _boot_two_sample_ci(hi["alias"], lo["alias"], "median", "ratio", rng)
    alias_diff_perm = _perm_test_two_sample(hi["alias"], lo["alias"], np.median, rng)
    ks_alias = stats.ks_2samp(hi["alias"], lo["alias"])

    # 4. Parallax-to-distance error inflation (low vs high): median |err| ratio + log-error variance ratio + Brown-Forsythe + KS
    abs_err_ratio_obs = float(np.median(lo["abs_rel"]) / np.median(hi["abs_rel"]))
    abs_err_ratio_ci = _boot_two_sample_ci(lo["abs_rel"], hi["abs_rel"], "median", "ratio", rng)
    abs_err_perm = _perm_test_two_sample(lo["abs_rel"], hi["abs_rel"], np.median, rng)
    ks_abs_err = stats.ks_2samp(lo["abs_rel"], hi["abs_rel"])
    var_lo = float(np.var(lo["log_diff"], ddof=1))
    var_hi = float(np.var(hi["log_diff"], ddof=1))
    var_ratio_obs = float(var_lo / var_hi)
    var_ratio_ci = _boot_two_sample_ci(lo["log_diff"], hi["log_diff"], "var", "ratio", rng)
    bf_res = stats.levene(lo["log_diff"], hi["log_diff"], center="median")

    # 5. CRLB-to-Bailer-Jones uncertainty width ratio inflation (low vs high): bootstrap CI + permutation + KS
    crlb_inf_obs = float(np.median(lo["w_ratio"]) / np.median(hi["w_ratio"]))
    crlb_inf_ci = _boot_two_sample_ci(lo["w_ratio"], hi["w_ratio"], "median", "ratio", rng)
    crlb_inf_perm = _perm_test_two_sample(lo["w_ratio"], hi["w_ratio"], np.median, rng)
    ks_crlb = stats.ks_2samp(lo["w_ratio"], hi["w_ratio"])

    # 6. RUWE > 1.4 (unresolved binary / astrometric excess noise proxy) vs RUWE <= 1.4
    m_bin = ruwe_all > 1.4
    m_sgl = ~m_bin
    pos_bin = m_bin & (plx_all > 0)
    pos_sgl = m_sgl & (plx_all > 0)
    off20_bin = (np.abs((1000.0 / plx_all[pos_bin]) / rgeo_all[pos_bin] - 1.0) > 0.2).astype(float)
    off20_sgl = (np.abs((1000.0 / plx_all[pos_sgl]) / rgeo_all[pos_sgl] - 1.0) > 0.2).astype(float)
    ruwe_off20_diff = float(np.mean(off20_bin) - np.mean(off20_sgl))
    ruwe_off20_ci = _boot_two_sample_ci(off20_bin, off20_sgl, "mean", "diff", rng)
    ruwe_off20_perm = _perm_test_two_sample(off20_bin, off20_sgl, np.mean, rng)
    ct_ruwe = np.array(
        [
            [int(np.sum(off20_bin)), int(off20_bin.size - np.sum(off20_bin))],
            [int(np.sum(off20_sgl)), int(off20_sgl.size - np.sum(off20_sgl))],
        ],
        dtype=float,
    )
    g_ruwe = stats.chi2_contingency(ct_ruwe, lambda_="log-likelihood", correction=False)
    ks_ruwe_alias = stats.ks_2samp(alias_all[m_bin], alias_all[m_sgl])

    return {
        "n_ci_boot": int(N_CI_BOOT),
        "n_perm": int(N_CI_BOOT),
        "within_stratum": within_stratum,
        "cross_stratum_high_vs_low": {
            "extinction_ignoring_cov_drop": {
                "diff_low_minus_high": ext_drop_obs,
                "ci95": [ext_drop_ci[0], ext_drop_ci[1]],
                "perm_p_value": ext_drop_perm["p_value"],
                "lrt_g_stat": float(g_ext.statistic),
                "lrt_p_value": float(g_ext.pvalue),
            },
            "naive_cov_recovery": {
                "diff_high_minus_low": cov_gain_obs,
                "ci95": [cov_gain_ci[0], cov_gain_ci[1]],
                "perm_p_value": cov_gain_perm["p_value"],
                "ks_stat": float(ks_cov.statistic),
                "ks_p_value": float(ks_cov.pvalue),
            },
            "alias_ratio_inflation": {
                "ratio_high_over_low": alias_ratio_obs,
                "ci95": [alias_ratio_ci[0], alias_ratio_ci[1]],
                "perm_p_value": alias_diff_perm["p_value"],
                "ks_stat": float(ks_alias.statistic),
                "ks_p_value": float(ks_alias.pvalue),
            },
            "distance_error_inflation": {
                "abs_rel_err_median_ratio_low_over_high": abs_err_ratio_obs,
                "abs_rel_err_ratio_ci95": [abs_err_ratio_ci[0], abs_err_ratio_ci[1]],
                "abs_rel_err_perm_p_value": abs_err_perm["p_value"],
                "abs_rel_err_ks_stat": float(ks_abs_err.statistic),
                "abs_rel_err_ks_p_value": float(ks_abs_err.pvalue),
                "log_err_var_ratio_low_over_high": var_ratio_obs,
                "log_err_var_ratio_ci95": [var_ratio_ci[0], var_ratio_ci[1]],
                "brown_forsythe_stat": float(bf_res.statistic),
                "brown_forsythe_p_value": float(bf_res.pvalue),
            },
            "crlb_width_ratio_inflation": {
                "ratio_low_over_high": crlb_inf_obs,
                "ci95": [crlb_inf_ci[0], crlb_inf_ci[1]],
                "perm_p_value": crlb_inf_perm["p_value"],
                "ks_stat": float(ks_crlb.statistic),
                "ks_p_value": float(ks_crlb.pvalue),
            },
        },
        "ruwe_binary_subgroup": {
            "n_ruwe_gt_1p4": int(m_bin.sum()),
            "n_ruwe_le_1p4": int(m_sgl.sum()),
            "off20_ruwe_gt_1p4": float(np.mean(off20_bin)),
            "off20_ruwe_le_1p4": float(np.mean(off20_sgl)),
            "off20_diff": ruwe_off20_diff,
            "off20_diff_ci95": [ruwe_off20_ci[0], ruwe_off20_ci[1]],
            "off20_perm_p_value": ruwe_off20_perm["p_value"],
            "off20_lrt_g_stat": float(g_ruwe.statistic),
            "off20_lrt_p_value": float(g_ruwe.pvalue),
            "median_ag_ruwe_gt_1p4": float(np.median(ag_all[m_bin])),
            "median_ag_ruwe_le_1p4": float(np.median(ag_all[m_sgl])),
            "alias_ks_stat": float(ks_ruwe_alias.statistic),
            "alias_ks_p_value": float(ks_ruwe_alias.pvalue),
        },
    }


def run_empirical_validation(rows: list[dict[str, Any]], cp1: dict[str, Any]) -> dict[str, Any]:
    a = _arrays(rows)
    cov, neg, brel = bootstrap_naive_coverage(a["r_med_geo"], a["parallax_error"])
    rng_ci = np.random.default_rng(np.random.PCG64(SEED))

    strata = {s: _stratum_metrics(a, a["stratum"] == s, cov, neg, brel, rng_ci) for s in STRATA}
    pooled = _stratum_metrics(a, np.ones(a["stratum"].size, dtype=bool), cov, neg, brel, rng_ci)

    f = a["parallax_over_error"]
    sigma_mu = SIGMA_MU_COEF / np.abs(f)
    ext_hit = (a["ag_gspphot"] <= Z90 * sigma_mu).astype(float)
    alias = a["ag_gspphot"] / sigma_mu

    fields: dict[str, Any] = {}
    fields_by_stratum: dict[str, dict[str, Any]] = {}
    for fld in sorted(set(a["field"].tolist())):
        m = a["field"] == fld
        ext_ci = _boot_ci_1d(ext_hit[m], "mean", rng_ci)
        fields[fld] = {
            "n": int(m.sum()),
            "median_ag": float(np.median(a["ag_gspphot"][m])),
            "alias_ratio_median": float(np.median(alias[m])),
            "extinction_ignoring_cov90": float(np.mean(ext_hit[m])),
            "extinction_ignoring_cov90_ci95": [ext_ci[0], ext_ci[1]],
        }
        fields_by_stratum[fld] = {}
        for s in STRATA:
            ms = m & (a["stratum"] == s)
            if ms.sum() > 0:
                ci_s = _boot_ci_1d(ext_hit[ms], "mean", rng_ci)
                fields_by_stratum[fld][s] = {
                    "n": int(ms.sum()),
                    "median_ag": float(np.median(a["ag_gspphot"][ms])),
                    "alias_ratio_median": float(np.median(alias[ms])),
                    "extinction_ignoring_cov90": float(np.mean(ext_hit[ms])),
                    "extinction_ignoring_cov90_ci95": [ci_s[0], ci_s[1]],
                }

    tests = _compute_hypothesis_tests(a, cov, strata, rng_ci)

    # Binned curves vs observed parallax_over_error with B=2,000 95% bootstrap CIs for the figure
    edges = np.array(F_BIN_EDGES)
    centers, cov_bins, ext_bins, counts = [], [], [], []
    cov_ci_lo, cov_ci_hi, ext_ci_lo, ext_ci_hi = [], [], [], []
    for lo_e, hi_e in zip(edges[:-1], edges[1:]):
        m = (f >= lo_e) & (f < hi_e)
        if m.sum() >= 10:
            centers.append(float(np.sqrt(lo_e * hi_e)))
            cov_bins.append(float(np.mean(cov[m])))
            ext_bins.append(float(np.mean(ext_hit[m])))
            counts.append(int(m.sum()))
            c_lo, c_hi = _boot_ci_1d(cov[m], "mean", rng_ci)
            e_lo, e_hi = _boot_ci_1d(ext_hit[m], "mean", rng_ci)
            cov_ci_lo.append(c_lo)
            cov_ci_hi.append(c_hi)
            ext_ci_lo.append(e_lo)
            ext_ci_hi.append(e_hi)

    rng_sc = np.random.default_rng(np.random.PCG64(SEED))
    pick = np.sort(rng_sc.choice(f.size, size=min(900, f.size), replace=False))
    scatter = {
        "f": [round(float(v), 4) for v in f[pick]],
        "alias_ratio": [round(float(v), 5) for v in alias[pick]],
        "stratum": [str(v) for v in a["stratum"][pick]],
    }

    m1 = cp1["metrics"]
    hi, lo = strata["high"], strata["low"]
    cs = tests["cross_stratum_high_vs_low"]
    ru = tests["ruwe_binary_subgroup"]

    headline: dict[str, Any] = {
        "n_sources": int(f.size),
        "n_fields": len(fields),
        "n_boot": N_BOOT,
        "n_ci_boot": N_CI_BOOT,
        **{f"n_{s}": strata[s]["n"] for s in STRATA},
        **{f"npos_{s}": strata[s]["n_pos"] for s in STRATA},
        **{f"medf_{s}": round(strata[s]["median_f"], 2) for s in STRATA},
        **{f"negplx_{s}": round(strata[s]["frac_nonpositive_parallax"], 3) for s in STRATA},
        **{f"invbias_{s}": round(strata[s]["inv_parallax_median_rel_bias"], 3) for s in STRATA},
        **{f"invbias_{s}_lo": round(strata[s]["inv_parallax_median_rel_bias_ci95"][0], 3) for s in STRATA},
        **{f"invbias_{s}_hi": round(strata[s]["inv_parallax_median_rel_bias_ci95"][1], 3) for s in STRATA},
        **{f"abserr_{s}": round(strata[s]["inv_parallax_abs_rel_err_median"], 3) for s in STRATA},
        **{f"abserr_{s}_lo": round(strata[s]["inv_parallax_abs_rel_err_median_ci95"][0], 3) for s in STRATA},
        **{f"abserr_{s}_hi": round(strata[s]["inv_parallax_abs_rel_err_median_ci95"][1], 3) for s in STRATA},
        **{f"off20_{s}": round(strata[s]["inv_parallax_frac_off20"], 3) for s in STRATA},
        **{f"off20_{s}_lo": round(strata[s]["inv_parallax_frac_off20_ci95"][0], 3) for s in STRATA},
        **{f"off20_{s}_hi": round(strata[s]["inv_parallax_frac_off20_ci95"][1], 3) for s in STRATA},
        **{f"dplx_{s}": round(strata[s]["dplx_zp_median_mas"], 4) for s in STRATA},
        **{f"wratio_{s}": round(strata[s]["crlb_bj_width_ratio_median"], 3) for s in STRATA},
        **{f"wratio_{s}_lo": round(strata[s]["crlb_bj_width_ratio_median_ci95"][0], 3) for s in STRATA},
        **{f"wratio_{s}_hi": round(strata[s]["crlb_bj_width_ratio_median_ci95"][1], 3) for s in STRATA},
        **{f"bootcov_{s}": round(strata[s]["boot_naive_cov90"], 3) for s in STRATA},
        **{f"bootcov_{s}_lo": round(strata[s]["boot_naive_cov90_ci95"][0], 3) for s in STRATA},
        **{f"bootcov_{s}_hi": round(strata[s]["boot_naive_cov90_ci95"][1], 3) for s in STRATA},
        **{f"bootbias_{s}": round(strata[s]["boot_median_rel_bias"], 3) for s in STRATA},
        **{f"alias_{s}": round(strata[s]["alias_ratio_median"], 3) for s in STRATA},
        **{f"alias_{s}_lo": round(strata[s]["alias_ratio_median_ci95"][0], 3) for s in STRATA},
        **{f"alias_{s}_hi": round(strata[s]["alias_ratio_median_ci95"][1], 3) for s in STRATA},
        **{f"aliasgt_{s}": round(strata[s]["alias_frac_gt1"], 3) for s in STRATA},
        **{f"extcov_{s}": round(strata[s]["extinction_ignoring_cov90"], 3) for s in STRATA},
        **{f"extcov_{s}_lo": round(strata[s]["extinction_ignoring_cov90_ci95"][0], 3) for s in STRATA},
        **{f"extcov_{s}_hi": round(strata[s]["extinction_ignoring_cov90_ci95"][1], 3) for s in STRATA},
        **{f"covgap_{s}": round(strata[s]["paired_cov_gap_naive_minus_ext"], 3) for s in STRATA},
        **{f"covgap_{s}_lo": round(strata[s]["paired_cov_gap_ci95"][0], 3) for s in STRATA},
        **{f"covgap_{s}_hi": round(strata[s]["paired_cov_gap_ci95"][1], 3) for s in STRATA},
        **{f"rho_{s}": round(strata[s]["ag_bprp_spearman"], 3) for s in STRATA},
        **{f"ruwe_{s}": round(strata[s]["frac_ruwe_gt_1p4"], 3) for s in STRATA},
        "rho_pooled": round(pooled["ag_bprp_spearman"], 3),
        "median_ag_pooled": round(pooled["median_ag"], 3),
        "syn_alias_ratio_high": round(float(m1["alias_to_crlb_ratio_high_snr"]), 3),
        "syn_misspec_high_cov": round(float(m1["misspec_high_cov90_av"]), 3),
        "syn_misspec_low_cov": round(float(m1["misspec_low_cov90_av"]), 3),
        "syn_teff_av_corr": round(float(m1["teff_av_degeneracy_corr"]), 3),
        "alias_high_over_syn": round(hi["alias_ratio_median"] / float(m1["alias_to_crlb_ratio_high_snr"]), 3),
        "bootneg_low": round(lo["boot_nonpositive_frac"], 3),
        "extcov_drop_low_to_high": round(lo["extinction_ignoring_cov90"] - hi["extinction_ignoring_cov90"], 3),
        "extcov_drop_ci_lo": round(cs["extinction_ignoring_cov_drop"]["ci95"][0], 3),
        "extcov_drop_ci_hi": round(cs["extinction_ignoring_cov_drop"]["ci95"][1], 3),
        "extcov_drop_lrt_g": round(cs["extinction_ignoring_cov_drop"]["lrt_g_stat"], 1),
        "bootcov_gain_high_vs_low": round(cs["naive_cov_recovery"]["diff_high_minus_low"], 3),
        "bootcov_gain_ci_lo": round(cs["naive_cov_recovery"]["ci95"][0], 3),
        "bootcov_gain_ci_hi": round(cs["naive_cov_recovery"]["ci95"][1], 3),
        "bootcov_gain_ks": round(cs["naive_cov_recovery"]["ks_stat"], 3),
        "alias_inflation_ratio": round(cs["alias_ratio_inflation"]["ratio_high_over_low"], 2),
        "alias_inflation_ci_lo": round(cs["alias_ratio_inflation"]["ci95"][0], 2),
        "alias_inflation_ci_hi": round(cs["alias_ratio_inflation"]["ci95"][1], 2),
        "alias_inflation_ks": round(cs["alias_ratio_inflation"]["ks_stat"], 3),
        "abserr_inflation_ratio": round(cs["distance_error_inflation"]["abs_rel_err_median_ratio_low_over_high"], 2),
        "abserr_inflation_ci_lo": round(cs["distance_error_inflation"]["abs_rel_err_ratio_ci95"][0], 2),
        "abserr_inflation_ci_hi": round(cs["distance_error_inflation"]["abs_rel_err_ratio_ci95"][1], 2),
        "abserr_inflation_ks": round(cs["distance_error_inflation"]["abs_rel_err_ks_stat"], 3),
        "logerr_var_ratio": round(cs["distance_error_inflation"]["log_err_var_ratio_low_over_high"], 1),
        "logerr_var_ratio_ci_lo": round(cs["distance_error_inflation"]["log_err_var_ratio_ci95"][0], 1),
        "logerr_var_ratio_ci_hi": round(cs["distance_error_inflation"]["log_err_var_ratio_ci95"][1], 1),
        "logerr_bf_stat": round(cs["distance_error_inflation"]["brown_forsythe_stat"], 1),
        "crlb_inflation_ratio": round(cs["crlb_width_ratio_inflation"]["ratio_low_over_high"], 3),
        "crlb_inflation_ci_lo": round(cs["crlb_width_ratio_inflation"]["ci95"][0], 3),
        "crlb_inflation_ci_hi": round(cs["crlb_width_ratio_inflation"]["ci95"][1], 3),
        "crlb_inflation_ks": round(cs["crlb_width_ratio_inflation"]["ks_stat"], 3),
        "ruwe_n_bin": ru["n_ruwe_gt_1p4"],
        "ruwe_off20_bin": round(ru["off20_ruwe_gt_1p4"], 3),
        "ruwe_off20_sgl": round(ru["off20_ruwe_le_1p4"], 3),
        "ruwe_off20_diff": round(ru["off20_diff"], 3),
        "ruwe_off20_ci_lo": round(ru["off20_diff_ci95"][0], 3),
        "ruwe_off20_ci_hi": round(ru["off20_diff_ci95"][1], 3),
        "ruwe_off20_lrt_g": round(ru["off20_lrt_g_stat"], 2),
        "ruwe_off20_perm_p": round(ru["off20_perm_p_value"], 4),
        "ruwe_med_ag_bin": round(ru["median_ag_ruwe_gt_1p4"], 3),
        "ruwe_med_ag_sgl": round(ru["median_ag_ruwe_le_1p4"], 3),
        "ruwe_alias_ks": round(ru["alias_ks_stat"], 3),
        "perm_p_floor": round(1.0 / (N_CI_BOOT + 1), 4),
        **{
            f"wilcox_dist_absz_{s}": round(abs(tests["within_stratum"][s]["wilcoxon_inv_vs_bj_log_dist"]["z_stat"]), 2)
            for s in STRATA
        },
        **{
            f"wilcox_width_absz_{s}": round(abs(tests["within_stratum"][s]["wilcoxon_crlb_vs_bj_width"]["z_stat"]), 2)
            for s in STRATA
        },
        **{
            f"wilcox_gap_absz_{s}": round(abs(tests["within_stratum"][s]["wilcoxon_paired_cov_gap"]["z_stat"]), 2)
            for s in STRATA
        },
    }

    # Field x stratum headline metrics (for field decomposition table)
    for fld in FIELDS:
        if fld in fields:
            headline[f"fld_{fld}_n"] = fields[fld]["n"]
            headline[f"fld_{fld}_ag"] = round(fields[fld]["median_ag"], 4)
            for s in STRATA:
                if s in fields_by_stratum.get(fld, {}):
                    fs = fields_by_stratum[fld][s]
                    headline[f"fld_{fld}_{s}_n"] = fs["n"]
                    headline[f"fld_{fld}_{s}_ag"] = round(fs["median_ag"], 3)
                    headline[f"fld_{fld}_{s}_alias"] = round(fs["alias_ratio_median"], 2)
                    headline[f"fld_{fld}_{s}_extcov"] = round(fs["extinction_ignoring_cov90"], 3)

    headline = {k: (v + 0.0 if isinstance(v, float) else v) for k, v in headline.items()}  # no "-0.000"
    return {
        "method": {
            "z90": Z90,
            "sigma_mu": "(5/ln10)/parallax_over_error",
            "n_boot": N_BOOT,
            "n_ci_boot": N_CI_BOOT,
            "n_perm": N_CI_BOOT,
            "seed": SEED,
            "rng": "PCG64",
            "truth": "r_med_geo (Bailer-Jones+2021)",
            "strata_f": [[None, 5], [5, 20], [20, None]],
        },
        "strata": strata,
        "pooled": pooled,
        "fields": fields,
        "fields_by_stratum": fields_by_stratum,
        "tests": tests,
        "curves": {
            "f_centers": centers,
            "boot_cov90": cov_bins,
            "boot_cov90_ci_lo": cov_ci_lo,
            "boot_cov90_ci_hi": cov_ci_hi,
            "extinction_ignoring_cov90": ext_bins,
            "extinction_ignoring_cov90_ci_lo": ext_ci_lo,
            "extinction_ignoring_cov90_ci_hi": ext_ci_hi,
            "counts": counts,
        },
        "scatter": scatter,
        "headline": headline,
    }
