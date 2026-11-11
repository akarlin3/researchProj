"""Label-free residual-space orthogonality diagnostics for misspecified inverse problems.

Separates elevated aleatoric sensor noise variance from structural forward-model or
noise-correlation misspecification BEFORE uncertainty intervals are trusted, using:
  1. Leverage-corrected studentized residuals and Rice-Gasser second-difference noise
     variance separation (hat{sigma}_noise^2 vs hat{sigma}_misfit^2).
  2. Scale-invariant Ljung-Box portmanteau serial autocorrelation test Q_LB on
     studentized fit residuals (single-specimen and cohort).
  3. Unbiased RBF Kernel Maximum Mean Discrepancy (MMD^2) with permutation p-values on
     self-normalized lag-enriched studentized residual embeddings, invariant to pure
     white-noise variance shifts (sigma -> c * sigma).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from procrustes.dgp import forward_jacobian, forward_model
from procrustes.methods import NLLSFitResult, fit_two_compartment_nlls


@dataclass
class ResidualDecompositionResult:
    """Per-specimen residual decomposition and scale-invariant test statistics."""

    raw_residuals: np.ndarray           # (N, M)
    leverage_corrected: np.ndarray      # (N, M) e_m / sqrt(1 - H_mm)
    unit_studentized: np.ndarray        # (N, M) self-normalized unit-RMS leverage residuals
    sigma_rms: np.ndarray               # (N,) naive residual RMS sqrt(||e||^2 / (M - p))
    sigma_rice: np.ndarray              # (N,) Rice second-difference high-freq noise std
    estimated_misfit_var: np.ndarray    # (N,) max(0, sigma_rms^2 - sigma_rice^2)
    ljung_box_q: np.ndarray             # (N,) Ljung-Box Q_LB statistic (scale-invariant)
    ljung_box_pvalue: np.ndarray        # (N,) asymptotic chi2_{L - p} p-values
    spectral_low_ratio: np.ndarray      # (N,) fraction of residual energy in lowest K DCT modes
    mmd_witness_score: np.ndarray       # (N,) per-specimen RKHS witness score (if reference given)


@dataclass(frozen=True)
class KernelMMDTestResult:
    """Two-sample unbiased RBF Kernel MMD test on studentized residual embeddings."""

    mmd2: float
    p_value: float
    null_threshold_95: float
    rejected: bool
    bandwidth_gamma: float


def _dct_low_freq_basis(m_cnt: int, n_modes: int = 8) -> np.ndarray:
    """Orthonormal Type-II DCT low-frequency basis vectors of shape (M, n_modes)."""
    n_idx = np.arange(m_cnt, dtype=float)[:, None]
    k_idx = np.arange(n_modes, dtype=float)[None, :]
    basis = np.cos(np.pi * (n_idx + 0.5) * k_idx / m_cnt)
    basis[:, 0] /= np.sqrt(m_cnt)
    if n_modes > 1:
        basis[:, 1:] *= np.sqrt(2.0 / m_cnt)
    return basis


def ljung_box_statistic(residuals: np.ndarray, max_lag: int = 8) -> np.ndarray:
    """Vectorized Ljung-Box portmanteau statistic Q_LB across rows of residuals (N, M)."""
    r = np.asarray(residuals, dtype=float)
    single = r.ndim == 1
    if single:
        r = r[None, :]
    n_obs, m_cnt = r.shape
    c0 = np.maximum(np.sum(r ** 2, axis=1), 1e-20)
    q = np.zeros(n_obs, dtype=float)
    for lag in range(1, max_lag + 1):
        c_lag = np.sum(r[:, lag:] * r[:, :-lag], axis=1)
        rho_lag = c_lag / c0
        q += (rho_lag ** 2) / (m_cnt - lag)
    q *= m_cnt * (m_cnt + 2.0)
    return float(q[0]) if single else q


def residual_embedding(unit_studentized: np.ndarray) -> np.ndarray:
    """Scale-invariant residual trajectory + lag-1 autocovariance embedding in R^{2M - 1}."""
    u = np.asarray(unit_studentized, dtype=float)
    if u.ndim == 1:
        u = u[None, :]
    lag_prod = u[:, 1:] * u[:, :-1]
    return np.hstack([u, lag_prod])


def analyze_residuals(
    y: np.ndarray,
    t: np.ndarray,
    precomputed_fit: NLLSFitResult | None = None,
    max_lag: int = 8,
    low_freq_modes: int = 8,
    reference_embeddings: np.ndarray | None = None,
    rbf_gamma: float | None = None,
) -> ResidualDecompositionResult:
    """Compute studentized residuals, Rice noise separation, Ljung-Box Q, and RKHS scores."""
    y_arr = np.asarray(y, dtype=float)
    if y_arr.ndim == 1:
        y_arr = y_arr[None, :]
    t_arr = np.asarray(t, dtype=float)
    fit = precomputed_fit if precomputed_fit is not None else fit_two_compartment_nlls(y_arr, t_arr)

    n_samples, m_cnt = y_arr.shape
    raw_e = y_arr - forward_model(fit.theta_hat, t_arr)
    lev_corr = np.empty_like(raw_e)

    for i in range(n_samples):
        j_i = forward_jacobian(fit.theta_hat[i], t_arr)
        jtj_inv = np.linalg.inv(j_i.T @ j_i + 1e-11 * np.eye(3))
        h_diag = np.sum(j_i * (j_i @ jtj_inv), axis=1)
        lev_corr[i] = raw_e[i] / np.sqrt(np.maximum(1.0 - h_diag, 1e-4))

    # Per-curve unit-RMS studentization (cancels arbitrary homoscedastic noise scale sigma_i)
    curve_rms = np.sqrt(np.maximum(np.mean(lev_corr ** 2, axis=1), 1e-20))
    unit_stud = lev_corr / curve_rms[:, None]

    # Rice-Gasser second-difference variance estimator for high-frequency white noise
    d2 = raw_e[:, 2:] - 2.0 * raw_e[:, 1:-1] + raw_e[:, :-2]
    sigma_rice = np.sqrt(np.maximum(np.mean(d2 ** 2, axis=1) / 6.0, 1e-20))
    sigma_rms = fit.sigma_rms
    misfit_var = np.maximum(0.0, (sigma_rms ** 2) - (sigma_rice ** 2))

    q_lb = ljung_box_statistic(unit_stud, max_lag=max_lag)
    dof_lb = max(max_lag - 3, 1)
    p_lb = 1.0 - chi2.cdf(q_lb, df=dof_lb)

    dct_b = _dct_low_freq_basis(m_cnt, n_modes=low_freq_modes)
    proj_low = unit_stud @ dct_b
    low_energy = np.sum(proj_low ** 2, axis=1)
    tot_energy = np.maximum(np.sum(unit_stud ** 2, axis=1), 1e-20)
    spec_ratio = low_energy / tot_energy

    if reference_embeddings is not None:
        emb = residual_embedding(unit_stud)
        ref = np.asarray(reference_embeddings, dtype=float)
        if rbf_gamma is None:
            sub = ref[: min(len(ref), 150)]
            d_mat = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=-1)
            med = float(np.median(d_mat[d_mat > 0.0]))
            rbf_gamma = 1.0 / max(med, 1e-8)
        # Witness distance to reference distribution mean embedding: 1 - E_{ref}[k(x, x_ref)]
        d_xr = np.sum((emb[:, None, :] - ref[None, :, :]) ** 2, axis=-1)
        witness = 1.0 - np.mean(np.exp(-rbf_gamma * d_xr), axis=1)
    else:
        witness = np.zeros(n_samples, dtype=float)

    return ResidualDecompositionResult(
        raw_residuals=raw_e,
        leverage_corrected=lev_corr,
        unit_studentized=unit_stud,
        sigma_rms=sigma_rms,
        sigma_rice=sigma_rice,
        estimated_misfit_var=misfit_var,
        ljung_box_q=q_lb,
        ljung_box_pvalue=p_lb,
        spectral_low_ratio=spec_ratio,
        mmd_witness_score=witness,
    )


def _unbiased_rbf_mmd2(x: np.ndarray, y: np.ndarray, gamma: float) -> float:
    """Unbiased U-statistic estimator of squared RBF Maximum Mean Discrepancy."""
    nx = x.shape[0]
    ny = y.shape[0]
    d_xx = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    k_xx = np.exp(-gamma * d_xx)
    np.fill_diagonal(k_xx, 0.0)

    d_yy = np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    k_yy = np.exp(-gamma * d_yy)
    np.fill_diagonal(k_yy, 0.0)

    d_xy = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    k_xy = np.exp(-gamma * d_xy)

    term_x = float(np.sum(k_xx)) / max(nx * (nx - 1), 1)
    term_y = float(np.sum(k_yy)) / max(ny * (ny - 1), 1)
    term_xy = 2.0 * float(np.mean(k_xy))
    return term_x + term_y - term_xy


def kernel_mmd_residual_test(
    test_unit_residuals: np.ndarray,
    ref_unit_residuals: np.ndarray,
    alpha: float = 0.05,
    n_permutations: int = 250,
    seed: int = 20261111,
) -> KernelMMDTestResult:
    """Permutation-calibrated unbiased RBF Kernel MMD test on studentized fit residuals."""
    rng = np.random.default_rng(seed)
    emb_test = residual_embedding(test_unit_residuals)
    emb_ref = residual_embedding(ref_unit_residuals)

    pooled = np.vstack([emb_test, emb_ref])
    sub_n = min(pooled.shape[0], 160)
    sub_idx = rng.choice(pooled.shape[0], size=sub_n, replace=False)
    sub = pooled[sub_idx]
    d_sub = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=-1)
    pos = d_sub[d_sub > 0.0]
    gamma = 1.0 / float(np.median(pos)) if pos.size > 0 else 1.0 / emb_test.shape[1]

    obs_mmd2 = _unbiased_rbf_mmd2(emb_test, emb_ref, gamma=gamma)

    # Precompute full Gram matrix once so 250 permutations run in milliseconds
    n_test = emb_test.shape[0]
    n_tot = pooled.shape[0]
    n_ref = emb_ref.shape[0]
    d_all = np.sum((pooled[:, None, :] - pooled[None, :, :]) ** 2, axis=-1)
    k_all = np.exp(-gamma * d_all)
    np.fill_diagonal(k_all, 0.0)

    null_stats = np.empty(n_permutations, dtype=float)
    for b in range(n_permutations):
        perm = rng.permutation(n_tot)
        idx_x = perm[:n_test]
        idx_y = perm[n_test:]
        k_xx = float(np.sum(k_all[np.ix_(idx_x, idx_x)])) / max(n_test * (n_test - 1), 1)
        k_yy = float(np.sum(k_all[np.ix_(idx_y, idx_y)])) / max(n_ref * (n_ref - 1), 1)
        # Restore diagonal zero isn't needed on off-block idx_x x idx_y
        k_xy = 2.0 * float(np.mean(k_all[np.ix_(idx_x, idx_y)]))
        null_stats[b] = k_xx + k_yy - k_xy

    p_val = float((1.0 + np.sum(null_stats >= obs_mmd2)) / (n_permutations + 1.0))
    thr_95 = float(np.quantile(null_stats, 1.0 - alpha))
    return KernelMMDTestResult(
        mmd2=obs_mmd2,
        p_value=p_val,
        null_threshold_95=thr_95,
        rejected=bool(p_val <= alpha),
        bandwidth_gamma=gamma,
    )
