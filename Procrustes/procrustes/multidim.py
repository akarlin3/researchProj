"""Multi-dimensional misspecification aliasing and residual-orthogonality recalibration triggers.

Generalizes Project Procrustes from 1D two-compartment decay curves (p = 3) to arbitrary
multi-dimensional nonlinear inverse problems f_0: R^p -> R^M, including 2D correlation
relaxometry grids (e.g., 2D T1-T2 / Laplace correlation grids of shape M_1 x M_2 with p = 5):

  1. General Tangent-Residual Aliasing & Vector PAR:
     Orthogonally splits Delta_mu = mu_true - f_0(theta_0) via the thin SVD of J_0 in R^{M x p},
     quantifies stealth parameter shifts, condition numbers kappa(J_0), and p x p Huber-White
     sandwich vs. nominal CRLB covariance matrices and coordinate/vector PAR.
  2. Canonical 2D Correlation Relaxometry Forward Operator (p = 5):
     Provides exact vectorized forward evaluation, analytical Jacobian J_0 in R^{(M_1 M_2) x 5},
     and 3-component structural perturbation to quantify how 2D acquisition rotates Delta_mu
     out of col(J_0) relative to 1D marginal projection.
  3. Scale-Invariant Multi-Dimensional Residual-Orthogonality Recalibration Trigger:
     Combines 2D discrete-Laplacian / multi-channel Rice noise-floor estimation (invariant to
     smooth structural misfit and exact under pure white-noise scaling sigma -> c * sigma),
     scale-invariant 2D neighbor-lag portmanteau / multi-channel Ljung-Box statistics, and
     cohort RBF Kernel MMD to deterministically triage cohorts into:
       - "TRUST_SYNTHETIC"       (orthogonal residuals; update noise scale if elevated)
       - "MONDRIAN_STRATIFY"     (moderate/heterogeneous misfit -> residual-stratified oracle CP)
       - "EXPAND_FORWARD_MODEL"  (severe structural discrepancy -> withhold reduced-model UQ)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2

from procrustes.diagnostics import KernelMMDTestResult, kernel_mmd_residual_test, ljung_box_statistic

RecalibrationAction = Literal["TRUST_SYNTHETIC", "MONDRIAN_STRATIFY", "EXPAND_FORWARD_MODEL"]


@dataclass(frozen=True)
class MultiDimAliasingDecomposition:
    """General p-dimensional tangent-residual aliasing and sandwich-vs-CRLB decomposition."""

    n_obs: int
    n_params: int
    delta_mu: np.ndarray              # (M,) full structural signal discrepancy
    tangent_part: np.ndarray          # (M,) P_{J_0} Delta_mu
    residual_part: np.ndarray         # (M,) (I - P_{J_0}) Delta_mu
    linear_bias: np.ndarray           # (p,) J_0^+ Delta_mu
    exact_bias: np.ndarray | None     # (p,) theta* - theta_0 (when nonlinear projection run)
    tangent_energy_fraction: float    # ||P_{J_0} Delta_mu||^2 / ||Delta_mu||^2
    residual_norm: float              # ||(I - P_{J_0}) Delta_mu||_2
    sigma_min_j0: float               # smallest singular value of J_0
    condition_number_j0: float        # sigma_max(J_0) / sigma_min(J_0)
    stealth_bias_bound: float         # ||P_{J_0} Delta_mu||_2 / sigma_min(J_0)
    crlb_cov: np.ndarray              # (p, p) nominal sigma0^2 (J_0^T J_0)^{-1}
    sandwich_cov: np.ndarray          # (p, p) Huber-White sandwich covariance
    par_per_coord: np.ndarray         # (p,) coordinate-wise Procrustes Aliasing Ratio
    par_vector: float                 # trace-normalized full-vector PAR across R^p


@dataclass(frozen=True)
class RecalibrationTriggerConfig:
    """Thresholds for the deterministic residual-orthogonality recalibration trigger."""

    mmd_alpha: float = 0.05
    portmanteau_alpha: float = 0.05
    portmanteau_alarm_fraction: float = 0.15
    severe_misfit_var_ratio: float = 0.35
    severe_mmd2_threshold: float = 0.025
    n_permutations: int = 200
    seed: int = 20261111


@dataclass(frozen=True)
class RecalibrationDecision:
    """Actionable output of the multi-dimensional residual-orthogonality recalibration gate."""

    action: RecalibrationAction
    mmd_result: KernelMMDTestResult
    mean_sigma_rms: float
    mean_sigma_rice: float
    misfit_variance_ratio: float      # mean(max(0, sigma_rms^2 - sigma_rice^2)) / mean(sigma_rice^2)
    portmanteau_alarm_rate: float     # fraction of curves/grids exceeding portmanteau_alpha
    median_portmanteau_stat: float
    noise_scale_ratio: float          # mean_sigma_rice / reference_sigma_rice
    reasons: tuple[str, ...]


def multidim_tangent_residual_decomposition(
    theta_0: np.ndarray,
    mu_true: np.ndarray,
    forward_fn: Callable[[np.ndarray], np.ndarray],
    jacobian_fn: Callable[[np.ndarray], np.ndarray],
    sigma0: float = 0.0045,
    sigma_cov: np.ndarray | None = None,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    compute_exact_projection: bool = True,
) -> MultiDimAliasingDecomposition:
    """Compute exact p-dimensional tangent-residual split, stealth bound, and vector PAR."""
    th0 = np.asarray(theta_0, dtype=float).ravel()
    mu = np.asarray(mu_true, dtype=float).ravel()
    f0 = np.asarray(forward_fn(th0), dtype=float).ravel()
    j0 = np.asarray(jacobian_fn(th0), dtype=float)

    n_obs, n_params = j0.shape
    if f0.shape[0] != n_obs or mu.shape[0] != n_obs:
        raise ValueError(f"Dimension mismatch: J_0 is {j0.shape}, f0 is {f0.shape}, mu is {mu.shape}")
    if th0.shape[0] != n_params:
        raise ValueError(f"Parameter dimension mismatch: theta_0 has {th0.shape[0]}, J_0 has {n_params} cols")

    delta_mu = mu - f0
    u_svd, s_svd, vt_svd = np.linalg.svd(j0, full_matrices=False)
    sigma_min = float(s_svd[-1])
    sigma_max = float(s_svd[0])
    cond_num = sigma_max / max(sigma_min, 1e-15)

    # Moore-Penrose pseudoinverse and orthogonal tangent projection
    inv_s = np.where(s_svd > 1e-14, 1.0 / s_svd, 0.0)
    proj_coeffs = u_svd.T @ delta_mu
    linear_bias = vt_svd.T @ (inv_s * proj_coeffs)
    tangent_part = u_svd @ proj_coeffs
    residual_part = delta_mu - tangent_part

    tot_energy = float(np.dot(delta_mu, delta_mu))
    tan_energy = float(np.dot(tangent_part, tangent_part))
    tan_frac = tan_energy / tot_energy if tot_energy > 1e-20 else 0.0
    res_norm = float(np.linalg.norm(residual_part))
    stealth_bound = float(np.linalg.norm(tangent_part) / max(sigma_min, 1e-15))

    exact_bias: np.ndarray | None = None
    theta_eval = th0
    if compute_exact_projection:
        lsq_kwargs: dict = {
            "jac": lambda th: np.asarray(jacobian_fn(th), dtype=float),
            "ftol": 1e-11,
            "xtol": 1e-11,
            "gtol": 1e-11,
            "max_nfev": 300,
        }
        if bounds is not None:
            lsq_kwargs["bounds"] = bounds
        res = least_squares(lambda th: np.asarray(forward_fn(th), dtype=float).ravel() - mu, th0, **lsq_kwargs)
        theta_eval = res.x
        exact_bias = theta_eval - th0

    # Nominal CRLB at theta_0 and Gauss-Newton sandwich covariance at theta_eval
    reg = 1e-12 * np.eye(n_params)
    jtj0_inv = np.linalg.inv(j0.T @ j0 + reg)
    crlb_cov = (sigma0 ** 2) * jtj0_inv

    j_star = np.asarray(jacobian_fn(theta_eval), dtype=float)
    jtj_star_inv = np.linalg.inv(j_star.T @ j_star + reg)
    if sigma_cov is None:
        meat = (sigma0 ** 2) * (j_star.T @ j_star)
    else:
        meat = j_star.T @ np.asarray(sigma_cov, dtype=float) @ j_star
    sandwich_cov = jtj_star_inv @ meat @ jtj_star_inv

    bias_vec = exact_bias if exact_bias is not None else linear_bias
    crlb_diag = np.maximum(np.diag(crlb_cov), 1e-15)
    sand_diag = np.diag(sandwich_cov)
    excess_var = np.maximum(0.0, sand_diag - crlb_diag)
    par_per_coord = (bias_vec ** 2 + excess_var) / crlb_diag

    crlb_trace = max(float(np.trace(crlb_cov)), 1e-15)
    excess_trace = max(0.0, float(np.trace(sandwich_cov)) - crlb_trace)
    par_vector = (float(np.dot(bias_vec, bias_vec)) + excess_trace) / crlb_trace

    return MultiDimAliasingDecomposition(
        n_obs=n_obs,
        n_params=n_params,
        delta_mu=delta_mu,
        tangent_part=tangent_part,
        residual_part=residual_part,
        linear_bias=linear_bias,
        exact_bias=exact_bias,
        tangent_energy_fraction=tan_frac,
        residual_norm=res_norm,
        sigma_min_j0=sigma_min,
        condition_number_j0=cond_num,
        stealth_bias_bound=stealth_bound,
        crlb_cov=crlb_cov,
        sandwich_cov=sandwich_cov,
        par_per_coord=par_per_coord,
        par_vector=par_vector,
    )


# ---------------------------------------------------------------------------
# Canonical 2D Correlation Relaxometry Forward Operator (T1-T2 / 2D Laplace)
# ---------------------------------------------------------------------------

def default_2d_sensor_grid(
    n_t1: int = 12,
    n_t2: int = 12,
    t1_bounds: tuple[float, float] = (0.02, 6.0),
    t2_bounds: tuple[float, float] = (0.01, 10.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Return log-spaced 1D coordinate arrays (t1, t2) spanning an M1 x M2 2D decay grid."""
    t1 = np.geomspace(t1_bounds[0], t1_bounds[1], n_t1)
    t2 = np.geomspace(t2_bounds[0], t2_bounds[1], n_t2)
    return t1, t2


def forward_model_2d_relaxometry(theta: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Two-component 2D correlation relaxometry map f_0(t1, t2; theta) flattened in row-major order.

    Parameters
    ----------
    theta : array-like of shape (5,)
        (f1, r1_a, r1_b, r2_a, r2_b) where component 1 has weight f1 and rates (r1_a, r1_b)
        along axes (t1, t2), and component 2 has weight (1 - f1) and rates (r2_a, r2_b).
    """
    f1, r1a, r1b, r2a, r2b = np.asarray(theta, dtype=float).ravel()
    e1 = np.outer(np.exp(-r1a * t1), np.exp(-r1b * t2))
    e2 = np.outer(np.exp(-r2a * t1), np.exp(-r2b * t2))
    return (f1 * e1 + (1.0 - f1) * e2).ravel()


def forward_jacobian_2d_relaxometry(theta: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Exact analytical Jacobian of ``forward_model_2d_relaxometry`` of shape (M1 * M2, 5)."""
    f1, r1a, r1b, r2a, r2b = np.asarray(theta, dtype=float).ravel()
    t1_col = t1[:, None]
    t2_row = t2[None, :]
    e1 = np.exp(-r1a * t1_col - r1b * t2_row)
    e2 = np.exp(-r2a * t1_col - r2b * t2_row)

    df1 = (e1 - e2).ravel()
    dr1a = (-f1 * t1_col * e1).ravel()
    dr1b = (-f1 * t2_row * e1).ravel()
    dr2a = (-(1.0 - f1) * t1_col * e2).ravel()
    dr2b = (-(1.0 - f1) * t2_row * e2).ravel()
    return np.column_stack([df1, dr1a, dr1b, dr2a, dr2b])


def true_signal_2d_three_component(
    theta: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    epsilon: float,
    r3_pair: tuple[float, float] | None = None,
) -> np.ndarray:
    """True 3-component 2D correlation signal perturbing the 2-component model by fraction ``epsilon``."""
    f1, r1a, r1b, r2a, r2b = np.asarray(theta, dtype=float).ravel()
    f0 = forward_model_2d_relaxometry(theta, t1, t2)
    if epsilon <= 0.0:
        return f0
    if r3_pair is None:
        # Cross-correlated intermediate mode breaking 1D collinearity
        r3a = float(np.sqrt(r1a * r2a) * 1.45)
        r3b = float(np.sqrt(r1b * r2b) * 0.72)
    else:
        r3a, r3b = r3_pair
    e3 = np.outer(np.exp(-r3a * t1), np.exp(-r3b * t2)).ravel()
    return (1.0 - epsilon) * f0 + epsilon * e3


# ---------------------------------------------------------------------------
# Multi-Dimensional Residual Orthogonality & Recalibration Trigger
# ---------------------------------------------------------------------------

def rice_noise_std_2d(residual_grids: np.ndarray) -> np.ndarray:
    """2D discrete-Laplacian Rice/Immerkaer noise std estimator for (N, M1, M2) grids.

    For i.i.d. N(0, sigma^2) white noise, the 5-point interior Laplacian
      L_{i,j} = e_{i-1,j} + e_{i+1,j} + e_{i,j-1} + e_{i,j+1} - 4 e_{i,j}
    has E[L_{i,j}^2] = (1 + 1 + 1 + 1 + 16) sigma^2 = 20 sigma^2 while annihilating
    constant and affine structural trends and strongly suppressing smooth 2D misfit.
    """
    grids = np.asarray(residual_grids, dtype=float)
    single = grids.ndim == 2
    if single:
        grids = grids[None, :, :]
    if grids.shape[1] < 3 or grids.shape[2] < 3:
        raise ValueError("2D Rice estimator requires grid dimensions >= 3x3")
    lap = (
        grids[:, :-2, 1:-1]
        + grids[:, 2:, 1:-1]
        + grids[:, 1:-1, :-2]
        + grids[:, 1:-1, 2:]
        - 4.0 * grids[:, 1:-1, 1:-1]
    )
    sigma = np.sqrt(np.maximum(np.mean(lap ** 2, axis=(1, 2)) / 20.0, 1e-20))
    return float(sigma[0]) if single else sigma


def spatial_portmanteau_2d(unit_grids: np.ndarray) -> np.ndarray:
    """Scale-invariant 2D directional-lag portmanteau statistic (row, col, and diagonal lags).

    Returns a chi-squared-like statistic Q_{2D} ~ chi2(df=4) under i.i.d. unit-variance noise
    across lags {(1,0), (0,1), (1,1), (1,-1)}, strictly invariant to positive rescaling.
    """
    grids = np.asarray(unit_grids, dtype=float)
    single = grids.ndim == 2
    if single:
        grids = grids[None, :, :]
    n_obs, m1, m2 = grids.shape
    m_tot = m1 * m2
    denom = np.maximum(np.sum(grids ** 2, axis=(1, 2)), 1e-20)

    # Four orthogonal nearest-neighbor spatial lags
    pairs = [
        (grids[:, 1:, :], grids[:, :-1, :], (m1 - 1) * m2),
        (grids[:, :, 1:], grids[:, :, :-1], m1 * (m2 - 1)),
        (grids[:, 1:, 1:], grids[:, :-1, :-1], (m1 - 1) * (m2 - 1)),
        (grids[:, 1:, :-1], grids[:, :-1, 1:], (m1 - 1) * (m2 - 1)),
    ]
    q_stat = np.zeros(n_obs, dtype=float)
    for a, b, n_pairs in pairs:
        rho = np.sum(a * b, axis=(1, 2)) / denom
        # Under white noise Var(rho) ~ n_pairs / m_tot^2 -> (m_tot^2 / n_pairs) * rho^2 ~ chi2_1
        q_stat += ((m_tot ** 2) / max(n_pairs, 1)) * (rho ** 2)

    return float(q_stat[0]) if single else q_stat


def leverage_studentize_multidim(
    raw_residuals: np.ndarray,
    jacobians: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leverage-corrected and unit-RMS self-normalized residuals for (N, M) and (N, M, p).

    Returns ``(leverage_corrected, unit_studentized)``, each of shape ``(N, M)``.
    """
    raw_e = np.asarray(raw_residuals, dtype=float)
    jacs = np.asarray(jacobians, dtype=float)
    if raw_e.ndim == 1:
        raw_e = raw_e[None, :]
    if jacs.ndim == 2:
        jacs = jacs[None, :, :]

    n_samples, m_cnt = raw_e.shape
    p_dim = jacs.shape[2]
    lev_corr = np.empty_like(raw_e)
    reg = 1e-11 * np.eye(p_dim)

    for i in range(n_samples):
        j_i = jacs[i]
        jtj_inv = np.linalg.inv(j_i.T @ j_i + reg)
        h_diag = np.sum(j_i * (j_i @ jtj_inv), axis=1)
        lev_corr[i] = raw_e[i] / np.sqrt(np.maximum(1.0 - h_diag, 1e-4))

    rms = np.sqrt(np.maximum(np.mean(lev_corr ** 2, axis=1), 1e-20))
    unit_stud = lev_corr / rms[:, None]
    return lev_corr, unit_stud


def evaluate_recalibration_trigger(
    test_residuals: np.ndarray,
    test_jacobians: np.ndarray,
    ref_residuals: np.ndarray,
    ref_jacobians: np.ndarray,
    grid_shape: tuple[int, int] | None = None,
    config: RecalibrationTriggerConfig | None = None,
) -> RecalibrationDecision:
    """Evaluate the scale-invariant multi-dimensional residual-orthogonality recalibration gate.

    Supports both 1D/multi-channel vectors ``(N, M)`` (using Rice second-difference + Ljung-Box)
    and 2D sensor grids ``grid_shape = (M1, M2)`` (using 2D Laplacian Rice + 2D spatial
    portmanteau). Strictly invariant to pure white-noise variance inflation ``sigma -> c * sigma``.
    """
    cfg = config if config is not None else RecalibrationTriggerConfig()
    test_e = np.asarray(test_residuals, dtype=float)
    ref_e = np.asarray(ref_residuals, dtype=float)
    test_j = np.asarray(test_jacobians, dtype=float)
    ref_j = np.asarray(ref_jacobians, dtype=float)

    n_test, m_cnt = test_e.shape
    p_dim = test_j.shape[2]

    _, test_unit = leverage_studentize_multidim(test_e, test_j)
    _, ref_unit = leverage_studentize_multidim(ref_e, ref_j)

    dof = max(m_cnt - p_dim, 1)
    sigma_rms_test = np.sqrt(np.maximum(np.sum(test_e ** 2, axis=1) / dof, 1e-20))

    if grid_shape is not None:
        m1, m2 = grid_shape
        if m1 * m2 != m_cnt:
            raise ValueError(f"grid_shape={grid_shape} incompatible with M={m_cnt}")
        sigma_rice_test = rice_noise_std_2d(test_e.reshape(n_test, m1, m2))
        sigma_rice_ref = rice_noise_std_2d(ref_e.reshape(ref_e.shape[0], m1, m2))
        q_test = spatial_portmanteau_2d(test_unit.reshape(n_test, m1, m2))
        q_ref = spatial_portmanteau_2d(ref_unit.reshape(ref_e.shape[0], m1, m2))
        # Empirical reference threshold at 1 - portmanteau_alpha preserves exact finite-sample level
        q_thresh = float(np.quantile(q_ref, 1.0 - cfg.portmanteau_alpha))
        alarm_rate = float(np.mean(q_test > q_thresh))
    else:
        d2_test = test_e[:, 2:] - 2.0 * test_e[:, 1:-1] + test_e[:, :-2]
        d2_ref = ref_e[:, 2:] - 2.0 * ref_e[:, 1:-1] + ref_e[:, :-2]
        sigma_rice_test = np.sqrt(np.maximum(np.mean(d2_test ** 2, axis=1) / 6.0, 1e-20))
        sigma_rice_ref = np.sqrt(np.maximum(np.mean(d2_ref ** 2, axis=1) / 6.0, 1e-20))
        max_lag = min(8, max(m_cnt // 4, 2))
        q_test = ljung_box_statistic(test_unit, max_lag=max_lag)
        q_ref = ljung_box_statistic(ref_unit, max_lag=max_lag)
        q_thresh = float(np.quantile(q_ref, 1.0 - cfg.portmanteau_alpha))
        alarm_rate = float(np.mean(q_test > q_thresh))

    mean_rms = float(np.mean(sigma_rms_test))
    mean_rice = float(np.mean(sigma_rice_test))
    ref_rice = float(np.mean(sigma_rice_ref))
    noise_ratio = mean_rice / max(ref_rice, 1e-15)

    misfit_var = np.maximum(0.0, sigma_rms_test ** 2 - sigma_rice_test ** 2)
    misfit_ratio = float(np.mean(misfit_var)) / max(float(np.mean(sigma_rice_test ** 2)), 1e-20)

    mmd_res = kernel_mmd_residual_test(
        test_unit,
        ref_unit,
        alpha=cfg.mmd_alpha,
        n_permutations=cfg.n_permutations,
        seed=cfg.seed,
    )

    reasons: list[str] = []
    if not mmd_res.rejected and alarm_rate <= cfg.portmanteau_alarm_fraction:
        action: RecalibrationAction = "TRUST_SYNTHETIC"
        reasons.append("Residuals consistent with leverage-projected white noise")
        if abs(noise_ratio - 1.0) > 0.25:
            reasons.append(f"Pure noise-scale shift detected ({noise_ratio:.2f}x); update sigma_0 without model expansion")
    elif (
        (mmd_res.rejected and misfit_ratio >= cfg.severe_misfit_var_ratio)
        or (mmd_res.rejected and mmd_res.mmd2 >= cfg.severe_mmd2_threshold and alarm_rate >= 0.50)
    ):
        action = "EXPAND_FORWARD_MODEL"
        reasons.append(f"Cohort Kernel MMD rejected orthogonality (MMD^2={mmd_res.mmd2:.4f}, p={mmd_res.p_value:.4f})")
        reasons.append(
            f"Severe structural misfit-to-noise ratio ({misfit_ratio:.3f}) and portmanteau alarm rate ({alarm_rate:.3f})"
        )
    else:
        action = "MONDRIAN_STRATIFY"
        reasons.append(f"Moderate/heterogeneous structural discrepancy detected (MMD^2={mmd_res.mmd2:.4f}, p={mmd_res.p_value:.4f})")
        reasons.append(f"Trigger residual-stratified Mondrian oracle conformal calibration (alarm_rate={alarm_rate:.3f})")

    return RecalibrationDecision(
        action=action,
        mmd_result=mmd_res,
        mean_sigma_rms=mean_rms,
        mean_sigma_rice=mean_rice,
        misfit_variance_ratio=misfit_ratio,
        portmanteau_alarm_rate=alarm_rate,
        median_portmanteau_stat=float(np.median(q_test)),
        noise_scale_ratio=noise_ratio,
        reasons=tuple(reasons),
    )
