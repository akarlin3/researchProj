"""Analytical decomposition of misspecified inverse-problem uncertainty (Project Procrustes).

Establishes three theoretical pillars for nonlinear parameter inversion under structural
forward-model or likelihood misspecification:
  1. Tangent-Residual Decomposition: Any deterministic model discrepancy
     Delta_mu = mu_true - f_0(theta_0) splits orthogonally via P_{J_0} = J_0 (J_0^T J_0)^{-1} J_0^T
     into an invisible tangent component P_{J_0} Delta_mu (which aliases linearly into parameter
     bias b = theta*(P_true) - theta_0 ≈ J_0^+ Delta_mu) and an observable orthogonal residual
     (I - P_{J_0}) Delta_mu.
  2. Exact Bias-Variance Decomposition: Around the pseudo-true projection theta*(P_true),
     total estimation MSE decomposes into Huber-White sandwich variance V_* plus squared
     structural projection bias ||theta*(P_true) - theta_0||^2.
  3. Procrustes Aliasing Ratio (PAR) & Coverage/Width Laws: Closed-form integral equations
     predicting (i) synthetic-to-real coverage collapse and (ii) oracle-calibrated global width
     inflation and conditional coverage loss along latent physical coordinates z.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

from procrustes.dgp import (
    FIT_BOUNDS_HIGH,
    FIT_BOUNDS_LOW,
    PRIMARY_PARAM_INDEX,
    DGPConfig,
    default_sensor_grid,
    forward_hessian,
    forward_jacobian,
    forward_model,
    heterogeneity_profile,
    noise_covariance,
    sample_prior_parameters,
    true_mean_signal,
)


@dataclass(frozen=True)
class TangentResidualDecomposition:
    """Orthogonal split of model discrepancy Delta_mu = mu_true - f_0(theta_0)."""

    delta_mu: np.ndarray            # (M,) full signal discrepancy
    tangent_part: np.ndarray        # (M,) P_{J_0} Delta_mu (invisible in fit residuals)
    residual_part: np.ndarray       # (M,) (I - P_{J_0}) Delta_mu (observable misfit)
    linear_bias: np.ndarray         # (3,) first-order bias J_0^+ Delta_mu
    exact_bias: np.ndarray          # (3,) exact nonlinear projection bias theta* - theta_0
    tangent_energy_fraction: float  # ||P_{J_0} Delta_mu||^2 / ||Delta_mu||^2
    sigma_min_j0: float             # smallest singular value of J_0
    stealth_bias_bound: float       # ||Delta_mu_parallel||_2 / sigma_min(J_0)


@dataclass(frozen=True)
class TheoreticalAliasingSummary:
    """Population analytical decomposition and Procrustes Aliasing Ratio at a given epsilon."""

    family: str
    epsilon: float
    alpha: float
    param_index: int
    mean_crlb_var: float
    mean_sandwich_var: float
    mean_sq_bias: float
    total_analytical_mse: float
    vector_sq_bias: float
    vector_sandwich_trace: float
    vector_crlb_trace: float
    par_total: float                # Excess (bias^2 + excess var) / nominal CRLB variance
    par_bias_to_var: float          # E[b_j^2] / E[V_{*,jj}]
    par_bias_fraction: float        # E[b_j^2] / (E[V_{*,jj}] + E[b_j^2])
    par_vector: float               # Vector Procrustes Aliasing Ratio across theta in R^3
    mean_tangent_energy_fraction: float
    predicted_synthetic_coverage: float
    predicted_oracle_half_width: float
    predicted_width_inflation: float
    predicted_tercile_coverage: tuple[float, float, float]


def pseudo_true_projection(
    mu_true: np.ndarray,
    t: np.ndarray,
    theta_init: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact noiseless L2 projection theta*(P_true) = argmin_theta ||mu_true - f_0(theta)||_2^2."""
    mu_arr = np.asarray(mu_true, dtype=float)
    t_arr = np.asarray(t, dtype=float)
    single = mu_arr.ndim == 1
    if single:
        mu_arr = mu_arr[None, :]

    n_samples = mu_arr.shape[0]
    out = np.empty((n_samples, 3), dtype=float)

    default_starts = [
        np.array([0.55, 0.35, 4.5], dtype=float),
        np.array([0.65, 0.25, 5.5], dtype=float),
    ]

    for i in range(n_samples):
        target = mu_arr[i]
        starts = list(default_starts)
        if theta_init is not None:
            th0 = theta_init if np.asarray(theta_init).ndim == 1 else theta_init[i]
            starts.insert(0, np.clip(th0, FIT_BOUNDS_LOW + 1e-4, FIT_BOUNDS_HIGH - 1e-4))

        best = None
        for x0 in starts:
            res = least_squares(
                lambda th: forward_model(th, t_arr) - target,
                x0,
                jac=lambda th: forward_jacobian(th, t_arr),
                bounds=(FIT_BOUNDS_LOW, FIT_BOUNDS_HIGH),
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
                max_nfev=300,
            )
            if best is None or res.cost < best.cost:
                best = res
            if best.cost < 1e-9:
                break
        assert best is not None
        out[i] = best.x

    return out[0] if single else out


def tangent_residual_decomposition(
    theta_0: np.ndarray,
    mu_true: np.ndarray,
    t: np.ndarray,
) -> TangentResidualDecomposition:
    """Orthogonally decompose model discrepancy into tangent bias vs observable residual."""
    th0 = np.asarray(theta_0, dtype=float)
    mu = np.asarray(mu_true, dtype=float)
    t_arr = np.asarray(t, dtype=float)

    f0 = forward_model(th0, t_arr)
    delta_mu = mu - f0
    j0 = forward_jacobian(th0, t_arr)
    u_svd, s_svd, vt_svd = np.linalg.svd(j0, full_matrices=False)
    sigma_min = float(s_svd[-1])

    # Moore-Penrose pseudoinverse J_0^+ and orthogonal projector P_{J_0} = U U^T
    linear_bias = vt_svd.T @ ((u_svd.T @ delta_mu) / s_svd)
    tangent_part = u_svd @ (u_svd.T @ delta_mu)
    residual_part = delta_mu - tangent_part

    theta_star = pseudo_true_projection(mu, t_arr, theta_init=th0)
    exact_bias = theta_star - th0

    tot_energy = float(np.dot(delta_mu, delta_mu))
    tan_energy = float(np.dot(tangent_part, tangent_part))
    tan_frac = tan_energy / tot_energy if tot_energy > 1e-20 else 0.0
    stealth_bound = float(np.linalg.norm(tangent_part) / max(sigma_min, 1e-15))

    return TangentResidualDecomposition(
        delta_mu=delta_mu,
        tangent_part=tangent_part,
        residual_part=residual_part,
        linear_bias=linear_bias,
        exact_bias=exact_bias,
        tangent_energy_fraction=tan_frac,
        sigma_min_j0=sigma_min,
        stealth_bias_bound=stealth_bound,
    )


def crlb_covariance(theta_0: np.ndarray, t: np.ndarray, sigma0: float) -> np.ndarray:
    """Nominal i.i.d. Gaussian Fisher / Cramer-Rao lower bound covariance sigma0^2 (J_0^T J_0)^{-1}."""
    j0 = forward_jacobian(theta_0, t)
    jtj = j0.T @ j0
    return (sigma0 ** 2) * np.linalg.inv(jtj + 1e-12 * np.eye(3))


def misspecified_sandwich_covariance(
    theta_star: np.ndarray,
    mu_true: np.ndarray,
    t: np.ndarray,
    sigma_cov: np.ndarray,
) -> np.ndarray:
    """Exact Huber-White misspecified M-estimator covariance H_*^{-1} J_*^T Sigma J_* H_*^{-1}."""
    j_star = forward_jacobian(theta_star, t)
    resid_star = np.asarray(mu_true, dtype=float) - forward_model(theta_star, t)
    hess_terms = forward_hessian(theta_star, t)  # (M, 3, 3)
    curvature = np.einsum("m,mij->ij", resid_star, hess_terms)
    h_star = (j_star.T @ j_star) - curvature
    # Stabilize against extreme curvature while keeping exact interior derivatives
    eigvals = np.linalg.eigvalsh(h_star)
    if eigvals[0] <= 1e-8:
        h_star = j_star.T @ j_star + 1e-8 * np.eye(3)
    h_inv = np.linalg.inv(h_star)
    meat = j_star.T @ sigma_cov @ j_star
    return h_inv @ meat @ h_inv


def folded_normal_coverage(
    half_width: np.ndarray | float,
    bias: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Exact probability P(|b + std * Z| <= half_width) for Z ~ N(0, 1)."""
    s = np.maximum(np.asarray(std, dtype=float), 1e-12)
    b = np.asarray(bias, dtype=float)
    q = np.asarray(half_width, dtype=float)
    return norm.cdf((q - b) / s) - norm.cdf((-q - b) / s)


def solve_oracle_conformal_quantile(
    bias: np.ndarray,
    std: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Solve population coverage integral E[Phi((q - b)/s) - Phi((-q - b)/s)] = 1 - alpha."""
    target = 1.0 - alpha
    upper = float(np.max(np.abs(bias)) + 6.0 * np.max(std) + 1e-4)

    def obj(q: float) -> float:
        return float(np.mean(folded_normal_coverage(q, bias, std))) - target

    return float(brentq(obj, 0.0, upper, xtol=1e-9))


def analytical_error_decomposition(
    config: DGPConfig,
    alpha: float = 0.10,
    param_index: int = PRIMARY_PARAM_INDEX,
    n_quad: int = 600,
    seed: int = 20261111,
) -> TheoreticalAliasingSummary:
    """Compute population bias-variance decomposition, Procrustes Aliasing Ratio, and coverage laws."""
    rng = np.random.default_rng(seed)
    t = default_sensor_grid(config.n_sensors, config.t_min, config.t_max)
    theta_0, z = sample_prior_parameters(n_quad, rng)
    eps_loc = config.epsilon * heterogeneity_profile(z, config.heterogeneous)
    mu_true = true_mean_signal(
        theta_0,
        t,
        family=config.family,
        eps_local=eps_loc,
        spectrum_mode=config.spectrum_mode,
    )
    theta_star = pseudo_true_projection(mu_true, t, theta_init=theta_0)
    bias_vec = theta_star - theta_0  # (N, 3)

    crlb_vars = np.empty(n_quad, dtype=float)
    sand_vars = np.empty(n_quad, dtype=float)
    crlb_traces = np.empty(n_quad, dtype=float)
    sand_traces = np.empty(n_quad, dtype=float)
    tan_fracs = np.empty(n_quad, dtype=float)

    for i in range(n_quad):
        c_cov = crlb_covariance(theta_0[i], t, config.sigma0)
        sig_cov = noise_covariance(t, config.sigma0, config.family, float(eps_loc[i]))
        s_cov = misspecified_sandwich_covariance(theta_star[i], mu_true[i], t, sig_cov)

        crlb_vars[i] = c_cov[param_index, param_index]
        sand_vars[i] = s_cov[param_index, param_index]
        crlb_traces[i] = np.trace(c_cov)
        sand_traces[i] = np.trace(s_cov)

        if config.epsilon > 0.0 and config.family != "correlated_noise":
            decomp = tangent_residual_decomposition(theta_0[i], mu_true[i], t)
            tan_fracs[i] = decomp.tangent_energy_fraction
        else:
            tan_fracs[i] = 0.0

    b_j = bias_vec[:, param_index]
    std_crlb = np.sqrt(np.maximum(crlb_vars, 1e-15))
    std_sand = np.sqrt(np.maximum(sand_vars, 1e-15))

    mean_crlb_var = float(np.mean(crlb_vars))
    mean_sand_var = float(np.mean(sand_vars))
    mean_sq_bias = float(np.mean(b_j ** 2))
    total_mse = mean_sand_var + mean_sq_bias

    vec_sq_bias = float(np.mean(np.sum(bias_vec ** 2, axis=1)))
    vec_sand_tr = float(np.mean(sand_traces))
    vec_crlb_tr = float(np.mean(crlb_traces))

    excess_var = float(np.mean(np.maximum(0.0, sand_vars - crlb_vars)))
    par_total = (mean_sq_bias + excess_var) / max(mean_crlb_var, 1e-15)
    par_bias_to_var = mean_sq_bias / max(mean_sand_var, 1e-15)
    par_bias_fraction = mean_sq_bias / max(total_mse, 1e-15)

    excess_vec_var = float(np.mean(np.maximum(0.0, sand_traces - crlb_traces)))
    par_vector = (vec_sq_bias + excess_vec_var) / max(vec_crlb_tr, 1e-15)

    # Baseline (epsilon=0) synthetic Split Conformal global quantile q_0
    q_syn_0 = solve_oracle_conformal_quantile(np.zeros_like(b_j), std_crlb, alpha=alpha)
    pred_syn_cov = float(np.mean(folded_normal_coverage(q_syn_0, b_j, std_sand)))

    # Oracle Split Conformal global quantile q_oracle(epsilon)
    q_oracle_eps = solve_oracle_conformal_quantile(b_j, std_sand, alpha=alpha)
    width_inflation = q_oracle_eps / max(q_syn_0, 1e-15)

    # Conditional coverage across latent z terciles under oracle calibration
    cov_per_sample = folded_normal_coverage(q_oracle_eps, b_j, std_sand)
    cuts = np.quantile(z, [1.0 / 3.0, 2.0 / 3.0])
    bins = np.digitize(z, cuts)
    tercile_cov = (
        float(np.mean(cov_per_sample[bins == 0])),
        float(np.mean(cov_per_sample[bins == 1])),
        float(np.mean(cov_per_sample[bins == 2])),
    )

    pos_mask = eps_loc > 1e-8
    mean_tan = float(np.mean(tan_fracs[pos_mask])) if np.any(pos_mask) else 0.0

    return TheoreticalAliasingSummary(
        family=config.family,
        epsilon=config.epsilon,
        alpha=alpha,
        param_index=param_index,
        mean_crlb_var=mean_crlb_var,
        mean_sandwich_var=mean_sand_var,
        mean_sq_bias=mean_sq_bias,
        total_analytical_mse=total_mse,
        vector_sq_bias=vec_sq_bias,
        vector_sandwich_trace=vec_sand_tr,
        vector_crlb_trace=vec_crlb_tr,
        par_total=par_total,
        par_bias_to_var=par_bias_to_var,
        par_bias_fraction=par_bias_fraction,
        par_vector=par_vector,
        mean_tangent_energy_fraction=mean_tan,
        predicted_synthetic_coverage=pred_syn_cov,
        predicted_oracle_half_width=q_oracle_eps,
        predicted_width_inflation=width_inflation,
        predicted_tercile_coverage=tercile_cov,
    )
