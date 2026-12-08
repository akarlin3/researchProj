"""Fisher-CRLB identifiability floors and misspecification parameter-aliasing quantification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from .obs_sim import (
    DEFAULT_SEED,
    StellarObservationBatch,
    forward_observables,
    generate_astrophysical_batch,
)


@dataclass(frozen=True)
class AliasingRegimeMetrics:
    """CRLB precision, extinction-temperature degeneracy, aliasing bias, and CI coverage."""

    snr_scale: float
    misspec_eps: float
    crlb_parallax_mas: float
    crlb_av_mag: float
    teff_av_corr: float
    analytic_alias_av_bias: float
    empirical_av_bias: float
    empirical_av_rmse: float
    coverage_90_av: float
    coverage_90_parallax: float


def compute_jacobian(theta: np.ndarray, step: float = 1e-5) -> np.ndarray:
    """Central-difference Jacobian d mu / d theta of the assumed R_V = 3.1 forward model."""
    theta = np.asarray(theta, dtype=float)
    y0 = forward_observables(theta, r_v=3.1, misspec_eps=0.0)
    jac = np.zeros((y0.size, theta.size), dtype=float)
    for j in range(theta.size):
        delta = np.zeros_like(theta)
        delta[j] = step
        y_plus = forward_observables(theta + delta, r_v=3.1, misspec_eps=0.0)
        y_minus = forward_observables(theta - delta, r_v=3.1, misspec_eps=0.0)
        jac[:, j] = (y_plus - y_minus) / (2.0 * step)
    return jac


def compute_fisher_and_aliasing(
    theta: np.ndarray,
    obs_sigma: np.ndarray,
    misspec_eps: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (crlb_cov, crlb_std, analytic_aliasing_shift) under assumed R_V = 3.1 model."""
    jac = compute_jacobian(theta)
    inv_var = 1.0 / np.maximum(obs_sigma**2, 1e-16)
    weighted_jac = jac * inv_var[:, None]
    fisher = jac.T @ weighted_jac + 1e-12 * np.eye(theta.size)
    cov = np.linalg.inv(fisher)
    crlb_std = np.sqrt(np.maximum(np.diag(cov), 1e-16))

    mu_true = forward_observables(theta, r_v=3.1, misspec_eps=misspec_eps)
    mu_assumed = forward_observables(theta, r_v=3.1, misspec_eps=0.0)
    delta_mu = mu_true - mu_assumed
    alias_shift = cov @ (jac.T @ (inv_var * delta_mu))
    return cov, crlb_std, alias_shift


def fit_wls_astrophysical(y_obs: np.ndarray, obs_sigma: np.ndarray) -> np.ndarray:
    """Fit assumed R_V = 3.1 forward model via bounded weighted nonlinear least squares."""
    x0 = np.array([max(float(y_obs[0]), 0.2), 4.5, 5.8, 1.0], dtype=float)
    bounds_lo = np.array([0.08, -2.0, 3.1, 0.0], dtype=float)
    bounds_hi = np.array([25.0, 12.0, 11.8, 5.8], dtype=float)

    def _resid(th: np.ndarray) -> np.ndarray:
        pred = forward_observables(th, r_v=3.1, misspec_eps=0.0)
        return (pred - y_obs) / obs_sigma

    sol = least_squares(_resid, x0=x0, bounds=(bounds_lo, bounds_hi), method="trf")
    return sol.x


def evaluate_batch(batch: StellarObservationBatch) -> AliasingRegimeMetrics:
    """Evaluate Fisher-CRLB bounds, WLS parameter aliasing, and 90% Gaussian CI coverage."""
    n = batch.theta_true.shape[0]
    z90 = float(norm.ppf(0.95))

    hats = np.zeros_like(batch.theta_true)
    stds = np.zeros_like(batch.theta_true)
    alias_preds = np.zeros_like(batch.theta_true)
    corrs_teff_av = np.zeros(n, dtype=float)

    for i in range(n):
        th_i = batch.theta_true[i]
        sig_i = batch.obs_sigma[i]
        cov_i, std_i, alias_i = compute_fisher_and_aliasing(
            th_i, sig_i, misspec_eps=batch.misspec_eps
        )
        stds[i] = std_i
        alias_preds[i] = alias_i
        denom = max(np.sqrt(cov_i[2, 2] * cov_i[3, 3]), 1e-16)
        corrs_teff_av[i] = cov_i[2, 3] / denom
        hats[i] = fit_wls_astrophysical(batch.obs_noisy[i], sig_i)

    # Evaluate local CRLB standard error at estimated parameter for realistic plug-in CI
    hat_stds = np.zeros_like(stds)
    for i in range(n):
        _, hat_std_i, _ = compute_fisher_and_aliasing(hats[i], batch.obs_sigma[i], misspec_eps=0.0)
        hat_stds[i] = hat_std_i

    err = hats - batch.theta_true
    cov90_par = float(np.mean(np.abs(err[:, 0]) <= z90 * hat_stds[:, 0]))
    cov90_av = float(np.mean(np.abs(err[:, 3]) <= z90 * hat_stds[:, 3]))

    return AliasingRegimeMetrics(
        snr_scale=batch.snr_scale,
        misspec_eps=batch.misspec_eps,
        crlb_parallax_mas=float(np.mean(stds[:, 0])),
        crlb_av_mag=float(np.mean(stds[:, 3])),
        teff_av_corr=float(np.mean(corrs_teff_av)),
        analytic_alias_av_bias=float(np.mean(alias_preds[:, 3])),
        empirical_av_bias=float(np.mean(err[:, 3])),
        empirical_av_rmse=float(np.sqrt(np.mean(err[:, 3] ** 2))),
        coverage_90_av=cov90_av,
        coverage_90_parallax=cov90_par,
    )


def run_parallax_benchmark(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run deterministic astrophysical CRLB & misspecification aliasing campaign."""
    regimes = [
        ("clean_low_snr", 0.6, 0.00),
        ("clean_high_snr", 2.4, 0.00),
        ("misspec_low_snr", 0.6, 0.28),
        ("misspec_high_snr", 2.4, 0.28),
    ]

    results_by_regime: dict[str, dict[str, float]] = {}
    for idx, (label, snr_s, eps) in enumerate(regimes):
        batch = generate_astrophysical_batch(
            seed=int(seed) + 31 * idx,
            n_targets=180,
            snr_scale=snr_s,
            misspec_eps=eps,
        )
        r = evaluate_batch(batch)
        results_by_regime[label] = {
            "snr_scale": round(r.snr_scale, 4),
            "misspec_eps": round(r.misspec_eps, 4),
            "crlb_parallax_mas": round(r.crlb_parallax_mas, 5),
            "crlb_av_mag": round(r.crlb_av_mag, 5),
            "teff_av_corr": round(r.teff_av_corr, 5),
            "analytic_alias_av_bias": round(r.analytic_alias_av_bias, 5),
            "empirical_av_bias": round(r.empirical_av_bias, 5),
            "empirical_av_rmse": round(r.empirical_av_rmse, 5),
            "coverage_90_av": round(r.coverage_90_av, 5),
            "coverage_90_parallax": round(r.coverage_90_parallax, 5),
        }

    c_lo = results_by_regime["clean_low_snr"]
    c_hi = results_by_regime["clean_high_snr"]
    m_lo = results_by_regime["misspec_low_snr"]
    m_hi = results_by_regime["misspec_high_snr"]

    crlb_shrink_ratio = round(c_lo["crlb_av_mag"] / max(c_hi["crlb_av_mag"], 1e-12), 4)
    alias_to_crlb_hi = round(abs(m_hi["empirical_av_bias"]) / max(m_hi["crlb_av_mag"], 1e-12), 4)

    metrics = {
        "n_targets_per_regime": 180,
        "n_bands": 6,
        "nominal_coverage": 0.90,
        "clean_low_crlb_av": c_lo["crlb_av_mag"],
        "clean_high_crlb_av": c_hi["crlb_av_mag"],
        "crlb_snr_shrink_ratio": crlb_shrink_ratio,
        "teff_av_degeneracy_corr": c_hi["teff_av_corr"],
        "clean_high_cov90_av": c_hi["coverage_90_av"],
        "clean_high_cov90_parallax": c_hi["coverage_90_parallax"],
        "misspec_low_cov90_av": m_lo["coverage_90_av"],
        "misspec_high_cov90_av": m_hi["coverage_90_av"],
        "misspec_analytic_bias_av": m_hi["analytic_alias_av_bias"],
        "misspec_empirical_bias_av": m_hi["empirical_av_bias"],
        "misspec_high_rmse_av": m_hi["empirical_av_rmse"],
        "alias_to_crlb_ratio_high_snr": alias_to_crlb_hi,
    }

    refutations = {
        "R1_well_specified_achieves_nominal_crlb_coverage": bool(
            0.84 <= c_hi["coverage_90_av"] <= 0.96
            and abs(crlb_shrink_ratio - 4.0) < 0.25
        ),
        "R2_tangent_aliasing_matches_empirical_wls_bias": bool(
            abs(m_hi["empirical_av_bias"]) > 0.08
            and abs(m_hi["empirical_av_bias"] - m_hi["analytic_alias_av_bias"]) < 0.06
        ),
        "R3_high_snr_amplifies_misspecification_undercoverage": bool(
            m_hi["coverage_90_av"] < m_lo["coverage_90_av"] - 0.15
            and m_hi["coverage_90_av"] < 0.35
        ),
    }

    return {
        "project": "Parallax",
        "division": "Division 15 — Astrophysics Research",
        "status": "In Drafting",
        "seed": int(seed),
        "rng": "PCG64",
        "synthetic_only": True,
        "parameters": {
            "n_targets_per_regime": 180,
            "bands_um": [0.44, 0.55, 0.65, 0.80, 1.25, 2.15],
            "assumed_rv": 3.1,
            "misspec_eps_high": 0.28,
        },
        "metrics": metrics,
        "regimes": results_by_regime,
        "refutation_checks": refutations,
    }
