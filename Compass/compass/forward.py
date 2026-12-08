"""Bi-exponential IVIM forward model, analytic Fisher information, and bounded NLLS fitter."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

# Parameter ordering: [S0, f, D, D_star]
PARAM_LOWER = np.array([0.5, 0.01, 2.0e-4, 4.0e-3], dtype=np.float64)
PARAM_UPPER = np.array([1.5, 0.50, 3.5e-3, 8.0e-2], dtype=np.float64)
PARAM_BOUNDS = (PARAM_LOWER, PARAM_UPPER)

# Relative-scale diagonal for numerical conditioning of Fisher matrices & NLLS x_scale
PARAM_SCALE = np.array([1.0, 0.2, 1.0e-3, 2.5e-2], dtype=np.float64)


@dataclass(frozen=True)
class IVIMParams:
    """Ground-truth or estimated bi-exponential IVIM parameters."""

    s0: float
    f: float
    d: float
    d_star: float

    def as_array(self) -> np.ndarray:
        return np.array([self.s0, self.f, self.d, self.d_star], dtype=np.float64)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "IVIMParams":
        return cls(s0=float(arr[0]), f=float(arr[1]), d=float(arr[2]), d_star=float(arr[3]))


def ivim_signal(b_values: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Evaluate noise-free bi-exponential IVIM signal S(b; S0, f, D, D*)."""
    b = np.asarray(b_values, dtype=np.float64)
    s0, f, d, d_star = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
    return s0 * ((1.0 - f) * np.exp(-b * d) + f * np.exp(-b * d_star))


def ivim_jacobian(b_values: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Analytic Jacobian dS/d(S0, f, D, D*) of shape (len(b_values), 4)."""
    b = np.asarray(b_values, dtype=np.float64)
    s0, f, d, d_star = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
    e_d = np.exp(-b * d)
    e_ds = np.exp(-b * d_star)
    jac = np.empty((b.size, 4), dtype=np.float64)
    jac[:, 0] = (1.0 - f) * e_d + f * e_ds
    jac[:, 1] = s0 * (e_ds - e_d)
    jac[:, 2] = -s0 * (1.0 - f) * b * e_d
    jac[:, 3] = -s0 * f * b * e_ds
    return jac


def simulate_rician_signal(
    b_values: np.ndarray,
    theta: np.ndarray,
    snr: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate Rician-corrupted magnitude diffusion-MRI measurements at given SNR."""
    clean = ivim_signal(b_values, theta)
    sigma = float(theta[0]) / float(snr)
    n1 = rng.normal(0.0, sigma, size=clean.shape)
    n2 = rng.normal(0.0, sigma, size=clean.shape)
    return np.hypot(clean + n1, n2)


def fisher_information(
    b_values: np.ndarray,
    theta: np.ndarray,
    sigma: float,
    prior_prec: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Gaussian-approximation Fisher Information Matrix I(b; theta)."""
    jac = ivim_jacobian(b_values, theta)
    fim = (jac.T @ jac) / (sigma * sigma)
    if prior_prec is not None:
        fim = fim + prior_prec
    return fim


def crlb_covariance(
    b_values: np.ndarray,
    theta: np.ndarray,
    sigma: float,
    ridge: float = 1e-9,
) -> np.ndarray:
    """Return scaled-regularized Cramér-Rao covariance matrix I^{-1}."""
    fim = fisher_information(b_values, theta, sigma)
    # Work in dimensionless scaled coordinates for numerical stability
    s = PARAM_SCALE
    fim_s = (s[:, None] * fim) * s[None, :]
    fim_s = fim_s + ridge * np.eye(4, dtype=np.float64)
    cov_s = np.linalg.inv(fim_s)
    return (s[:, None] * cov_s) * s[None, :]


def crlb_dstar_relative(b_values: np.ndarray, theta: np.ndarray, sigma: float) -> float:
    """Return relative Cramér-Rao standard deviation sqrt(CRLB(D*)) / D*."""
    cov = crlb_covariance(b_values, theta, sigma)
    var_ds = max(float(cov[3, 3]), 0.0)
    return float(np.sqrt(var_ds) / max(float(theta[3]), 1e-8))


def is_dstar_railed(d_star_hat: float, tol: float = 0.02) -> bool:
    """Return True if estimated D* hits either lower or upper parameter bound."""
    lo, hi = float(PARAM_LOWER[3]), float(PARAM_UPPER[3])
    return (d_star_hat <= lo * (1.0 + tol)) or (d_star_hat >= hi * (1.0 - tol))


def _segmented_warm_start(b_values: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fast segmented log-linear warm start for IVIM bi-exponential fitting."""
    b = np.asarray(b_values, dtype=np.float64)
    y_pos = np.maximum(np.asarray(y, dtype=np.float64), 1e-6)
    s0_est = float(np.clip(y_pos[np.argmin(b)], PARAM_LOWER[0], PARAM_UPPER[0]))

    hi_mask = b >= 200.0
    if np.count_nonzero(hi_mask) >= 2:
        b_hi = b[hi_mask]
        ly_hi = np.log(y_pos[hi_mask] / s0_est)
        b_mean = float(np.mean(b_hi))
        ly_mean = float(np.mean(ly_hi))
        xm = b_hi - b_mean
        denom = float(np.dot(xm, xm))
        if denom > 0.0:
            slope = float(np.dot(xm, ly_hi - ly_mean) / denom)
            intercept = ly_mean - slope * b_mean
            d_est = float(np.clip(-slope, PARAM_LOWER[2], PARAM_UPPER[2]))
            f_est = float(np.clip(1.0 - np.exp(intercept), 0.04, 0.42))
        else:
            d_est = 1.1e-3
            f_est = 0.18
    else:
        d_est = 1.1e-3
        f_est = 0.18

    ds_cands = np.array((0.008, 0.015, 0.025, 0.040, 0.060), dtype=np.float64)
    base = (1.0 - f_est) * np.exp(-b * d_est)
    preds = s0_est * (base[None, :] + f_est * np.exp(-np.outer(ds_cands, b)))
    sses = np.sum((preds - y_pos[None, :]) ** 2, axis=1)
    best_ds = float(ds_cands[int(np.argmin(sses))])

    return np.array([s0_est, f_est, d_est, best_ds], dtype=np.float64)


def fit_ivim_nlls(
    b_values: np.ndarray,
    y: np.ndarray,
    x0: np.ndarray | None = None,
    max_nfev: int = 80,
) -> tuple[np.ndarray, bool]:
    """Bounded trust-region reflective NLLS fit with analytic Jacobian.

    Returns (theta_hat, dstar_railed).
    """
    b = np.asarray(b_values, dtype=np.float64)
    y_obs = np.asarray(y, dtype=np.float64)
    init = _segmented_warm_start(b, y_obs) if x0 is None else np.clip(x0, PARAM_LOWER * 1.001, PARAM_UPPER * 0.999)

    def residuals(theta: np.ndarray) -> np.ndarray:
        return ivim_signal(b, theta) - y_obs

    def jac(theta: np.ndarray) -> np.ndarray:
        return ivim_jacobian(b, theta)

    res = least_squares(
        residuals,
        init,
        jac=jac,
        bounds=PARAM_BOUNDS,
        method="trf",
        x_scale=PARAM_SCALE,
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-7,
        max_nfev=max_nfev,
    )
    theta_hat = res.x.astype(np.float64)
    return theta_hat, is_dstar_railed(float(theta_hat[3]))
