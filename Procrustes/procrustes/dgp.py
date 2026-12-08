"""Data-generating processes (DGPs) for multi-compartment relaxometry and kinetics.

Frames controlled structural forward-model and noise-model misspecification (epsilon >= 0)
around a canonical two-compartment exponential decay inverse problem:

    f_0(t; theta) = w_1 * exp(-r_1 * t) + (1 - w_1) * exp(-r_2 * t),
    theta = (w_1, r_1, r_2),   0 < w_1 < 1,   0 < r_1 < r_2.

Three misspecification families reduce identically to the well-specified Gaussian
two-compartment model at epsilon = 0:
  (a) 'three_compartment': True 3-compartment / continuous-spectrum decay fit by f_0.
  (b) 'power_law_tail': True anomalous Pareto/Becquerel algebraic tail fit by f_0.
  (c) 'correlated_noise': True AR(1) non-stationary sensor noise fit under i.i.d. Gaussian likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import least_squares

DGPFamily = Literal["three_compartment", "power_law_tail", "correlated_noise"]

PARAM_NAMES: tuple[str, str, str] = ("w1", "r1", "r2")
PRIMARY_PARAM_INDEX: int = 1  # r1: primary slow relaxation/kinetic rate

# Physical prior support for well-conditioned 2-compartment systems (r2 / r1 >= 5.45)
PRIOR_LOW = np.array([0.40, 0.20, 3.00], dtype=float)
PRIOR_HIGH = np.array([0.75, 0.55, 7.00], dtype=float)

# Parameter bounds used for 2-compartment NLLS inversion (generous so interior solutions never rail)
FIT_BOUNDS_LOW = np.array([0.02, 0.02, 0.90], dtype=float)
FIT_BOUNDS_HIGH = np.array([0.98, 2.00, 25.00], dtype=float)

# Structural constants for unmodeled physics
GAMMA_SPECTRUM_SHAPE: float = 5.0
FAST_BOUND_RATE: float = 22.0
POWER_LAW_BETA: float = 1.15


@dataclass(frozen=True)
class DGPConfig:
    """Configuration for a multi-compartment decay DGP."""

    family: DGPFamily = "three_compartment"
    epsilon: float = 0.0
    sigma0: float = 0.0045
    n_sensors: int = 64
    t_min: float = 0.01
    t_max: float = 12.0
    heterogeneous: bool = True
    spectrum_mode: Literal["hybrid_continuous", "continuous_only", "discrete_three"] = "hybrid_continuous"

    def __post_init__(self) -> None:
        if self.epsilon < 0.0 or self.epsilon > 0.33:
            raise ValueError(f"epsilon must lie in [0, 0.33], got {self.epsilon}")
        if self.sigma0 <= 0.0:
            raise ValueError(f"sigma0 must be positive, got {self.sigma0}")
        if self.family not in ("three_compartment", "power_law_tail", "correlated_noise"):
            raise ValueError(f"Unknown DGP family: {self.family!r}")


@dataclass
class DGPSample:
    """Simulated cohort from a controlled misspecification DGP."""

    t: np.ndarray              # (M,) sensor times
    y: np.ndarray              # (N, M) noisy observations
    mu_true: np.ndarray        # (N, M) noise-free true decay curves
    mu_assumed: np.ndarray     # (N, M) assumed 2-compartment curve at theta_true
    theta_true: np.ndarray     # (N, 3) ground-truth primary parameters (w1, r1, r2)
    z: np.ndarray              # (N,) latent physical heterogeneity coordinate in [0, 1]
    eps_local: np.ndarray      # (N,) local perturbation amplitude epsilon * g(z)
    config: DGPConfig


def default_sensor_grid(n_sensors: int = 64, t_min: float = 0.01, t_max: float = 12.0) -> np.ndarray:
    """Logarithmically spaced relaxometry / chemical kinetics observation schedule."""
    return np.geomspace(t_min, t_max, n_sensors).astype(float)


def heterogeneity_profile(z: np.ndarray, heterogeneous: bool = True) -> np.ndarray:
    """Latent physical modulation g(z) >= 0 with E_{Z~Unif(0,1)}[g(Z)] = 1."""
    z_arr = np.asarray(z, dtype=float)
    if not heterogeneous:
        return np.ones_like(z_arr)
    return 3.0 * (z_arr ** 2)


def forward_model(theta: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Assumed 2-compartment forward operator f_0(t; theta).

    Supports theta of shape (3,) -> returns (M,) or (N, 3) -> returns (N, M).
    """
    th = np.asarray(theta, dtype=float)
    t_arr = np.asarray(t, dtype=float)
    if th.ndim == 1:
        w1, r1, r2 = th[0], th[1], th[2]
        return w1 * np.exp(-r1 * t_arr) + (1.0 - w1) * np.exp(-r2 * t_arr)
    w1 = th[:, 0:1]
    r1 = th[:, 1:2]
    r2 = th[:, 2:3]
    t_row = t_arr[None, :]
    return w1 * np.exp(-r1 * t_row) + (1.0 - w1) * np.exp(-r2 * t_row)


def forward_jacobian(theta: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Analytical Jacobian J(theta) = df_0 / dtheta of shape (M, 3) or (N, M, 3)."""
    th = np.asarray(theta, dtype=float)
    t_arr = np.asarray(t, dtype=float)
    if th.ndim == 1:
        w1, r1, r2 = th[0], th[1], th[2]
        e1 = np.exp(-r1 * t_arr)
        e2 = np.exp(-r2 * t_arr)
        return np.column_stack([e1 - e2, -w1 * t_arr * e1, -(1.0 - w1) * t_arr * e2])
    w1 = th[:, 0:1]
    r1 = th[:, 1:2]
    r2 = th[:, 2:3]
    t_row = t_arr[None, :]
    e1 = np.exp(-r1 * t_row)
    e2 = np.exp(-r2 * t_row)
    return np.stack([e1 - e2, -w1 * t_row * e1, -(1.0 - w1) * t_row * e2], axis=-1)


def forward_hessian(theta: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Analytical per-sensor Hessian d^2 f_0(t_m; theta) / (dtheta dtheta^T) of shape (M, 3, 3)."""
    th = np.asarray(theta, dtype=float)
    t_arr = np.asarray(t, dtype=float)
    w1, r1, r2 = float(th[0]), float(th[1]), float(th[2])
    m_cnt = t_arr.shape[0]
    e1 = np.exp(-r1 * t_arr)
    e2 = np.exp(-r2 * t_arr)
    hess = np.zeros((m_cnt, 3, 3), dtype=float)
    # Cross derivatives with w1
    hess[:, 0, 1] = -t_arr * e1
    hess[:, 1, 0] = hess[:, 0, 1]
    hess[:, 0, 2] = t_arr * e2
    hess[:, 2, 0] = hess[:, 0, 2]
    # Second derivatives wrt rates
    hess[:, 1, 1] = w1 * (t_arr ** 2) * e1
    hess[:, 2, 2] = (1.0 - w1) * (t_arr ** 2) * e2
    return hess


def true_mean_signal(
    theta_true: np.ndarray,
    t: np.ndarray,
    family: DGPFamily,
    eps_local: np.ndarray | float,
    spectrum_mode: str = "hybrid_continuous",
) -> np.ndarray:
    """Deterministic true signal mu_true(t; theta_0, eps_loc) for a single sample or batch."""
    th = np.asarray(theta_true, dtype=float)
    single = th.ndim == 1
    if single:
        th = th[None, :]
    t_row = np.asarray(t, dtype=float)[None, :]
    eps_col = np.broadcast_to(np.asarray(eps_local, dtype=float), (th.shape[0],))[:, None]

    f_base = forward_model(th, t)
    if family == "correlated_noise":
        out = f_base
    elif family == "three_compartment":
        r_int = np.sqrt(th[:, 1:2] * th[:, 2:3])
        if spectrum_mode == "discrete_three":
            psi = 0.5 * np.exp(-r_int * t_row) + 0.5 * np.exp(-FAST_BOUND_RATE * t_row)
        elif spectrum_mode == "continuous_only":
            psi = (1.0 + (r_int * t_row) / GAMMA_SPECTRUM_SHAPE) ** (-GAMMA_SPECTRUM_SHAPE)
        else:
            gamma_laplace = (1.0 + (r_int * t_row) / GAMMA_SPECTRUM_SHAPE) ** (-GAMMA_SPECTRUM_SHAPE)
            psi = 0.5 * gamma_laplace + 0.5 * np.exp(-FAST_BOUND_RATE * t_row)
        out = (1.0 - eps_col) * f_base + eps_col * psi
    elif family == "power_law_tail":
        w1 = th[:, 0:1]
        r1 = th[:, 1:2]
        r2 = th[:, 2:3]
        slow_exp = np.exp(-r1 * t_row)
        slow_pl = (1.0 + (r1 * t_row) / POWER_LAW_BETA) ** (-POWER_LAW_BETA)
        out = w1 * ((1.0 - eps_col) * slow_exp + eps_col * slow_pl) + (1.0 - w1) * np.exp(-r2 * t_row)
    else:
        raise ValueError(f"Unknown DGP family: {family!r}")

    return out[0] if single else out


def noise_covariance(
    t: np.ndarray,
    sigma0: float,
    family: DGPFamily,
    eps_local: float,
) -> np.ndarray:
    """True M x M observation noise covariance Sigma(eps_local) for a single curve."""
    t_arr = np.asarray(t, dtype=float)
    m_cnt = t_arr.shape[0]
    if family != "correlated_noise" or eps_local == 0.0:
        return (sigma0 ** 2) * np.eye(m_cnt, dtype=float)
    rho = float(np.tanh(2.8 * eps_local))
    sig_vec = sigma0 * (1.0 + 3.5 * eps_local * np.exp(-t_arr / 1.8))
    idx = np.arange(m_cnt)
    corr = rho ** np.abs(idx[:, None] - idx[None, :])
    return np.outer(sig_vec, sig_vec) * corr


def sample_prior_parameters(n_samples: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample (theta_true, z) from the physical population prior."""
    u = rng.uniform(0.0, 1.0, size=(n_samples, 3))
    theta_true = PRIOR_LOW[None, :] + u * (PRIOR_HIGH - PRIOR_LOW)[None, :]
    z = rng.uniform(0.0, 1.0, size=n_samples)
    return theta_true, z


def generate_dataset(
    n_samples: int,
    config: DGPConfig,
    rng: np.random.Generator,
    theta_true: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> DGPSample:
    """Generate a dataset of size n_samples under DGPConfig."""
    t = default_sensor_grid(config.n_sensors, config.t_min, config.t_max)
    if theta_true is None or z is None:
        th_gen, z_gen = sample_prior_parameters(n_samples, rng)
        if theta_true is None:
            theta_true = th_gen
        if z is None:
            z = z_gen
    theta_true = np.asarray(theta_true, dtype=float)
    z = np.asarray(z, dtype=float)

    eps_local = config.epsilon * heterogeneity_profile(z, config.heterogeneous)
    mu_assumed = forward_model(theta_true, t)
    mu_true = true_mean_signal(
        theta_true,
        t,
        family=config.family,
        eps_local=eps_local,
        spectrum_mode=config.spectrum_mode,
    )

    m_cnt = t.shape[0]
    if config.family != "correlated_noise" or config.epsilon == 0.0:
        noise = rng.normal(0.0, config.sigma0, size=(n_samples, m_cnt))
    else:
        noise = np.empty((n_samples, m_cnt), dtype=float)
        innovations = rng.normal(0.0, 1.0, size=(n_samples, m_cnt))
        for i in range(n_samples):
            eloc = float(eps_local[i])
            if eloc <= 0.0:
                noise[i] = config.sigma0 * innovations[i]
            else:
                rho = float(np.tanh(2.8 * eloc))
                ar = np.empty(m_cnt, dtype=float)
                ar[0] = innovations[i, 0]
                scale = np.sqrt(max(1.0 - rho * rho, 1e-8))
                for m in range(1, m_cnt):
                    ar[m] = rho * ar[m - 1] + scale * innovations[i, m]
                sig_vec = config.sigma0 * (1.0 + 3.5 * eloc * np.exp(-t / 1.8))
                noise[i] = sig_vec * ar

    y = mu_true + noise
    return DGPSample(
        t=t,
        y=y,
        mu_true=mu_true,
        mu_assumed=mu_assumed,
        theta_true=theta_true,
        z=z,
        eps_local=eps_local,
        config=config,
    )


def generate_oracle_pseudo_labels(
    sample: DGPSample,
    rng: np.random.Generator,
    sigma_oracle: float = 2.0e-4,
    n_ref_sensors: int = 96,
) -> np.ndarray:
    """Generate calibration pseudo-labels via high-SNR broadband oracle projection.

    Acquires an independent high-SNR extended-schedule reference waveform y_ref on
    [0.002, 24.0] s for each held-out calibration specimen and projects y_ref onto an
    augmented multi-rate + algebraic-tail physical dictionary without accessing theta_true
    during optimization.
    """
    t_ref = np.geomspace(0.002, 24.0, n_ref_sensors)
    mu_ref = true_mean_signal(
        sample.theta_true,
        t_ref,
        family=sample.config.family,
        eps_local=sample.eps_local,
        spectrum_mode=sample.config.spectrum_mode,
    )
    y_ref = mu_ref + rng.normal(0.0, sigma_oracle, size=mu_ref.shape)

    n_samples = y_ref.shape[0]
    pseudo_theta = np.empty((n_samples, 3), dtype=float)

    lb4 = np.array([0.05, 0.05, 1.20, 0.0], dtype=float)
    ub4 = np.array([0.95, 1.50, 15.0, 0.92], dtype=float)
    starts4 = [
        np.array([0.58, 0.35, 4.8, 0.10], dtype=float),
        np.array([0.58, 0.35, 4.8, 0.45], dtype=float),
    ]

    for i in range(n_samples):
        yi = y_ref[i]

        def resid_spec(u: np.ndarray) -> np.ndarray:
            w1, r1, r2, a_spec = u
            base = w1 * np.exp(-r1 * t_ref) + (1.0 - w1) * np.exp(-r2 * t_ref)
            rint = np.sqrt(r1 * r2)
            if sample.config.spectrum_mode == "discrete_three":
                spec = 0.5 * np.exp(-rint * t_ref) + 0.5 * np.exp(-FAST_BOUND_RATE * t_ref)
            elif sample.config.spectrum_mode == "continuous_only":
                spec = (1.0 + (rint * t_ref) / GAMMA_SPECTRUM_SHAPE) ** (-GAMMA_SPECTRUM_SHAPE)
            else:
                spec = 0.5 * ((1.0 + (rint * t_ref) / GAMMA_SPECTRUM_SHAPE) ** (-GAMMA_SPECTRUM_SHAPE)) + 0.5 * np.exp(
                    -FAST_BOUND_RATE * t_ref
                )
            return (1.0 - a_spec) * base + a_spec * spec - yi

        def resid_pl(u: np.ndarray) -> np.ndarray:
            w1, r1, r2, a_pl = u
            e1 = np.exp(-r1 * t_ref)
            pl = (1.0 + (r1 * t_ref) / POWER_LAW_BETA) ** (-POWER_LAW_BETA)
            return w1 * ((1.0 - a_pl) * e1 + a_pl * pl) + (1.0 - w1) * np.exp(-r2 * t_ref) - yi

        best_res = None
        thresh = 1.4 * n_ref_sensors * (sigma_oracle ** 2)
        for fn in (resid_spec, resid_pl):
            for x0 in starts4:
                res = least_squares(fn, x0, bounds=(lb4, ub4), ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=250)
                if best_res is None or res.cost < best_res.cost:
                    best_res = res
                if best_res.cost < thresh:
                    break
            if best_res is not None and best_res.cost < thresh:
                break
        assert best_res is not None
        pseudo_theta[i] = best_res.x[:3]

    return pseudo_theta
