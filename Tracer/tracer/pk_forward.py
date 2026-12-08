"""Deterministic Tofts and Extended-Tofts DCE-MRI forward model with Parker and dispersed AIFs."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PKParams:
    """Extended-Tofts pharmacokinetic parameters."""

    ktrans_per_min: float = 0.25
    ve: float = 0.30
    vp: float = 0.03


def parker_population_aif(
    t_s: np.ndarray,
    bat_s: float = 15.0,
) -> np.ndarray:
    """Population-averaged Parker et al. (2006) arterial input function (mM) shifted by BAT."""
    t_rel_min = (np.asarray(t_s, dtype=np.float64) - float(bat_s)) / 60.0
    cp = np.zeros_like(t_rel_min, dtype=np.float64)
    pos = t_rel_min > 0.0
    t = t_rel_min[pos]

    # Canonical Parker (2006) constants (plasma concentration, Hct = 0.42 -> factor 1/(1-0.42))
    a1, a2 = 0.809, 0.330
    t1, t2 = 0.17046, 0.365
    s1, s2 = 0.0563, 0.132
    alpha, beta = 1.050, 0.1685
    s_sig, tau = 38.078, 0.483

    g1 = (a1 / (s1 * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((t - t1) / s1) ** 2)
    g2 = (a2 / (s2 * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((t - t2) / s2) ** 2)
    sigmoid_exp = alpha * np.exp(-beta * t) / (1.0 + np.exp(-s_sig * (t - tau)))
    # Convert whole-blood to plasma concentration (Hct = 0.42)
    cp[pos] = (g1 + g2 + sigmoid_exp) / (1.0 - 0.42)
    return cp


def dispersed_patient_aif(
    t_s: np.ndarray,
    bat_s: float = 15.0,
    dispersion_tau_s: float = 0.0,
    peak_scale: float = 1.0,
) -> np.ndarray:
    """Patient-specific AIF applying causal vascular exponential dispersion and optional scaling."""
    t_arr = np.asarray(t_s, dtype=np.float64)
    if dispersion_tau_s <= 1e-6:
        return peak_scale * parker_population_aif(t_arr, bat_s=bat_s)

    # Evaluate on a fine uniform grid to perform exact causal exponential dispersion
    t_end = float(np.max(t_arr))
    dt_fine = 0.25
    t_fine = np.arange(0.0, t_end + dt_fine, dt_fine, dtype=np.float64)
    cp_raw = parker_population_aif(t_fine, bat_s=bat_s)

    # Exact recursive exponential filter: dC_disp/dt = (C_raw - C_disp) / tau
    decay = float(np.exp(-dt_fine / dispersion_tau_s))
    cp_disp = np.zeros_like(cp_raw)
    for k in range(1, len(t_fine)):
        cp_disp[k] = cp_disp[k - 1] * decay + 0.5 * (cp_raw[k] + cp_raw[k - 1]) * (1.0 - decay)

    return peak_scale * np.interp(t_arr, t_fine, cp_disp)


def extended_tofts_concentration(
    t_s: np.ndarray,
    cp: np.ndarray,
    params: PKParams,
) -> np.ndarray:
    """Exact piecewise-linear recursive integration of the Extended-Tofts ODE on grid t_s.

    Ct(t) = vp * Cp(t) + Ktrans * integral_0^t Cp(tau) * exp(-kep * (t - tau)) dtau
    where kep = Ktrans / ve (min^-1). Setting vp = 0 reduces identically to the standard Tofts model.
    """
    t_min = np.asarray(t_s, dtype=np.float64) / 60.0
    cp_arr = np.asarray(cp, dtype=np.float64)
    ktrans = float(params.ktrans_per_min)
    ve = max(float(params.ve), 1e-6)
    vp = float(params.vp)
    kep = ktrans / ve

    n = len(t_min)
    conv = np.zeros(n, dtype=np.float64)
    for k in range(1, n):
        dt = float(t_min[k] - t_min[k - 1])
        if dt <= 0.0:
            conv[k] = conv[k - 1]
            continue
        x = kep * dt
        e_neg = float(np.exp(-x))
        c0 = float(cp_arr[k - 1])
        c1 = float(cp_arr[k])
        if x < 1e-5:
            # Stable Taylor expansion for very small kep * dt
            integ = 0.5 * (c0 + c1) * dt
        else:
            # Exact integral of linear segment c(u) = c0 + (c1 - c0) * u/dt against exp(-kep*(dt-u))
            w0 = (1.0 - e_neg - x * e_neg) / (kep * x)
            w1 = (x - 1.0 + e_neg) / (kep * x)
            integ = c0 * (e_neg * (1.0 - e_neg) / kep if False else (1.0 - e_neg) / kep - w1) + c1 * w1
            # Simplify exact analytical weights:
            # I = c0 * (1 - exp(-x))/kep + (c1 - c0) * (x - 1 + exp(-x)) / (kep * x)
            integ = c0 * ((1.0 - e_neg) / kep) + (c1 - c0) * ((x - 1.0 + e_neg) / (kep * x))
            _ = w0
        conv[k] = conv[k - 1] * e_neg + integ

    return vp * cp_arr + ktrans * conv


def simulate_dce_curve(
    dt_s: float,
    params: PKParams,
    duration_s: float = 300.0,
    bat_s: float = 15.0,
    dispersion_tau_s: float = 0.0,
    noise_sd: float = 0.0,
    rician: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a high-resolution physical Ct(t) curve sampled at Delta t with optional noise.

    Returns (t_sampled_s, ct_clean, ct_noisy).
    """
    dt_fine = 0.25
    t_fine = np.arange(0.0, duration_s + dt_fine, dt_fine, dtype=np.float64)
    cp_fine = dispersed_patient_aif(t_fine, bat_s=bat_s, dispersion_tau_s=dispersion_tau_s)
    ct_fine = extended_tofts_concentration(t_fine, cp_fine, params)

    t_samp = np.arange(0.0, duration_s + 0.5 * dt_s, dt_s, dtype=np.float64)
    ct_clean = np.interp(t_samp, t_fine, ct_fine)

    if noise_sd <= 0.0:
        return t_samp, ct_clean, ct_clean.copy()

    if rng is None:
        rng = np.random.default_rng(np.random.PCG64(42))

    if rician:
        n1 = rng.normal(0.0, noise_sd, size=len(t_samp))
        n2 = rng.normal(0.0, noise_sd, size=len(t_samp))
        ct_noisy = np.sqrt((ct_clean + n1) ** 2 + n2**2)
    else:
        ct_noisy = ct_clean + rng.normal(0.0, noise_sd, size=len(t_samp))

    return t_samp, ct_clean, ct_noisy
