"""Deterministic noisy astrometric + multi-band photometric inverse-problem generator."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

DEFAULT_SEED: int = 42
# Optical-to-NIR effective band wavelengths (microns): B, V, R, I, J, Ks
BAND_WAVELENGTHS_UM: np.ndarray = np.array([0.44, 0.55, 0.65, 0.80, 1.25, 2.15], dtype=float)


@dataclass(frozen=True)
class StellarObservationBatch:
    """Synthetic stellar observations [parallax_mas, m_B, m_V, m_R, m_I, m_J, m_Ks]."""

    seed: int
    rng_name: str
    theta_true: np.ndarray
    obs_clean: np.ndarray
    obs_noisy: np.ndarray
    obs_sigma: np.ndarray
    misspec_eps: float
    snr_scale: float


def _make_pcg64_rng(seed: int = DEFAULT_SEED) -> np.random.Generator:
    rng = np.random.default_rng(np.random.PCG64(int(seed)))
    if not isinstance(rng.bit_generator, np.random.PCG64):
        raise RuntimeError("Expected PCG64 bit generator.")
    return rng


def extinction_curve_cardelli_like(wavelengths_um: np.ndarray, r_v: float = 3.1) -> np.ndarray:
    """Cardelli-Clayton-Mathis style optical + NIR power-law (lambda^-1.61) extinction A_lambda / A_V."""
    lam = np.asarray(wavelengths_um, dtype=float)
    # Power-law infrared/optical backbone anchored to 1.0 at V = 0.55 um plus R_V-sensitive blue curvature
    backbone = (lam / 0.55) ** (-1.61)
    blue_excess = ((3.1 / float(r_v)) - 1.0) * 0.55 * ((0.55 / lam) - 1.0) + 0.14 * (3.1 / float(r_v)) * (
        ((0.55 / lam) - 1.0) ** 2
    )
    return np.clip(backbone + blue_excess, 0.05, 3.20)


def forward_observables(
    theta: np.ndarray,
    *,
    r_v: float = 3.1,
    misspec_eps: float = 0.0,
) -> np.ndarray:
    """Map theta = [parallax_mas, abs_mag_M0, teff_kK, a_v] -> [parallax_mas, 6 apparent mags].

    Uses Planck blackbody log-flux ratios plus UV/blue Balmer curvature for stellar SED, so
    stellar temperature and Cardelli dust extinction are strongly correlated yet full-rank identifiable.
    When misspec_eps > 0, the true astrophysical scene has a perturbed dust law (R_V shift) plus an
    unresolved cool M-dwarf companion brightening the red/NIR bands.
    """
    theta_2d = np.atleast_2d(np.asarray(theta, dtype=float))
    parallax_mas = np.clip(theta_2d[:, 0], 0.05, 50.0)
    abs_m0 = theta_2d[:, 1]
    teff_kk = np.clip(theta_2d[:, 2], 3.0, 12.0)
    a_v = np.clip(theta_2d[:, 3], 0.0, 6.0)

    dist_mod = 10.0 - 5.0 * np.log10(parallax_mas)

    # Exact Planck-law magnitude color m_lambda - m_V + Balmer-region blue dip
    lam = BAND_WAVELENGTHS_UM[None, :]
    c2 = 14.3877  # hc / k_B in (um * kK)
    ex_lam = np.expm1(np.clip(c2 / (lam * teff_kk[:, None]), 0.05, 60.0))
    ex_v = np.expm1(np.clip(c2 / (0.55 * teff_kk[:, None]), 0.05, 60.0))
    planck_color = 2.5 * np.log10((ex_lam / ex_v) * ((lam / 0.55) ** 5))
    balmer_term = 0.38 * np.exp(-((BAND_WAVELENGTHS_UM[None, :] - 0.44) / 0.14) ** 2) * (
        (6.0 / teff_kk[:, None]) ** 1.5 - 1.0
    )
    color_term = planck_color + balmer_term

    eff_rv = float(r_v) + 3.6 * float(misspec_eps)
    ext_ratio = extinction_curve_cardelli_like(BAND_WAVELENGTHS_UM, r_v=eff_rv)
    extinction = a_v[:, None] * ext_ratio[None, :]

    # Unresolved cool companion brightens red/NIR bands when misspec_eps > 0
    nir_weight = (BAND_WAVELENGTHS_UM / 2.15) ** 1.8
    companion_brightening = -0.65 * float(misspec_eps) * nir_weight[None, :]

    mags = dist_mod[:, None] + abs_m0[:, None] + color_term + extinction + companion_brightening
    out = np.column_stack([parallax_mas, mags])
    return out[0] if np.ndim(theta) == 1 else out


def generate_astrophysical_batch(
    *,
    seed: int = DEFAULT_SEED,
    n_targets: int = 240,
    snr_scale: float = 1.0,
    misspec_eps: float = 0.0,
    theta_anchor: tuple[float, float, float, float] = (2.5, 4.6, 5.8, 1.2),
) -> StellarObservationBatch:
    """Generate heteroscedastic astrometric + photometric batch around an anchor stellar population."""
    rng = _make_pcg64_rng(seed)
    base = np.array(theta_anchor, dtype=float)
    theta_true = np.tile(base, (n_targets, 1))
    # Mild intrinsic target-to-target scatter so cohort spans realistic SED/extinction locus
    jitter_scales = np.array([0.35, 0.30, 0.45, 0.25], dtype=float)
    theta_true += rng.uniform(-1.0, 1.0, size=(n_targets, 4)) * jitter_scales[None, :]
    theta_true[:, 0] = np.clip(theta_true[:, 0], 0.5, 10.0)
    theta_true[:, 2] = np.clip(theta_true[:, 2], 3.8, 9.5)
    theta_true[:, 3] = np.clip(theta_true[:, 3], 0.1, 3.5)

    obs_clean = forward_observables(theta_true, r_v=3.1, misspec_eps=misspec_eps)

    # Heteroscedastic measurement noise: fainter apparent magnitudes have larger photon shot noise
    mags = obs_clean[:, 1:]
    sigma_parallax = (0.14 / float(snr_scale)) * (1.0 + 0.08 * np.maximum(mags[:, 1] - 12.0, 0.0))
    sigma_mags = (0.022 / float(snr_scale)) * np.exp(0.16 * np.maximum(mags - 12.0, 0.0))
    obs_sigma = np.column_stack([sigma_parallax, sigma_mags])

    obs_noisy = obs_clean + obs_sigma * rng.standard_normal(obs_clean.shape)
    return StellarObservationBatch(
        seed=int(seed),
        rng_name="PCG64",
        theta_true=theta_true,
        obs_clean=obs_clean,
        obs_noisy=obs_noisy,
        obs_sigma=obs_sigma,
        misspec_eps=float(misspec_eps),
        snr_scale=float(snr_scale),
    )
