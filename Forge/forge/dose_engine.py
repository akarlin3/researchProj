"""Analytical Pencil-Beam & Monte Carlo dose-deposition engine and LQ / LKB radiobiology.

Implements:
  * 2D/3D analytical Gaussian pencil-beam dose-deposition kernel (with optional 1.5 T
    transverse MR-Linac Lorentz electron drift perturbation).
  * Stochastic Monte Carlo photon/secondary-electron energy-deposition kernel converging
    at O(N_histories^{-1/2}) to the analytical pencil-beam kernel.
  * Oxygen-modified Linear-Quadratic (LQ) voxel survival and Poisson Tumor Control
    Probability (TCP) across hypoxic and normoxic tumor subvolumes.
  * Lyman-Kutcher-Burman (LKB) Organ-at-Risk Normal Tissue Complication Probability (NTCP)
    via EQD2 generalized Equivalent Uniform Dose (gEUD) reduction.
  * Cumulative Dose-Volume Histogram (DVH) and ICRU-83 plan-quality metrics (D95, D98,
    D50, D2, V107, spurious normoxic V107, Homogeneity Index).
  * Matrix-compatible `ForgeDoseEngine.replan` interface adapter.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, shift
from scipy.special import ndtr

from .phantom import SyntheticTumorDRO, compute_cellularity_and_po2


@dataclass(frozen=True)
class DoseEngineConfig:
    """Physical delivery and radiobiological model parameters."""

    dose_ref_gy: float = 66.0
    dose_min_gy: float = 46.0
    dose_max_gy: float = 88.0
    n_fractions: int = 30
    sigma_dose_mm: float = 1.5
    ptv_margin_mm: float = 4.5
    b_field_tesla: float = 0.0  # optional transverse B-field Lorentz drift

    # Linear-Quadratic + Alper-Howard-Flanders fractionated OER parameters
    alpha_max_gy_inv: float = 0.232
    alpha_beta_tumor_gy: float = 10.0
    oer_max: float = 1.68
    k_m_mmhg: float = 3.2
    clonogen_density_scale_mm3: float = 5.8e3

    # Lyman-Kutcher-Burman (LKB) adjacent serial-wall OAR parameters
    alpha_beta_oar_gy: float = 3.0
    lkb_n: float = 0.05
    lkb_m: float = 0.075
    lkb_td50_gy: float = 61.2
    ntcp_cap: float = 0.05


def _upsample_nearest(arr: np.ndarray, factor: int) -> np.ndarray:
    """Upsample a 2D or 3D array by integer `factor` along all spatial axes."""
    if factor == 1:
        return arr.copy()
    out = arr
    for ax in range(arr.ndim):
        out = np.repeat(out, factor, axis=ax)
    return out


def analytical_pencil_beam_dose(
    fluence_grid: np.ndarray,
    dx_mm: float,
    sigma_dose_mm: float,
    b_field_tesla: float = 0.0,
) -> np.ndarray:
    """Convolve a 2D or 3D fluence map with an analytical Gaussian pencil-beam kernel.

    When `b_field_tesla != 0`, applies a first-order lateral Lorentz electron-return skew
    displacement along the last axis (`+x`, perpendicular to beam and B-field).
    """
    fluence = np.asarray(fluence_grid, dtype=float)
    sigma_vox = max(float(sigma_dose_mm) / float(dx_mm), 1e-6)
    blurred = gaussian_filter(fluence, sigma=sigma_vox, mode="nearest")
    if abs(b_field_tesla) > 1e-6:
        drift_vox = (0.35 * float(b_field_tesla)) / float(dx_mm)
        shift_vec = [0.0] * (fluence.ndim - 1) + [drift_vox]
        skewed = shift(blurred, shift=shift_vec, order=1, mode="nearest")
        blurred = 0.80 * blurred + 0.20 * skewed
    return blurred


def monte_carlo_dose_kernel(
    fluence_grid: np.ndarray,
    dx_mm: float,
    sigma_dose_mm: float,
    n_histories: int = 400_000,
    b_field_tesla: float = 0.0,
    seed: int = 20261111,
) -> np.ndarray:
    """Stochastic Monte Carlo photon/secondary-electron energy-deposition kernel.

    Samples `n_histories` primary interaction sites proportional to `fluence_grid`,
    transports secondary Compton electron steps with isotropic Gaussian scatter
    `sigma_dose_mm` (plus optional transverse Lorentz drift), and tallies voxel dose.
    """
    fluence = np.maximum(np.asarray(fluence_grid, dtype=float), 0.0)
    total_fluence = float(np.sum(fluence))
    if total_fluence <= 0.0:
        return np.zeros_like(fluence)

    rng = np.random.default_rng(seed)
    probs = fluence.ravel() / total_fluence
    sampled_flat = rng.choice(fluence.size, size=int(n_histories), replace=True, p=probs)
    coords = np.column_stack(np.unravel_index(sampled_flat, fluence.shape)).astype(float)

    # Sub-voxel uniform interaction position + Gaussian secondary-electron lateral transport
    sigma_vox = float(sigma_dose_mm) / float(dx_mm)
    displaced = coords + rng.uniform(-0.5, 0.5, size=coords.shape) + rng.normal(
        0.0, sigma_vox, size=coords.shape
    )
    if abs(b_field_tesla) > 1e-6:
        lorentz_flag = rng.random(int(n_histories)) < 0.20
        displaced[lorentz_flag, -1] += (0.35 * float(b_field_tesla)) / float(dx_mm)

    # Reflection / nearest clamping at grid boundaries to match mode="nearest" boundary physics
    idx_cols = []
    for ax, dim in enumerate(fluence.shape):
        idx_cols.append(np.clip(np.floor(displaced[:, ax] + 0.5).astype(int), 0, dim - 1))

    flat_dest = np.ravel_multi_index(tuple(idx_cols), fluence.shape)
    counts = np.bincount(flat_dest, minlength=fluence.size).astype(float)
    dose_mc = counts.reshape(fluence.shape) * (total_fluence / float(n_histories))
    return dose_mc


def build_baseline_soc_field(dro: SyntheticTumorDRO, cfg: DoseEngineConfig) -> np.ndarray:
    """Construct the baseline Uniform Standard-of-Care (SOC) absorbed dose distribution."""
    ptv_mask = dro.dist_from_tumor_mm <= cfg.ptv_margin_mm
    oar_prv_spare = dro.oar_mask & (dro.dist_from_tumor_mm > 2.0)
    bath = 0.25 * cfg.dose_ref_gy * np.exp(-np.maximum(dro.dist_from_tumor_mm - cfg.ptv_margin_mm, 0.0) / 15.0)
    ptv_fluence = np.where(ptv_mask & (~oar_prv_spare), cfg.dose_ref_gy, bath)
    base_dose = analytical_pencil_beam_dose(
        ptv_fluence,
        dx_mm=dro.cfg.dx_dose_mm,
        sigma_dose_mm=2.0,
        b_field_tesla=cfg.b_field_tesla,
    )
    scale = cfg.dose_ref_gy / float(np.mean(base_dose[dro.tumor_mask]))
    return base_dose * scale


def deliver_prescribed_dose(
    w_img: np.ndarray,
    dro: SyntheticTumorDRO,
    cfg: DoseEngineConfig,
    sigma_dose_mm: Optional[float] = None,
    base_soc_dose: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Deliver an imaging-grid DPBN prescription `w_img` through the physical penumbra kernel.

    Enforces exact integral tumor absorbed dose conservation:
    `mean(delivered_dose[dro.tumor_mask]) == cfg.dose_ref_gy`.
    """
    sig_mm = cfg.sigma_dose_mm if sigma_dose_mm is None else float(sigma_dose_mm)
    if base_soc_dose is None:
        base_soc_dose = build_baseline_soc_field(dro, cfg)

    tum_img = dro.tumor_mask_img
    delta_img = np.where(tum_img, w_img - float(np.mean(w_img[tum_img])), 0.0)
    delta_fine = _upsample_nearest(delta_img, dro.cfg.upsample_factor)
    delta_fine = np.where(dro.tumor_mask, delta_fine, 0.0)
    delta_fine[dro.tumor_mask] -= float(np.mean(delta_fine[dro.tumor_mask]))

    delta_blurred = analytical_pencil_beam_dose(
        delta_fine,
        dx_mm=dro.cfg.dx_dose_mm,
        sigma_dose_mm=sig_mm,
        b_field_tesla=cfg.b_field_tesla,
    )
    delivered = np.maximum(base_soc_dose + delta_blurred, 0.0)
    scale = cfg.dose_ref_gy / float(np.mean(delivered[dro.tumor_mask]))
    return delivered * scale


def compute_oer_and_lq(
    f_arr: np.ndarray,
    D_arr: np.ndarray,
    vox_vol_mm3: float,
    cfg: DoseEngineConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Alper-Howard-Flanders OER and LQ `(alpha, beta, n0)` from `(f, D)`."""
    phi_c, po2 = compute_cellularity_and_po2(f_arr, D_arr)
    m_oer = cfg.oer_max
    km = cfg.k_m_mmhg
    omf = (1.0 / m_oer) * (m_oer * po2 + km) / (po2 + km)
    oer = 1.0 / omf

    alpha = cfg.alpha_max_gy_inv * omf
    beta_max = cfg.alpha_max_gy_inv / cfg.alpha_beta_tumor_gy
    beta = beta_max * (omf ** 2)

    viability = 0.35 + 0.65 * (po2 / (po2 + 5.0))
    n0 = phi_c * viability * cfg.clonogen_density_scale_mm3 * float(vox_vol_mm3)
    return alpha, beta, n0, oer, po2


def compute_tcp(
    dose_grid: np.ndarray,
    dro: SyntheticTumorDRO,
    cfg: DoseEngineConfig,
) -> Dict[str, object]:
    """Compute voxel-level and subvolume Poisson Tumor Control Probability (TCP)."""
    dose = np.asarray(dose_grid, dtype=float)
    alpha, beta, n0, oer, _ = compute_oer_and_lq(
        dro.f_true, dro.D_true, dro.cfg.dose_voxel_volume_mm3, cfg
    )
    nf = float(cfg.n_fractions)
    log_sf = -alpha * dose - beta * (dose ** 2) / nf
    surviving_clonogens = n0 * np.exp(np.clip(log_sf, -120.0, 20.0))
    voxel_tcp = np.exp(-np.minimum(surviving_clonogens, 500.0))

    lam_total = float(np.sum(surviving_clonogens[dro.tumor_mask]))
    lam_hyp = float(np.sum(surviving_clonogens[dro.hypoxic_core_mask]))
    lam_norm = float(np.sum(surviving_clonogens[dro.normoxic_rim_mask]))

    return {
        "tcp_total": float(np.exp(-lam_total)),
        "tcp_hypoxic": float(np.exp(-lam_hyp)),
        "tcp_normoxic": float(np.exp(-lam_norm)),
        "expected_surviving_clonogens": lam_total,
        "voxel_tcp": voxel_tcp,
    }


def compute_lkb_ntcp(
    dose_grid: np.ndarray,
    oar_mask: np.ndarray,
    cfg: DoseEngineConfig,
) -> Dict[str, float]:
    """Compute Lyman-Kutcher-Burman (LKB) Organ-at-Risk NTCP from EQD2 gEUD."""
    d_oar = np.asarray(dose_grid, dtype=float)[oar_mask]
    if d_oar.size == 0:
        return {"ntcp": 0.0, "geud_eqd2_gy": 0.0, "mean_oar_gy": 0.0, "d2_oar_gy": 0.0}

    ab = cfg.alpha_beta_oar_gy
    nf = float(cfg.n_fractions)
    eqd2 = d_oar * (d_oar / nf + ab) / (2.0 + ab)
    a_exp = 1.0 / cfg.lkb_n
    # Numerically stable log-sum-exp style power mean for serial small n
    max_eq = float(np.max(eqd2))
    if max_eq <= 1e-8:
        geud = 0.0
    else:
        geud = max_eq * float(np.mean((np.maximum(eqd2, 1e-8) / max_eq) ** a_exp) ** cfg.lkb_n)

    t_probit = (geud - cfg.lkb_td50_gy) / (cfg.lkb_m * cfg.lkb_td50_gy)
    ntcp = float(ndtr(t_probit))
    return {
        "ntcp": ntcp,
        "geud_eqd2_gy": geud,
        "mean_oar_gy": float(np.mean(d_oar)),
        "d2_oar_gy": float(np.percentile(d_oar, 98.0)),
    }


def compute_dvh(
    dose_grid: np.ndarray,
    mask: np.ndarray,
    dose_bins_gy: np.ndarray,
) -> np.ndarray:
    """Compute cumulative Dose-Volume Histogram `V(D)` (% volume receiving `>= D`)."""
    vals = np.asarray(dose_grid, dtype=float)[mask]
    bins = np.asarray(dose_bins_gy, dtype=float)
    if vals.size == 0:
        return np.zeros_like(bins)
    return 100.0 * np.mean(vals[:, None] >= bins[None, :], axis=0)


def compute_dvh_metrics(
    dose_grid: np.ndarray,
    dro: SyntheticTumorDRO,
    cfg: DoseEngineConfig,
) -> Dict[str, float]:
    """Compute clinical ICRU-83 DVH metrics across whole tumor, hypoxic core, and normoxic rim."""
    dose = np.asarray(dose_grid, dtype=float)
    d_tum = dose[dro.tumor_mask]
    d_hyp = dose[dro.hypoxic_core_mask]
    d_norm = dose[dro.normoxic_rim_mask]

    d98 = float(np.percentile(d_tum, 2.0))
    d95 = float(np.percentile(d_tum, 5.0))
    d50 = float(np.percentile(d_tum, 50.0))
    d2 = float(np.percentile(d_tum, 98.0))
    hi = (d2 - d98) / max(d50, 1e-6)

    hot_thresh = 1.07 * cfg.dose_ref_gy
    v107_tum = 100.0 * float(np.mean(d_tum > hot_thresh))
    v107_norm = 100.0 * float(np.mean(d_norm > hot_thresh)) if d_norm.size > 0 else 0.0

    d95_hyp = float(np.percentile(d_hyp, 5.0)) if d_hyp.size > 0 else d95
    d98_hyp = float(np.percentile(d_hyp, 2.0)) if d_hyp.size > 0 else d98

    return {
        "integral_mean_gy": float(np.mean(d_tum)),
        "d98_gy": d98,
        "d95_gy": d95,
        "d50_gy": d50,
        "d2_gy": d2,
        "d95_hypoxic_gy": d95_hyp,
        "d98_hypoxic_gy": d98_hyp,
        "mean_hypoxic_gy": float(np.mean(d_hyp)) if d_hyp.size > 0 else float(np.mean(d_tum)),
        "v107_pct": v107_tum,
        "v107_spurious_normoxic_pct": v107_norm,
        "homogeneity_index": float(hi),
    }


class ForgeDoseEngine:
    """Drop-in dose-replan engine fulfilling `Matrix/matrix/interfaces/dose.py`'s contract.

    Translates per-voxel gated actions (`TREAT=1`, `SPARE=0`, `ESCALATE=2`) into a
    pencil-beam-convolved prescription update on 1D-flattened or 2D grids without
    requiring changes to `Matrix/matrix/loop.py`.
    """

    name = "forge-pencil-beam-dose"
    label = "Forge analytical pencil-beam dose engine"
    provisional = False

    def __init__(self, sigma_dose_mm: float = 2.0, voxel_size_mm: float = 2.5):
        self.sigma_dose_mm = float(sigma_dose_mm)
        self.voxel_size_mm = float(voxel_size_mm)

    def replan(self, current_dose: np.ndarray, action: np.ndarray, state, cfg) -> Dict[str, np.ndarray]:
        cur = np.asarray(current_dose, dtype=float)
        act = np.asarray(action, dtype=int)
        target = cur.copy()
        treat = act == 1
        spare = act == 0
        target[treat] = np.minimum(cfg.dose_baseline + cfg.dose_boost, cfg.dose_max)
        target[spare] = np.maximum(cur[spare] - cfg.dose_spare_cut, cfg.dose_min)

        if hasattr(cfg, "ny") and hasattr(cfg, "nx") and cur.size == cfg.ny * cfg.nx:
            grid = target.reshape(cfg.ny, cfg.nx)
            delivered = analytical_pencil_beam_dose(
                grid, dx_mm=self.voxel_size_mm, sigma_dose_mm=self.sigma_dose_mm
            )
            new_dose = np.clip(delivered.reshape(cur.shape), cfg.dose_min, cfg.dose_max)
        else:
            new_dose = np.clip(target, cfg.dose_min, cfg.dose_max)
        return {"dose": new_dose, "delta": new_dose - cur}
