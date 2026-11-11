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
from scipy.ndimage import distance_transform_edt, gaussian_filter, shift
from scipy.special import erf, ndtr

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


@dataclass(frozen=True)
class IMRTBeamConfig:
    """Coplanar multi-beam IMRT pencil-beam & 1.5 T luminal ERE configuration."""

    gantry_angles_deg: Tuple[float, ...] = (0.0, 40.0, 80.0, 120.0, 160.0, 200.0, 240.0, 280.0, 320.0)
    bixel_width_mm: float = 1.5
    mu_eff_mm_inv: float = 0.0045
    pelvis_axes_mm: Tuple[float, float] = (135.0, 95.0)
    ere_lambda_mm: float = 2.2
    ere_exit_gain: float = 0.40
    ere_reentry_deficit: float = 0.10
    lorentz_lateral_drift_mm_per_t: float = 0.35


def build_imrt_dose_influence_matrix(
    dro: SyntheticTumorDRO,
    sigma_dose_mm: float = 1.5,
    b_field_tesla: float = 1.5,
    beam_cfg: Optional[IMRTBeamConfig] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Build a multi-beam coplanar IMRT pencil-beam dose-influence matrix `D_dep` (`(N_vox, N_bixels)`).

    Includes depth-dependent exponential photon attenuation with reduced radiological path
    length through luminal gas cavities, error-function (`erf`) lateral beamlet penumbra
    `sigma_dose_mm`, transverse Lorentz secondary-electron lateral drift, and 1.5 T Lorentz
    electron-return-effect (ERE) exit enhancement / re-entry build-down at the luminal
    tissue-to-air interface.
    """
    if beam_cfg is None:
        beam_cfg = IMRTBeamConfig()
    if dro.cfg.ndim != 2:
        raise ValueError("build_imrt_dose_influence_matrix requires a 2D axial DRO")

    lumen_mask = dro.lumen_mask if dro.lumen_mask is not None else np.zeros(dro.cfg.shape_dose, dtype=bool)
    ny, nx = dro.cfg.shape_dose
    dx = dro.cfg.dx_dose_mm
    yy, xx = np.mgrid[0:ny, 0:nx] * dx
    cy, cx = (ny - 1) * dx / 2.0, (nx - 1) * dx / 2.0
    rx = (xx - cx).ravel()
    ry = (yy - cy).ravel()

    has_lumen = bool(np.any(lumen_mask))
    if has_lumen:
        dist_lumen = distance_transform_edt(~lumen_mask) * dx
        gy_d, gx_d = np.gradient(dist_lumen, dx)
        gnorm = np.maximum(np.hypot(gx_d, gy_d), 1e-6)
        nx_into_air = (-gx_d / gnorm).ravel()
        ny_into_air = (-gy_d / gnorm).ravel()
        d_lum_flat = dist_lumen.ravel()
        rx_lum = (xx - cx)[lumen_mask]
        ry_lum = (yy - cy)[lumen_mask]
    else:
        nx_into_air = np.zeros_like(rx)
        ny_into_air = np.zeros_like(ry)
        d_lum_flat = np.full_like(rx, 1e6)
        rx_lum = np.empty(0)
        ry_lum = np.empty(0)

    tissue_flat = (~lumen_mask).ravel().astype(float)
    ptv_mask = dro.dist_from_tumor_mm <= 4.5
    rx_ptv = (xx - cx)[ptv_mask]
    ry_ptv = (yy - cy)[ptv_mask]

    cols = []
    beam_ids = []
    a_pelvis, b_pelvis = beam_cfg.pelvis_axes_mm
    bw = float(beam_cfg.bixel_width_mm)
    ere_scale = float(np.tanh(abs(b_field_tesla) / 1.0)) if (abs(b_field_tesla) > 1e-6 and has_lumen) else 0.0

    for b_idx, ang_deg in enumerate(beam_cfg.gantry_angles_deg):
        th = np.deg2rad(float(ang_deg))
        kx, ky = -np.sin(th), -np.cos(th)
        ux, uy = np.cos(th), -np.sin(th)

        s_coord = rx * kx + ry * ky
        u_coord = rx * ux + ry * uy

        denom_ell = np.sqrt((kx / a_pelvis) ** 2 + (ky / b_pelvis) ** 2)
        d_iso = 1.0 / denom_ell
        if has_lumen:
            u_lum_min = float(np.min(rx_lum * ux + ry_lum * uy))
            u_lum_max = float(np.max(rx_lum * ux + ry_lum * uy))
            s_lum_center = float(np.mean(rx_lum * kx + ry_lum * ky))
            in_lum_shadow = (u_coord >= u_lum_min - 1.0) & (u_coord <= u_lum_max + 1.0) & (s_coord > s_lum_center)
            air_chord = np.where(in_lum_shadow, 11.0, 0.0)
        else:
            air_chord = 0.0

        d_rad = np.maximum(d_iso + s_coord - air_chord, 0.0)
        atten = np.exp(-beam_cfg.mu_eff_mm_inv * (d_rad - d_iso))

        if ere_scale > 0.0:
            cos_exit = np.maximum(0.0, nx_into_air * kx + ny_into_air * ky)
            cos_reent = np.maximum(0.0, -(nx_into_air * kx + ny_into_air * ky))
            lorentz_asym = 1.0 - 0.25 * np.sign(b_field_tesla) * (nx_into_air * ux + ny_into_air * uy)
            decay = np.exp(-d_lum_flat / beam_cfg.ere_lambda_mm)
            ere_factor = 1.0 + ere_scale * (
                beam_cfg.ere_exit_gain * cos_exit * lorentz_asym - beam_cfg.ere_reentry_deficit * cos_reent
            ) * decay
        else:
            ere_factor = np.ones_like(atten)

        delta_u_lorentz = -beam_cfg.lorentz_lateral_drift_mm_per_t * float(b_field_tesla)

        u_ptv = rx_ptv * ux + ry_ptv * uy
        u_min = np.floor(float(np.min(u_ptv)) / bw) * bw - bw
        u_max = np.ceil(float(np.max(u_ptv)) / bw) * bw + bw
        centers = np.arange(u_min, u_max + 0.5 * bw, bw)

        sig = max(float(sigma_dose_mm), 0.4)
        denom_erf = np.sqrt(2.0) * sig
        u_eff = (u_coord - delta_u_lorentz)[:, None]
        arg_lo = (u_eff - (centers[None, :] - 0.5 * bw)) / denom_erf
        arg_hi = (u_eff - (centers[None, :] + 0.5 * bw)) / denom_erf
        prof = 0.5 * (erf(arg_lo) - erf(arg_hi))

        beam_block = (atten * ere_factor * tissue_flat)[:, None] * prof
        cols.append(beam_block)
        beam_ids.extend([b_idx] * centers.size)

    d_dep = np.hstack(cols)
    meta = {
        "n_beams": len(beam_cfg.gantry_angles_deg),
        "gantry_angles_deg": list(beam_cfg.gantry_angles_deg),
        "bixel_width_mm": bw,
        "n_bixels": int(d_dep.shape[1]),
        "beam_ids": np.asarray(beam_ids, dtype=int),
        "sigma_dose_mm": float(sigma_dose_mm),
        "b_field_tesla": float(b_field_tesla),
    }
    return d_dep, meta


class IMRTFluenceOptimizer:
    """Projected Nesterov/FISTA fluence optimizer (`psi >= 0`) for coplanar multi-beam IMRT."""

    def __init__(self, dro: SyntheticTumorDRO, d_dep: np.ndarray, dose_ref_gy: float = 66.0):
        self.dro = dro
        self.shape = dro.cfg.shape_dose
        self.d_dep = d_dep
        self.dose_ref_gy = float(dose_ref_gy)
        lumen_mask = dro.lumen_mask if dro.lumen_mask is not None else np.zeros(self.shape, dtype=bool)

        tum_flat = dro.tumor_mask.ravel()
        ptv_shell = (dro.dist_from_tumor_mm > 0.0) & (dro.dist_from_tumor_mm <= 3.5) & (~dro.oar_mask) & (~lumen_mask)
        oar_flat = dro.oar_mask.ravel()
        ring_mask = (dro.dist_from_tumor_mm > 3.5) & (dro.dist_from_tumor_mm <= 16.0) & (~dro.oar_mask) & (~lumen_mask)
        ext_mask = (dro.dist_from_tumor_mm > 16.0) & (~dro.oar_mask) & (~lumen_mask)

        self.d_tum = d_dep[tum_flat]
        self.d_ptv_shell = d_dep[ptv_shell.ravel()]
        self.d_oar = d_dep[oar_flat]

        n_tum = float(self.d_tum.shape[0])
        n_shell = float(self.d_ptv_shell.shape[0])
        n_ring = float(np.sum(ring_mask))
        n_ext = float(np.sum(ext_mask))

        d_ring = d_dep[ring_mask.ravel()]
        d_ext = d_dep[ext_mask.ravel()]
        self.h_base = (
            (self.d_tum.T @ self.d_tum) / n_tum
            + 0.25 * (self.d_ptv_shell.T @ self.d_ptv_shell) / n_shell
            + 0.045 * (d_ring.T @ d_ring) / n_ring
            + 0.025 * (d_ext.T @ d_ext) / n_ext
            + 2.5e-4 * np.eye(d_dep.shape[1])
        )
        self.rhs_shell = 0.25 * (self.d_ptv_shell.T @ np.full(self.d_ptv_shell.shape[0], self.dose_ref_gy)) / n_shell
        self.g_oar = (self.d_oar.T @ self.d_oar) / float(self.d_oar.shape[0])
        self.lip_base = float(np.linalg.eigvalsh(self.h_base)[-1])
        self.norm_oar = float(np.linalg.eigvalsh(self.g_oar)[-1])

    def optimize_fluence(
        self,
        w_img: np.ndarray,
        oar_hinge_gy: float = 54.8,
        oar_weight: float = 0.20,
        n_iter: int = 45,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Solve for non-negative bixel fluences `psi >= 0` with exact GTV integral dose `dose_ref_gy`."""
        tum_img = self.dro.tumor_mask_img
        w_centered = np.where(tum_img, w_img - float(np.mean(w_img[tum_img])) + self.dose_ref_gy, self.dose_ref_gy)
        d_des_fine = _upsample_nearest(w_centered, self.dro.cfg.upsample_factor)
        d_des_tum = d_des_fine[self.dro.tumor_mask]
        d_des_tum = d_des_tum * (self.dose_ref_gy / float(np.mean(d_des_tum)))

        rhs = (self.d_tum.T @ d_des_tum) / float(self.d_tum.shape[0]) + self.rhs_shell
        lip = self.lip_base + float(oar_weight) * self.norm_oar
        inv_l = 1.0 / lip
        n_oar = float(self.d_oar.shape[0])

        x = np.maximum(np.linalg.solve(self.h_base + 0.12 * float(oar_weight) * self.g_oar, rhs), 0.0)
        y = x.copy()
        t = 1.0
        for _ in range(n_iter):
            y_pos = np.maximum(y, 0.0)
            oar_over = np.maximum(self.d_oar @ y_pos - float(oar_hinge_gy), 0.0)
            grad = (self.h_base @ y_pos - rhs) + (float(oar_weight) / n_oar) * (self.d_oar.T @ oar_over)
            x_next = np.maximum(y_pos - inv_l * grad, 0.0)
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            y = x_next + ((t - 1.0) / t_next) * (x_next - x)
            x = x_next
            t = t_next

        dose_grid = (self.d_dep @ x).reshape(self.shape)
        scale = self.dose_ref_gy / float(np.mean(dose_grid[self.dro.tumor_mask]))
        return dose_grid * scale, x * scale

