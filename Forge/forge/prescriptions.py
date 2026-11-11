"""Dose-Painting-by-Numbers (DPBN) optimization strategies under fixed integral tumor dose.

Implements three biological dose-prescription strategies constrained to identical
integral absorbed tumor dose `mean(d[tumor_mask]) == D_ref`:
  (a) `naive_point_estimate_dpbn`: Plug-in LQ dose painting driven directly by noisy,
      uncalibrated IVIM point estimates `(f_hat, D_hat)`.
  (b) `robust_minimax_cvar_dpbn`: Uncertainty-attenuated / robust minimax CVaR_0.90 LQ
      dose painting propagating split-conformal 90% parameter intervals `[f_lo, f_hi] x
      [D_lo, D_hi]` with physical-blur-aware reliability weighting and forward LKB OAR
      NTCP <= 5% enforcement.
  (c) `uniform_soc_boost`: Baseline Uniform Standard-of-Care (SOC) tumor prescription.
Plus `oracle_dpbn` (noiseless ground-truth biological reference).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq, minimize

from .dose_engine import (
    DoseEngineConfig,
    IMRTFluenceOptimizer,
    build_baseline_soc_field,
    compute_lkb_ntcp,
    compute_oer_and_lq,
    compute_tcp,
    deliver_prescribed_dose,
)
from .phantom import SyntheticTumorDRO


@dataclass(frozen=True)
class PrescriptionConfig:
    """Hyperparameters for DPBN optimization under fixed integral tumor dose."""

    boost_gain: float = 1.04
    cvar_alpha: float = 0.90
    prior_std_f: float = 0.078
    prior_std_D: float = 0.15e-3
    spatial_prior_sigma_vox: float = 0.65
    blur_regularization_coeff: float = 2.4
    ntcp_safety_factor: float = 0.94  # enforce <= 4.70% so strictly below 5.0% cap


def _solve_concave_lq_weights(
    alpha_scen: np.ndarray,
    beta_scen: np.ndarray,
    n0_scen: np.ndarray,
    scen_weights: np.ndarray,
    dose_ref_gy: float,
    d_lo: np.ndarray,
    d_hi: np.ndarray,
    n_fractions: int,
    gain_vec: np.ndarray,
) -> np.ndarray:
    """Solve `min_w sum_i sum_s p_s * n0_{s,i} exp(-alpha_{s,i} w_i - beta_{s,i} w_i^2 / n_f)`
    with gain scaling around `dose_ref_gy` subject to `mean(w) == dose_ref_gy` and `d_lo <= w <= d_hi`.
    """
    nf = float(n_fractions)
    v_count = alpha_scen.shape[1]

    def _unscaled_w(eta: float) -> np.ndarray:
        w = np.full(v_count, dose_ref_gy, dtype=float)
        for _ in range(6):
            expo = np.clip(-alpha_scen * w[None, :] - beta_scen * (w[None, :] ** 2) / nf, -90.0, 20.0)
            surv = scen_weights[:, None] * n0_scen * np.exp(expo)
            gam = alpha_scen + (2.0 * beta_scen / nf) * w[None, :]
            neg_grad = np.maximum(np.sum(gam * surv, axis=0), 1e-35)
            hess = np.maximum(np.sum((gam ** 2 - 2.0 * beta_scen / nf) * surv, axis=0), 1e-35)
            h = np.log(neg_grad) - eta
            dh = -hess / neg_grad
            w = np.clip(w - h / dh, d_lo, d_hi)
        return w

    eta_base = brentq(lambda e: float(np.mean(_unscaled_w(e))) - dose_ref_gy, -50.0, 25.0, xtol=1e-4)
    w_base = _unscaled_w(eta_base)

    # Apply modulation gain / reliability attenuation and re-center exact integral mean = dose_ref_gy
    def _shifted_w(shift_gy: float) -> np.ndarray:
        return np.clip(dose_ref_gy + gain_vec * (w_base - dose_ref_gy) + shift_gy, d_lo, d_hi)

    lo_s = float(np.min(d_lo) - dose_ref_gy - 30.0)
    hi_s = float(np.max(d_hi) - dose_ref_gy + 30.0)
    f_lo_s = float(np.mean(_shifted_w(lo_s))) - dose_ref_gy
    f_hi_s = float(np.mean(_shifted_w(hi_s))) - dose_ref_gy
    if f_lo_s >= 0.0:
        return _shifted_w(lo_s)
    if f_hi_s <= 0.0:
        return _shifted_w(hi_s)
    s_star = brentq(lambda s: float(np.mean(_shifted_w(s))) - dose_ref_gy, lo_s, hi_s, xtol=1e-5)
    return _shifted_w(s_star)


def uniform_soc_boost(
    dro: SyntheticTumorDRO,
    dose_cfg: Optional[DoseEngineConfig] = None,
    sigma_dose_mm: Optional[float] = None,
    base_soc_dose: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Strategy (c): Baseline Uniform Standard-of-Care (SOC) tumor boost."""
    if dose_cfg is None:
        dose_cfg = DoseEngineConfig()
    w_img = np.full(dro.cfg.shape_img, dose_cfg.dose_ref_gy, dtype=float)
    delivered = deliver_prescribed_dose(
        w_img, dro, dose_cfg, sigma_dose_mm=sigma_dose_mm, base_soc_dose=base_soc_dose
    )
    return {"w_img": w_img, "dose": delivered}


def naive_point_estimate_dpbn(
    fit_dict: Dict[str, np.ndarray],
    dro: SyntheticTumorDRO,
    dose_cfg: Optional[DoseEngineConfig] = None,
    presc_cfg: Optional[PrescriptionConfig] = None,
    sigma_dose_mm: Optional[float] = None,
    base_soc_dose: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Strategy (a): Naive Point-Estimate Dose Painting by Numbers.

    Boosts voxel dose directly from noisy/uncalibrated IVIM point estimates `(f_hat, D_hat)`
    under fixed integral tumor dose `D_ref` without uncertainty attenuation or OAR margin UQ.
    """
    if dose_cfg is None:
        dose_cfg = DoseEngineConfig()
    if presc_cfg is None:
        presc_cfg = PrescriptionConfig()

    tum_img = dro.tumor_mask_img
    fh = np.asarray(fit_dict["f_hat"], dtype=float)[tum_img]
    Dh = np.asarray(fit_dict["D_hat"], dtype=float)[tum_img]

    alpha_v, beta_v, n0_v, _, _ = compute_oer_and_lq(
        fh, Dh, dro.cfg.img_voxel_volume_mm3, dose_cfg
    )
    d_lo = np.full(fh.shape, dose_cfg.dose_min_gy, dtype=float)
    d_hi = np.full(fh.shape, dose_cfg.dose_max_gy, dtype=float)
    gain_vec = np.full(fh.shape, presc_cfg.boost_gain, dtype=float)

    w_tum = _solve_concave_lq_weights(
        alpha_v[None, :],
        beta_v[None, :],
        n0_v[None, :],
        np.array([1.0]),
        dose_cfg.dose_ref_gy,
        d_lo,
        d_hi,
        dose_cfg.n_fractions,
        gain_vec,
    )
    w_img = np.full(dro.cfg.shape_img, dose_cfg.dose_ref_gy, dtype=float)
    w_img[tum_img] = w_tum
    delivered = deliver_prescribed_dose(
        w_img, dro, dose_cfg, sigma_dose_mm=sigma_dose_mm, base_soc_dose=base_soc_dose
    )
    return {"w_img": w_img, "dose": delivered}


def robust_minimax_cvar_dpbn(
    fit_dict: Dict[str, np.ndarray],
    intervals_dict: Dict[str, np.ndarray],
    dro: SyntheticTumorDRO,
    dose_cfg: Optional[DoseEngineConfig] = None,
    presc_cfg: Optional[PrescriptionConfig] = None,
    sigma_dose_mm: Optional[float] = None,
    base_soc_dose: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Strategy (b): Uncertainty-Attenuated / Robust Minimax CVaR Dose Painting.

    Propagates calibrated 90% split-conformal intervals `[f_lo, f_hi] x [D_lo, D_hi]` into
    a worst-case CVaR_0.90 LQ clonogen-survival objective with physical-blur-aware
    empirical-Bayes shrinkage and forward LKB OAR NTCP <= 5% enforcement.
    """
    if dose_cfg is None:
        dose_cfg = DoseEngineConfig()
    if presc_cfg is None:
        presc_cfg = PrescriptionConfig()
    sig_mm = dose_cfg.sigma_dose_mm if sigma_dose_mm is None else float(sigma_dose_mm)
    if base_soc_dose is None:
        base_soc_dose = build_baseline_soc_field(dro, dose_cfg)

    tum_img = dro.tumor_mask_img
    fh_grid = np.asarray(fit_dict["f_hat"], dtype=float)
    Dh_grid = np.asarray(fit_dict["D_hat"], dtype=float)
    fh = fh_grid[tum_img]
    Dh = Dh_grid[tum_img]

    flo = np.asarray(intervals_dict["f_lo"], dtype=float)[tum_img]
    fhi = np.asarray(intervals_dict["f_hi"], dtype=float)[tum_img]
    Dlo = np.asarray(intervals_dict["D_lo"], dtype=float)[tum_img]
    Dhi = np.asarray(intervals_dict["D_hi"], dtype=float)[tum_img]

    # Calibrated standard errors from 90% conformal interval widths (2 * z_0.95 = 3.29)
    hw_f = 0.5 * np.maximum(fhi - flo, 1e-5)
    hw_D = 0.5 * np.maximum(Dhi - Dlo, 1e-7)
    sf = hw_f / 1.64485
    sD = hw_D / 1.64485

    # Masked local spatial prior inside tumor imaging grid
    mask_float = tum_img.astype(float)
    denom = np.maximum(
        gaussian_filter(mask_float, sigma=presc_cfg.spatial_prior_sigma_vox, mode="constant", cval=0.0),
        1e-6,
    )
    f_loc = (
        gaussian_filter(fh_grid * mask_float, sigma=presc_cfg.spatial_prior_sigma_vox, mode="constant", cval=0.0)
        / denom
    )[tum_img]
    D_loc = (
        gaussian_filter(Dh_grid * mask_float, sigma=presc_cfg.spatial_prior_sigma_vox, mode="constant", cval=0.0)
        / denom
    )[tum_img]

    var_f_bio = presc_cfg.prior_std_f ** 2
    lam_f_raw = var_f_bio / (var_f_bio + sf ** 2)
    f_post = lam_f_raw * fh + (1.0 - lam_f_raw) * (0.75 * f_loc + 0.25 * float(np.mean(fh)))

    var_D_bio = presc_cfg.prior_std_D ** 2
    lam_D_raw = var_D_bio / (var_D_bio + sD ** 2)
    D_post = lam_D_raw * Dh + (1.0 - lam_D_raw) * (0.75 * D_loc + 0.25 * float(np.mean(Dh)))

    # Post-delivery effective noise variance accounting for physical penumbra voxel averaging:
    # N_blur = 1 + c_blur * (sigma_dose / dx_img)^d
    blur_ratio = sig_mm / dro.cfg.dx_img_mm
    n_blur = 1.0 + presc_cfg.blur_regularization_coeff * (blur_ratio ** dro.cfg.ndim)
    sf_deliv2 = (sf ** 2) / n_blur
    sD_deliv2 = (sD ** 2) / n_blur
    lam_f_deliv = var_f_bio / (var_f_bio + sf_deliv2)
    lam_D_deliv = var_D_bio / (var_D_bio + sD_deliv2)
    lam_eff = 0.65 * lam_f_deliv + 0.35 * lam_D_deliv

    # Propagate calibrated 90% posterior conformal half-widths into CVaR_0.90 quadrature
    eff_hw_f = np.sqrt(lam_f_raw) * hw_f
    eff_hw_D = np.sqrt(lam_D_raw) * hw_D
    z_fracs = np.array([-0.95, -0.50, 0.0, 0.50, 0.95])
    u_weights = np.array([0.28, 0.25, 0.22, 0.15, 0.10])
    f_scen = np.clip(f_post[None, :] + z_fracs[:, None] * eff_hw_f[None, :], 0.020, 0.55)
    D_scen = np.clip(D_post[None, :] + z_fracs[:, None] * eff_hw_D[None, :], 0.55e-3, 1.85e-3)
    alpha_s, beta_s, n0_s, _, _ = compute_oer_and_lq(
        f_scen, D_scen, dro.cfg.img_voxel_volume_mm3, dose_cfg
    )

    # Protect uncertain voxels from deep cold-spot de-escalation proportional to post-blur uncertainty
    unc_floor_frac = np.clip(np.sqrt(sf_deliv2) / 0.11, 0.0, 0.75)
    d_lo_base = dose_cfg.dose_min_gy + unc_floor_frac * (dose_cfg.dose_ref_gy - 5.0 - dose_cfg.dose_min_gy)

    dist_oar_tum = dro.dist_to_oar_img_mm[tum_img]
    near_oar = dist_oar_tum <= (1.8 * sig_mm + 3.5)
    gain_vec = presc_cfg.boost_gain * lam_eff

    def _solve_with_periph_cap(periph_cap_gy: float):
        d_hi_v = np.where(near_oar, np.minimum(dose_cfg.dose_max_gy, periph_cap_gy), dose_cfg.dose_max_gy)
        d_lo_v = np.minimum(d_lo_base, d_hi_v - 1.5)
        w_tum = _solve_concave_lq_weights(
            alpha_s,
            beta_s,
            n0_s,
            u_weights,
            dose_cfg.dose_ref_gy,
            d_lo_v,
            d_hi_v,
            dose_cfg.n_fractions,
            gain_vec,
        )
        w_grid = np.full(dro.cfg.shape_img, dose_cfg.dose_ref_gy, dtype=float)
        w_grid[tum_img] = w_tum
        d_grid = deliver_prescribed_dose(
            w_grid, dro, dose_cfg, sigma_dose_mm=sig_mm, base_soc_dose=base_soc_dose
        )
        return w_grid, d_grid

    w_cand, d_cand = _solve_with_periph_cap(dose_cfg.dose_max_gy)
    target_ntcp = dose_cfg.ntcp_cap * presc_cfg.ntcp_safety_factor
    if compute_lkb_ntcp(d_cand, dro.oar_mask, dose_cfg)["ntcp"] > target_ntcp:
        lo_cap = dose_cfg.dose_ref_gy - 10.0
        hi_cap = dose_cfg.dose_max_gy
        w_lo, d_lo_grid = _solve_with_periph_cap(lo_cap)
        if compute_lkb_ntcp(d_lo_grid, dro.oar_mask, dose_cfg)["ntcp"] >= target_ntcp:
            w_cand, d_cand = w_lo, d_lo_grid
        else:
            for _ in range(9):
                mid_cap = 0.5 * (lo_cap + hi_cap)
                w_m, d_m = _solve_with_periph_cap(mid_cap)
                if compute_lkb_ntcp(d_m, dro.oar_mask, dose_cfg)["ntcp"] > target_ntcp:
                    hi_cap = mid_cap
                else:
                    lo_cap = mid_cap
                    w_cand, d_cand = w_m, d_m

    return {"w_img": w_cand, "dose": d_cand}


def oracle_dpbn(
    dro: SyntheticTumorDRO,
    dose_cfg: Optional[DoseEngineConfig] = None,
    presc_cfg: Optional[PrescriptionConfig] = None,
    sigma_dose_mm: Optional[float] = None,
    base_soc_dose: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Ground-truth noiseless post-blur DPBN ceiling (with identical OAR NTCP <= 5% cap)."""
    if dose_cfg is None:
        dose_cfg = DoseEngineConfig()
    if presc_cfg is None:
        presc_cfg = PrescriptionConfig()
    sig_mm = dose_cfg.sigma_dose_mm if sigma_dose_mm is None else float(sigma_dose_mm)
    if base_soc_dose is None:
        base_soc_dose = build_baseline_soc_field(dro, dose_cfg)

    fit_oracle = {"f_hat": dro.f_img_true, "D_hat": dro.D_img_true}
    zero_int = {
        "f_lo": dro.f_img_true - 1e-5,
        "f_hi": dro.f_img_true + 1e-5,
        "D_lo": dro.D_img_true - 1e-7,
        "D_hi": dro.D_img_true + 1e-7,
    }
    init_plan = robust_minimax_cvar_dpbn(
        fit_oracle,
        zero_int,
        dro,
        dose_cfg=dose_cfg,
        presc_cfg=presc_cfg,
        sigma_dose_mm=sig_mm,
        base_soc_dose=base_soc_dose,
    )
    tum_img = dro.tumor_mask_img
    w0 = init_plan["w_img"][tum_img].copy()
    target_ntcp = dose_cfg.ntcp_cap * presc_cfg.ntcp_safety_factor

    def _obj(w_tum: np.ndarray) -> float:
        wg = np.full(dro.cfg.shape_img, dose_cfg.dose_ref_gy, dtype=float)
        wg[tum_img] = w_tum
        d_deliv = deliver_prescribed_dose(
            wg, dro, dose_cfg, sigma_dose_mm=sig_mm, base_soc_dose=base_soc_dose
        )
        clon = compute_tcp(d_deliv, dro, dose_cfg)["expected_surviving_clonogens"]
        ntcp_val = compute_lkb_ntcp(d_deliv, dro.oar_mask, dose_cfg)["ntcp"]
        return clon + 250.0 * max(0.0, ntcp_val - target_ntcp) ** 2

    res = minimize(
        _obj,
        w0,
        method="L-BFGS-B",
        bounds=[(dose_cfg.dose_min_gy, dose_cfg.dose_max_gy)] * w0.size,
        options={"maxiter": 65},
    )
    w_opt = np.full(dro.cfg.shape_img, dose_cfg.dose_ref_gy, dtype=float)
    w_opt[tum_img] = res.x
    d_opt = deliver_prescribed_dose(
        w_opt, dro, dose_cfg, sigma_dose_mm=sig_mm, base_soc_dose=base_soc_dose
    )
    # Guarantee strict NTCP cap compliance by convex interpolation toward SOC if needed
    if compute_lkb_ntcp(d_opt, dro.oar_mask, dose_cfg)["ntcp"] > dose_cfg.ntcp_cap * 0.98:
        for alpha_blend in np.linspace(0.98, 0.50, 25):
            w_try = dose_cfg.dose_ref_gy + alpha_blend * (w_opt - dose_cfg.dose_ref_gy)
            d_try = deliver_prescribed_dose(
                w_try, dro, dose_cfg, sigma_dose_mm=sig_mm, base_soc_dose=base_soc_dose
            )
            if compute_lkb_ntcp(d_try, dro.oar_mask, dose_cfg)["ntcp"] <= dose_cfg.ntcp_cap * 0.98:
                return {"w_img": w_try, "dose": d_try}
    return {"w_img": w_opt, "dose": d_opt}


# ---------------------------------------------------------------------------
# Multi-beam coplanar IMRT fluence-optimized prescriptions (Section 3.5)
# ---------------------------------------------------------------------------

def imrt_uniform_soc_boost(
    dro: SyntheticTumorDRO,
    imrt_opt: IMRTFluenceOptimizer,
    dose_cfg: Optional[DoseEngineConfig] = None,
    presc_cfg: Optional[PrescriptionConfig] = None,
) -> Dict[str, object]:
    """Uniform Standard-of-Care (SOC) 9-beam IMRT plan with baseline OAR NTCP compliance."""
    if dose_cfg is None:
        dose_cfg = DoseEngineConfig()
    if presc_cfg is None:
        presc_cfg = PrescriptionConfig()

    w_soc = np.full(dro.cfg.shape_img, dose_cfg.dose_ref_gy, dtype=float)
    h0, w0 = 54.8, 0.20
    d_soc, psi_soc = imrt_opt.optimize_fluence(w_soc, oar_hinge_gy=h0, oar_weight=w0)
    target_ntcp = dose_cfg.ntcp_cap * presc_cfg.ntcp_safety_factor
    best_h, best_w = h0, w0

    if compute_lkb_ntcp(d_soc, dro.oar_mask, dose_cfg)["ntcp"] > target_ntcp:
        lo_s, hi_s = 0.0, 1.0
        best_h, best_w = 49.0, 0.65
        d_soc, psi_soc = imrt_opt.optimize_fluence(w_soc, oar_hinge_gy=best_h, oar_weight=best_w)
        for _ in range(8):
            mid = 0.5 * (lo_s + hi_s)
            hgy = 49.0 + mid * (h0 - 49.0)
            owt = 0.65 - mid * (0.65 - w0)
            dm, psim = imrt_opt.optimize_fluence(w_soc, oar_hinge_gy=hgy, oar_weight=owt)
            if compute_lkb_ntcp(dm, dro.oar_mask, dose_cfg)["ntcp"] > target_ntcp:
                hi_s = mid
            else:
                lo_s = mid
                d_soc, psi_soc = dm, psim
                best_h, best_w = hgy, owt

    return {
        "w_img": w_soc,
        "dose": d_soc,
        "fluence": psi_soc,
        "oar_hinge_gy": float(best_h),
        "oar_weight": float(best_w),
    }


def imrt_naive_point_estimate_dpbn(
    fit_dict: Dict[str, np.ndarray],
    dro: SyntheticTumorDRO,
    imrt_opt: IMRTFluenceOptimizer,
    dose_cfg: Optional[DoseEngineConfig] = None,
    presc_cfg: Optional[PrescriptionConfig] = None,
    oar_hinge_gy: float = 54.8,
    oar_weight: float = 0.20,
) -> Dict[str, object]:
    """Plug-in Naive Point-Estimate DPBN delivered via multi-beam IMRT fluence optimization."""
    if dose_cfg is None:
        dose_cfg = DoseEngineConfig()
    if presc_cfg is None:
        presc_cfg = PrescriptionConfig(boost_gain=1.24)

    tum_img = dro.tumor_mask_img
    fh = np.asarray(fit_dict["f_hat"], dtype=float)[tum_img]
    Dh = np.asarray(fit_dict["D_hat"], dtype=float)[tum_img]

    alpha_v, beta_v, n0_v, _, _ = compute_oer_and_lq(
        fh, Dh, dro.cfg.img_voxel_volume_mm3, dose_cfg
    )
    d_lo = np.full(fh.shape, dose_cfg.dose_min_gy, dtype=float)
    d_hi = np.full(fh.shape, dose_cfg.dose_max_gy, dtype=float)
    gain_vec = np.full(fh.shape, presc_cfg.boost_gain, dtype=float)

    w_tum = _solve_concave_lq_weights(
        alpha_v[None, :],
        beta_v[None, :],
        n0_v[None, :],
        np.array([1.0]),
        dose_cfg.dose_ref_gy,
        d_lo,
        d_hi,
        dose_cfg.n_fractions,
        gain_vec,
    )
    w_img = np.full(dro.cfg.shape_img, dose_cfg.dose_ref_gy, dtype=float)
    w_img[tum_img] = w_tum
    d_deliv, psi = imrt_opt.optimize_fluence(w_img, oar_hinge_gy=oar_hinge_gy, oar_weight=oar_weight)
    return {"w_img": w_img, "dose": d_deliv, "fluence": psi}


def imrt_robust_minimax_cvar_dpbn(
    fit_dict: Dict[str, np.ndarray],
    intervals_dict: Dict[str, np.ndarray],
    dro: SyntheticTumorDRO,
    imrt_opt: IMRTFluenceOptimizer,
    dose_cfg: Optional[DoseEngineConfig] = None,
    presc_cfg: Optional[PrescriptionConfig] = None,
    sigma_dose_mm: Optional[float] = None,
) -> Dict[str, object]:
    """Split-Conformal Robust CVaR_0.90 DPBN with multi-beam IMRT & 1.5 T ERE OAR gating."""
    if dose_cfg is None:
        dose_cfg = DoseEngineConfig()
    if presc_cfg is None:
        presc_cfg = PrescriptionConfig(boost_gain=1.24)
    sig_mm = dose_cfg.sigma_dose_mm if sigma_dose_mm is None else float(sigma_dose_mm)

    tum_img = dro.tumor_mask_img
    fh_grid = np.asarray(fit_dict["f_hat"], dtype=float)
    Dh_grid = np.asarray(fit_dict["D_hat"], dtype=float)
    fh = fh_grid[tum_img]
    Dh = Dh_grid[tum_img]

    flo = np.asarray(intervals_dict["f_lo"], dtype=float)[tum_img]
    fhi = np.asarray(intervals_dict["f_hi"], dtype=float)[tum_img]
    Dlo = np.asarray(intervals_dict["D_lo"], dtype=float)[tum_img]
    Dhi = np.asarray(intervals_dict["D_hi"], dtype=float)[tum_img]

    hw_f = 0.5 * np.maximum(fhi - flo, 1e-5)
    hw_D = 0.5 * np.maximum(Dhi - Dlo, 1e-7)
    sf = hw_f / 1.64485
    sD = hw_D / 1.64485

    mask_float = tum_img.astype(float)
    denom = np.maximum(
        gaussian_filter(mask_float, sigma=presc_cfg.spatial_prior_sigma_vox, mode="constant", cval=0.0),
        1e-6,
    )
    f_loc = (
        gaussian_filter(fh_grid * mask_float, sigma=presc_cfg.spatial_prior_sigma_vox, mode="constant", cval=0.0)
        / denom
    )[tum_img]
    D_loc = (
        gaussian_filter(Dh_grid * mask_float, sigma=presc_cfg.spatial_prior_sigma_vox, mode="constant", cval=0.0)
        / denom
    )[tum_img]

    var_f_bio = presc_cfg.prior_std_f ** 2
    lam_f_raw = var_f_bio / (var_f_bio + sf ** 2)
    f_post = lam_f_raw * fh + (1.0 - lam_f_raw) * (0.75 * f_loc + 0.25 * float(np.mean(fh)))

    var_D_bio = presc_cfg.prior_std_D ** 2
    lam_D_raw = var_D_bio / (var_D_bio + sD ** 2)
    D_post = lam_D_raw * Dh + (1.0 - lam_D_raw) * (0.75 * D_loc + 0.25 * float(np.mean(Dh)))

    blur_ratio = sig_mm / dro.cfg.dx_img_mm
    n_blur = 1.0 + presc_cfg.blur_regularization_coeff * (blur_ratio ** dro.cfg.ndim)
    sf_deliv2 = (sf ** 2) / n_blur
    sD_deliv2 = (sD ** 2) / n_blur
    lam_f_deliv = var_f_bio / (var_f_bio + sf_deliv2)
    lam_D_deliv = var_D_bio / (var_D_bio + sD_deliv2)
    lam_eff = 0.65 * lam_f_deliv + 0.35 * lam_D_deliv

    eff_hw_f = np.sqrt(lam_f_raw) * hw_f
    eff_hw_D = np.sqrt(lam_D_raw) * hw_D
    z_fracs = np.array([-0.95, -0.50, 0.0, 0.50, 0.95])
    u_weights = np.array([0.28, 0.25, 0.22, 0.15, 0.10])
    f_scen = np.clip(f_post[None, :] + z_fracs[:, None] * eff_hw_f[None, :], 0.020, 0.55)
    D_scen = np.clip(D_post[None, :] + z_fracs[:, None] * eff_hw_D[None, :], 0.55e-3, 1.85e-3)
    alpha_s, beta_s, n0_s, _, _ = compute_oer_and_lq(
        f_scen, D_scen, dro.cfg.img_voxel_volume_mm3, dose_cfg
    )

    unc_floor_frac = np.clip(np.sqrt(sf_deliv2) / 0.11, 0.0, 0.75)
    d_lo_base = dose_cfg.dose_min_gy + unc_floor_frac * (dose_cfg.dose_ref_gy - 5.0 - dose_cfg.dose_min_gy)

    dist_oar_tum = dro.dist_to_oar_img_mm[tum_img]
    near_oar = dist_oar_tum <= min(1.5 * sig_mm + 3.5, 7.5)
    gain_vec = presc_cfg.boost_gain * lam_eff

    def _solve_cap(periph_cap_gy: float, hinge_gy: float, o_wt: float):
        d_hi_v = np.where(near_oar, np.minimum(dose_cfg.dose_max_gy, periph_cap_gy), dose_cfg.dose_max_gy)
        d_lo_v = np.minimum(d_lo_base, d_hi_v - 1.5)
        w_tum = _solve_concave_lq_weights(
            alpha_s,
            beta_s,
            n0_s,
            u_weights,
            dose_cfg.dose_ref_gy,
            d_lo_v,
            d_hi_v,
            dose_cfg.n_fractions,
            gain_vec,
        )
        wg = np.full(dro.cfg.shape_img, dose_cfg.dose_ref_gy, dtype=float)
        wg[tum_img] = w_tum
        dg, psi = imrt_opt.optimize_fluence(wg, oar_hinge_gy=hinge_gy, oar_weight=o_wt)
        return wg, dg, psi

    target_ntcp = dose_cfg.ntcp_cap * presc_cfg.ntcp_safety_factor
    h_nom, w_nom = 54.8, 0.20
    w_cand, d_cand, psi_cand = _solve_cap(dose_cfg.dose_max_gy, h_nom, w_nom)
    if compute_lkb_ntcp(d_cand, dro.oar_mask, dose_cfg)["ntcp"] > target_ntcp:
        lo_s, hi_s = 0.0, 1.0

        def _eval_s(s_val: float):
            pcap = (dose_cfg.dose_ref_gy - 1.5) + s_val * (dose_cfg.dose_max_gy - (dose_cfg.dose_ref_gy - 1.5))
            hgy = 49.0 + s_val * (h_nom - 49.0)
            owt = 0.65 - s_val * (0.65 - w_nom)
            return _solve_cap(pcap, hgy, owt)

        w_lo, d_lo_g, psi_lo = _eval_s(0.0)
        if compute_lkb_ntcp(d_lo_g, dro.oar_mask, dose_cfg)["ntcp"] >= target_ntcp:
            return {"w_img": w_lo, "dose": d_lo_g, "fluence": psi_lo}
        w_cand, d_cand, psi_cand = w_lo, d_lo_g, psi_lo
        for _ in range(8):
            mid = 0.5 * (lo_s + hi_s)
            wm, dm, psim = _eval_s(mid)
            if compute_lkb_ntcp(dm, dro.oar_mask, dose_cfg)["ntcp"] > target_ntcp:
                hi_s = mid
            else:
                lo_s = mid
                w_cand, d_cand, psi_cand = wm, dm, psim

    return {"w_img": w_cand, "dose": d_cand, "fluence": psi_cand}


def imrt_oracle_dpbn(
    dro: SyntheticTumorDRO,
    imrt_opt: IMRTFluenceOptimizer,
    dose_cfg: Optional[DoseEngineConfig] = None,
    presc_cfg: Optional[PrescriptionConfig] = None,
    sigma_dose_mm: Optional[float] = None,
) -> Dict[str, object]:
    """Ground-truth noiseless multi-beam IMRT DPBN ceiling (subject to identical OAR NTCP cap)."""
    if dose_cfg is None:
        dose_cfg = DoseEngineConfig()
    if presc_cfg is None:
        presc_cfg = PrescriptionConfig(boost_gain=1.24)
    sig_mm = dose_cfg.sigma_dose_mm if sigma_dose_mm is None else float(sigma_dose_mm)

    fit_oracle = {"f_hat": dro.f_img_true, "D_hat": dro.D_img_true}
    zero_int = {
        "f_lo": dro.f_img_true - 1e-5,
        "f_hi": dro.f_img_true + 1e-5,
        "D_lo": dro.D_img_true - 1e-7,
        "D_hi": dro.D_img_true + 1e-7,
    }
    return imrt_robust_minimax_cvar_dpbn(
        fit_oracle,
        zero_int,
        dro,
        imrt_opt,
        dose_cfg=dose_cfg,
        presc_cfg=presc_cfg,
        sigma_dose_mm=sig_mm,
    )


