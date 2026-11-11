r"""Real In-Vivo Multi-Shell Human Brain Subsampling Experiment (Experiment 4).

Evaluates fractional diffusion order identifiability, boundary railing on ``[0.1, 1.0]``,
empirical Rician Cramér-Rao lower bounds ``CRLB(alpha)``, and Conformalized Quantile
Regression (CQR) interval widths on open multi-shell human brain diffusion MRI data
(Hansen & Jespersen, *Sci. Data* 2016; ``dipy.data.read_cfin_dwi``, 16 shells from
``b = 0`` to ``b = 3000 s/mm^2`` in ``200 s/mm^2`` increments).

Compares on a representative mid-axial brain slice (``z = 9``) across White Matter (WM),
Cortical Gray Matter (GM), and Ventricular Cerebrospinal Fluid (CSF) ROIs:
  (a) Clinical low-b subsample (``b <= 1000 s/mm^2``, 6 shells: ``0..1000 s/mm^2``), vs.
  (b) Full high-b acquisition (``b <= 3000 s/mm^2``, 16 shells: ``0..3000 s/mm^2``),
across 4-parameter CTRW, 3-parameter CTRW (``beta = 1``), and KWW stretched-exponential models.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from . import estimators, fim

CFIN_SLICE_Z: int = 9
CLINICAL_BMAX: float = 1000.0
HIGHB_BMAX: float = 3000.0


def _default_slice_cache_path() -> Path:
    return Path(__file__).resolve().parents[1] / "results" / f"cfin_slice_z{CFIN_SLICE_Z}.npz"


def load_cfin_slice(
    slice_z: int = CFIN_SLICE_Z,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Load and preprocess mid-axial human brain multi-shell DWI slice from ``cfin_multib``.

    Extracts 3-orthogonal-direction clinical trace shells (``trace3_4d``) and 33-direction
    spherical powder-averaged shells (``powder_4d``) across ``b in {0, 200, ..., 3000} s/mm^2``,
    segments brain parenchyma via ``median_otsu`` and anatomical WM / GM / CSF ROIs via
    clinical-shell (``b <= 1000``) diffusion tensor FA and MD, and estimates both peripheral
    background Rayleigh noise (``sigma_bg``) and central-brain coil Rician noise floor
    (``sigma_vent``) from core lateral-ventricle CSF at ``b = 3000 s/mm^2``.
    """
    if cache_path is None:
        cache_path = (
            _default_slice_cache_path()
            if int(slice_z) == CFIN_SLICE_Z
            else Path(__file__).resolve().parents[1] / "results" / f"cfin_slice_z{int(slice_z)}.npz"
        )

    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as npz:
            return {
                "slice_z": int(npz["slice_z"]),
                "shells": npz["shells"].astype(float),
                "n_dirs_trace": npz["n_dirs_trace"].astype(float),
                "n_dirs_powder": npz["n_dirs_powder"].astype(float),
                "b0_slice": npz["b0_slice"].astype(float),
                "trace3_4d": npz["trace3_4d"].astype(float),
                "powder_4d": npz["powder_4d"].astype(float),
                "brain_mask": npz["brain_mask"].astype(bool),
                "wm_mask": npz["wm_mask"].astype(bool),
                "gm_mask": npz["gm_mask"].astype(bool),
                "csf_mask": npz["csf_mask"].astype(bool),
                "vent_core_mask": npz["vent_core_mask"].astype(bool),
                "fa_map": npz["fa_map"].astype(float),
                "md_map": npz["md_map"].astype(float),
                "sigma_bg": float(npz["sigma_bg"]),
                "sigma_vent": float(npz["sigma_vent"]),
                "voxel_size_mm": npz["voxel_size_mm"].astype(float),
            }

    from dipy.core.gradients import gradient_table
    from dipy.data import fetch_cfin_multib, read_cfin_dwi
    import dipy.reconst.dti as dti
    from dipy.segment.mask import median_otsu

    fetch_cfin_multib()
    img, gtab = read_cfin_dwi()
    data = np.asarray(img.get_fdata(), dtype=float)
    voxel_size_mm = np.asarray(img.header.get_zooms()[:3], dtype=float)

    z = int(slice_z)
    slice_4d = data[:, :, z, :]
    bvals_round = np.round(gtab.bvals, -2)
    shells = np.unique(bvals_round)

    # Whole-brain Otsu mask on b = 0 reference volume
    b0_vol = data[:, :, :, gtab.b0s_mask].mean(axis=-1)
    _, mask_3d = median_otsu(b0_vol, median_radius=2, numpass=1)
    brain_mask = np.asarray(mask_3d[:, :, z], dtype=bool)

    # Anatomical ROI segmentation from clinical b <= 1000 DTI
    clin_vol_mask = bvals_round <= CLINICAL_BMAX
    gtab_clin = gradient_table(
        gtab.bvals[clin_vol_mask], bvecs=gtab.bvecs[clin_vol_mask]
    )
    tenfit = dti.TensorModel(gtab_clin).fit(
        slice_4d[:, :, None, clin_vol_mask], mask=brain_mask[:, :, None]
    )
    fa_map = np.asarray(tenfit.fa[:, :, 0], dtype=float)
    md_map = np.asarray(tenfit.md[:, :, 0], dtype=float)

    wm_mask = brain_mask & (fa_map >= 0.40) & (md_map >= 0.55e-3) & (md_map <= 1.05e-3)
    gm_mask = brain_mask & (fa_map >= 0.08) & (fa_map < 0.25) & (md_map >= 0.70e-3) & (md_map <= 1.15e-3)
    csf_mask = brain_mask & (fa_map < 0.22) & (md_map >= 2.0e-3)
    vent_core_mask = brain_mask & (fa_map < 0.20) & (md_map >= 2.4e-3)

    # Noise-floor estimation:
    # 1. Peripheral air corners on b = 0 (Rayleigh mean E[M] = sigma * sqrt(pi / 2))
    b0_slice = slice_4d[:, :, gtab.b0s_mask].mean(axis=-1)
    air_mask = np.zeros_like(brain_mask)
    air_mask[:14, :14] = True
    air_mask[:14, -14:] = True
    air_mask[-14:, :14] = True
    air_mask[-14:, -14:] = True
    air_mask &= b0_slice > 0.0
    rayleigh_scale = float(np.sqrt(np.pi / 2.0))
    sigma_bg = float(np.mean(b0_slice[air_mask]) / rayleigh_scale)

    # 2. Central-coil noise floor from core lateral ventricles at b = 3000 s/mm^2
    #    where free water (D_CSF ~ 3.0e-3 mm^2/s) attenuates by exp(-9) ~ 1.2e-4.
    b3000_vent = slice_4d[vent_core_mask][:, bvals_round == HIGHB_BMAX]
    sigma_vent = float(np.mean(b3000_vent) / rayleigh_scale)

    # Construct 3-orthogonal-direction clinical trace DWI and 33-direction spherical average
    nx, ny = b0_slice.shape
    n_sh = shells.size
    trace3_4d = np.zeros((nx, ny, n_sh), dtype=float)
    powder_4d = np.zeros((nx, ny, n_sh), dtype=float)
    n_dirs_trace = np.zeros(n_sh, dtype=float)
    n_dirs_powder = np.zeros(n_sh, dtype=float)

    for i, sh in enumerate(shells):
        idx = np.flatnonzero(bvals_round == sh)
        powder_4d[:, :, i] = slice_4d[:, :, idx].mean(axis=-1)
        n_dirs_powder[i] = float(idx.size)
        if sh == 0.0:
            trace3_4d[:, :, i] = slice_4d[:, :, idx].mean(axis=-1)
            n_dirs_trace[i] = float(idx.size)
        else:
            bv = np.abs(gtab.bvecs[idx])
            sel = [int(idx[int(np.argmax(bv[:, ax_i]))]) for ax_i in range(3)]
            trace3_4d[:, :, i] = slice_4d[:, :, sel].mean(axis=-1)
            n_dirs_trace[i] = 3.0

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        slice_z=np.int64(z),
        shells=shells,
        n_dirs_trace=n_dirs_trace,
        n_dirs_powder=n_dirs_powder,
        b0_slice=b0_slice,
        trace3_4d=trace3_4d,
        powder_4d=powder_4d,
        brain_mask=brain_mask,
        wm_mask=wm_mask,
        gm_mask=gm_mask,
        csf_mask=csf_mask,
        vent_core_mask=vent_core_mask,
        fa_map=fa_map,
        md_map=md_map,
        sigma_bg=np.float64(sigma_bg),
        sigma_vent=np.float64(sigma_vent),
        voxel_size_mm=voxel_size_mm,
    )
    return {
        "slice_z": z,
        "shells": shells,
        "n_dirs_trace": n_dirs_trace,
        "n_dirs_powder": n_dirs_powder,
        "b0_slice": b0_slice,
        "trace3_4d": trace3_4d,
        "powder_4d": powder_4d,
        "brain_mask": brain_mask,
        "wm_mask": wm_mask,
        "gm_mask": gm_mask,
        "csf_mask": csf_mask,
        "vent_core_mask": vent_core_mask,
        "fa_map": fa_map,
        "md_map": md_map,
        "sigma_bg": sigma_bg,
        "sigma_vent": sigma_vent,
        "voxel_size_mm": voxel_size_mm,
    }


def batch_rician_crlb_alpha(
    b: np.ndarray,
    n_dirs: np.ndarray,
    theta_batch: np.ndarray,
    sigma_norm: float,
    signal_model: Literal["ctrw", "kww"] = "ctrw",
    fixed_beta: float | None = None,
    ctrw_eval: Literal["exact", "fast_lut"] = "exact",
) -> np.ndarray:
    """Vectorized voxel-wise Rician ``CRLB_SE(alpha)`` accounting for shell direction counts."""
    b_arr = np.asarray(b, dtype=float)
    nd_arr = np.asarray(n_dirs, dtype=float)
    th = np.atleast_2d(np.asarray(theta_batch, dtype=float))
    n_vox, p_dim = th.shape

    scales = np.ones(p_dim, dtype=float)
    scales[0] = 1e-3
    S, J_scaled = estimators._eval_batch_model_and_jac(
        b_arr, th / scales[None, :], scales, signal_model, ctrw_eval, fixed_beta
    )
    w = nd_arr[None, :] * fim.rician_info_factor(S / float(sigma_norm)) / (float(sigma_norm) ** 2)
    fim_scaled = np.einsum("bm,bmi,bmj->bij", w, J_scaled, J_scaled)

    se_alpha = np.empty(n_vox, dtype=float)
    reg = 1e-12 * np.eye(p_dim, dtype=float)
    for k in range(n_vox):
        try:
            cov_k = np.linalg.inv(fim_scaled[k] + reg)
            se_alpha[k] = float(np.sqrt(max(cov_k[1, 1], 0.0)))
        except np.linalg.LinAlgError:
            se_alpha[k] = float("inf")
    return se_alpha


def _slice_batch_fit(fit: estimators.BatchFitResult, sl: slice) -> estimators.BatchFitResult:
    beta_sub = None if fit.beta_hat is None else fit.beta_hat[sl]
    return estimators.BatchFitResult(
        theta_hat=fit.theta_hat[sl],
        D_hat=fit.D_hat[sl],
        alpha_hat=fit.alpha_hat[sl],
        beta_hat=beta_sub,
        S0_hat=fit.S0_hat[sl],
        rss=fit.rss[sl],
        railing=estimators.detect_boundary_railing(fit.alpha_hat[sl], beta_sub),
    )


def _calibrate_invivo_cqr(
    rng: np.random.Generator,
    b_full: np.ndarray,
    n_dirs_full: np.ndarray,
    clin_mask: np.ndarray,
    sigma_norm: float,
    empirical_s0: np.ndarray,
    signal_model: Literal["ctrw", "kww"],
    fixed_beta: float | None,
    n_samples: int = 3000,
    delta: float = 0.10,
) -> tuple[estimators.CQRAlphaModel, estimators.CQRAlphaModel]:
    """Calibrate matched 3-direction Rician trace CQR models for clinical and high-b schedules."""
    n_tot = max(int(n_samples), 200)
    n_tr = n_tot // 2

    alpha_sim = rng.uniform(0.10, 1.00, size=n_tot)
    D_sim = np.exp(rng.uniform(np.log(0.35e-3), np.log(3.2e-3), size=n_tot))
    s0_pool = np.clip(empirical_s0, 0.3, 3.0)
    s0_sim = rng.choice(s0_pool, size=n_tot, replace=True)

    if signal_model == "kww" or fixed_beta is not None:
        th_sim = np.column_stack([D_sim, alpha_sim, s0_sim])
        scales = np.array([1e-3, 1.0, 1.0], dtype=float)
    else:
        beta_sim = rng.uniform(0.35, 1.00, size=n_tot)
        th_sim = np.column_stack([D_sim, alpha_sim, beta_sim, s0_sim])
        scales = np.array([1e-3, 1.0, 1.0, 1.0], dtype=float)

    S_clean, _ = estimators._eval_batch_model_and_jac(
        b_full, th_sim / scales[None, :], scales, signal_model, "fast_lut", fixed_beta
    )
    M_sim_full = np.empty_like(S_clean)
    for m_idx in range(b_full.size):
        nd = max(int(round(float(n_dirs_full[m_idx]))), 1)
        acc = np.zeros(n_tot, dtype=float)
        for _ in range(nd):
            g_re = rng.normal(S_clean[:, m_idx], sigma_norm)
            g_im = rng.normal(0.0, sigma_norm)
            acc += np.hypot(g_re, g_im)
        M_sim_full[:, m_idx] = acc / float(nd)

    b_clin = b_full[clin_mask]
    M_sim_clin = M_sim_full[:, clin_mask]

    fit_sim_c = estimators.fit_nlls_batch(
        b_clin, M_sim_clin, signal_model=signal_model, fixed_beta=fixed_beta, exact_polish_iters=1
    )
    fit_sim_h = estimators.fit_nlls_batch(
        b_full, M_sim_full, signal_model=signal_model, fixed_beta=fixed_beta, exact_polish_iters=1
    )

    cqr_clin = estimators.fit_cqr_alpha(
        b_clin,
        M_sim_clin[:n_tr],
        _slice_batch_fit(fit_sim_c, slice(0, n_tr)),
        alpha_sim[:n_tr],
        M_sim_clin[n_tr:],
        _slice_batch_fit(fit_sim_c, slice(n_tr, n_tot)),
        alpha_sim[n_tr:],
        delta=delta,
    )
    cqr_highb = estimators.fit_cqr_alpha(
        b_full,
        M_sim_full[:n_tr],
        _slice_batch_fit(fit_sim_h, slice(0, n_tr)),
        alpha_sim[:n_tr],
        M_sim_full[n_tr:],
        _slice_batch_fit(fit_sim_h, slice(n_tr, n_tot)),
        alpha_sim[n_tr:],
        delta=delta,
    )
    return cqr_clin, cqr_highb


def _summarize_roi(
    fit_res: estimators.BatchFitResult,
    crlb_ref: np.ndarray,
    crlb_plugin: np.ndarray,
    cqr_lo: np.ndarray,
    cqr_hi: np.ndarray,
    roi_submask: np.ndarray,
    hist_edges: np.ndarray,
) -> dict[str, Any]:
    a_sub = fit_res.alpha_hat[roi_submask]
    D_sub = fit_res.D_hat[roi_submask]
    rail_up = fit_res.railing.alpha_upper[roi_submask]
    rail_lo = fit_res.railing.alpha_lower[roi_submask]
    rail_any = fit_res.railing.alpha_any[roi_submask]
    crlb_r = crlb_ref[roi_submask]
    crlb_p = crlb_plugin[roi_submask]
    widths = (cqr_hi - cqr_lo)[roi_submask]
    counts, _ = np.histogram(a_sub, bins=hist_edges)

    out: dict[str, Any] = {
        "n_voxels": int(np.sum(roi_submask)),
        "alpha_median": float(np.median(a_sub)),
        "alpha_mean": float(np.mean(a_sub)),
        "alpha_iqr": float(np.percentile(a_sub, 75) - np.percentile(a_sub, 25)),
        "D_median_x1e3": float(np.median(D_sub) * 1e3),
        "railing_total_rate": float(np.mean(rail_any)),
        "railing_upper_rate": float(np.mean(rail_up)),
        "railing_lower_rate": float(np.mean(rail_lo)),
        "crlb_alpha_median": float(np.median(crlb_r)),
        "crlb_alpha_iqr": float(np.percentile(crlb_r, 75) - np.percentile(crlb_r, 25)),
        "crlb_plugin_median": float(np.median(crlb_p)),
        "crlb_exceed_support_rate": float(np.mean(crlb_r > 0.90)),
        "cqr_width_median": float(np.median(widths)),
        "cqr_width_mean": float(np.mean(widths)),
        "cqr_width_iqr": float(np.percentile(widths, 75) - np.percentile(widths, 25)),
        "hist_counts": counts.tolist(),
    }
    if fit_res.beta_hat is not None:
        b_sub = fit_res.beta_hat[roi_submask]
        out["beta_median"] = float(np.median(b_sub))
        out["beta_railing_rate"] = float(np.mean(fit_res.railing.beta_any[roi_submask]))
    return out


def _unmask_2d(brain_mask: np.ndarray, values: np.ndarray, fill: float = -1.0) -> list[list[float]]:
    arr = np.full(brain_mask.shape, fill, dtype=float)
    arr[brain_mask] = np.round(values, 4)
    return arr.tolist()


def run_experiment4(
    seed_seq: np.random.SeedSequence,
    n_cqr_samples: int = 3000,
    delta: float = 0.10,
    slice_z: int = CFIN_SLICE_Z,
) -> dict[str, Any]:
    """Execute Experiment 4: Real In-Vivo High-b vs. Clinical-b Subsampling Audit."""
    rng = np.random.default_rng(seed_seq)
    sl = load_cfin_slice(slice_z=slice_z)

    shells = sl["shells"]
    clin_shell_mask = shells <= CLINICAL_BMAX
    b_clin = shells[clin_shell_mask]
    b_full = shells

    brain_mask = sl["brain_mask"]
    wm_mask = sl["wm_mask"]
    gm_mask = sl["gm_mask"]
    csf_mask = sl["csf_mask"]
    b0_slice = sl["b0_slice"]

    sigma_bg = float(sl["sigma_bg"])
    sigma_vent = float(sl["sigma_vent"])
    s0_scale = float(np.median(b0_slice[brain_mask]))
    sigma_norm = sigma_vent / s0_scale

    M_full = sl["trace3_4d"][brain_mask] / s0_scale
    M_clin = M_full[:, clin_shell_mask]
    n_dirs_full = sl["n_dirs_trace"]
    n_dirs_clin = n_dirs_full[clin_shell_mask]

    # Powder-averaged (33 directions/shell) sensitivity signals
    M_pow_full = sl["powder_4d"][brain_mask] / s0_scale
    M_pow_clin = M_pow_full[:, clin_shell_mask]

    n_brain = int(np.sum(brain_mask))
    roi_submasks = {
        "all_brain": np.ones(n_brain, dtype=bool),
        "wm": wm_mask[brain_mask],
        "gm": gm_mask[brain_mask],
        "csf": csf_mask[brain_mask],
    }

    snr_rois: dict[str, dict[str, float]] = {}
    for rkey, m2d in [
        ("all_brain", brain_mask),
        ("wm", wm_mask),
        ("gm", gm_mask),
        ("csf", csf_mask),
    ]:
        b0_vals = b0_slice[m2d]
        snr_rois[rkey] = {
            "n_voxels": int(np.sum(m2d)),
            "b0_median": float(np.median(b0_vals)),
            "snr_vent_median": float(np.median(b0_vals) / sigma_vent),
            "snr_trace3_eff_median": float(np.median(b0_vals) * np.sqrt(3.0) / sigma_vent),
            "snr_bg_median": float(np.median(b0_vals) / sigma_bg),
        }

    hist_edges = np.linspace(0.1, 1.0, 19)
    ctrw_eval_mode: Literal["exact", "fast_lut"] = "exact" if n_cqr_samples >= 1000 else "fast_lut"
    polish_iters = 3 if n_cqr_samples >= 1000 else 1

    model_specs: list[tuple[str, Literal["ctrw", "kww"], float | None]] = [
        ("ctrw_4p", "ctrw", None),
        ("ctrw_3p", "ctrw", 1.0),
        ("kww", "kww", None),
    ]

    models_out: dict[str, Any] = {}
    powder_sensitivity: dict[str, Any] = {}
    spatial_maps: dict[str, Any] = {
        "shape": list(brain_mask.shape),
        "brain_mask": brain_mask.astype(int).tolist(),
        "roi_label_map": (
            np.where(wm_mask, 1, np.where(gm_mask, 2, np.where(csf_mask, 3, 0))).tolist()
        ),
        "b0_norm": _unmask_2d(brain_mask, b0_slice[brain_mask] / s0_scale, fill=0.0),
    }

    for mkey, sig_mod, fb in model_specs:
        fit_clin = estimators.fit_nlls_batch(
            b_clin, M_clin, signal_model=sig_mod, fixed_beta=fb, exact_polish_iters=polish_iters
        )
        fit_highb = estimators.fit_nlls_batch(
            b_full, M_full, signal_model=sig_mod, fixed_beta=fb, exact_polish_iters=polish_iters
        )

        # Reference-state empirical CRLB(alpha) evaluated at high-b fit parameters
        crlb_clin_ref = batch_rician_crlb_alpha(
            b_clin, n_dirs_clin, fit_highb.theta_hat, sigma_norm,
            signal_model=sig_mod, fixed_beta=fb, ctrw_eval=ctrw_eval_mode,
        )
        crlb_highb_ref = batch_rician_crlb_alpha(
            b_full, n_dirs_full, fit_highb.theta_hat, sigma_norm,
            signal_model=sig_mod, fixed_beta=fb, ctrw_eval=ctrw_eval_mode,
        )
        crlb_clin_plug = batch_rician_crlb_alpha(
            b_clin, n_dirs_clin, fit_clin.theta_hat, sigma_norm,
            signal_model=sig_mod, fixed_beta=fb, ctrw_eval="fast_lut",
        )

        cqr_c, cqr_h = _calibrate_invivo_cqr(
            rng=rng,
            b_full=b_full,
            n_dirs_full=n_dirs_full,
            clin_mask=clin_shell_mask,
            sigma_norm=sigma_norm,
            empirical_s0=fit_highb.S0_hat,
            signal_model=sig_mod,
            fixed_beta=fb,
            n_samples=n_cqr_samples,
            delta=delta,
        )
        lo_c, hi_c = cqr_c.predict_intervals(b_clin, M_clin, fit_clin)
        lo_h, hi_h = cqr_h.predict_intervals(b_full, M_full, fit_highb)

        clin_rois = {
            rname: _summarize_roi(
                fit_clin, crlb_clin_ref, crlb_clin_plug, lo_c, hi_c, rmask, hist_edges
            )
            for rname, rmask in roi_submasks.items()
        }
        highb_rois = {
            rname: _summarize_roi(
                fit_highb, crlb_highb_ref, crlb_highb_ref, lo_h, hi_h, rmask, hist_edges
            )
            for rname, rmask in roi_submasks.items()
        }

        models_out[mkey] = {
            "clinical_1000": clin_rois,
            "highb_3000": highb_rois,
            "cqr_q_offset_clinical": float(cqr_c.q_offset),
            "cqr_q_offset_highb": float(cqr_h.q_offset),
        }

        # 33-direction spherical average sensitivity check
        f_pow_c = estimators.fit_nlls_batch(
            b_clin, M_pow_clin, signal_model=sig_mod, fixed_beta=fb, exact_polish_iters=1
        )
        f_pow_h = estimators.fit_nlls_batch(
            b_full, M_pow_full, signal_model=sig_mod, fixed_beta=fb, exact_polish_iters=1
        )
        powder_sensitivity[mkey] = {
            "clinical_railing_rate": float(f_pow_c.railing.alpha_total_rate),
            "highb_railing_rate": float(f_pow_h.railing.alpha_total_rate),
            "wm_highb_alpha_median": float(np.median(f_pow_h.alpha_hat[roi_submasks["wm"]])),
            "gm_highb_alpha_median": float(np.median(f_pow_h.alpha_hat[roi_submasks["gm"]])),
        }

        # Store compact 2D maps for Figure 4 spatial visualization
        if mkey in ("ctrw_4p", "ctrw_3p", "kww"):
            spatial_maps[f"{mkey}_alpha_clin"] = _unmask_2d(brain_mask, fit_clin.alpha_hat)
            spatial_maps[f"{mkey}_alpha_highb"] = _unmask_2d(brain_mask, fit_highb.alpha_hat)
            spatial_maps[f"{mkey}_railed_clin"] = _unmask_2d(
                brain_mask, fit_clin.railing.alpha_any.astype(float), fill=0.0
            )
            spatial_maps[f"{mkey}_railed_highb"] = _unmask_2d(
                brain_mask, fit_highb.railing.alpha_any.astype(float), fill=0.0
            )

    return {
        "dataset": {
            "name": "CFIN Multi-Shell Human Brain DWI (dipy.data.cfin_multib)",
            "citation_key": "hansen2016",
            "slice_z": int(sl["slice_z"]),
            "voxel_size_mm": [float(v) for v in sl["voxel_size_mm"]],
            "clinical_shells_s_mm2": [float(v) for v in b_clin],
            "full_shells_s_mm2": [float(v) for v in b_full],
            "n_shells_clinical": int(b_clin.size),
            "n_shells_full": int(b_full.size),
            "trace_directions_per_shell": 3,
            "powder_directions_per_shell": 33,
            "sigma_bg": sigma_bg,
            "sigma_vent": sigma_vent,
            "s0_scale": s0_scale,
            "sigma_norm": sigma_norm,
            "rois": snr_rois,
        },
        "hist_edges": hist_edges.tolist(),
        "delta": float(delta),
        "n_cqr_calibration_samples": int(n_cqr_samples),
        "models": models_out,
        "powder_avg_33dir_sensitivity": powder_sensitivity,
        "spatial_maps": spatial_maps,
    }
