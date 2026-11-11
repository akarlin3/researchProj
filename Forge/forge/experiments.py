#!/usr/bin/env python3
"""End-to-end computational experiments for Project Forge (Seed = 20261111, N = 1,000 MC).

Executes:
  * Experiment 1 (DVH & Hot-Spot Instability): Quantifies spurious spatial hot-spots
    (V107, normoxic V107), cold-spot degradation (D95, D95_hypoxic), and expected TCP
    deficit as IVIM-DWI SNR drops from 50 to 15 across N = 1,000 Monte Carlo realizations.
  * Experiment 2 (Value of Uncertainty-Aware Robust Optimization): Demonstrates that
    propagating split-conformal 90% parameter intervals into a worst-case CVaR_0.90 LQ
    objective prevents hypoxic-core cold-spot underdosing while capping OAR LKB NTCP < 5%.
  * Experiment 3 (Sensitivity to Spatial Resolution & Dose Blur): Sweeps lateral penumbra
    width `sigma_dose in [1.5, 6.0] mm` vs imaging SNR `in [12, 50]` (N = 1,000 MC per cell)
    to map the transition between mandatory explicit UQ propagation (`sigma_dose / dx_img <= 1`)
    and natural physical dose-blur regularization (`sigma_dose / dx_img > 1`).
  * Kernel & 3D Volumetric Verification: Validates stochastic Monte Carlo particle-history
    dose deposition against the analytical pencil-beam kernel and confirms 3D DRO behavior.

Writes machine-readable results to `Forge/results/forge_benchmark.json`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np

from scipy.ndimage import distance_transform_edt

from .dose_engine import (
    DoseEngineConfig,
    IMRTBeamConfig,
    IMRTFluenceOptimizer,
    analytical_pencil_beam_dose,
    build_baseline_soc_field,
    build_imrt_dose_influence_matrix,
    compute_dvh,
    compute_dvh_metrics,
    compute_lkb_ntcp,
    compute_tcp,
    deliver_prescribed_dose,
    monte_carlo_dose_kernel,
)
from .phantom import (
    PhantomConfig,
    SplitConformalCalibrator,
    fit_ivim_parameters,
    generate_anatomical_concave_dro,
    generate_tumor_dro,
    simulate_ivim_acquisition,
)
from .prescriptions import (
    PrescriptionConfig,
    imrt_naive_point_estimate_dpbn,
    imrt_oracle_dpbn,
    imrt_robust_minimax_cvar_dpbn,
    imrt_uniform_soc_boost,
    naive_point_estimate_dpbn,
    oracle_dpbn,
    robust_minimax_cvar_dpbn,
    uniform_soc_boost,
)

MASTER_SEED: int = 20261111
N_MC_DEFAULT: int = 1000
N_MC_ANAT_DEFAULT: int = 500
EXP12_SNRS: Tuple[float, ...] = (50.0, 35.0, 25.0, 20.0, 15.0)
EXP3_SNRS: Tuple[float, ...] = (50.0, 35.0, 25.0, 20.0, 15.0, 12.0)
EXP3_SIGMAS_MM: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
ANAT_SIGMAS_MM: Tuple[float, ...] = (1.5, 3.0, 5.0)
DVH_BINS_GY: np.ndarray = np.linspace(36.0, 88.0, 105)


def _bootstrap_mean_ci(values: np.ndarray, seed: int = 20261111, n_boot: int = 1000) -> List[float]:
    """Return `[mean, ci95_lo, ci95_hi]` via percentile bootstrap."""
    arr = np.asarray(values, dtype=float)
    m = float(np.mean(arr))
    if arr.size <= 1:
        return [m, m, m]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [m, float(lo), float(hi)]


def _summary_stats(values: np.ndarray, seed: int = 20261111) -> Dict[str, object]:
    arr = np.asarray(values, dtype=float)
    p05, p25, p50, p75, p95 = np.percentile(arr, [5.0, 25.0, 50.0, 75.0, 95.0])
    return {
        "mean_ci95": _bootstrap_mean_ci(arr, seed=seed),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(p50),
        "iqr": float(p75 - p25),
        "p05": float(p05),
        "p95": float(p95),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _evaluate_plan(dose_grid: np.ndarray, dro, dose_cfg: DoseEngineConfig) -> Dict[str, float]:
    tcp_res = compute_tcp(dose_grid, dro, dose_cfg)
    ntcp_res = compute_lkb_ntcp(dose_grid, dro.oar_mask, dose_cfg)
    dvh_m = compute_dvh_metrics(dose_grid, dro, dose_cfg)
    return {
        "tcp": float(tcp_res["tcp_total"]),
        "tcp_hypoxic": float(tcp_res["tcp_hypoxic"]),
        "tcp_normoxic": float(tcp_res["tcp_normoxic"]),
        "surviving_clonogens": float(tcp_res["expected_surviving_clonogens"]),
        "ntcp": float(ntcp_res["ntcp"]),
        "geud_oar_gy": float(ntcp_res["geud_eqd2_gy"]),
        "mean_oar_gy": float(ntcp_res["mean_oar_gy"]),
        "d2_oar_gy": float(ntcp_res["d2_oar_gy"]),
        **dvh_m,
    }


def _run_snr_chunk(args: Tuple) -> Dict[str, object]:
    """Worker evaluating a deterministic batch of realizations at one SNR across all penumbras."""
    snr, child_seeds, sigmas_mm, record_dvh = args
    dro = generate_tumor_dro(PhantomConfig(seed=MASTER_SEED))
    dose_cfg = DoseEngineConfig(sigma_dose_mm=1.5)
    presc_cfg = PrescriptionConfig()
    base_soc = build_baseline_soc_field(dro, dose_cfg)
    calibrator = SplitConformalCalibrator.fit(dro, snr=snr, alpha=0.10, n_cal_scans=150, cal_seed=990000)

    n_chunk = len(child_seeds)
    cov_f = np.empty(n_chunk)
    cov_D = np.empty(n_chunk)
    width_f = np.empty(n_chunk)
    width_D = np.empty(n_chunk)

    metric_keys = (
        "tcp",
        "tcp_hypoxic",
        "tcp_normoxic",
        "ntcp",
        "geud_oar_gy",
        "d95_gy",
        "d98_gy",
        "d2_gy",
        "d95_hypoxic_gy",
        "d98_hypoxic_gy",
        "mean_hypoxic_gy",
        "v107_pct",
        "v107_spurious_normoxic_pct",
        "homogeneity_index",
        "integral_mean_gy",
    )
    per_sigma = {
        sd: {
            "naive": {k: np.empty(n_chunk) for k in metric_keys},
            "robust": {k: np.empty(n_chunk) for k in metric_keys},
        }
        for sd in sigmas_mm
    }

    dvh_store = None
    if record_dvh:
        n_bins = DVH_BINS_GY.size
        dvh_store = {
            strat: {
                reg: np.empty((n_chunk, n_bins))
                for reg in ("tumor", "hypoxic_core", "normoxic_rim", "oar")
            }
            for strat in ("naive", "robust")
        }

    tum_img = dro.tumor_mask_img
    f_true_tum = dro.f_img_true[tum_img]
    D_true_tum = dro.D_img_true[tum_img]

    for idx, c_seed in enumerate(child_seeds):
        rng = np.random.default_rng(c_seed)
        sig = simulate_ivim_acquisition(dro, snr=snr, rng=rng, family="biexp")
        fd = fit_ivim_parameters(sig, bvals=dro.cfg.bvals, b_split=dro.cfg.b_split)
        iv = calibrator.predict_intervals(fd)

        flo_t = iv["f_lo"][tum_img]
        fhi_t = iv["f_hi"][tum_img]
        Dlo_t = iv["D_lo"][tum_img]
        Dhi_t = iv["D_hi"][tum_img]
        cov_f[idx] = float(np.mean((f_true_tum >= flo_t) & (f_true_tum <= fhi_t)))
        cov_D[idx] = float(np.mean((D_true_tum >= Dlo_t) & (D_true_tum <= Dhi_t)))
        width_f[idx] = float(np.mean(fhi_t - flo_t))
        width_D[idx] = float(np.mean(Dhi_t - Dlo_t))

        # Naive prescription weights are independent of delivery penumbra sigma_dose
        naive_w = naive_point_estimate_dpbn(
            fd, dro, dose_cfg, presc_cfg, sigma_dose_mm=sigmas_mm[0], base_soc_dose=base_soc
        )["w_img"]

        for sd in sigmas_mm:
            d_naive = deliver_prescribed_dose(
                naive_w, dro, dose_cfg, sigma_dose_mm=sd, base_soc_dose=base_soc
            )
            d_robust = robust_minimax_cvar_dpbn(
                fd, iv, dro, dose_cfg, presc_cfg, sigma_dose_mm=sd, base_soc_dose=base_soc
            )["dose"]

            m_n = _evaluate_plan(d_naive, dro, dose_cfg)
            m_r = _evaluate_plan(d_robust, dro, dose_cfg)
            for k in metric_keys:
                per_sigma[sd]["naive"][k][idx] = m_n[k]
                per_sigma[sd]["robust"][k][idx] = m_r[k]

            if record_dvh and abs(sd - 1.5) < 1e-6:
                for strat_name, d_map in (("naive", d_naive), ("robust", d_robust)):
                    dvh_store[strat_name]["tumor"][idx] = compute_dvh(d_map, dro.tumor_mask, DVH_BINS_GY)
                    dvh_store[strat_name]["hypoxic_core"][idx] = compute_dvh(
                        d_map, dro.hypoxic_core_mask, DVH_BINS_GY
                    )
                    dvh_store[strat_name]["normoxic_rim"][idx] = compute_dvh(
                        d_map, dro.normoxic_rim_mask, DVH_BINS_GY
                    )
                    dvh_store[strat_name]["oar"][idx] = compute_dvh(d_map, dro.oar_mask, DVH_BINS_GY)

    return {
        "cov_f": cov_f,
        "cov_D": cov_D,
        "width_f": width_f,
        "width_D": width_D,
        "per_sigma": per_sigma,
        "dvh_store": dvh_store,
    }


def _dvh_band_dict(arr_2d: np.ndarray) -> Dict[str, List[float]]:
    p05, p25, p50, p75, p95 = np.percentile(arr_2d, [5.0, 25.0, 50.0, 75.0, 95.0], axis=0)
    return {
        "mean": np.mean(arr_2d, axis=0).tolist(),
        "p05": p05.tolist(),
        "p25": p25.tolist(),
        "p50": p50.tolist(),
        "p75": p75.tolist(),
        "p95": p95.tolist(),
    }


def run_mc_kernel_verification(dro, dose_cfg: DoseEngineConfig) -> Dict[str, object]:
    """Verify Monte Carlo particle-history dose kernel convergence against analytical pencil beam."""
    presc_cfg = PrescriptionConfig()
    ora_w = oracle_dpbn(dro, dose_cfg, presc_cfg)["w_img"]
    # Build non-negative fine fluence map
    uf = dro.cfg.upsample_factor
    w_fine = np.repeat(np.repeat(ora_w, uf, axis=0), uf, axis=1)
    fluence = np.where(dro.tumor_mask, w_fine, 0.20 * dose_cfg.dose_ref_gy)

    d_analytic = analytical_pencil_beam_dose(fluence, dx_mm=dro.cfg.dx_dose_mm, sigma_dose_mm=2.0)
    convergence = []
    for n_hist in (25_000, 100_000, 400_000, 1_600_000):
        d_mc = monte_carlo_dose_kernel(
            fluence, dx_mm=dro.cfg.dx_dose_mm, sigma_dose_mm=2.0, n_histories=n_hist, seed=MASTER_SEED
        )
        rel_rmse_tum = float(
            np.sqrt(np.mean((d_mc[dro.tumor_mask] - d_analytic[dro.tumor_mask]) ** 2))
            / np.mean(d_analytic[dro.tumor_mask])
        )
        convergence.append({"n_histories": n_hist, "tumor_rel_rmse": rel_rmse_tum})

    # Verify 1.5 T transverse B-field Lorentz drift agreement
    d_an_b = analytical_pencil_beam_dose(
        fluence, dx_mm=dro.cfg.dx_dose_mm, sigma_dose_mm=2.0, b_field_tesla=1.5
    )
    d_mc_b = monte_carlo_dose_kernel(
        fluence,
        dx_mm=dro.cfg.dx_dose_mm,
        sigma_dose_mm=2.0,
        n_histories=1_000_000,
        b_field_tesla=1.5,
        seed=MASTER_SEED + 7,
    )
    rel_rmse_bfield = float(
        np.sqrt(np.mean((d_mc_b[dro.tumor_mask] - d_an_b[dro.tumor_mask]) ** 2))
        / np.mean(d_an_b[dro.tumor_mask])
    )
    return {
        "convergence_by_histories": convergence,
        "bfield_1p5T_rel_rmse_at_1M": rel_rmse_bfield,
    }


def run_3d_volumetric_check(n_mc_3d: int = 100) -> Dict[str, object]:
    """Confirm 3D volumetric DRO (`24 x 48 x 48` dose grid, `8 x 16 x 16` DWI grid) behavior."""
    cfg3d = PhantomConfig(shape_dose=(24, 48, 48), dx_dose_mm=1.25, upsample_factor=3, seed=MASTER_SEED)
    dro3d = generate_tumor_dro(cfg3d)
    dcfg = DoseEngineConfig(sigma_dose_mm=1.5)
    pcfg = PrescriptionConfig()
    base3d = build_baseline_soc_field(dro3d, dcfg)
    soc3d = _evaluate_plan(uniform_soc_boost(dro3d, dcfg, base_soc_dose=base3d)["dose"], dro3d, dcfg)
    ora3d = _evaluate_plan(oracle_dpbn(dro3d, dcfg, pcfg, base_soc_dose=base3d)["dose"], dro3d, dcfg)

    cal = SplitConformalCalibrator.fit(dro3d, snr=15.0, alpha=0.10, n_cal_scans=60, cal_seed=880000)
    ss = np.random.SeedSequence(MASTER_SEED + 3000)
    tcp_n, tcp_r, ntcp_n, ntcp_r = [], [], [], []
    for cs in ss.spawn(n_mc_3d):
        rng = np.random.default_rng(cs)
        sig = simulate_ivim_acquisition(dro3d, snr=15.0, rng=rng)
        fd = fit_ivim_parameters(sig, bvals=cfg3d.bvals, b_split=cfg3d.b_split)
        iv = cal.predict_intervals(fd)
        dn = naive_point_estimate_dpbn(fd, dro3d, dcfg, pcfg, sigma_dose_mm=1.5, base_soc_dose=base3d)["dose"]
        dr = robust_minimax_cvar_dpbn(fd, iv, dro3d, dcfg, pcfg, sigma_dose_mm=1.5, base_soc_dose=base3d)["dose"]
        mn = _evaluate_plan(dn, dro3d, dcfg)
        mr = _evaluate_plan(dr, dro3d, dcfg)
        tcp_n.append(mn["tcp"])
        tcp_r.append(mr["tcp"])
        ntcp_n.append(mn["ntcp"])
        ntcp_r.append(mr["ntcp"])

    return {
        "shape_dose": list(cfg3d.shape_dose),
        "shape_img": list(cfg3d.shape_img),
        "n_tumor_voxels_dose": int(np.sum(dro3d.tumor_mask)),
        "n_mc": n_mc_3d,
        "snr": 15.0,
        "soc_tcp": soc3d["tcp"],
        "oracle_tcp": ora3d["tcp"],
        "naive_tcp_mean": float(np.mean(tcp_n)),
        "robust_tcp_mean": float(np.mean(tcp_r)),
        "naive_ntcp_breach_rate": float(np.mean(np.asarray(ntcp_n) > dcfg.ntcp_cap)),
        "robust_ntcp_max": float(np.max(ntcp_r)),
    }


def _run_anat_chunk(args: Tuple) -> Dict[str, object]:
    """Worker evaluating a deterministic batch of anatomical concave IMRT realizations at SNR=15."""
    snr, child_seeds, sigmas_mm, soc_hinges = args
    dro = generate_anatomical_concave_dro(PhantomConfig(seed=MASTER_SEED))
    dcfg = DoseEngineConfig(sigma_dose_mm=1.5, b_field_tesla=1.5)
    pcfg = PrescriptionConfig(boost_gain=1.24)
    calibrator = SplitConformalCalibrator.fit(dro, snr=snr, alpha=0.10, n_cal_scans=150, cal_seed=995000)

    imrt_opts = {}
    for sd in sigmas_mm:
        d_dep, _ = build_imrt_dose_influence_matrix(dro, sigma_dose_mm=sd, b_field_tesla=1.5)
        imrt_opts[sd] = IMRTFluenceOptimizer(dro, d_dep, dose_ref_gy=dcfg.dose_ref_gy)

    n_chunk = len(child_seeds)
    cov_f = np.empty(n_chunk)
    cov_D = np.empty(n_chunk)
    metric_keys = (
        "tcp",
        "tcp_hypoxic",
        "ntcp",
        "d95_gy",
        "d95_hypoxic_gy",
        "v107_pct",
        "v107_spurious_normoxic_pct",
        "integral_mean_gy",
    )
    per_sigma = {
        sd: {
            "naive": {k: np.empty(n_chunk) for k in metric_keys},
            "robust": {k: np.empty(n_chunk) for k in metric_keys},
        }
        for sd in sigmas_mm
    }

    tum_img = dro.tumor_mask_img
    f_true_tum = dro.f_img_true[tum_img]
    D_true_tum = dro.D_img_true[tum_img]

    for idx, c_seed in enumerate(child_seeds):
        rng = np.random.default_rng(c_seed)
        sig = simulate_ivim_acquisition(dro, snr=snr, rng=rng, family="biexp")
        fd = fit_ivim_parameters(sig, bvals=dro.cfg.bvals, b_split=dro.cfg.b_split)
        iv = calibrator.predict_intervals(fd)

        cov_f[idx] = float(np.mean((f_true_tum >= iv["f_lo"][tum_img]) & (f_true_tum <= iv["f_hi"][tum_img])))
        cov_D[idx] = float(np.mean((D_true_tum >= iv["D_lo"][tum_img]) & (D_true_tum <= iv["D_hi"][tum_img])))

        for sd in sigmas_mm:
            h_soc, w_soc_wt = soc_hinges[sd]
            d_naive = imrt_naive_point_estimate_dpbn(
                fd, dro, imrt_opts[sd], dose_cfg=dcfg, presc_cfg=pcfg, oar_hinge_gy=h_soc, oar_weight=w_soc_wt
            )["dose"]
            d_robust = imrt_robust_minimax_cvar_dpbn(
                fd, iv, dro, imrt_opts[sd], dose_cfg=dcfg, presc_cfg=pcfg, sigma_dose_mm=sd
            )["dose"]
            m_n = _evaluate_plan(d_naive, dro, dcfg)
            m_r = _evaluate_plan(d_robust, dro, dcfg)
            for k in metric_keys:
                per_sigma[sd]["naive"][k][idx] = m_n[k]
                per_sigma[sd]["robust"][k][idx] = m_r[k]

    return {"cov_f": cov_f, "cov_D": cov_D, "per_sigma": per_sigma}


def run_anatomical_imrt_benchmark(
    n_mc_anat: int = N_MC_ANAT_DEFAULT,
    max_workers: int | None = None,
) -> Dict[str, object]:
    """Section 3.5 benchmark: Non-circular concave GTV-OAR geometry with 9-beam IMRT & 1.5 T ERE."""
    dro = generate_anatomical_concave_dro(PhantomConfig(seed=MASTER_SEED))
    dcfg = DoseEngineConfig(sigma_dose_mm=1.5, b_field_tesla=1.5)
    pcfg = PrescriptionConfig(boost_gain=1.24)
    beam_cfg = IMRTBeamConfig()
    snr = 15.0

    # Quantify 1.5 T luminal ERE mucosal enhancement vs 0 T on fixed 9-beam fluence
    d_dep_0t, meta_0t = build_imrt_dose_influence_matrix(dro, sigma_dose_mm=1.5, b_field_tesla=0.0, beam_cfg=beam_cfg)
    d_dep_15t, _ = build_imrt_dose_influence_matrix(dro, sigma_dose_mm=1.5, b_field_tesla=1.5, beam_cfg=beam_cfg)
    opt_0t = IMRTFluenceOptimizer(dro, d_dep_0t, dose_ref_gy=dcfg.dose_ref_gy)
    soc_0t = imrt_uniform_soc_boost(dro, opt_0t, dose_cfg=dcfg, presc_cfg=pcfg)
    d_fixed_0t = soc_0t["dose"]
    d_fixed_15t = (d_dep_15t @ soc_0t["fluence"]).reshape(dro.cfg.shape_dose)
    d_fixed_15t = d_fixed_15t * (dcfg.dose_ref_gy / float(np.mean(d_fixed_15t[dro.tumor_mask])))

    mucosa_mask = dro.oar_mask & (distance_transform_edt(~dro.lumen_mask) * dro.cfg.dx_dose_mm <= 2.0)
    ere_ratio = d_fixed_15t[mucosa_mask] / np.maximum(d_fixed_0t[mucosa_mask], 1e-6)
    ere_summary = {
        "b_field_tesla": 1.5,
        "peak_mucosal_enhancement_pct": float(100.0 * (np.max(ere_ratio) - 1.0)),
        "p90_mucosal_enhancement_pct": float(100.0 * (np.percentile(ere_ratio, 90.0) - 1.0)),
        "ntcp_0t_pct": float(100.0 * compute_lkb_ntcp(d_fixed_0t, dro.oar_mask, dcfg)["ntcp"]),
        "ntcp_1p5t_uncompensated_pct": float(100.0 * compute_lkb_ntcp(d_fixed_15t, dro.oar_mask, dcfg)["ntcp"]),
    }

    soc_by_sigma = {}
    oracle_by_sigma = {}
    soc_hinges = {}
    for sd in ANAT_SIGMAS_MM:
        d_dep, _ = build_imrt_dose_influence_matrix(dro, sigma_dose_mm=sd, b_field_tesla=1.5, beam_cfg=beam_cfg)
        opt = IMRTFluenceOptimizer(dro, d_dep, dose_ref_gy=dcfg.dose_ref_gy)
        soc_plan = imrt_uniform_soc_boost(dro, opt, dose_cfg=dcfg, presc_cfg=pcfg)
        ora_plan = imrt_oracle_dpbn(dro, opt, dose_cfg=dcfg, presc_cfg=pcfg, sigma_dose_mm=sd)
        soc_by_sigma[f"{sd:.1f}"] = _evaluate_plan(soc_plan["dose"], dro, dcfg)
        oracle_by_sigma[f"{sd:.1f}"] = _evaluate_plan(ora_plan["dose"], dro, dcfg)
        soc_hinges[sd] = (soc_plan["oar_hinge_gy"], soc_plan["oar_weight"])

    if max_workers is None:
        max_workers = min(os.cpu_count() or 4, 8)
    ss_anat = np.random.SeedSequence(MASTER_SEED + 5000)
    realization_seeds = ss_anat.spawn(n_mc_anat)
    n_chunks = min(max_workers, max(1, n_mc_anat // 25))
    seed_chunks = np.array_split(np.array(realization_seeds, dtype=object), n_chunks)
    tasks = [(snr, list(ch), ANAT_SIGMAS_MM, soc_hinges) for ch in seed_chunks if len(ch) > 0]

    if len(tasks) > 1 and max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            chunk_outputs = list(pool.map(_run_anat_chunk, tasks))
    else:
        chunk_outputs = [_run_anat_chunk(t) for t in tasks]

    cov_f = np.concatenate([c["cov_f"] for c in chunk_outputs])
    cov_D = np.concatenate([c["cov_D"] for c in chunk_outputs])

    by_sigma = {}
    for sd in ANAT_SIGMAS_MM:
        sd_key = f"{sd:.1f}"
        raw = {}
        merged = {}
        for strat in ("naive", "robust"):
            keys = chunk_outputs[0]["per_sigma"][sd][strat].keys()
            raw[strat] = {k: np.concatenate([c["per_sigma"][sd][strat][k] for c in chunk_outputs]) for k in keys}
            merged[strat] = {
                k: _summary_stats(raw[strat][k], seed=MASTER_SEED + 500 + int(sd * 10)) for k in keys
            }
            merged[strat]["ntcp_exceed_5pct_rate"] = float(np.mean(raw[strat]["ntcp"] > dcfg.ntcp_cap))

        diff_tcp = raw["robust"]["tcp"] - raw["naive"]["tcp"]
        by_sigma[sd_key] = {
            "sigma_dose_mm": float(sd),
            "blur_to_voxel_ratio": float(sd / dro.cfg.dx_img_mm),
            "uniform_soc": soc_by_sigma[sd_key],
            "oracle_dpbn": oracle_by_sigma[sd_key],
            "naive": merged["naive"],
            "robust": merged["robust"],
            "delta_tcp_robust_minus_naive": _summary_stats(diff_tcp, seed=MASTER_SEED + 600 + int(sd * 10)),
        }

    return {
        "n_mc": int(n_mc_anat),
        "snr": snr,
        "b_field_tesla": 1.5,
        "n_beams": int(meta_0t["n_beams"]),
        "gantry_angles_deg": meta_0t["gantry_angles_deg"],
        "bixel_width_mm": float(meta_0t["bixel_width_mm"]),
        "n_bixels": int(meta_0t["n_bixels"]),
        "sigmas_dose_mm": list(ANAT_SIGMAS_MM),
        "anatomy_summary": {
            "n_tumor_voxels_dose": int(np.sum(dro.tumor_mask)),
            "n_hypoxic_core_voxels_dose": int(np.sum(dro.hypoxic_core_mask)),
            "n_oar_voxels_dose": int(np.sum(dro.oar_mask)),
            "n_lumen_voxels_dose": int(np.sum(dro.lumen_mask)),
            "n_tumor_voxels_img": int(np.sum(dro.tumor_mask_img)),
            "min_tum_oar_gap_mm": float(np.min(dro.dist_to_oar_mm[dro.tumor_mask])),
        },
        "conformal_calibration": {
            "empirical_coverage_f": _summary_stats(cov_f, seed=MASTER_SEED + 511),
            "empirical_coverage_D": _summary_stats(cov_D, seed=MASTER_SEED + 512),
        },
        "ere_luminal_effect": ere_summary,
        "by_sigma_mm": by_sigma,
    }


def run_all_experiments(
    n_mc: int = N_MC_DEFAULT,
    n_mc_anat: int = N_MC_ANAT_DEFAULT,
    max_workers: int | None = None,
) -> Dict[str, object]:
    """Execute Experiments 1--4 plus kernel and 3D checks, returning full benchmark dict."""
    t_start = time.time()
    dro = generate_tumor_dro(PhantomConfig(seed=MASTER_SEED))
    dose_cfg = DoseEngineConfig(sigma_dose_mm=1.5)
    presc_cfg = PrescriptionConfig()
    base_soc = build_baseline_soc_field(dro, dose_cfg)

    # Deterministic SOC and Oracle references across penumbra widths
    soc_by_sigma = {}
    oracle_by_sigma = {}
    for sd in EXP3_SIGMAS_MM:
        d_soc = uniform_soc_boost(dro, dose_cfg, sigma_dose_mm=sd, base_soc_dose=base_soc)["dose"]
        d_ora = oracle_dpbn(dro, dose_cfg, presc_cfg, sigma_dose_mm=sd, base_soc_dose=base_soc)["dose"]
        soc_by_sigma[f"{sd:.1f}"] = _evaluate_plan(d_soc, dro, dose_cfg)
        oracle_by_sigma[f"{sd:.1f}"] = _evaluate_plan(d_ora, dro, dose_cfg)

    soc_dvhs = {
        "tumor": compute_dvh(base_soc, dro.tumor_mask, DVH_BINS_GY).tolist(),
        "hypoxic_core": compute_dvh(base_soc, dro.hypoxic_core_mask, DVH_BINS_GY).tolist(),
        "normoxic_rim": compute_dvh(base_soc, dro.normoxic_rim_mask, DVH_BINS_GY).tolist(),
        "oar": compute_dvh(base_soc, dro.oar_mask, DVH_BINS_GY).tolist(),
    }
    d_ora_primary = oracle_dpbn(dro, dose_cfg, presc_cfg, sigma_dose_mm=1.5, base_soc_dose=base_soc)["dose"]
    oracle_dvhs = {
        "tumor": compute_dvh(d_ora_primary, dro.tumor_mask, DVH_BINS_GY).tolist(),
        "hypoxic_core": compute_dvh(d_ora_primary, dro.hypoxic_core_mask, DVH_BINS_GY).tolist(),
        "normoxic_rim": compute_dvh(d_ora_primary, dro.normoxic_rim_mask, DVH_BINS_GY).tolist(),
        "oar": compute_dvh(d_ora_primary, dro.oar_mask, DVH_BINS_GY).tolist(),
    }

    if max_workers is None:
        max_workers = min(os.cpu_count() or 4, 8)

    # Spawn independent reproducible SeedSequences per (SNR, realization)
    root_ss = np.random.SeedSequence(MASTER_SEED)
    snr_sequences = root_ss.spawn(len(EXP3_SNRS))

    exp12_by_snr: Dict[str, object] = {}
    dvh_bands_by_snr: Dict[str, object] = {}
    phase_grid: List[Dict[str, object]] = []

    for snr_idx, snr in enumerate(EXP3_SNRS):
        t_snr = time.time()
        realization_seeds = snr_sequences[snr_idx].spawn(n_mc)
        record_dvh = snr in (50.0, 15.0)

        # Split across worker chunks preserving deterministic ordering
        n_chunks = min(max_workers, max(1, n_mc // 25))
        seed_chunks = np.array_split(np.array(realization_seeds, dtype=object), n_chunks)
        tasks = [(snr, list(ch), EXP3_SIGMAS_MM, record_dvh) for ch in seed_chunks if len(ch) > 0]

        if len(tasks) > 1 and max_workers > 1:
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                chunk_outputs = list(pool.map(_run_snr_chunk, tasks))
        else:
            chunk_outputs = [_run_snr_chunk(t) for t in tasks]

        cov_f = np.concatenate([c["cov_f"] for c in chunk_outputs])
        cov_D = np.concatenate([c["cov_D"] for c in chunk_outputs])
        width_f = np.concatenate([c["width_f"] for c in chunk_outputs])
        width_D = np.concatenate([c["width_D"] for c in chunk_outputs])

        # Aggregate per penumbra
        for sd in EXP3_SIGMAS_MM:
            sd_key = f"{sd:.1f}"
            ora_tcp = oracle_by_sigma[sd_key]["tcp"]
            merged = {}
            raw_arrays = {}
            for strat in ("naive", "robust"):
                keys = chunk_outputs[0]["per_sigma"][sd][strat].keys()
                raw_arrays[strat] = {
                    k: np.concatenate([c["per_sigma"][sd][strat][k] for c in chunk_outputs]) for k in keys
                }
                merged[strat] = {
                    k: _summary_stats(raw_arrays[strat][k], seed=MASTER_SEED + int(snr * 10 + sd * 10))
                    for k in keys
                }
                tcp_def = ora_tcp - raw_arrays[strat]["tcp"]
                merged[strat]["expected_tcp_deficit"] = _summary_stats(
                    tcp_def, seed=MASTER_SEED + int(snr * 100)
                )
                merged[strat]["ntcp_exceed_5pct_rate"] = float(
                    np.mean(raw_arrays[strat]["ntcp"] > dose_cfg.ntcp_cap)
                )
                merged[strat]["tcp_below_soc_rate"] = float(
                    np.mean(raw_arrays[strat]["tcp"] < soc_by_sigma[sd_key]["tcp"])
                )

            diff_tcp = raw_arrays["robust"]["tcp"] - raw_arrays["naive"]["tcp"]
            diff_d95 = raw_arrays["robust"]["d95_gy"] - raw_arrays["naive"]["d95_gy"]
            diff_d95_hyp = raw_arrays["robust"]["d95_hypoxic_gy"] - raw_arrays["naive"]["d95_hypoxic_gy"]

            cell_record = {
                "snr": float(snr),
                "noise_sigma_s0": float(1.0 / snr),
                "sigma_dose_mm": float(sd),
                "blur_to_voxel_ratio": float(sd / dro.cfg.dx_img_mm),
                "soc_tcp": soc_by_sigma[sd_key]["tcp"],
                "oracle_tcp": ora_tcp,
                "naive_tcp_mean": merged["naive"]["tcp"]["mean"],
                "naive_tcp_ci95": merged["naive"]["tcp"]["mean_ci95"],
                "robust_tcp_mean": merged["robust"]["tcp"]["mean"],
                "robust_tcp_ci95": merged["robust"]["tcp"]["mean_ci95"],
                "delta_tcp_robust_minus_naive": _summary_stats(diff_tcp, seed=MASTER_SEED + 77),
                "naive_v107_pct": merged["naive"]["v107_pct"]["mean"],
                "robust_v107_pct": merged["robust"]["v107_pct"]["mean"],
                "naive_spurious_v107_normoxic_pct": merged["naive"]["v107_spurious_normoxic_pct"]["mean"],
                "robust_spurious_v107_normoxic_pct": merged["robust"]["v107_spurious_normoxic_pct"]["mean"],
                "naive_d95_gy": merged["naive"]["d95_gy"]["mean"],
                "robust_d95_gy": merged["robust"]["d95_gy"]["mean"],
                "naive_d95_hypoxic_gy": merged["naive"]["d95_hypoxic_gy"]["mean"],
                "robust_d95_hypoxic_gy": merged["robust"]["d95_hypoxic_gy"]["mean"],
                "naive_ntcp_mean": merged["naive"]["ntcp"]["mean"],
                "naive_ntcp_p95": merged["naive"]["ntcp"]["p95"],
                "naive_ntcp_exceed_5pct_rate": merged["naive"]["ntcp_exceed_5pct_rate"],
                "robust_ntcp_mean": merged["robust"]["ntcp"]["mean"],
                "robust_ntcp_p95": merged["robust"]["ntcp"]["p95"],
                "robust_ntcp_max": merged["robust"]["ntcp"]["max"],
                "robust_ntcp_exceed_5pct_rate": merged["robust"]["ntcp_exceed_5pct_rate"],
            }
            phase_grid.append(cell_record)

            if abs(sd - 1.5) < 1e-6 and snr in EXP12_SNRS:
                exp12_by_snr[f"{int(snr)}"] = {
                    "snr": float(snr),
                    "conformal_calibration": {
                        "nominal_coverage": 0.90,
                        "empirical_coverage_f": _summary_stats(cov_f, seed=MASTER_SEED + 11),
                        "empirical_coverage_D": _summary_stats(cov_D, seed=MASTER_SEED + 12),
                        "mean_interval_width_f": float(np.mean(width_f)),
                        "mean_interval_width_D_mm2_s": float(np.mean(width_D)),
                    },
                    "naive": merged["naive"],
                    "robust": merged["robust"],
                    "paired_differences": {
                        "tcp_robust_minus_naive": _summary_stats(diff_tcp, seed=MASTER_SEED + 21),
                        "d95_robust_minus_naive_gy": _summary_stats(diff_d95, seed=MASTER_SEED + 22),
                        "d95_hypoxic_robust_minus_naive_gy": _summary_stats(
                            diff_d95_hyp, seed=MASTER_SEED + 23
                        ),
                    },
                }

        if record_dvh:
            snr_dvh = {}
            for strat in ("naive", "robust"):
                snr_dvh[strat] = {}
                for reg in ("tumor", "hypoxic_core", "normoxic_rim", "oar"):
                    stacked = np.vstack([c["dvh_store"][strat][reg] for c in chunk_outputs])
                    snr_dvh[strat][reg] = _dvh_band_dict(stacked)
            dvh_bands_by_snr[f"{int(snr)}"] = snr_dvh

        print(
            f"  [Forge] Completed SNR={snr:4.0f} ({n_mc} MC x {len(EXP3_SIGMAS_MM)} penumbras) "
            f"in {time.time() - t_snr:.2f}s"
        )

    # Compute Experiment 1 headline SNR 50 -> 15 degradation deltas on Naive DPBN
    e50 = exp12_by_snr["50"]["naive"]
    e15 = exp12_by_snr["15"]["naive"]
    exp1_headline = {
        "snr_high": 50.0,
        "snr_low": 15.0,
        "sigma_dose_mm": 1.5,
        "naive_tcp_drop": e50["tcp"]["mean"] - e15["tcp"]["mean"],
        "naive_d95_drop_gy": e50["d95_gy"]["mean"] - e15["d95_gy"]["mean"],
        "naive_d95_hypoxic_drop_gy": e50["d95_hypoxic_gy"]["mean"] - e15["d95_hypoxic_gy"]["mean"],
        "naive_v107_increase_pct": e15["v107_pct"]["mean"] - e50["v107_pct"]["mean"],
        "naive_spurious_normoxic_v107_increase_pct": (
            e15["v107_spurious_normoxic_pct"]["mean"] - e50["v107_spurious_normoxic_pct"]["mean"]
        ),
        "naive_expected_tcp_deficit_snr50": e50["expected_tcp_deficit"]["mean"],
        "naive_expected_tcp_deficit_snr15": e15["expected_tcp_deficit"]["mean"],
    }

    r15 = exp12_by_snr["15"]["robust"]
    exp2_headline = {
        "snr": 15.0,
        "sigma_dose_mm": 1.5,
        "soc_tcp": soc_by_sigma["1.5"]["tcp"],
        "soc_ntcp": soc_by_sigma["1.5"]["ntcp"],
        "oracle_tcp": oracle_by_sigma["1.5"]["tcp"],
        "naive_tcp_mean": e15["tcp"]["mean"],
        "robust_tcp_mean": r15["tcp"]["mean"],
        "robust_vs_naive_tcp_gain": r15["tcp"]["mean"] - e15["tcp"]["mean"],
        "robust_vs_soc_tcp_gain": r15["tcp"]["mean"] - soc_by_sigma["1.5"]["tcp"],
        "naive_d95_gy": e15["d95_gy"]["mean"],
        "robust_d95_gy": r15["d95_gy"]["mean"],
        "naive_d95_hypoxic_gy": e15["d95_hypoxic_gy"]["mean"],
        "robust_d95_hypoxic_gy": r15["d95_hypoxic_gy"]["mean"],
        "naive_ntcp_mean": e15["ntcp"]["mean"],
        "naive_ntcp_p95": e15["ntcp"]["p95"],
        "naive_ntcp_exceed_5pct_rate": e15["ntcp_exceed_5pct_rate"],
        "robust_ntcp_mean": r15["ntcp"]["mean"],
        "robust_ntcp_p95": r15["ntcp"]["p95"],
        "robust_ntcp_max": r15["ntcp"]["max"],
        "robust_ntcp_exceed_5pct_rate": r15["ntcp_exceed_5pct_rate"],
    }

    print("  [Forge] Running Monte Carlo vs analytical dose kernel verification...")
    kernel_check = run_mc_kernel_verification(dro, dose_cfg)
    print("  [Forge] Running 3D volumetric DRO verification...")
    vol3d_check = run_3d_volumetric_check(n_mc_3d=100)
    print(f"  [Forge] Running Section 3.5 anatomical concave 9-beam IMRT benchmark (N={n_mc_anat} MC)...")
    t_anat = time.time()
    anat_imrt = run_anatomical_imrt_benchmark(n_mc_anat=n_mc_anat, max_workers=max_workers)
    print(f"  [Forge] Completed anatomical concave IMRT benchmark in {time.time() - t_anat:.2f}s")

    elapsed = time.time() - t_start
    return {
        "metadata": {
            "project": "Forge",
            "description": (
                "In-silico radiotherapy dose-painting feasibility and split-conformal "
                "uncertainty propagation benchmark on synthetic quantitative IVIM-DWI phantoms."
            ),
            "clinical_data_used": False,
            "seed": MASTER_SEED,
            "n_mc": int(n_mc),
            "n_mc_anatomical_imrt": int(n_mc_anat),
            "elapsed_seconds": round(elapsed, 2),
        },
        "dro_summary": {
            "shape_dose": list(dro.cfg.shape_dose),
            "dx_dose_mm": dro.cfg.dx_dose_mm,
            "shape_img": list(dro.cfg.shape_img),
            "dx_img_mm": dro.cfg.dx_img_mm,
            "slice_thickness_mm": dro.cfg.slice_thickness_mm,
            "bvals_s_mm2": list(dro.cfg.bvals),
            "n_tumor_voxels_dose": int(np.sum(dro.tumor_mask)),
            "n_hypoxic_core_voxels_dose": int(np.sum(dro.hypoxic_core_mask)),
            "n_hypoxic_shell_voxels_dose": int(np.sum(dro.hypoxic_shell_mask)),
            "n_normoxic_rim_voxels_dose": int(np.sum(dro.normoxic_rim_mask)),
            "n_oar_voxels_dose": int(np.sum(dro.oar_mask)),
            "n_tumor_voxels_img": int(np.sum(dro.tumor_mask_img)),
            "mean_po2_hypoxic_core_mmhg": float(np.mean(dro.po2_mmhg_true[dro.hypoxic_core_mask])),
            "mean_po2_normoxic_rim_mmhg": float(np.mean(dro.po2_mmhg_true[dro.normoxic_rim_mask])),
            "mean_f_hypoxic_core": float(np.mean(dro.f_true[dro.hypoxic_core_mask])),
            "mean_f_normoxic_rim": float(np.mean(dro.f_true[dro.normoxic_rim_mask])),
            "mean_D_hypoxic_core_mm2_s": float(np.mean(dro.D_true[dro.hypoxic_core_mask])),
            "mean_D_normoxic_rim_mm2_s": float(np.mean(dro.D_true[dro.normoxic_rim_mask])),
        },
        "radiobiology_config": {
            "dose_ref_gy": dose_cfg.dose_ref_gy,
            "dose_min_gy": dose_cfg.dose_min_gy,
            "dose_max_gy": dose_cfg.dose_max_gy,
            "n_fractions": dose_cfg.n_fractions,
            "alpha_max_gy_inv": dose_cfg.alpha_max_gy_inv,
            "alpha_beta_tumor_gy": dose_cfg.alpha_beta_tumor_gy,
            "oer_max": dose_cfg.oer_max,
            "k_m_mmhg": dose_cfg.k_m_mmhg,
            "alpha_beta_oar_gy": dose_cfg.alpha_beta_oar_gy,
            "lkb_n": dose_cfg.lkb_n,
            "lkb_m": dose_cfg.lkb_m,
            "lkb_td50_gy": dose_cfg.lkb_td50_gy,
            "ntcp_cap": dose_cfg.ntcp_cap,
            "boost_gain": presc_cfg.boost_gain,
            "cvar_alpha": presc_cfg.cvar_alpha,
        },
        "baselines_by_sigma_mm": {
            "uniform_soc": soc_by_sigma,
            "oracle_dpbn": oracle_by_sigma,
        },
        "experiment_1_hotspot_instability": {
            "headline": exp1_headline,
            "by_snr": exp12_by_snr,
        },
        "experiment_2_robust_optimization": {
            "headline": exp2_headline,
            "dvh_dose_bins_gy": DVH_BINS_GY.tolist(),
            "dvh_uniform_soc": soc_dvhs,
            "dvh_oracle_dpbn": oracle_dvhs,
            "dvh_mc_bands_by_snr": dvh_bands_by_snr,
        },
        "experiment_3_penumbra_phase_diagram": {
            "snrs": list(EXP3_SNRS),
            "sigmas_dose_mm": list(EXP3_SIGMAS_MM),
            "dx_img_mm": dro.cfg.dx_img_mm,
            "grid": phase_grid,
        },
        "experiment_4_anatomical_concave_imrt": anat_imrt,
        "kernel_mc_verification": kernel_check,
        "volumetric_3d_verification": vol3d_check,
    }


def main() -> int:
    forge_root = Path(__file__).resolve().parent.parent
    out_path = forge_root / "results" / "forge_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Running Project Forge benchmark (Seed={MASTER_SEED}, N={N_MC_DEFAULT} MC)...")
    results = run_all_experiments(n_mc=N_MC_DEFAULT)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved benchmark results -> {out_path} ({results['metadata']['elapsed_seconds']:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
