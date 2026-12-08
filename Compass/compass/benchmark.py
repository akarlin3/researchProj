"""Compass v1.0 deterministic 2D stress benchmark (SNR x Budget), Rician noise-floor ablation, paired bootstrap CIs, Wilcoxon tests, and consistency gate."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
import numpy as np
from scipy.stats import wilcoxon

from compass.data_loader import CACHE_DIR, load_ivim_protocols, verify_cache_integrity
from compass.designer import AdaptiveMeasurementDesigner, compute_static_crlb_optimal_schedule
from compass.forward import crlb_dstar_relative, fit_ivim_nlls, ivim_signal, simulate_rician_signal
from compass.submodularity import SUBMOD_N_BOOT, SUBMOD_SEED, run_submodularity_tightness_benchmark

DEFAULT_SEED = 20261205
SNR_GRID: tuple[int, ...] = (15, 25, 40, 80)
BUDGET_GRID: tuple[int, ...] = (4, 6, 8, 12, 16)
TISSUE_ORDER: tuple[str, ...] = ("liver", "pancreas", "kidney", "tumor")
METHODS: tuple[str, ...] = (
    "uniform_grid",
    "clinical_osipi",
    "static_crlb_optimal",
    "compass_rician",
    "compass_gaussian_naive",
)

METHOD_LABELS: dict[str, str] = {
    "uniform_grid": "Uniform Grid",
    "clinical_osipi": "Clinical OSIPI",
    "static_crlb_optimal": "Static CRLB-Optimal",
    "compass_rician": "Compass Rician",
    "compass_gaussian_naive": "Compass Gaussian-Naive",
}


def _assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_or_inf(v, f"{path}[{i}]")


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 1000,
    seed: int = DEFAULT_SEED,
    stat: str = "mean_diff",
    alternative: str = "two-sided",
) -> dict[str, float]:
    """Paired bootstrap 95% CI and Wilcoxon signed-rank p-value for difference (a - b)."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    n = va.size
    rng = np.random.default_rng(np.random.PCG64(seed))
    idx = rng.integers(0, n, size=(n_boot, n))

    if stat == "rmse_diff":
        point = float(np.sqrt(np.mean(va)) - np.sqrt(np.mean(vb)))
        boot = np.sqrt(np.mean(va[idx], axis=1)) - np.sqrt(np.mean(vb[idx], axis=1))
    else:
        diff = va - vb
        point = float(np.mean(diff))
        boot = np.mean(diff[idx], axis=1)

    lo, hi = np.quantile(boot, [0.025, 0.975])
    diffs = va - vb
    if np.all(np.abs(diffs) < 1e-12):
        pval = 1.0
    else:
        try:
            pval = float(wilcoxon(diffs, alternative=alternative, zero_method="wilcox").pvalue)
        except Exception:
            pval = 1.0
    return {
        "delta": round(point, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "wilcoxon_p": round(pval, 6),
    }


def _bootstrap_metric_ci(
    vals: np.ndarray,
    n_boot: int = 1000,
    seed: int = DEFAULT_SEED,
    is_sq_err: bool = False,
) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = arr.size
    rng = np.random.default_rng(np.random.PCG64(seed))
    idx = rng.integers(0, n, size=(n_boot, n))
    if is_sq_err:
        point = float(np.sqrt(np.mean(arr)))
        boot = np.sqrt(np.mean(arr[idx], axis=1))
    else:
        point = float(np.mean(arr))
        boot = np.mean(arr[idx], axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return round(point, 6), round(float(lo), 6), round(float(hi), 6)


def sample_multitissue_cohort(
    protocols: dict[str, Any],
    n_per_tissue: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[str]]:
    """Sample balanced cohort across liver, pancreas, kidney, and tumor OSIPI priors."""
    priors = protocols["tissue_priors"]
    thetas = []
    labels = []
    for tname in TISSUE_ORDER:
        p = priors[tname]
        for _ in range(n_per_tissue):
            f = float(rng.uniform(p["f_range"][0], p["f_range"][1]))
            d = float(rng.uniform(p["d_range"][0], p["d_range"][1]))
            ds = float(rng.uniform(p["d_star_range"][0], p["d_star_range"][1]))
            thetas.append([1.0, f, d, ds])
            labels.append(tname)
    return np.asarray(thetas, dtype=np.float64), labels


def _summarize_arrays(
    sq_ds: np.ndarray,
    rail: np.ndarray,
    fl2: np.ndarray,
    fl25: np.ndarray,
    sq_d: np.ndarray,
    seed: int,
) -> dict[str, float]:
    rmse, rmse_lo, rmse_hi = _bootstrap_metric_ci(sq_ds, n_boot=1000, seed=seed + 1, is_sq_err=True)
    rl, rl_lo, rl_hi = _bootstrap_metric_ci(rail, n_boot=1000, seed=seed + 2, is_sq_err=False)
    w2, w2_lo, w2_hi = _bootstrap_metric_ci(fl2, n_boot=1000, seed=seed + 3, is_sq_err=False)
    w25, w25_lo, w25_hi = _bootstrap_metric_ci(fl25, n_boot=1000, seed=seed + 4, is_sq_err=False)
    d_rmse = round(float(np.sqrt(np.mean(sq_d))), 6)
    return {
        "dstar_rmse": rmse,
        "dstar_rmse_ci_lo": rmse_lo,
        "dstar_rmse_ci_hi": rmse_hi,
        "railing_rate": rl,
        "railing_rate_ci_lo": rl_lo,
        "railing_rate_ci_hi": rl_hi,
        "rician_floor_waste": w2,
        "rician_floor_waste_ci_lo": w2_lo,
        "rician_floor_waste_ci_hi": w2_hi,
        "high_b_noise_waste": w25,
        "high_b_noise_waste_ci_lo": w25_lo,
        "high_b_noise_waste_ci_hi": w25_hi,
        "d_rmse": d_rmse,
    }


def _eval_cell(
    method: str,
    thetas: np.ndarray,
    tissue_labels: list[str],
    snr: float,
    budget: int,
    protocols: dict[str, Any],
    static_crlb_sched: np.ndarray,
    seed: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, list[float]]]:
    rng = np.random.default_rng(np.random.PCG64(seed))
    cand_pool = np.asarray(protocols["schedules"]["candidate_pool"], dtype=np.float64)
    n = thetas.shape[0]
    sq_errs = np.empty(n, dtype=np.float64)
    sq_d_errs = np.empty(n, dtype=np.float64)
    railed = np.empty(n, dtype=np.float64)
    rel_crlbs = np.empty(n, dtype=np.float64)
    floor_waste_2s = np.empty(n, dtype=np.float64)
    floor_waste_25s = np.empty(n, dtype=np.float64)
    sampled_by_tissue: dict[str, list[float]] = {t: [] for t in TISSUE_ORDER}

    if method == "uniform_grid":
        b_fixed = np.linspace(0.0, 1000.0, budget, dtype=np.float64)
        designer = None
    elif method == "clinical_osipi":
        b_fixed = np.asarray(protocols["schedules"]["clinical_by_budget"][str(budget)], dtype=np.float64)
        designer = None
    elif method == "static_crlb_optimal":
        b_fixed = static_crlb_sched
        designer = None
    elif method == "compass_rician":
        b_fixed = None
        designer = AdaptiveMeasurementDesigner(total_budget=budget, candidate_bvalues=cand_pool, rician_aware=True)
    elif method == "compass_gaussian_naive":
        b_fixed = None
        designer = AdaptiveMeasurementDesigner(total_budget=budget, candidate_bvalues=cand_pool, rician_aware=False)
    else:
        raise ValueError(f"Unknown method: {method}")

    for i in range(n):
        th = thetas[i]
        sigma = float(th[0]) / float(snr)
        if designer is not None:
            res = designer.run_adaptive_voxel(th, snr, rng)
            th_hat = res.theta_hat
            is_r = res.dstar_railed
            b_used = res.b_values
            sampled_by_tissue[tissue_labels[i]].extend([float(x) for x in b_used[len(designer.pilot_bvalues) :]])
        else:
            assert b_fixed is not None
            y = simulate_rician_signal(b_fixed, th, snr, rng)
            th_hat, is_r = fit_ivim_nlls(b_fixed, y, max_nfev=65)
            b_used = b_fixed

        clean_sig = ivim_signal(b_used, th)
        sq_errs[i] = float((th_hat[3] - th[3]) ** 2)
        sq_d_errs[i] = float((th_hat[2] - th[2]) ** 2)
        railed[i] = 1.0 if is_r else 0.0
        rel_crlbs[i] = crlb_dstar_relative(b_used, th, sigma)
        floor_waste_2s[i] = float(np.mean(clean_sig < 2.0 * sigma))
        floor_waste_25s[i] = float(np.mean(clean_sig < 2.5 * sigma))

    summary = _summarize_arrays(sq_errs, railed, floor_waste_2s, floor_waste_25s, sq_d_errs, seed=seed)
    summary["median_rel_crlb"] = round(float(np.median(rel_crlbs)), 6)
    raw_arrays = {
        "sq_ds": sq_errs,
        "sq_d": sq_d_errs,
        "rail": railed,
        "fl2": floor_waste_2s,
        "fl25": floor_waste_25s,
    }
    return summary, raw_arrays, sampled_by_tissue


def run_compass_benchmark(
    seed: int = DEFAULT_SEED,
    n_per_tissue: int = 12,
    snr_grid: tuple[int, ...] = SNR_GRID,
    budget_grid: tuple[int, ...] = BUDGET_GRID,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Run full 2D SNR x Budget benchmark + Rician noise-floor ablation with paired bootstrap CIs & Wilcoxon tests."""
    protocols = load_ivim_protocols(cache_dir=cache_dir)
    manifest = verify_cache_integrity(cache_dir=cache_dir)
    cand_pool = np.asarray(protocols["schedules"]["candidate_pool"], dtype=np.float64)

    rng = np.random.default_rng(np.random.PCG64(seed))
    thetas, tissue_labels = sample_multitissue_cohort(protocols, n_per_tissue=n_per_tissue, rng=rng)
    tissue_arr = np.array(tissue_labels)

    static_crlb_schedules: dict[int, np.ndarray] = {
        k: compute_static_crlb_optimal_schedule(k, protocols["tissue_priors"], cand_pool, snr=40.0)
        for k in budget_grid
    }

    sweep_2d: dict[str, dict[str, dict[str, Any]]] = {}
    raw: dict[tuple[int, int, str], dict[str, np.ndarray]] = {}
    sampling_density_snr40_k8: dict[str, list[float]] = {}

    for snr in snr_grid:
        s_key = f"snr_{snr}"
        sweep_2d[s_key] = {}
        for k in budget_grid:
            k_key = f"k_{k:02d}"
            sweep_2d[s_key][k_key] = {}
            cell_seed = seed + snr * 100 + k
            for m in METHODS:
                summ, arrs, sampled = _eval_cell(
                    m, thetas, tissue_labels, float(snr), k, protocols, static_crlb_schedules[k], cell_seed
                )
                sweep_2d[s_key][k_key][m] = summ
                raw[(snr, k, m)] = arrs
                if snr == 40 and k == 8 and m == "compass_rician":
                    sampling_density_snr40_k8 = sampled

    # 1. Budget Pareto pooled across all SNRs
    budget_pareto: dict[str, dict[str, Any]] = {}
    for k in budget_grid:
        k_key = f"k_{k:02d}"
        budget_pareto[k_key] = {}
        for m in METHODS:
            pooled_sq = np.concatenate([raw[(s, k, m)]["sq_ds"] for s in snr_grid])
            pooled_rl = np.concatenate([raw[(s, k, m)]["rail"] for s in snr_grid])
            pooled_fl2 = np.concatenate([raw[(s, k, m)]["fl2"] for s in snr_grid])
            pooled_fl25 = np.concatenate([raw[(s, k, m)]["fl25"] for s in snr_grid])
            pooled_d = np.concatenate([raw[(s, k, m)]["sq_d"] for s in snr_grid])
            budget_pareto[k_key][m] = _summarize_arrays(
                pooled_sq, pooled_rl, pooled_fl2, pooled_fl25, pooled_d, seed=seed + k * 17
            )

    # 2. Rician noise-floor ablation: compass_rician vs compass_gaussian_naive
    def _ablation_block(
        snrs: tuple[int, ...],
        budgets: tuple[int, ...],
        mask: np.ndarray | None,
        block_seed: int,
    ) -> dict[str, Any]:
        def _cat(m: str, field: str) -> np.ndarray:
            parts = []
            for s in snrs:
                for k in budgets:
                    arr = raw[(s, k, m)][field]
                    parts.append(arr[mask] if mask is not None else arr)
            return np.concatenate(parts)

        r_sq, g_sq = _cat("compass_rician", "sq_ds"), _cat("compass_gaussian_naive", "sq_ds")
        r_rl, g_rl = _cat("compass_rician", "rail"), _cat("compass_gaussian_naive", "rail")
        r_f2, g_f2 = _cat("compass_rician", "fl2"), _cat("compass_gaussian_naive", "fl2")
        r_f25, g_f25 = _cat("compass_rician", "fl25"), _cat("compass_gaussian_naive", "fl25")
        r_d, g_d = _cat("compass_rician", "sq_d"), _cat("compass_gaussian_naive", "sq_d")

        return {
            "n_paired": int(r_sq.size),
            "compass_rician": _summarize_arrays(r_sq, r_rl, r_f2, r_f25, r_d, seed=block_seed + 10),
            "compass_gaussian_naive": _summarize_arrays(g_sq, g_rl, g_f2, g_f25, g_d, seed=block_seed + 20),
            "paired_tests": {
                "rmse_delta_gauss_minus_rician": paired_bootstrap_ci(
                    g_sq, r_sq, n_boot=1000, seed=block_seed + 31, stat="rmse_diff"
                ),
                "railing_delta_gauss_minus_rician": paired_bootstrap_ci(
                    g_rl, r_rl, n_boot=1000, seed=block_seed + 32, stat="mean_diff"
                ),
                "floor_waste_delta_gauss_minus_rician": paired_bootstrap_ci(
                    g_f2, r_f2, n_boot=1000, seed=block_seed + 33, stat="mean_diff"
                ),
                "high_b_waste_delta_gauss_minus_rician": paired_bootstrap_ci(
                    g_f25, r_f25, n_boot=1000, seed=block_seed + 34, stat="mean_diff"
                ),
                "d_rmse_delta_gauss_minus_rician": paired_bootstrap_ci(
                    g_d, r_d, n_boot=1000, seed=block_seed + 35, stat="rmse_diff"
                ),
            },
        }

    ablation_by_snr: dict[str, Any] = {}
    for snr in snr_grid:
        ablation_by_snr[f"snr_{snr}"] = _ablation_block((snr,), budget_grid, None, block_seed=seed + 1000 + snr)

    ablation_by_tissue: dict[str, Any] = {}
    ablation_by_tissue_snr15: dict[str, Any] = {}
    for idx_t, tname in enumerate(TISSUE_ORDER):
        t_mask = tissue_arr == tname
        ablation_by_tissue[tname] = _ablation_block(snr_grid, budget_grid, t_mask, block_seed=seed + 2000 + idx_t * 50)
        if 15 in snr_grid:
            ablation_by_tissue_snr15[tname] = _ablation_block(
                (15,), budget_grid, t_mask, block_seed=seed + 3000 + idx_t * 50
            )

    ablation_overall = _ablation_block(snr_grid, budget_grid, None, block_seed=seed + 4000)

    # 3. Primary statistical comparisons (paired bootstrap B=1000 + Wilcoxon signed-rank)
    def _pool_pair(k_a: int, m_a: str, k_b: int, m_b: str, s_off: int) -> tuple[dict[str, float], dict[str, float]]:
        sq_a = np.concatenate([raw[(s, k_a, m_a)]["sq_ds"] for s in snr_grid])
        sq_b = np.concatenate([raw[(s, k_b, m_b)]["sq_ds"] for s in snr_grid])
        rl_a = np.concatenate([raw[(s, k_a, m_a)]["rail"] for s in snr_grid])
        rl_b = np.concatenate([raw[(s, k_b, m_b)]["rail"] for s in snr_grid])
        rmse_ci = paired_bootstrap_ci(sq_a, sq_b, n_boot=1000, seed=seed + s_off, stat="rmse_diff")
        rail_ci = paired_bootstrap_ci(rl_a, rl_b, n_boot=1000, seed=seed + s_off + 1, stat="mean_diff")
        return rmse_ci, rail_ci

    k8_available = 8 in budget_grid
    k16_available = 16 in budget_grid
    stat_tests: dict[str, Any] = {}
    if k8_available:
        m_clin_rmse, m_clin_rail = _pool_pair(8, "clinical_osipi", 8, "compass_rician", 501)
        m_uni_rmse, m_uni_rail = _pool_pair(8, "uniform_grid", 8, "compass_rician", 503)
        m_stat_rmse, m_stat_rail = _pool_pair(8, "static_crlb_optimal", 8, "compass_rician", 505)
        stat_tests["matched_k8_vs_clinical_osipi"] = {"rmse_reduction": m_clin_rmse, "railing_reduction": m_clin_rail}
        stat_tests["matched_k8_vs_uniform_grid"] = {"rmse_reduction": m_uni_rmse, "railing_reduction": m_uni_rail}
        stat_tests["matched_k8_vs_static_crlb"] = {"rmse_reduction": m_stat_rmse, "railing_reduction": m_stat_rail}
    if k8_available and k16_available:
        hb_rmse, hb_rail = _pool_pair(16, "clinical_osipi", 8, "compass_rician", 507)
        stat_tests["half_budget_k8_compass_vs_k16_clinical_osipi"] = {
            "rmse_delta_clin16_minus_comp8": hb_rmse,
            "railing_delta_clin16_minus_comp8": hb_rail,
        }
    stat_tests["rician_vs_gaussian_overall"] = ablation_overall["paired_tests"]
    if "snr_15" in ablation_by_snr:
        stat_tests["rician_vs_gaussian_snr15"] = ablation_by_snr["snr_15"]["paired_tests"]

    # Headline summary
    headline: dict[str, Any] = {}
    if k8_available:
        p8_clin = budget_pareto["k_08"]["clinical_osipi"]
        p8_uni = budget_pareto["k_08"]["uniform_grid"]
        p8_stat = budget_pareto["k_08"]["static_crlb_optimal"]
        p8_comp = budget_pareto["k_08"]["compass_rician"]
        p8_gaus = budget_pareto["k_08"]["compass_gaussian_naive"]
        headline.update(
            {
                "k8_uniform_rmse": p8_uni["dstar_rmse"],
                "k8_clinical_rmse": p8_clin["dstar_rmse"],
                "k8_static_crlb_rmse": p8_stat["dstar_rmse"],
                "k8_compass_rmse": p8_comp["dstar_rmse"],
                "k8_gaussian_naive_rmse": p8_gaus["dstar_rmse"],
                "k8_uniform_railing_pct": round(p8_uni["railing_rate"] * 100.0, 2),
                "k8_clinical_railing_pct": round(p8_clin["railing_rate"] * 100.0, 2),
                "k8_static_crlb_railing_pct": round(p8_stat["railing_rate"] * 100.0, 2),
                "k8_compass_railing_pct": round(p8_comp["railing_rate"] * 100.0, 2),
                "k8_gaussian_naive_railing_pct": round(p8_gaus["railing_rate"] * 100.0, 2),
                "k8_rmse_red_vs_clinical_pct": round(
                    (p8_clin["dstar_rmse"] - p8_comp["dstar_rmse"]) / max(p8_clin["dstar_rmse"], 1e-9) * 100.0, 2
                ),
                "k8_rmse_red_vs_uniform_pct": round(
                    (p8_uni["dstar_rmse"] - p8_comp["dstar_rmse"]) / max(p8_uni["dstar_rmse"], 1e-9) * 100.0, 2
                ),
                "k8_rmse_red_vs_static_crlb_pct": round(
                    (p8_stat["dstar_rmse"] - p8_comp["dstar_rmse"]) / max(p8_stat["dstar_rmse"], 1e-9) * 100.0, 2
                ),
                "k8_railing_red_vs_clinical_pct": round(
                    (p8_clin["railing_rate"] - p8_comp["railing_rate"]) / max(p8_clin["railing_rate"], 1e-9) * 100.0, 2
                ),
                "k8_railing_red_vs_uniform_pct": round(
                    (p8_uni["railing_rate"] - p8_comp["railing_rate"]) / max(p8_uni["railing_rate"], 1e-9) * 100.0, 2
                ),
            }
        )
    if k16_available:
        p16_clin = budget_pareto["k_16"]["clinical_osipi"]
        p16_comp = budget_pareto["k_16"]["compass_rician"]
        headline.update(
            {
                "k16_clinical_rmse": p16_clin["dstar_rmse"],
                "k16_compass_rmse": p16_comp["dstar_rmse"],
                "k16_clinical_railing_pct": round(p16_clin["railing_rate"] * 100.0, 2),
                "k16_compass_railing_pct": round(p16_comp["railing_rate"] * 100.0, 2),
            }
        )
    if 12 in budget_grid:
        p12_clin = budget_pareto["k_12"]["clinical_osipi"]
        p12_comp = budget_pareto["k_12"]["compass_rician"]
        headline.update(
            {
                "k12_clinical_rmse": p12_clin["dstar_rmse"],
                "k12_compass_rmse": p12_comp["dstar_rmse"],
                "k12_clinical_railing_pct": round(p12_clin["railing_rate"] * 100.0, 2),
                "k12_compass_railing_pct": round(p12_comp["railing_rate"] * 100.0, 2),
            }
        )
    if sampling_density_snr40_k8:
        headline["liver_median_b"] = round(float(np.median(sampling_density_snr40_k8["liver"])), 1)
        headline["pancreas_median_b"] = round(float(np.median(sampling_density_snr40_k8["pancreas"])), 1)
        headline["kidney_median_b"] = round(float(np.median(sampling_density_snr40_k8["kidney"])), 1)
        headline["tumor_median_b"] = round(float(np.median(sampling_density_snr40_k8["tumor"])), 1)
    if "snr_15" in ablation_by_snr:
        s15_r = ablation_by_snr["snr_15"]["compass_rician"]
        s15_g = ablation_by_snr["snr_15"]["compass_gaussian_naive"]
        headline["snr15_rician_floor_waste_pct"] = round(s15_r["rician_floor_waste"] * 100.0, 2)
        headline["snr15_gaussian_floor_waste_pct"] = round(s15_g["rician_floor_waste"] * 100.0, 2)
        headline["snr15_floor_waste_red_pct"] = round(
            (s15_g["rician_floor_waste"] - s15_r["rician_floor_waste"])
            / max(s15_g["rician_floor_waste"], 1e-9)
            * 100.0,
            2,
        )
        if "kidney" in ablation_by_tissue_snr15:
            kr = ablation_by_tissue_snr15["kidney"]["compass_rician"]
            kg = ablation_by_tissue_snr15["kidney"]["compass_gaussian_naive"]
            headline["snr15_kidney_rician_floor_waste_pct"] = round(kr["rician_floor_waste"] * 100.0, 2)
            headline["snr15_kidney_gaussian_floor_waste_pct"] = round(kg["rician_floor_waste"] * 100.0, 2)
            headline["snr15_kidney_floor_waste_red_pct"] = round(
                (kg["rician_floor_waste"] - kr["rician_floor_waste"])
                / max(kg["rician_floor_waste"], 1e-9)
                * 100.0,
                2,
            )

    submod_tightness = run_submodularity_tightness_benchmark(
        protocols=protocols,
        seed=SUBMOD_SEED,
        n_per_tissue=n_per_tissue,
        snr_grid=snr_grid,
        k_grid=(4, 6, 8),
        n_boot=SUBMOD_N_BOOT,
    )

    metrics: dict[str, Any] = {
        "project": "Compass",
        "version": "1.0.0",
        "seed": seed,
        "rng": "PCG64",
        "bootstrap_resamples": 1000,
        "data_source": manifest["data_source"],
        "cache_sha256": manifest["files"]["ivim_protocols.json"]["sha256"],
        "n_per_tissue": n_per_tissue,
        "n_voxels_per_cell": int(thetas.shape[0]),
        "snr_grid": list(snr_grid),
        "budget_grid": list(budget_grid),
        "tissues": list(TISSUE_ORDER),
        "methods": list(METHODS),
        "clinical_8b_schedule": protocols["schedules"]["osipi_clinical_8b"],
        "static_crlb_schedules": {str(k): [round(float(x), 1) for x in v] for k, v in static_crlb_schedules.items()},
        "sweep_2d": sweep_2d,
        "budget_pareto": budget_pareto,
        "rician_ablation": {
            "by_snr": ablation_by_snr,
            "by_tissue": ablation_by_tissue,
            "by_tissue_snr15": ablation_by_tissue_snr15,
            "overall_pooled": ablation_overall,
        },
        "sampling_density_snr40_k8": sampling_density_snr40_k8,
        "statistical_tests": stat_tests,
        "submodularity_tightness": submod_tightness,
        "headline": headline,
    }
    _assert_no_nan_or_inf(metrics)
    return metrics


def render_summary_markdown(metrics: dict[str, Any]) -> str:
    """Render human-readable summary Markdown strictly synchronized with compass_metrics.json."""
    h = metrics["headline"]
    st = metrics["statistical_tests"]
    abl = metrics["rician_ablation"]
    lines = [
        "# Compass v1.0.0 — Deterministic Benchmark & Rician Ablation Summary",
        "",
        f"- **Seed / RNG:** `{metrics['seed']}` (`{metrics['rng']}`), paired bootstrap `B = {metrics['bootstrap_resamples']}`",
        f"- **Data Source:** `{metrics['data_source']}` (cache SHA-256: `{metrics['cache_sha256']}`)",
        f"- **2D Stress Grid:** `SNR in {metrics['snr_grid']}` x `K in {metrics['budget_grid']}` (`{metrics['n_voxels_per_cell']}` voxels/cell across liver, pancreas, kidney, tumor)",
        "",
        "## Budget Pareto Summary (Pooled Across All SNRs)",
        "",
        "| Budget K | Method | D* RMSE | Railing Rate (%) | Floor Waste <2sigma (%) |",
        "|---:|---|---:|---:|---:|",
    ]
    for k in metrics["budget_grid"]:
        k_key = f"k_{k:02d}"
        for m in METHODS:
            row = metrics["budget_pareto"][k_key][m]
            lines.append(
                f"| {k} | {METHOD_LABELS[m]} | {row['dstar_rmse']:.6f} | "
                f"{row['railing_rate'] * 100.0:.2f}% | {row['rician_floor_waste'] * 100.0:.2f}% |"
            )

    lines.extend(
        [
            "",
            "## Rician Noise-Floor Ablation by SNR (Pooled Across Budgets K in {4, 6, 8, 12, 16})",
            "",
            "| SNR | Rician D* RMSE | Gaussian D* RMSE | Rician Rail (%) | Gaussian Rail (%) | Rician Floor<2s (%) | Gaussian Floor<2s (%) | Floor Waste p |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for snr in metrics["snr_grid"]:
        entry = abl["by_snr"][f"snr_{snr}"]
        rc = entry["compass_rician"]
        gc = entry["compass_gaussian_naive"]
        fp = entry["paired_tests"]["floor_waste_delta_gauss_minus_rician"]["wilcoxon_p"]
        lines.append(
            f"| {snr} | {rc['dstar_rmse']:.6f} | {gc['dstar_rmse']:.6f} | "
            f"{rc['railing_rate'] * 100.0:.2f}% | {gc['railing_rate'] * 100.0:.2f}% | "
            f"{rc['rician_floor_waste'] * 100.0:.2f}% | {gc['rician_floor_waste'] * 100.0:.2f}% | {fp:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Rician Noise-Floor Ablation by Tissue (Pooled Across All SNRs & Budgets)",
            "",
            "| Tissue | Rician D* RMSE | Gaussian D* RMSE | Rician Rail (%) | Gaussian Rail (%) | Rician Floor<2s (%) | Gaussian Floor<2s (%) | RMSE Delta p |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tname in metrics["tissues"]:
        entry = abl["by_tissue"][tname]
        rc = entry["compass_rician"]
        gc = entry["compass_gaussian_naive"]
        rp = entry["paired_tests"]["rmse_delta_gauss_minus_rician"]["wilcoxon_p"]
        lines.append(
            f"| {tname} | {rc['dstar_rmse']:.6f} | {gc['dstar_rmse']:.6f} | "
            f"{rc['railing_rate'] * 100.0:.2f}% | {gc['railing_rate'] * 100.0:.2f}% | "
            f"{rc['rician_floor_waste'] * 100.0:.2f}% | {gc['rician_floor_waste'] * 100.0:.2f}% | {rp:.6f} |"
        )

    mc = st.get("matched_k8_vs_clinical_osipi")
    mu = st.get("matched_k8_vs_uniform_grid")
    hb = st.get("half_budget_k8_compass_vs_k16_clinical_osipi")
    r15 = st.get("rician_vs_gaussian_snr15")
    lines.extend(["", "## Paired Statistical Tests (`B = 1000`, Two-Sided Wilcoxon Signed-Rank)", ""])
    if mc:
        lines.extend(
            [
                "- **Matched Budget (`K=8` Compass Rician vs. `K=8` Clinical OSIPI):**",
                f"  - RMSE reduction delta: `{mc['rmse_reduction']['delta']:.6f}` (95% CI `[{mc['rmse_reduction']['ci_lo']:.6f}, {mc['rmse_reduction']['ci_hi']:.6f}]`, Wilcoxon `p = {mc['rmse_reduction']['wilcoxon_p']:.6f}`)",
                f"  - Railing reduction delta: `{mc['railing_reduction']['delta']:.6f}` (95% CI `[{mc['railing_reduction']['ci_lo']:.6f}, {mc['railing_reduction']['ci_hi']:.6f}]`, Wilcoxon `p = {mc['railing_reduction']['wilcoxon_p']:.6f}`)",
            ]
        )
    if mu:
        lines.extend(
            [
                "- **Matched Budget (`K=8` Compass Rician vs. `K=8` Uniform Grid):**",
                f"  - RMSE reduction delta: `{mu['rmse_reduction']['delta']:.6f}` (95% CI `[{mu['rmse_reduction']['ci_lo']:.6f}, {mu['rmse_reduction']['ci_hi']:.6f}]`, Wilcoxon `p = {mu['rmse_reduction']['wilcoxon_p']:.6f}`)",
                f"  - Railing reduction delta: `{mu['railing_reduction']['delta']:.6f}` (95% CI `[{mu['railing_reduction']['ci_lo']:.6f}, {mu['railing_reduction']['ci_hi']:.6f}]`, Wilcoxon `p = {mu['railing_reduction']['wilcoxon_p']:.6f}`)",
            ]
        )
    if hb:
        lines.extend(
            [
                "- **50% Budget Comparison (`K=8` Compass Rician vs. `K=16` Clinical OSIPI):**",
                f"  - RMSE delta (`Clin16 - Comp8`): `{hb['rmse_delta_clin16_minus_comp8']['delta']:.6f}` (95% CI `[{hb['rmse_delta_clin16_minus_comp8']['ci_lo']:.6f}, {hb['rmse_delta_clin16_minus_comp8']['ci_hi']:.6f}]`)",
                f"  - Railing delta (`Clin16 - Comp8`): `{hb['railing_delta_clin16_minus_comp8']['delta']:.6f}` (95% CI `[{hb['railing_delta_clin16_minus_comp8']['ci_lo']:.6f}, {hb['railing_delta_clin16_minus_comp8']['ci_hi']:.6f}]`)",
            ]
        )
    if r15:
        fw = r15["floor_waste_delta_gauss_minus_rician"]
        hw = r15["high_b_waste_delta_gauss_minus_rician"]
        lines.extend(
            [
                "- **Low-SNR Rician Noise-Floor Ablation (`SNR=15`, Gaussian-Naive minus Rician):**",
                f"  - Floor waste (`<2sigma`) reduction: `{fw['delta']:.6f}` (95% CI `[{fw['ci_lo']:.6f}, {fw['ci_hi']:.6f}]`, Wilcoxon `p = {fw['wilcoxon_p']:.6f}`)",
                f"  - Near-floor waste (`<2.5sigma`) reduction: `{hw['delta']:.6f}` (95% CI `[{hw['ci_lo']:.6f}, {hw['ci_hi']:.6f}]`, Wilcoxon `p = {hw['wilcoxon_p']:.6f}`)",
            ]
        )

    if "liver_median_b" in h and "tumor_median_b" in h:
        lines.extend(
            [
                "",
                "## Adaptive Steering Medians (SNR 40, K = 8)",
                "",
                f"- Liver (fast D*): `{h['liver_median_b']:.1f}` s/mm^2",
                f"- Pancreas (moderate D*): `{h['pancreas_median_b']:.1f}` s/mm^2",
                f"- Kidney (high D): `{h['kidney_median_b']:.1f}` s/mm^2",
                f"- Tumor (slow D*): `{h['tumor_median_b']:.1f}` s/mm^2",
                "",
            ]
        )

    sub = metrics.get("submodularity_tightness")
    if sub:
        lines.extend(
            [
                "## Submodularity & Exhaustive K-Subset Tightness Check (`PCG64`, seed=42, B=2000)",
                "",
                f"- Ground set: `{sub['candidate_grid_name']}` (`M = {sub['candidate_grid_size']}`), draws `N = {sub['n_draws']}`, Nemhauser--Wolsey floor `1 - 1/e = {sub['nemhauser_wolsey_floor']:.6f}`, violations = `{sub['headline']['total_bound_violations']}`",
                "",
                "| Regime | SNR | Curvature c | CC Bound | K=4 Ratio | K=6 Ratio | K=8 Ratio |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for rname, rlabel in (("cold_start", "Cold-Start"), ("pilot_anchored", "Pilot-Anchored")):
            for snr in sub["snr_grid"]:
                entry = sub["regimes"][rname][f"snr_{snr}"]
                lines.append(
                    f"| {rlabel} | {snr} | {entry['curvature']['mean']:.4f} | {entry['cc_bound']['mean']:.4f} | "
                    f"{entry['by_k']['k_04']['mean']:.5f} | {entry['by_k']['k_06']['mean']:.5f} | "
                    f"{entry['by_k']['k_08']['mean']:.5f} |"
                )
        lines.append("")
    return "\n".join(lines)


def write_results(metrics: dict[str, Any], results_dir: Path) -> tuple[Path, Path, str]:
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "compass_metrics.json"
    md_path = results_dir / "compass_summary.md"
    text = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    json_path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (results_dir / "compass_metrics.sha256").write_text(f"{digest}  {json_path.name}\n", encoding="utf-8")
    md_path.write_text(render_summary_markdown(metrics), encoding="utf-8")
    return json_path, md_path, digest


def verify_consistency(
    metrics_json_path: str | Path | None = None,
    summary_md_path: str | Path | None = None,
    cache_dir: Path = CACHE_DIR,
    require_figures: bool = False,
) -> dict[str, Any]:
    """Verify zero NaN/inf, SHA-256 cache integrity, and exact JSON <-> Markdown parity."""
    root = Path(__file__).resolve().parent.parent
    jpath = Path(metrics_json_path) if metrics_json_path else root / "results" / "compass_metrics.json"
    mpath = Path(summary_md_path) if summary_md_path else root / "results" / "compass_summary.md"

    if not jpath.exists() or not mpath.exists():
        raise FileNotFoundError(f"Missing Compass results artifacts: {jpath}, {mpath}")

    raw = jpath.read_text(encoding="utf-8")
    if re.search(r"\b(NaN|Infinity|-Infinity)\b", raw):
        raise ValueError("compass_metrics.json contains raw NaN/Infinity")
    metrics = json.loads(raw)
    _assert_no_nan_or_inf(metrics)

    # Verify cache manifest SHA-256 integrity
    manifest = verify_cache_integrity(cache_dir=cache_dir)
    if metrics["cache_sha256"] != manifest["files"]["ivim_protocols.json"]["sha256"]:
        raise AssertionError("Metrics cache_sha256 does not match data/cache/manifest.json")

    md = mpath.read_text(encoding="utf-8")
    if re.search(r"\b(nan|inf|-inf)\b", md, flags=re.IGNORECASE):
        raise ValueError("compass_summary.md contains NaN/inf tokens")

    # Verify exact Budget Pareto table row parity between JSON and Markdown
    label_to_key = {v: k for k, v in METHOD_LABELS.items()}
    pareto_pattern = re.compile(
        r"^\|\s*(\d+)\s*\|\s*(Uniform Grid|Clinical OSIPI|Static CRLB-Optimal|Compass Rician|Compass Gaussian-Naive)\s*\|\s*"
        r"([0-9.]+)\s*\|\s*([0-9.]+)%\s*\|\s*([0-9.]+)%\s*\|$",
        flags=re.MULTILINE,
    )
    rows = pareto_pattern.findall(md)
    expected_rows = len(metrics["budget_grid"]) * len(METHODS)
    if len(rows) != expected_rows:
        raise AssertionError(f"Expected {expected_rows} Budget Pareto rows in Markdown, found {len(rows)}")
    for k_s, mlabel, rmse_s, rail_s, fl_s in rows:
        k_key = f"k_{int(k_s):02d}"
        m_key = label_to_key[mlabel]
        ref = metrics["budget_pareto"][k_key][m_key]
        if f"{ref['dstar_rmse']:.6f}" != rmse_s:
            raise AssertionError(f"RMSE mismatch at {k_key}/{m_key}: {ref['dstar_rmse']:.6f} vs {rmse_s}")
        if f"{ref['railing_rate'] * 100.0:.2f}" != rail_s:
            raise AssertionError(f"Railing mismatch at {k_key}/{m_key}: {ref['railing_rate'] * 100.0:.2f} vs {rail_s}")
        if f"{ref['rician_floor_waste'] * 100.0:.2f}" != fl_s:
            raise AssertionError(
                f"Floor waste mismatch at {k_key}/{m_key}: {ref['rician_floor_waste'] * 100.0:.2f} vs {fl_s}"
            )

    # Verify Rician ablation by-SNR table parity
    snr_pattern = re.compile(
        r"^\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)%\s*\|\s*([0-9.]+)%\s*\|\s*"
        r"([0-9.]+)%\s*\|\s*([0-9.]+)%\s*\|\s*([0-9.]+)\s*\|$",
        flags=re.MULTILINE,
    )
    snr_rows = snr_pattern.findall(md)
    if len(snr_rows) != len(metrics["snr_grid"]):
        raise AssertionError(f"Expected {len(metrics['snr_grid'])} SNR ablation rows, found {len(snr_rows)}")
    for snr_s, r_rmse, g_rmse, r_rl, g_rl, r_fl, g_fl, fp_s in snr_rows:
        entry = metrics["rician_ablation"]["by_snr"][f"snr_{int(snr_s)}"]
        rc, gc = entry["compass_rician"], entry["compass_gaussian_naive"]
        assert f"{rc['dstar_rmse']:.6f}" == r_rmse
        assert f"{gc['dstar_rmse']:.6f}" == g_rmse
        assert f"{rc['railing_rate'] * 100.0:.2f}" == r_rl
        assert f"{gc['railing_rate'] * 100.0:.2f}" == g_rl
        assert f"{rc['rician_floor_waste'] * 100.0:.2f}" == r_fl
        assert f"{gc['rician_floor_waste'] * 100.0:.2f}" == g_fl
        assert f"{entry['paired_tests']['floor_waste_delta_gauss_minus_rician']['wilcoxon_p']:.6f}" == fp_s

    # Verify Rician ablation by-tissue table parity
    tissue_pattern = re.compile(
        r"^\|\s*(liver|pancreas|kidney|tumor)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)%\s*\|\s*([0-9.]+)%\s*\|\s*"
        r"([0-9.]+)%\s*\|\s*([0-9.]+)%\s*\|\s*([0-9.]+)\s*\|$",
        flags=re.MULTILINE,
    )
    tissue_rows = tissue_pattern.findall(md)
    if len(tissue_rows) != len(metrics["tissues"]):
        raise AssertionError(f"Expected {len(metrics['tissues'])} tissue ablation rows, found {len(tissue_rows)}")
    for tname, r_rmse, g_rmse, r_rl, g_rl, r_fl, g_fl, rp_s in tissue_rows:
        entry = metrics["rician_ablation"]["by_tissue"][tname]
        rc, gc = entry["compass_rician"], entry["compass_gaussian_naive"]
        assert f"{rc['dstar_rmse']:.6f}" == r_rmse
        assert f"{gc['dstar_rmse']:.6f}" == g_rmse
        assert f"{rc['railing_rate'] * 100.0:.2f}" == r_rl
        assert f"{gc['railing_rate'] * 100.0:.2f}" == g_rl
        assert f"{rc['rician_floor_waste'] * 100.0:.2f}" == r_fl
        assert f"{gc['rician_floor_waste'] * 100.0:.2f}" == g_fl
        assert f"{entry['paired_tests']['rmse_delta_gauss_minus_rician']['wilcoxon_p']:.6f}" == rp_s

    # Verify Submodularity & Exhaustive K-Subset Tightness table parity
    sub = metrics.get("submodularity_tightness")
    if sub is None:
        raise AssertionError("Missing submodularity_tightness section in compass_metrics.json")
    if sub["headline"]["total_bound_violations"] != 0:
        raise AssertionError(f"Non-zero submodularity bound violations: {sub['headline']['total_bound_violations']}")
    submod_pattern = re.compile(
        r"^\|\s*(Cold-Start|Pilot-Anchored)\s*\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*"
        r"([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|$",
        flags=re.MULTILINE,
    )
    submod_rows = submod_pattern.findall(md)
    expected_submod_rows = 2 * len(sub["snr_grid"])
    if len(submod_rows) != expected_submod_rows:
        raise AssertionError(f"Expected {expected_submod_rows} submodularity rows in Markdown, found {len(submod_rows)}")
    rlabel_to_key = {"Cold-Start": "cold_start", "Pilot-Anchored": "pilot_anchored"}
    for rlabel, snr_s, c_s, cc_s, r4_s, r6_s, r8_s in submod_rows:
        entry = sub["regimes"][rlabel_to_key[rlabel]][f"snr_{int(snr_s)}"]
        assert f"{entry['curvature']['mean']:.4f}" == c_s
        assert f"{entry['cc_bound']['mean']:.4f}" == cc_s
        assert f"{entry['by_k']['k_04']['mean']:.5f}" == r4_s
        assert f"{entry['by_k']['k_06']['mean']:.5f}" == r6_s
        assert f"{entry['by_k']['k_08']['mean']:.5f}" == r8_s

    # Optionally verify rendered vector PDF figures when requested
    fig_dir = root / "results" / "figs"
    required_figs = (
        "fig1_budget_pareto.pdf",
        "fig2_adaptive_sampling_density.pdf",
        "fig3_rician_ablation.pdf",
        "fig4_submodularity_tightness.pdf",
    )
    checked_figures = 0
    if require_figures:
        for fig_name in required_figs:
            fp = fig_dir / fig_name
            if not fp.exists() or fp.stat().st_size == 0:
                raise AssertionError(f"Missing or empty figure: {fp}")
            checked_figures += 1

    return {
        "status": "PASS",
        "checked_pareto_rows": len(rows),
        "checked_snr_ablation_rows": len(snr_rows),
        "checked_tissue_ablation_rows": len(tissue_rows),
        "checked_submodularity_rows": len(submod_rows),
        "checked_figures": checked_figures,
        "cache_sha256": metrics["cache_sha256"],
    }
