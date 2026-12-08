"""Kadanoff block-spin coarse-graining error and finite-size metastable scaling analysis."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from .quench_sim import DEFAULT_SEED, QuenchEnsembleResult, simulate_quench_ensemble


@dataclass(frozen=True)
class CoarseGrainMetrics:
    """Comparison between block-averaged microscopic dynamics and naive continuum closure."""

    block_size: int
    cubic_closure_defect: float
    continuum_trajectory_rmse: float
    coarse_variance_ratio: float


def block_coarse_grain_2d(fields: np.ndarray, block_size: int) -> np.ndarray:
    """Spatial Kadanoff block-averaging of [B, L, L] lattice fields into [B, L/b, L/b]."""
    n_rep, side, _ = fields.shape
    if side % block_size != 0:
        raise ValueError(f"Lattice size {side} must be divisible by block_size {block_size}")
    new_side = side // block_size
    reshaped = fields.reshape(n_rep, new_side, block_size, new_side, block_size)
    return np.mean(reshaped, axis=(2, 4))


def integrate_continuum_ode(
    m0: np.ndarray,
    *,
    n_steps: int,
    dt: float,
    quench_depth: float,
    bias_field: float,
) -> np.ndarray:
    """Deterministic zero-dimensional mean-field Landau-Ginzburg ODE dM/dt = r M - M^3 + h."""
    m = m0.copy()
    traj = np.zeros((m0.size, n_steps), dtype=float)
    for step in range(n_steps):
        m = m + dt * (quench_depth * m - (m**3) + bias_field)
        traj[:, step] = m
    return traj


def evaluate_coarse_graining(
    ensemble: QuenchEnsembleResult,
    block_size: int = 4,
    bias_field: float = 0.08,
) -> CoarseGrainMetrics:
    """Measure non-commutativity closure defect <|overline(phi^3) - overline(phi)^3|> and ODE drift."""
    coarse_phi = block_coarse_grain_2d(ensemble.mid_fields, block_size=block_size)
    coarse_of_cube = block_coarse_grain_2d(ensemble.mid_fields**3, block_size=block_size)
    closure_defect = float(np.mean(np.abs(coarse_of_cube - (coarse_phi**3))))

    m0 = ensemble.magnetization_traces[:, 0]
    n_steps = ensemble.magnetization_traces.shape[1]
    ode_traj = integrate_continuum_ode(
        m0,
        n_steps=n_steps,
        dt=ensemble.dt,
        quench_depth=ensemble.quench_depth,
        bias_field=bias_field,
    )
    traj_rmse = float(np.sqrt(np.mean((ensemble.magnetization_traces - ode_traj) ** 2)))

    micro_var = float(np.var(ensemble.mid_fields))
    coarse_var = float(np.var(coarse_phi))
    var_ratio = coarse_var / max(micro_var, 1e-12)

    return CoarseGrainMetrics(
        block_size=int(block_size),
        cubic_closure_defect=closure_defect,
        continuum_trajectory_rmse=traj_rmse,
        coarse_variance_ratio=var_ratio,
    )


def run_quench_benchmark(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run finite-size scaling and spatial coarse-graining benchmark across lattice sizes and quenches."""
    # 1. Finite-size metastable survival sweep near barrier (L = 16, 24, 32)
    sizes = [16, 24, 32]
    fss_rows: dict[str, dict[str, float]] = {}
    ensembles_by_l: dict[int, QuenchEnsembleResult] = {}

    for idx, side in enumerate(sizes):
        ens = simulate_quench_ensemble(
            seed=int(seed) + 17 * idx,
            lattice_size=side,
            n_replicas=48,
            n_steps=160,
            dt=0.06,
            quench_depth=0.65,
            noise_temp=0.34,
            bias_field=0.11,
        )
        ensembles_by_l[side] = ens
        fss_rows[f"L{side}"] = {
            "lattice_size": side,
            "survived_fraction": round(ens.survived_fraction, 5),
            "median_passage_time": round(ens.median_passage_time, 5),
            "weibull_shape_k": round(ens.weibull_shape_k, 5),
        }

    # 2. Deep ordered quench contrast at L = 24 (strong barrier suppresses thermal escape)
    deep_ens = simulate_quench_ensemble(
        seed=int(seed) + 99,
        lattice_size=24,
        n_replicas=48,
        n_steps=160,
        dt=0.06,
        quench_depth=1.35,
        noise_temp=0.06,
        bias_field=0.11,
    )

    # 3. Block-scale coarse-graining sweep on L = 24 critical/shallow vs deep quench
    cg_b2 = evaluate_coarse_graining(ensembles_by_l[24], block_size=2, bias_field=0.11)
    cg_b4 = evaluate_coarse_graining(ensembles_by_l[24], block_size=4, bias_field=0.11)
    cg_b8 = evaluate_coarse_graining(ensembles_by_l[24], block_size=8, bias_field=0.11)
    cg_deep_b4 = evaluate_coarse_graining(deep_ens, block_size=4, bias_field=0.11)

    metrics = {
        "n_replicas": 48,
        "l16_median_lifetime": fss_rows["L16"]["median_passage_time"],
        "l24_median_lifetime": fss_rows["L24"]["median_passage_time"],
        "l32_median_lifetime": fss_rows["L32"]["median_passage_time"],
        "l24_weibull_k": fss_rows["L24"]["weibull_shape_k"],
        "shallow_survived_frac": fss_rows["L24"]["survived_fraction"],
        "deep_survived_frac": round(deep_ens.survived_fraction, 5),
        "deep_median_lifetime": round(deep_ens.median_passage_time, 5),
        "closure_defect_b2": round(cg_b2.cubic_closure_defect, 5),
        "closure_defect_b4": round(cg_b4.cubic_closure_defect, 5),
        "closure_defect_b8": round(cg_b8.cubic_closure_defect, 5),
        "closure_defect_deep_b4": round(cg_deep_b4.cubic_closure_defect, 5),
        "continuum_rmse_shallow": round(cg_b4.continuum_trajectory_rmse, 5),
        "continuum_rmse_deep": round(cg_deep_b4.continuum_trajectory_rmse, 5),
        "var_ratio_b4": round(cg_b4.coarse_variance_ratio, 5),
    }

    refutations = {
        "R1_deep_quench_prolongs_metastable_survival": bool(
            deep_ens.survived_fraction > ensembles_by_l[24].survived_fraction + 0.30
            and deep_ens.median_passage_time > ensembles_by_l[24].median_passage_time
        ),
        "R2_nucleation_hazard_exhibits_aging_weibull_gt_1": bool(
            ensembles_by_l[24].weibull_shape_k > 1.15
        ),
        "R3_subgrid_cubic_closure_error_grows_with_coarse_scale_and_criticality": bool(
            cg_b8.cubic_closure_defect > cg_b2.cubic_closure_defect
            and cg_b4.cubic_closure_defect > cg_deep_b4.cubic_closure_defect
            and cg_b4.continuum_trajectory_rmse > cg_deep_b4.continuum_trajectory_rmse
        ),
    }

    return {
        "project": "Quench",
        "division": "Division 16 — Condensed Matter Research",
        "status": "In Drafting",
        "seed": int(seed),
        "rng": "PCG64",
        "synthetic_only": True,
        "parameters": {
            "sizes": sizes,
            "n_replicas": 48,
            "n_steps": 160,
            "dt": 0.06,
            "block_scales": [2, 4, 8],
        },
        "metrics": metrics,
        "finite_size_scaling": fss_rows,
        "refutation_checks": refutations,
    }


CP2_LATTICE_SIZES: tuple[int, ...] = (16, 24, 32, 40)

CP2_QUENCH_REGIMES: tuple[dict[str, Any], ...] = (
    {"id": "R1_near_crit", "label": "Near-Critical High-Noise", "r": 0.50, "T": 0.42},
    {"id": "R2_shallow", "label": "Shallow Barrier", "r": 0.65, "T": 0.34},
    {"id": "R3_lower_trans", "label": "Lower Crossover Barrier", "r": 0.73, "T": 0.30},
    {"id": "R4_upper_trans", "label": "Upper Crossover Barrier", "r": 0.77, "T": 0.285},
    {"id": "R5_mod_deep", "label": "Moderately Deep Ordered", "r": 1.00, "T": 0.16},
    {"id": "R6_deep_ordered", "label": "Deep Ordered Low-Noise", "r": 1.35, "T": 0.06},
)


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    x_mean = float(np.mean(x))
    denom = float(np.sum((x - x_mean) ** 2))
    if denom < 1e-12:
        return 0.0
    return float(np.sum((x - x_mean) * (y - float(np.mean(y)))) / denom)


def run_cp2_phase_sweep(
    seed: int = DEFAULT_SEED,
    *,
    n_replicas: int = 32,
    n_steps: int = 140,
    dt: float = 0.06,
    bias_field: float = 0.11,
    coupling_kappa: float = 0.55,
    block_size: int = 4,
) -> dict[str, Any]:
    """Run deterministic 4x6 (L x quench-regime) CP2 phase-diagram sweep for Quench."""
    master_rng = np.random.default_rng(np.random.PCG64(int(seed)))
    if not isinstance(master_rng.bit_generator, np.random.PCG64):
        raise RuntimeError("Expected PCG64 bit generator.")

    n_sizes = len(CP2_LATTICE_SIZES)
    n_regimes = len(CP2_QUENCH_REGIMES)

    surv_mat = np.zeros((n_regimes, n_sizes), dtype=float)
    life_mat = np.zeros((n_regimes, n_sizes), dtype=float)
    weib_mat = np.zeros((n_regimes, n_sizes), dtype=float)
    clos_mat = np.zeros((n_regimes, n_sizes), dtype=float)
    rmse_mat = np.zeros((n_regimes, n_sizes), dtype=float)
    varr_mat = np.zeros((n_regimes, n_sizes), dtype=float)

    cells: dict[str, dict[str, Any]] = {}
    cell_list: list[dict[str, Any]] = []

    for r_idx, reg in enumerate(CP2_QUENCH_REGIMES):
        for s_idx, side in enumerate(CP2_LATTICE_SIZES):
            cell_seed = int(master_rng.integers(1, 2**31 - 1))
            ens = simulate_quench_ensemble(
                seed=cell_seed,
                lattice_size=side,
                n_replicas=n_replicas,
                n_steps=n_steps,
                dt=dt,
                quench_depth=float(reg["r"]),
                noise_temp=float(reg["T"]),
                bias_field=bias_field,
                coupling_kappa=coupling_kappa,
            )
            cg = evaluate_coarse_graining(ens, block_size=block_size, bias_field=bias_field)

            surv_val = round(ens.survived_fraction, 5)
            life_val = round(ens.median_passage_time, 5)
            weib_val = round(ens.weibull_shape_k, 5)
            clos_val = round(cg.cubic_closure_defect, 5)
            rmse_val = round(cg.continuum_trajectory_rmse, 5)
            varr_val = round(cg.coarse_variance_ratio, 5)

            surv_mat[r_idx, s_idx] = surv_val
            life_mat[r_idx, s_idx] = life_val
            weib_mat[r_idx, s_idx] = weib_val
            clos_mat[r_idx, s_idx] = clos_val
            rmse_mat[r_idx, s_idx] = rmse_val
            varr_mat[r_idx, s_idx] = varr_val

            cell_key = f"{reg['id']}_L{side}"
            rec = {
                "cell_key": cell_key,
                "regime_id": reg["id"],
                "regime_label": reg["label"],
                "quench_depth": round(float(reg["r"]), 4),
                "noise_temp": round(float(reg["T"]), 4),
                "lattice_size": int(side),
                "cell_seed": cell_seed,
                "survived_fraction": surv_val,
                "median_passage_time": life_val,
                "weibull_shape_k": weib_val,
                "closure_defect_b4": clos_val,
                "continuum_trajectory_rmse": rmse_val,
                "coarse_variance_ratio_b4": varr_val,
            }
            cells[cell_key] = rec
            cell_list.append(rec)

    sizes_arr = np.array(CP2_LATTICE_SIZES, dtype=float)
    regime_summaries: dict[str, dict[str, Any]] = {}
    for r_idx, reg in enumerate(CP2_QUENCH_REGIMES):
        slope_life = round(_ols_slope(sizes_arr, life_mat[r_idx, :]), 5)
        slope_clos = round(_ols_slope(sizes_arr, clos_mat[r_idx, :]), 5)
        regime_summaries[reg["id"]] = {
            "quench_depth": round(float(reg["r"]), 4),
            "noise_temp": round(float(reg["T"]), 4),
            "l16_median_lifetime": round(float(life_mat[r_idx, 0]), 5),
            "l40_median_lifetime": round(float(life_mat[r_idx, -1]), 5),
            "l24_survived_fraction": round(float(surv_mat[r_idx, 1]), 5),
            "l40_survived_fraction": round(float(surv_mat[r_idx, -1]), 5),
            "l24_weibull_k": round(float(weib_mat[r_idx, 1]), 5),
            "l24_closure_defect_b4": round(float(clos_mat[r_idx, 1]), 5),
            "l40_closure_defect_b4": round(float(clos_mat[r_idx, -1]), 5),
            "l24_continuum_rmse": round(float(rmse_mat[r_idx, 1]), 5),
            "l40_continuum_rmse": round(float(rmse_mat[r_idx, -1]), 5),
            "fss_lifetime_slope_per_l": slope_life,
            "fss_closure_slope_per_l": slope_clos,
            "mean_closure_defect_b4": round(float(np.mean(clos_mat[r_idx, :])), 5),
            "mean_continuum_rmse": round(float(np.mean(rmse_mat[r_idx, :])), 5),
        }

    active_weibull = weib_mat[surv_mat < 0.85]
    mean_active_k = round(float(np.mean(active_weibull)), 5) if active_weibull.size else 1.0

    headline = {
        "n_grid_cells": int(n_regimes * n_sizes),
        "n_regimes": int(n_regimes),
        "n_lattice_sizes": int(n_sizes),
        "n_replicas": int(n_replicas),
        "n_steps": int(n_steps),
        "horizon_time": round(float(n_steps) * float(dt), 4),
        "min_survived_fraction": round(float(np.min(surv_mat)), 5),
        "max_survived_fraction": round(float(np.max(surv_mat)), 5),
        "min_median_lifetime": round(float(np.min(life_mat)), 5),
        "max_median_lifetime": round(float(np.max(life_mat)), 5),
        "max_weibull_k": round(float(np.max(weib_mat)), 5),
        "mean_active_weibull_k": mean_active_k,
        "min_closure_defect_b4": round(float(np.min(clos_mat)), 5),
        "max_closure_defect_b4": round(float(np.max(clos_mat)), 5),
        "min_continuum_rmse": round(float(np.min(rmse_mat)), 5),
        "max_continuum_rmse": round(float(np.max(rmse_mat)), 5),
        "near_crit_fss_slope": regime_summaries["R1_near_crit"]["fss_lifetime_slope_per_l"],
        "shallow_fss_slope": regime_summaries["R2_shallow"]["fss_lifetime_slope_per_l"],
        "crossover_fss_slope": regime_summaries["R3_lower_trans"]["fss_lifetime_slope_per_l"],
    }

    return {
        "project": "Quench",
        "checkpoint": "CP2",
        "division": "Division 16 — Condensed Matter Research",
        "seed": int(seed),
        "rng": "PCG64",
        "synthetic_only": True,
        "parameters": {
            "lattice_sizes": list(CP2_LATTICE_SIZES),
            "regimes": [dict(r) for r in CP2_QUENCH_REGIMES],
            "n_replicas": int(n_replicas),
            "n_steps": int(n_steps),
            "dt": float(dt),
            "bias_field": float(bias_field),
            "coupling_kappa": float(coupling_kappa),
            "block_size": int(block_size),
        },
        "headline": headline,
        "matrices": {
            "axes": ["regime_index (6)", "lattice_size_index (4)"],
            "survived_fraction": surv_mat.tolist(),
            "median_passage_time": life_mat.tolist(),
            "weibull_shape_k": weib_mat.tolist(),
            "closure_defect_b4": clos_mat.tolist(),
            "continuum_trajectory_rmse": rmse_mat.tolist(),
            "coarse_variance_ratio_b4": varr_mat.tolist(),
        },
        "regime_summaries": regime_summaries,
        "cells": cells,
        "cell_records": cell_list,
    }

