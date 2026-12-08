"""Fisher-CRLB conditioning and inverse source-localization identifiability walls."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from .neural_sim import (
    DEFAULT_SEED,
    NeuralForwardObservation,
    generate_coupled_neural_observations,
    hemodynamic_hrf_kernel,
)


@dataclass(frozen=True)
class InverseWallMetrics:
    """Summary of forward conditioning, Fisher-CRLB bounds, and inverse recovery error."""

    spectral_decay: float
    snr_db: float
    effective_rank: float
    fisher_condition_number: float
    relative_crlb_rms: float
    inverse_relative_rmse: float
    nullspace_leakage_fraction: float
    bold_highfreq_attenuation_db: float
    identifiable: bool


def compute_effective_rank(matrix: np.ndarray) -> float:
    """Roy-Vetterli spectral entropy effective rank exp(H(p)) of singular values."""
    svals = np.linalg.svd(matrix, compute_uv=False)
    pos = svals[svals > 1e-15]
    if pos.size == 0:
        return 0.0
    probs = pos / np.sum(pos)
    entropy = -float(np.sum(probs * np.log(probs)))
    return float(np.exp(entropy))


def solve_tikhonov_inverse(
    lead_field: np.ndarray,
    eeg_noisy: np.ndarray,
    noise_std: float,
    source_prior_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-norm Wiener/Tikhonov inverse estimator and resolution matrix R = W L."""
    n_sources = lead_field.shape[1]
    reg_lambda = (float(noise_std) / max(float(source_prior_std), 1e-8)) ** 2
    gram = lead_field.T @ lead_field + reg_lambda * np.eye(n_sources)
    inv_op = np.linalg.solve(gram, lead_field.T)
    estimated_sources = inv_op @ eeg_noisy
    resolution_matrix = inv_op @ lead_field
    return estimated_sources, resolution_matrix


def compute_fisher_crlb_metrics(
    obs: NeuralForwardObservation,
    *,
    collapse_rel_crlb_threshold: float = 0.50,
) -> InverseWallMetrics:
    """Compute Fisher-CRLB conditioning, inverse localization error, and hemodynamic attenuation."""
    lead = obs.lead_field
    true_src = obs.excitatory_rates_hz
    src_rms = float(np.sqrt(np.mean(true_src**2)))
    src_std = float(np.std(true_src))

    # Per-frame Gaussian Fisher Information I = (1 / sigma^2) L^T L
    sigma2 = max(obs.noise_std_eeg**2, 1e-16)
    fisher = (lead.T @ lead) / sigma2
    eigvals = np.linalg.eigvalsh(fisher)
    eigvals_clipped = np.maximum(eigvals, 1e-18)
    cond_num = float(eigvals_clipped[-1] / eigvals_clipped[0])

    # Unbiased instantaneous CRLB variance trace(I^{-1}) / P normalized by source RMS
    crlb_per_source_var = float(np.mean(1.0 / eigvals_clipped))
    rel_crlb_rms = float(np.sqrt(crlb_per_source_var) / max(src_rms, 1e-8))

    est_src, res_mat = solve_tikhonov_inverse(
        lead_field=lead,
        eeg_noisy=obs.eeg_noisy,
        noise_std=obs.noise_std_eeg,
        source_prior_std=src_std,
    )
    inv_rel_rmse = float(
        np.sqrt(np.mean((est_src - true_src) ** 2)) / max(src_rms, 1e-8)
    )

    # Resolution matrix leakage: fraction of energy lost or aliased off-diagonal ||I - R||_F^2 / P
    ident_diff = np.eye(lead.shape[1]) - res_mat
    leakage = float(np.sum(ident_diff**2) / float(lead.shape[1]))

    # Temporal coarse-graining attenuation of HRF at gamma/beta band (2.5 Hz vs DC)
    hrf = hemodynamic_hrf_kernel(dt_sec=obs.dt_sec, duration_sec=12.0)
    freq_resp = np.abs(np.fft.rfft(hrf, n=512))
    freqs = np.fft.rfftfreq(512, d=obs.dt_sec)
    dc_gain = max(float(freq_resp[0]), 1e-12)
    idx_fast = int(np.argmin(np.abs(freqs - 1.5)))
    fast_gain = max(float(freq_resp[idx_fast]), 1e-12)
    bold_atten_db = float(20.0 * np.log10(dc_gain / fast_gain))

    eff_rank = compute_effective_rank(lead)
    identifiable = bool(rel_crlb_rms < collapse_rel_crlb_threshold and inv_rel_rmse < 0.45)

    return InverseWallMetrics(
        spectral_decay=obs.spectral_decay,
        snr_db=obs.snr_db,
        effective_rank=eff_rank,
        fisher_condition_number=cond_num,
        relative_crlb_rms=rel_crlb_rms,
        inverse_relative_rmse=inv_rel_rmse,
        nullspace_leakage_fraction=leakage,
        bold_highfreq_attenuation_db=bold_atten_db,
        identifiable=identifiable,
    )


def evaluate_identifiability_wall(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run deterministic grid over lead-field rank decay and SNR to map the inverse wall."""
    decays = [0.08, 0.25, 0.48, 0.72]
    snrs_db = [35.0, 25.0, 15.0, 8.0]

    grid_rows: list[dict[str, Any]] = []
    for d_idx, decay in enumerate(decays):
        for s_idx, snr_db in enumerate(snrs_db):
            cell_seed = int(seed) + 100 * d_idx + 10 * s_idx
            obs = generate_coupled_neural_observations(
                seed=cell_seed,
                spectral_decay=decay,
                snr_db=snr_db,
            )
            m = compute_fisher_crlb_metrics(obs)
            grid_rows.append(
                {
                    "spectral_decay": round(m.spectral_decay, 4),
                    "snr_db": round(m.snr_db, 2),
                    "effective_rank": round(m.effective_rank, 4),
                    "fisher_condition_number": round(m.fisher_condition_number, 4),
                    "relative_crlb_rms": round(m.relative_crlb_rms, 6),
                    "inverse_relative_rmse": round(m.inverse_relative_rmse, 6),
                    "nullspace_leakage_fraction": round(m.nullspace_leakage_fraction, 6),
                    "bold_highfreq_attenuation_db": round(m.bold_highfreq_attenuation_db, 4),
                    "identifiable": m.identifiable,
                }
            )

    well_cond = next(
        r for r in grid_rows if r["spectral_decay"] == 0.08 and r["snr_db"] == 35.0
    )
    mid_cond = next(
        r for r in grid_rows if r["spectral_decay"] == 0.25 and r["snr_db"] == 25.0
    )
    ill_high_snr = next(
        r for r in grid_rows if r["spectral_decay"] == 0.72 and r["snr_db"] == 35.0
    )
    wall_regime = next(
        r for r in grid_rows if r["spectral_decay"] == 0.72 and r["snr_db"] == 8.0
    )

    identifiable_count = sum(1 for r in grid_rows if r["identifiable"])
    collapsed_count = len(grid_rows) - identifiable_count
    cond_inflation_ratio = round(
        wall_regime["fisher_condition_number"] / max(well_cond["fisher_condition_number"], 1e-12),
        2,
    )

    metrics = {
        "n_sources": 12,
        "n_sensors": 24,
        "n_grid_cells": len(grid_rows),
        "identifiable_cells": identifiable_count,
        "collapsed_cells": collapsed_count,
        "well_eff_rank": well_cond["effective_rank"],
        "wall_eff_rank": wall_regime["effective_rank"],
        "well_cond_number": well_cond["fisher_condition_number"],
        "wall_cond_number": wall_regime["fisher_condition_number"],
        "cond_inflation_ratio": cond_inflation_ratio,
        "well_rel_crlb": well_cond["relative_crlb_rms"],
        "mid_rel_crlb": mid_cond["relative_crlb_rms"],
        "ill_high_snr_rel_crlb": ill_high_snr["relative_crlb_rms"],
        "wall_rel_crlb": wall_regime["relative_crlb_rms"],
        "well_inv_rmse": well_cond["inverse_relative_rmse"],
        "mid_inv_rmse": mid_cond["inverse_relative_rmse"],
        "wall_inv_rmse": wall_regime["inverse_relative_rmse"],
        "well_leakage": well_cond["nullspace_leakage_fraction"],
        "wall_leakage": wall_regime["nullspace_leakage_fraction"],
        "bold_highfreq_atten_db": well_cond["bold_highfreq_attenuation_db"],
    }

    refutations = {
        "R1_rank_degradation_collapses_crlb": bool(
            wall_regime["relative_crlb_rms"] > 10.0 * well_cond["relative_crlb_rms"]
            and wall_regime["relative_crlb_rms"] > 0.50
        ),
        "R2_tikhonov_leakage_exceeds_half_in_wall": bool(
            wall_regime["nullspace_leakage_fraction"] > 0.50
            and well_cond["nullspace_leakage_fraction"] < 0.05
        ),
        "R3_hemodynamic_filter_attenuates_fast_modes": bool(
            well_cond["bold_highfreq_attenuation_db"] > 20.0
        ),
    }

    return {
        "project": "Synapse",
        "division": "Division 14 — Neuroscience Research",
        "status": "In Drafting",
        "seed": int(seed),
        "rng": "PCG64",
        "synthetic_only": True,
        "parameters": {
            "spectral_decays": decays,
            "snrs_db": snrs_db,
            "n_sources": 12,
            "n_sensors": 24,
            "n_steps": 320,
            "dt_sec": 0.05,
            "collapse_rel_crlb_threshold": 0.50,
        },
        "metrics": metrics,
        "grid": grid_rows,
        "refutation_checks": refutations,
    }


def run_cp2_phase_sweep(seed: int = DEFAULT_SEED, n_trials: int = 6) -> dict[str, Any]:
    """Run CP2 2D phase-diagram sweep (rank decay x SNR and sensor density x SNR)."""
    master_rng = np.random.default_rng(np.random.PCG64(int(seed)))
    if not isinstance(master_rng.bit_generator, np.random.PCG64):
        raise RuntimeError("Expected PCG64 bit generator for CP2 sweep.")

    n_sources = 12
    base_sensors = 24
    spectral_decays = [0.06, 0.18, 0.32, 0.50, 0.72]
    snrs_db = [5.0, 10.0, 15.0, 20.0, 28.0, 35.0]
    sensor_counts = [8, 12, 16, 24, 36]
    fixed_sensor_decay = 0.22

    n_d = len(spectral_decays)
    n_s = len(snrs_db)

    eff_rank_mat = np.zeros((n_d, n_s), dtype=float)
    cond_mat = np.zeros((n_d, n_s), dtype=float)
    log10_cond_mat = np.zeros((n_d, n_s), dtype=float)
    rel_crlb_mat = np.zeros((n_d, n_s), dtype=float)
    log10_crlb_mat = np.zeros((n_d, n_s), dtype=float)
    inv_rmse_mat = np.zeros((n_d, n_s), dtype=float)
    leakage_mat = np.zeros((n_d, n_s), dtype=float)
    collapse_frac_mat = np.zeros((n_d, n_s), dtype=float)

    cells: list[dict[str, Any]] = []
    for i, decay in enumerate(spectral_decays):
        for j, snr_db in enumerate(snrs_db):
            trial_seeds = master_rng.integers(10_000, 9_000_000, size=n_trials)
            trial_metrics = [
                compute_fisher_crlb_metrics(
                    generate_coupled_neural_observations(
                        seed=int(ts),
                        n_sources=n_sources,
                        n_sensors=base_sensors,
                        spectral_decay=decay,
                        snr_db=snr_db,
                    )
                )
                for ts in trial_seeds
            ]
            erank = float(np.mean([m.effective_rank for m in trial_metrics]))
            cond = float(np.mean([m.fisher_condition_number for m in trial_metrics]))
            rcrlb = float(np.mean([m.relative_crlb_rms for m in trial_metrics]))
            rrmse = float(np.mean([m.inverse_relative_rmse for m in trial_metrics]))
            leak = float(np.mean([m.nullspace_leakage_fraction for m in trial_metrics]))
            cfrac = float(np.mean([0.0 if m.identifiable else 1.0 for m in trial_metrics]))

            eff_rank_mat[i, j] = round(erank, 5)
            cond_mat[i, j] = round(cond, 4)
            log10_cond_mat[i, j] = round(float(np.log10(max(cond, 1e-12))), 5)
            rel_crlb_mat[i, j] = round(rcrlb, 6)
            log10_crlb_mat[i, j] = round(float(np.log10(max(rcrlb, 1e-12))), 5)
            inv_rmse_mat[i, j] = round(rrmse, 6)
            leakage_mat[i, j] = round(leak, 6)
            collapse_frac_mat[i, j] = round(cfrac, 5)

            cells.append(
                {
                    "spectral_decay": round(decay, 4),
                    "snr_db": round(snr_db, 2),
                    "n_sensors": base_sensors,
                    "effective_rank": eff_rank_mat[i, j],
                    "fisher_condition_number": cond_mat[i, j],
                    "log10_fisher_cond": log10_cond_mat[i, j],
                    "relative_crlb_rms": rel_crlb_mat[i, j],
                    "log10_rel_crlb": log10_crlb_mat[i, j],
                    "inverse_relative_rmse": inv_rmse_mat[i, j],
                    "nullspace_leakage_fraction": leakage_mat[i, j],
                    "collapse_fraction": collapse_frac_mat[i, j],
                }
            )

    n_m = len(sensor_counts)
    sensor_rmse_mat = np.zeros((n_m, n_s), dtype=float)
    sensor_leak_mat = np.zeros((n_m, n_s), dtype=float)
    sensor_erank_mat = np.zeros((n_m, n_s), dtype=float)
    sensor_collapse_mat = np.zeros((n_m, n_s), dtype=float)
    sensor_cells: list[dict[str, Any]] = []

    for m_idx, m_sens in enumerate(sensor_counts):
        for j, snr_db in enumerate(snrs_db):
            trial_seeds = master_rng.integers(10_000, 9_000_000, size=n_trials)
            trial_metrics = [
                compute_fisher_crlb_metrics(
                    generate_coupled_neural_observations(
                        seed=int(ts),
                        n_sources=n_sources,
                        n_sensors=m_sens,
                        spectral_decay=fixed_sensor_decay,
                        snr_db=snr_db,
                    )
                )
                for ts in trial_seeds
            ]
            erank = float(np.mean([m.effective_rank for m in trial_metrics]))
            rrmse = float(np.mean([m.inverse_relative_rmse for m in trial_metrics]))
            leak = float(np.mean([m.nullspace_leakage_fraction for m in trial_metrics]))
            cfrac = float(np.mean([0.0 if m.identifiable else 1.0 for m in trial_metrics]))

            sensor_erank_mat[m_idx, j] = round(erank, 5)
            sensor_rmse_mat[m_idx, j] = round(rrmse, 6)
            sensor_leak_mat[m_idx, j] = round(leak, 6)
            sensor_collapse_mat[m_idx, j] = round(cfrac, 5)
            sensor_cells.append(
                {
                    "n_sensors": int(m_sens),
                    "snr_db": round(snr_db, 2),
                    "spectral_decay": fixed_sensor_decay,
                    "structural_nullity": max(0, n_sources - int(m_sens)),
                    "effective_rank": sensor_erank_mat[m_idx, j],
                    "inverse_relative_rmse": sensor_rmse_mat[m_idx, j],
                    "nullspace_leakage_fraction": sensor_leak_mat[m_idx, j],
                    "collapse_fraction": sensor_collapse_mat[m_idx, j],
                }
            )

    collapsed_phase_cells = int(np.sum(collapse_frac_mat >= 0.5))
    identifiable_phase_cells = int(n_d * n_s - collapsed_phase_cells)
    overall_collapse_fraction = round(float(np.mean(collapse_frac_mat)), 5)

    headline = {
        "n_phase_cells": int(n_d * n_s),
        "n_sensor_cells": int(n_m * n_s),
        "n_trials_per_cell": int(n_trials),
        "identifiable_phase_cells": identifiable_phase_cells,
        "collapsed_phase_cells": collapsed_phase_cells,
        "overall_collapse_fraction": overall_collapse_fraction,
        "erank_gamma06": eff_rank_mat[0, -1],
        "erank_gamma32": eff_rank_mat[2, -1],
        "erank_gamma72": eff_rank_mat[4, -1],
        "crlb_gamma06_snr35": rel_crlb_mat[0, 5],
        "crlb_gamma06_snr05": rel_crlb_mat[0, 0],
        "crlb_gamma32_snr20": rel_crlb_mat[2, 3],
        "crlb_gamma72_snr35": rel_crlb_mat[4, 5],
        "crlb_gamma72_snr05": rel_crlb_mat[4, 0],
        "erank_m08": sensor_erank_mat[0, 5],
        "rmse_m08_snr10": sensor_rmse_mat[0, 1],
        "rmse_m08_snr35": sensor_rmse_mat[0, 5],
        "leak_m08_snr10": sensor_leak_mat[0, 1],
        "leak_m08_snr35": sensor_leak_mat[0, 5],
        "erank_m12": sensor_erank_mat[1, 5],
        "rmse_m12_snr10": sensor_rmse_mat[1, 1],
        "rmse_m12_snr35": sensor_rmse_mat[1, 5],
        "leak_m12_snr10": sensor_leak_mat[1, 1],
        "leak_m12_snr35": sensor_leak_mat[1, 5],
        "erank_m16": sensor_erank_mat[2, 5],
        "rmse_m16_snr10": sensor_rmse_mat[2, 1],
        "rmse_m16_snr20": sensor_rmse_mat[2, 3],
        "rmse_m16_snr35": sensor_rmse_mat[2, 5],
        "leak_m16_snr10": sensor_leak_mat[2, 1],
        "leak_m16_snr20": sensor_leak_mat[2, 3],
        "leak_m16_snr35": sensor_leak_mat[2, 5],
        "erank_m24": sensor_erank_mat[3, 5],
        "rmse_m24_snr10": sensor_rmse_mat[3, 1],
        "rmse_m24_snr35": sensor_rmse_mat[3, 5],
        "leak_m24_snr10": sensor_leak_mat[3, 1],
        "leak_m24_snr35": sensor_leak_mat[3, 5],
        "erank_m36": sensor_erank_mat[4, 5],
        "rmse_m36_snr10": sensor_rmse_mat[4, 1],
        "rmse_m36_snr35": sensor_rmse_mat[4, 5],
        "leak_m36_snr10": sensor_leak_mat[4, 1],
        "leak_m36_snr35": sensor_leak_mat[4, 5],
    }

    return {
        "project": "Synapse",
        "checkpoint": "CP2",
        "seed": int(seed),
        "rng": "PCG64",
        "synthetic_only": True,
        "axes": {
            "spectral_decays": spectral_decays,
            "snrs_db": snrs_db,
            "sensor_counts": sensor_counts,
            "fixed_sensor_decay": fixed_sensor_decay,
            "n_sources": n_sources,
            "base_sensors": base_sensors,
        },
        "headline": headline,
        "matrices": {
            "effective_rank": eff_rank_mat.tolist(),
            "fisher_condition_number": cond_mat.tolist(),
            "log10_fisher_cond": log10_cond_mat.tolist(),
            "relative_crlb_rms": rel_crlb_mat.tolist(),
            "log10_rel_crlb": log10_crlb_mat.tolist(),
            "inverse_relative_rmse": inv_rmse_mat.tolist(),
            "nullspace_leakage_fraction": leakage_mat.tolist(),
            "collapse_fraction": collapse_frac_mat.tolist(),
            "sensor_effective_rank": sensor_erank_mat.tolist(),
            "sensor_inverse_relative_rmse": sensor_rmse_mat.tolist(),
            "sensor_nullspace_leakage": sensor_leak_mat.tolist(),
            "sensor_collapse_fraction": sensor_collapse_mat.tolist(),
        },
        "cells": cells,
        "sensor_cells": sensor_cells,
    }

