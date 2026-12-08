"""Inverse timbral/formant parameter recovery walls under room misspecification and ERB binning."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.optimize import least_squares

from .acoustic_sim import (
    DEFAULT_SEED,
    RoomTimbreBatch,
    erb_filterbank_matrix,
    generate_room_timbre_batch,
    harmonic_source_envelope_db,
    room_transfer_gain_db,
)


@dataclass(frozen=True)
class SpectralWallMetrics:
    """CRLB and WLS timbral recovery metrics under assumed room T60 and ERB filterbank resolution."""

    true_t60_sec: float
    assumed_t60_sec: float
    n_erb_bands: int
    snr_db: float
    crlb_f2_khz: float
    fisher_cond_number: float
    f1_rmse_khz: float
    f2_rmse_khz: float
    tilt_rmse_db_oct: float
    coverage_90_tilt: float


def compute_erb_crlb(
    freqs_hz: np.ndarray,
    theta: np.ndarray,
    assumed_t60_sec: float,
    erb_mat: np.ndarray,
    noise_sigma_db: float,
) -> tuple[np.ndarray, float]:
    """Compute Fisher-CRLB stds and condition number after psychoacoustic ERB coarse-graining."""
    step = 1e-4
    room_assumed = room_transfer_gain_db(freqs_hz, assumed_t60_sec)
    jac_partial = np.zeros((freqs_hz.size, theta.size), dtype=float)
    for j in range(theta.size):
        d = np.zeros_like(theta)
        d[j] = step
        hi = harmonic_source_envelope_db(freqs_hz, theta + d) + room_assumed
        lo = harmonic_source_envelope_db(freqs_hz, theta - d) + room_assumed
        jac_partial[:, j] = (hi - lo) / (2.0 * step)

    # Linear projection through ERB filterbank plus 0.30 dB per-band auditory sensory JND noise
    auditory_jnd_db = 0.30
    jac_erb = erb_mat @ jac_partial
    cov_erb = (noise_sigma_db**2) * (erb_mat @ erb_mat.T) + (auditory_jnd_db**2) * np.eye(
        erb_mat.shape[0]
    )
    fisher = jac_erb.T @ np.linalg.solve(cov_erb, jac_erb) + 1e-12 * np.eye(theta.size)
    eigs = np.maximum(np.linalg.eigvalsh(fisher), 1e-15)
    cond = float(eigs[-1] / eigs[0])
    cov_theta = np.linalg.inv(fisher)
    stds = np.sqrt(np.maximum(np.diag(cov_theta), 1e-16))
    return stds, cond


def evaluate_spectral_wall_regime(
    batch: RoomTimbreBatch,
    *,
    assumed_t60_sec: float,
    n_erb_bands: int,
) -> SpectralWallMetrics:
    """Invert ERB-binned observations under an assumed room T60 transfer model."""
    erb_mat = erb_filterbank_matrix(batch.freqs_hz, n_bands=n_erb_bands)
    auditory_jnd_db = 0.30
    rng_jnd = np.random.default_rng(np.random.PCG64(int(batch.seed) + 1000 + int(n_erb_bands)))
    y_erb = (batch.noisy_partial_db @ erb_mat.T) + auditory_jnd_db * rng_jnd.standard_normal(
        (batch.theta_true.shape[0], n_erb_bands)
    )
    room_assumed = room_transfer_gain_db(batch.freqs_hz, assumed_t60_sec)
    noise_sigma_db = 8.686 * (10.0 ** (-float(batch.snr_db) / 20.0)) + 0.18
    cov_erb = (noise_sigma_db**2) * (erb_mat @ erb_mat.T) + (auditory_jnd_db**2) * np.eye(n_erb_bands)
    chol_inv = np.linalg.inv(np.linalg.cholesky(cov_erb))

    n_notes = batch.theta_true.shape[0]
    hats = np.zeros_like(batch.theta_true)
    stds_all = np.zeros_like(batch.theta_true)
    conds = np.zeros(n_notes, dtype=float)

    x0 = np.array([0.72, 1.95, 4.2], dtype=float)
    lo = np.array([0.25, 1.15, 0.5], dtype=float)
    hi = np.array([1.25, 3.20, 9.5], dtype=float)

    for i in range(n_notes):
        obs_i = y_erb[i]

        def _res(th: np.ndarray) -> np.ndarray:
            pred_partial = harmonic_source_envelope_db(batch.freqs_hz, th) + room_assumed
            return chol_inv @ (erb_mat @ pred_partial - obs_i)

        sol = least_squares(_res, x0=x0, bounds=(lo, hi), method="trf")
        hats[i] = sol.x
        stds_i, cond_i = compute_erb_crlb(
            batch.freqs_hz, hats[i], assumed_t60_sec, erb_mat, noise_sigma_db
        )
        stds_all[i] = stds_i
        conds[i] = cond_i

    err = hats - batch.theta_true
    z90 = 1.6448536
    cov90_tilt = float(np.mean(np.abs(err[:, 2]) <= z90 * stds_all[:, 2]))

    return SpectralWallMetrics(
        true_t60_sec=batch.true_t60_sec,
        assumed_t60_sec=float(assumed_t60_sec),
        n_erb_bands=int(n_erb_bands),
        snr_db=batch.snr_db,
        crlb_f2_khz=float(np.mean(stds_all[:, 1])),
        fisher_cond_number=float(np.mean(conds)),
        f1_rmse_khz=float(np.sqrt(np.mean(err[:, 0] ** 2))),
        f2_rmse_khz=float(np.sqrt(np.mean(err[:, 1] ** 2))),
        tilt_rmse_db_oct=float(np.sqrt(np.mean(err[:, 2] ** 2))),
        coverage_90_tilt=cov90_tilt,
    )


def run_cadence_benchmark(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Evaluate timbral recovery across matched vs misspecified room T60 and fine vs coarse ERB banks."""
    batch_reverb = generate_room_timbre_batch(
        seed=seed,
        n_notes=72,
        true_t60_sec=0.95,
        snr_db=28.0,
        n_erb_bands=32,
    )

    # 1. Matched room transfer + fine 32-band ERB
    matched_fine = evaluate_spectral_wall_regime(
        batch_reverb, assumed_t60_sec=0.95, n_erb_bands=32
    )
    # 2. Matched room transfer + coarse 6-band ERB psychoacoustic bottleneck
    matched_coarse = evaluate_spectral_wall_regime(
        batch_reverb, assumed_t60_sec=0.95, n_erb_bands=6
    )
    # 3. Anechoic room misspecification (assumed T60 = 0.0 s on reverberant T60 = 0.95 s room)
    misspec_fine = evaluate_spectral_wall_regime(
        batch_reverb, assumed_t60_sec=0.00, n_erb_bands=32
    )
    # 4. Compounded room misspecification + coarse 6-band ERB
    misspec_coarse = evaluate_spectral_wall_regime(
        batch_reverb, assumed_t60_sec=0.00, n_erb_bands=6
    )

    coarse_crlb_inflation = round(
        matched_coarse.crlb_f2_khz / max(matched_fine.crlb_f2_khz, 1e-12), 4
    )
    tilt_rmse_inflation = round(
        misspec_fine.tilt_rmse_db_oct / max(matched_fine.tilt_rmse_db_oct, 1e-12), 4
    )

    metrics = {
        "n_notes": 72,
        "n_partials": 44,
        "true_t60_sec": round(batch_reverb.true_t60_sec, 4),
        "rir_t60_measured_sec": round(batch_reverb.rir_t60_measured_sec, 4),
        "matched_fine_crlb_f2": round(matched_fine.crlb_f2_khz, 5),
        "matched_coarse_crlb_f2": round(matched_coarse.crlb_f2_khz, 5),
        "coarse_crlb_inflation": coarse_crlb_inflation,
        "matched_fine_cond": round(matched_fine.fisher_cond_number, 2),
        "matched_coarse_cond": round(matched_coarse.fisher_cond_number, 2),
        "matched_fine_f2_rmse": round(matched_fine.f2_rmse_khz, 5),
        "matched_coarse_f2_rmse": round(matched_coarse.f2_rmse_khz, 5),
        "matched_fine_tilt_rmse": round(matched_fine.tilt_rmse_db_oct, 5),
        "misspec_fine_tilt_rmse": round(misspec_fine.tilt_rmse_db_oct, 5),
        "misspec_coarse_f2_rmse": round(misspec_coarse.f2_rmse_khz, 5),
        "tilt_rmse_inflation": tilt_rmse_inflation,
        "matched_fine_cov90_tilt": round(matched_fine.coverage_90_tilt, 5),
        "misspec_fine_cov90_tilt": round(misspec_fine.coverage_90_tilt, 5),
    }

    refutations = {
        "R1_psychoacoustic_erb_coarse_graining_inflates_formant_crlb": bool(
            matched_coarse.crlb_f2_khz > 2.0 * matched_fine.crlb_f2_khz
            and matched_coarse.f2_rmse_khz > matched_fine.f2_rmse_khz
        ),
        "R2_room_misspecification_aliases_into_spectral_tilt": bool(
            misspec_fine.tilt_rmse_db_oct > 4.0 * matched_fine.tilt_rmse_db_oct
            and misspec_fine.coverage_90_tilt < 0.25
        ),
        "R3_compounded_room_and_erb_wall_degrades_formant_recovery": bool(
            misspec_coarse.f2_rmse_khz > matched_fine.f2_rmse_khz * 2.5
        ),
    }

    return {
        "project": "Cadence",
        "division": "Division 17 — Acoustics Research",
        "status": "In Drafting",
        "seed": int(seed),
        "rng": "PCG64",
        "synthetic_only": True,
        "parameters": {
            "n_notes": 72,
            "f0_hz": 110.0,
            "n_partials": 44,
            "true_t60_sec": 0.95,
            "erb_bands": [32, 6],
        },
        "metrics": metrics,
        "refutation_checks": refutations,
    }


def _source_envelope_and_jac(
    freqs_hz: np.ndarray,
    f_khz: np.ndarray,
    octaves: np.ndarray,
    th: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact source log-magnitude envelope and [n_partials, 3] analytic Jacobian."""
    f1, f2, tilt = float(th[0]), float(th[1]), float(th[2])
    bw1, bw2 = 0.16, 0.24
    diff1 = f_khz**2 - f1**2
    diff2 = f_khz**2 - f2**2
    d1 = diff1**2 + (bw1 * f_khz) ** 2 + 1e-6
    d2 = diff2**2 + (bw2 * f_khz) ** 2 + 1e-6
    env = -6.5 * np.log10(d1) - 5.5 * np.log10(d2) - tilt * octaves

    scale = 40.0 / np.log(10.0)
    jac = np.empty((freqs_hz.size, 3), dtype=float)
    jac[:, 0] = 0.65 * scale * f1 * diff1 / d1
    jac[:, 1] = 0.55 * scale * f2 * diff2 / d2
    jac[:, 2] = -octaves
    return env, jac


def _evaluate_erb_regime_fast(
    batch: RoomTimbreBatch,
    *,
    assumed_t60_sec: float,
    n_erb_bands: int,
) -> SpectralWallMetrics:
    """Fast WLS + CRLB evaluation using exact analytic Jacobian for CP2 multi-cell sweeps."""
    erb_mat = erb_filterbank_matrix(batch.freqs_hz, n_bands=n_erb_bands)
    auditory_jnd_db = 0.30
    rng_jnd = np.random.default_rng(np.random.PCG64(int(batch.seed) + 1000 + int(n_erb_bands)))
    y_erb = (batch.noisy_partial_db @ erb_mat.T) + auditory_jnd_db * rng_jnd.standard_normal(
        (batch.theta_true.shape[0], n_erb_bands)
    )
    room_assumed = room_transfer_gain_db(batch.freqs_hz, assumed_t60_sec)
    noise_sigma_db = 8.686 * (10.0 ** (-float(batch.snr_db) / 20.0)) + 0.18
    cov_erb = (noise_sigma_db**2) * (erb_mat @ erb_mat.T) + (auditory_jnd_db**2) * np.eye(n_erb_bands)
    chol_inv = np.linalg.inv(np.linalg.cholesky(cov_erb))
    proj_mat = chol_inv @ erb_mat

    f_khz = batch.freqs_hz / 1000.0
    octaves = np.log2(np.maximum(batch.freqs_hz / 220.0, 1e-3))

    n_notes = batch.theta_true.shape[0]
    hats = np.zeros_like(batch.theta_true)
    stds_all = np.zeros_like(batch.theta_true)
    conds = np.zeros(n_notes, dtype=float)

    x0 = np.array([0.72, 1.95, 4.2], dtype=float)
    lo = np.array([0.25, 1.15, 0.5], dtype=float)
    hi = np.array([1.25, 3.20, 9.5], dtype=float)

    for i in range(n_notes):
        obs_i = y_erb[i]
        rhs_i = chol_inv @ obs_i

        last_th: np.ndarray | None = None
        last_val: tuple[np.ndarray, np.ndarray] | None = None

        def _eval_both(th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nonlocal last_th, last_val
            if last_th is not None and np.array_equal(th, last_th) and last_val is not None:
                return last_val
            last_th = th.copy()
            last_val = _source_envelope_and_jac(batch.freqs_hz, f_khz, octaves, th)
            return last_val

        def _res(th: np.ndarray) -> np.ndarray:
            env, _ = _eval_both(th)
            return proj_mat @ (env + room_assumed) - rhs_i

        def _jac(th: np.ndarray) -> np.ndarray:
            _, jac_p = _eval_both(th)
            return proj_mat @ jac_p

        sol = least_squares(_res, x0=x0, jac=_jac, bounds=(lo, hi), method="trf", ftol=2e-5, xtol=2e-5)
        hats[i] = sol.x
        _, jac_hat = _source_envelope_and_jac(batch.freqs_hz, f_khz, octaves, hats[i])
        w_jac = proj_mat @ jac_hat
        fisher = (w_jac.T @ w_jac) + 1e-12 * np.eye(3)
        eigs = np.maximum(np.linalg.eigvalsh(fisher), 1e-15)
        conds[i] = float(eigs[-1] / eigs[0])
        cov_theta = np.linalg.inv(fisher)
        stds_all[i] = np.sqrt(np.maximum(np.diag(cov_theta), 1e-16))

    err = hats - batch.theta_true
    z90 = 1.6448536
    cov90_tilt = float(np.mean(np.abs(err[:, 2]) <= z90 * stds_all[:, 2]))

    return SpectralWallMetrics(
        true_t60_sec=batch.true_t60_sec,
        assumed_t60_sec=float(assumed_t60_sec),
        n_erb_bands=int(n_erb_bands),
        snr_db=batch.snr_db,
        crlb_f2_khz=float(np.mean(stds_all[:, 1])),
        fisher_cond_number=float(np.mean(conds)),
        f1_rmse_khz=float(np.sqrt(np.mean(err[:, 0] ** 2))),
        f2_rmse_khz=float(np.sqrt(np.mean(err[:, 1] ** 2))),
        tilt_rmse_db_oct=float(np.sqrt(np.mean(err[:, 2] ** 2))),
        coverage_90_tilt=cov90_tilt,
    )


def evaluate_direct_harmonic_regime(
    batch: RoomTimbreBatch,
    *,
    assumed_t60_sec: float,
) -> tuple[float, float]:
    """High-resolution unbinned 44-partial harmonic WLS inversion (no ERB coarse-graining)."""
    room_assumed = room_transfer_gain_db(batch.freqs_hz, assumed_t60_sec)
    noise_sigma_db = 8.686 * (10.0 ** (-float(batch.snr_db) / 20.0)) + 0.18
    inv_sigma = 1.0 / max(noise_sigma_db, 1e-6)
    f_khz = batch.freqs_hz / 1000.0
    octaves = np.log2(np.maximum(batch.freqs_hz / 220.0, 1e-3))

    n_notes = batch.theta_true.shape[0]
    hats = np.zeros_like(batch.theta_true)
    x0 = np.array([0.72, 1.95, 4.2], dtype=float)
    lo = np.array([0.25, 1.15, 0.5], dtype=float)
    hi = np.array([1.25, 3.20, 9.5], dtype=float)

    for i in range(n_notes):
        obs_i = batch.noisy_partial_db[i]
        last_th_d: np.ndarray | None = None
        last_val_d: tuple[np.ndarray, np.ndarray] | None = None

        def _eval_d(th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nonlocal last_th_d, last_val_d
            if last_th_d is not None and np.array_equal(th, last_th_d) and last_val_d is not None:
                return last_val_d
            last_th_d = th.copy()
            last_val_d = _source_envelope_and_jac(batch.freqs_hz, f_khz, octaves, th)
            return last_val_d

        def _res(th: np.ndarray) -> np.ndarray:
            env, _ = _eval_d(th)
            return (env + room_assumed - obs_i) * inv_sigma

        def _jac(th: np.ndarray) -> np.ndarray:
            _, jac_p = _eval_d(th)
            return jac_p * inv_sigma

        sol = least_squares(_res, x0=x0, jac=_jac, bounds=(lo, hi), method="trf", ftol=2e-5, xtol=2e-5)
        hats[i] = sol.x

    err = hats - batch.theta_true
    f2_rmse = float(np.sqrt(np.mean(err[:, 1] ** 2)))
    tilt_rmse = float(np.sqrt(np.mean(err[:, 2] ** 2)))
    return f2_rmse, tilt_rmse


def run_cadence_cp2_sweep(
    seed: int = DEFAULT_SEED,
    n_notes: int = 28,
) -> dict[str, Any]:
    """Deterministic CP2 2D sweep (true_t60_sec x snr_db) and multi-resolution ERB profile."""
    t60_grid = [0.05, 0.30, 0.65, 1.00, 1.40]
    snr_grid = [8.0, 16.0, 24.0, 32.0]
    erb_grid = [6, 12, 24, 44]
    ref_erb_bands = 32
    profile_snr_db = 24.0

    n_t = len(t60_grid)
    n_s = len(snr_grid)
    n_b = len(erb_grid)

    matched_f2_rmse = np.zeros((n_t, n_s), dtype=float)
    misspec_f2_rmse = np.zeros((n_t, n_s), dtype=float)
    matched_tilt_rmse = np.zeros((n_t, n_s), dtype=float)
    misspec_tilt_rmse = np.zeros((n_t, n_s), dtype=float)
    crlb_f2_mat = np.zeros((n_t, n_s), dtype=float)
    matched_cov90_tilt = np.zeros((n_t, n_s), dtype=float)
    misspec_cov90_tilt = np.zeros((n_t, n_s), dtype=float)

    for i_t, t60 in enumerate(t60_grid):
        for j_s, snr in enumerate(snr_grid):
            cell_seed = int(seed) + 100 * i_t + 17 * j_s
            batch = generate_room_timbre_batch(
                seed=cell_seed,
                n_notes=n_notes,
                true_t60_sec=t60,
                snr_db=snr,
                n_erb_bands=ref_erb_bands,
            )
            m_match = _evaluate_erb_regime_fast(
                batch, assumed_t60_sec=t60, n_erb_bands=ref_erb_bands
            )
            m_miss = _evaluate_erb_regime_fast(
                batch, assumed_t60_sec=0.0, n_erb_bands=ref_erb_bands
            )
            matched_f2_rmse[i_t, j_s] = round(m_match.f2_rmse_khz, 5)
            misspec_f2_rmse[i_t, j_s] = round(m_miss.f2_rmse_khz, 5)
            matched_tilt_rmse[i_t, j_s] = round(m_match.tilt_rmse_db_oct, 5)
            misspec_tilt_rmse[i_t, j_s] = round(m_miss.tilt_rmse_db_oct, 5)
            crlb_f2_mat[i_t, j_s] = round(m_match.crlb_f2_khz, 5)
            matched_cov90_tilt[i_t, j_s] = round(m_match.coverage_90_tilt, 5)
            misspec_cov90_tilt[i_t, j_s] = round(m_miss.coverage_90_tilt, 5)

    fb_matched_crlb_f2 = np.zeros((n_b, n_t), dtype=float)
    fb_matched_f2_rmse = np.zeros((n_b, n_t), dtype=float)
    fb_misspec_f2_rmse = np.zeros((n_b, n_t), dtype=float)
    fb_misspec_tilt_rmse = np.zeros((n_b, n_t), dtype=float)
    fb_fisher_cond = np.zeros((n_b, n_t), dtype=float)
    direct_matched_f2_rmse = np.zeros(n_t, dtype=float)
    direct_misspec_f2_rmse = np.zeros(n_t, dtype=float)
    direct_misspec_tilt_rmse = np.zeros(n_t, dtype=float)

    for i_t, t60 in enumerate(t60_grid):
        prof_seed = int(seed) + 500 + 31 * i_t
        batch_prof = generate_room_timbre_batch(
            seed=prof_seed,
            n_notes=n_notes,
            true_t60_sec=t60,
            snr_db=profile_snr_db,
            n_erb_bands=44,
        )
        d_match_f2, _ = evaluate_direct_harmonic_regime(batch_prof, assumed_t60_sec=t60)
        d_miss_f2, d_miss_tilt = evaluate_direct_harmonic_regime(batch_prof, assumed_t60_sec=0.0)
        direct_matched_f2_rmse[i_t] = round(d_match_f2, 5)
        direct_misspec_f2_rmse[i_t] = round(d_miss_f2, 5)
        direct_misspec_tilt_rmse[i_t] = round(d_miss_tilt, 5)

        for k_b, nb in enumerate(erb_grid):
            fb_match = _evaluate_erb_regime_fast(
                batch_prof, assumed_t60_sec=t60, n_erb_bands=nb
            )
            fb_miss = _evaluate_erb_regime_fast(
                batch_prof, assumed_t60_sec=0.0, n_erb_bands=nb
            )
            fb_matched_crlb_f2[k_b, i_t] = round(fb_match.crlb_f2_khz, 5)
            fb_matched_f2_rmse[k_b, i_t] = round(fb_match.f2_rmse_khz, 5)
            fb_misspec_f2_rmse[k_b, i_t] = round(fb_miss.f2_rmse_khz, 5)
            fb_misspec_tilt_rmse[k_b, i_t] = round(fb_miss.tilt_rmse_db_oct, 5)
            fb_fisher_cond[k_b, i_t] = round(fb_match.fisher_cond_number, 2)

    # Index 3 corresponds to true_t60_sec = 1.00 s; index 0 -> 0.05 s; index 4 -> 1.40 s
    headline = {
        "n_grid_cells": int(n_t * n_s),
        "n_notes_per_cell": int(n_notes),
        "min_misspec_tilt_rmse": round(float(np.min(misspec_tilt_rmse)), 5),
        "max_misspec_tilt_rmse": round(float(np.max(misspec_tilt_rmse)), 5),
        "min_matched_tilt_rmse": round(float(np.min(matched_tilt_rmse)), 5),
        "max_matched_tilt_rmse": round(float(np.max(matched_tilt_rmse)), 5),
        "dry_lo_snr_misspec_cov90": round(float(misspec_cov90_tilt[0, 0]), 5),
        "wet_hi_snr_misspec_cov90": round(float(misspec_cov90_tilt[-1, -1]), 5),
        "mean_matched_cov90_tilt": round(float(np.mean(matched_cov90_tilt)), 5),
        "wet_lo_snr_misspec_f2_rmse": round(float(misspec_f2_rmse[-1, 0]), 5),
        "dry_hi_snr_matched_f2_rmse": round(float(matched_f2_rmse[0, -1]), 5),
        "erb6_t100_matched_f2_rmse": round(float(fb_matched_f2_rmse[0, 3]), 5),
        "erb12_t100_matched_f2_rmse": round(float(fb_matched_f2_rmse[1, 3]), 5),
        "erb24_t100_matched_f2_rmse": round(float(fb_matched_f2_rmse[2, 3]), 5),
        "erb44_t100_matched_f2_rmse": round(float(fb_matched_f2_rmse[3, 3]), 5),
        "direct_t100_matched_f2_rmse": round(float(direct_matched_f2_rmse[3]), 5),
        "erb6_t100_misspec_f2_rmse": round(float(fb_misspec_f2_rmse[0, 3]), 5),
        "erb44_t100_misspec_f2_rmse": round(float(fb_misspec_f2_rmse[3, 3]), 5),
        "direct_t100_misspec_f2_rmse": round(float(direct_misspec_f2_rmse[3]), 5),
        "erb6_t100_crlb_f2": round(float(fb_matched_crlb_f2[0, 3]), 5),
        "erb44_t100_crlb_f2": round(float(fb_matched_crlb_f2[3, 3]), 5),
    }

    return {
        "project": "Cadence",
        "checkpoint": "CP2",
        "seed": int(seed),
        "rng": "PCG64",
        "synthetic_only": True,
        "axes": {
            "true_t60_sec": t60_grid,
            "snr_db": snr_grid,
            "n_erb_bands": erb_grid,
            "grid_ref_erb_bands": ref_erb_bands,
            "profile_snr_db": profile_snr_db,
        },
        "matrices": {
            "matched_f2_rmse_khz": matched_f2_rmse.tolist(),
            "misspec_f2_rmse_khz": misspec_f2_rmse.tolist(),
            "matched_tilt_rmse_db_oct": matched_tilt_rmse.tolist(),
            "misspec_tilt_rmse_db_oct": misspec_tilt_rmse.tolist(),
            "crlb_f2_khz": crlb_f2_mat.tolist(),
            "matched_cov90_tilt": matched_cov90_tilt.tolist(),
            "misspec_cov90_tilt": misspec_cov90_tilt.tolist(),
        },
        "filterbank_profiles": {
            "matched_crlb_f2_khz": fb_matched_crlb_f2.tolist(),
            "matched_f2_rmse_khz": fb_matched_f2_rmse.tolist(),
            "misspec_f2_rmse_khz": fb_misspec_f2_rmse.tolist(),
            "misspec_tilt_rmse_db_oct": fb_misspec_tilt_rmse.tolist(),
            "matched_fisher_cond": fb_fisher_cond.tolist(),
            "direct_harmonic_matched_f2_rmse_khz": direct_matched_f2_rmse.tolist(),
            "direct_harmonic_misspec_f2_rmse_khz": direct_misspec_f2_rmse.tolist(),
            "direct_harmonic_misspec_tilt_rmse_db_oct": direct_misspec_tilt_rmse.tolist(),
        },
        "headline": headline,
    }
