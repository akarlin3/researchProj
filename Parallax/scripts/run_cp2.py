#!/usr/bin/env python3
"""Run deterministic CP2 2D phase-diagram sweep for Parallax (`seed=42`, `PCG64`).

Sweeps fractional astrometric/photometric `snr_scale in [0.5, 1.0, 1.6, 2.4, 3.6]` x
extinction/companion forward-model misspecification `misspec_eps in [0.00, 0.07, 0.14, 0.21, 0.28, 0.35]`
(5 x 6 = 30 cells, n_targets=48 per cell) and writes `results/cp2_sweep.json`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parallax.obs_sim import (  # noqa: E402
    DEFAULT_SEED,
    StellarObservationBatch,
    forward_observables,
    generate_astrophysical_batch,
)

SNR_GRID: tuple[float, ...] = (0.5, 1.0, 1.6, 2.4, 3.6)
EPS_GRID: tuple[float, ...] = (0.00, 0.07, 0.14, 0.21, 0.28, 0.35)
N_TARGETS_CELL: int = 48
_STEP: float = 1e-5
_STEP_OFFSETS: np.ndarray = np.vstack([_STEP * np.eye(4), -_STEP * np.eye(4)])
_BOUNDS_LO: np.ndarray = np.array([0.08, -2.0, 3.1, 0.0], dtype=float)
_BOUNDS_HI: np.ndarray = np.array([25.0, 12.0, 11.8, 5.8], dtype=float)
_Z90: float = float(norm.ppf(0.95))


def compute_payload_sha256(payload: dict[str, Any]) -> str:
    core = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _batch_jacobians(thetas: np.ndarray) -> np.ndarray:
    """Vectorized central-difference Jacobians (N, 7, 4) for assumed R_V = 3.1 forward model."""
    n = thetas.shape[0]
    probes = (thetas[:, None, :] + _STEP_OFFSETS[None, :, :]).reshape(8 * n, 4)
    vals = forward_observables(probes, r_v=3.1, misspec_eps=0.0).reshape(n, 8, 7)
    jac_t = (vals[:, :4, :] - vals[:, 4:, :]) / (2.0 * _STEP)
    return np.transpose(jac_t, (0, 2, 1))


def _fit_wls_polish(y_obs: np.ndarray, inv_sigma: np.ndarray, x_init: np.ndarray) -> np.ndarray:
    """Bounded trust-region reflective WLS polish for boundary-active targets."""
    x0 = np.clip(x_init, _BOUNDS_LO + 1e-8, _BOUNDS_HI - 1e-8)

    def _resid(th: np.ndarray) -> np.ndarray:
        return (forward_observables(th, r_v=3.1, misspec_eps=0.0) - y_obs) * inv_sigma

    def _jac(th: np.ndarray) -> np.ndarray:
        vals = forward_observables(th[None, :] + _STEP_OFFSETS, r_v=3.1, misspec_eps=0.0)
        dmu = ((vals[:4] - vals[4:]) / (2.0 * _STEP)).T
        return dmu * inv_sigma[:, None]

    sol = least_squares(
        _resid,
        x0=x0,
        jac=_jac,
        bounds=(_BOUNDS_LO, _BOUNDS_HI),
        method="trf",
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-7,
    )
    return sol.x


def _fit_wls_batch(obs_noisy: np.ndarray, obs_sigma: np.ndarray) -> np.ndarray:
    """Vectorized projected Levenberg-Marquardt batch solver with TRF polish on active bounds."""
    n = obs_noisy.shape[0]
    inv_sigma = 1.0 / np.maximum(obs_sigma, 1e-12)
    th = np.column_stack(
        [
            np.clip(obs_noisy[:, 0], 0.2, 20.0),
            np.full(n, 4.5),
            np.full(n, 5.8),
            np.full(n, 1.0),
        ]
    )
    lam = np.full(n, 1e-3, dtype=float)
    eye4 = np.eye(4, dtype=float)[None, :, :]

    for _ in range(18):
        pred = forward_observables(th, r_v=3.1, misspec_eps=0.0)
        res = (pred - obs_noisy) * inv_sigma
        cost = 0.5 * np.sum(res**2, axis=1)
        jac_w = _batch_jacobians(th) * inv_sigma[:, :, None]
        grad = np.einsum("nji,nj->ni", jac_w, res)
        hess = np.einsum("nij,nik->njk", jac_w, jac_w) + lam[:, None, None] * eye4
        step = np.linalg.solve(hess, -grad[..., None])[..., 0]
        cand = np.clip(th + step, _BOUNDS_LO[None, :], _BOUNDS_HI[None, :])
        res_c = (forward_observables(cand, r_v=3.1, misspec_eps=0.0) - obs_noisy) * inv_sigma
        cost_c = 0.5 * np.sum(res_c**2, axis=1)
        accept = cost_c <= cost + 1e-12
        th = np.where(accept[:, None], cand, th)
        lam = np.where(accept, np.maximum(lam * 0.35, 1e-9), np.minimum(lam * 4.0, 1e4))

    # Verify projected KKT stationarity; polish any non-interior or unconverged target via TRF
    pred = forward_observables(th, r_v=3.1, misspec_eps=0.0)
    res = (pred - obs_noisy) * inv_sigma
    jac_w = _batch_jacobians(th) * inv_sigma[:, :, None]
    grad = np.einsum("nji,nj->ni", jac_w, res)
    proj_step = np.clip(th - grad, _BOUNDS_LO[None, :], _BOUNDS_HI[None, :]) - th
    kkt_err = np.max(np.abs(proj_step), axis=1)
    near_bound = np.any((th <= _BOUNDS_LO[None, :] + 1e-4) | (th >= _BOUNDS_HI[None, :] - 1e-4), axis=1)

    for i in np.where((kkt_err > 1e-5) | near_bound)[0]:
        th[i] = _fit_wls_polish(obs_noisy[i], inv_sigma[i], th[i])

    return th


def _evaluate_cell_fast(batch: StellarObservationBatch) -> dict[str, float]:
    jacs = _batch_jacobians(batch.theta_true)
    inv_var = 1.0 / np.maximum(batch.obs_sigma**2, 1e-16)
    weighted_jacs = jacs * inv_var[:, :, None]
    fishers = np.einsum("nij,nik->njk", jacs, weighted_jacs) + 1e-12 * np.eye(4)[None, :, :]
    covs = np.linalg.inv(fishers)
    stds = np.sqrt(np.maximum(np.diagonal(covs, axis1=1, axis2=2), 1e-16))

    mu_true = forward_observables(batch.theta_true, r_v=3.1, misspec_eps=batch.misspec_eps)
    mu_assumed = forward_observables(batch.theta_true, r_v=3.1, misspec_eps=0.0)
    delta_mu = mu_true - mu_assumed
    rhs = np.einsum("nji,nj->ni", jacs, inv_var * delta_mu)
    alias_preds = np.einsum("nij,nj->ni", covs, rhs)

    corrs_teff_av = covs[:, 2, 3] / np.maximum(np.sqrt(covs[:, 2, 2] * covs[:, 3, 3]), 1e-16)

    hats = _fit_wls_batch(batch.obs_noisy, batch.obs_sigma)

    hat_jacs = _batch_jacobians(hats)
    hat_fishers = (
        np.einsum("nij,nik->njk", hat_jacs, hat_jacs * inv_var[:, :, None])
        + 1e-12 * np.eye(4)[None, :, :]
    )
    hat_covs = np.linalg.inv(hat_fishers)
    hat_stds = np.sqrt(np.maximum(np.diagonal(hat_covs, axis1=1, axis2=2), 1e-16))

    err = hats - batch.theta_true
    cov90_par = float(np.mean(np.abs(err[:, 0]) <= _Z90 * hat_stds[:, 0]))
    cov90_av = float(np.mean(np.abs(err[:, 3]) <= _Z90 * hat_stds[:, 3]))
    crlb_av = float(np.mean(stds[:, 3]))
    emp_bias_av = float(np.mean(err[:, 3]))

    return {
        "crlb_av_mag": round(crlb_av, 5),
        "crlb_parallax_mas": round(float(np.mean(stds[:, 0])), 5),
        "teff_av_corr": round(float(np.mean(corrs_teff_av)), 5),
        "analytic_alias_av_bias": round(float(np.mean(alias_preds[:, 3])), 5),
        "empirical_av_bias": round(emp_bias_av, 5),
        "empirical_av_rmse": round(float(np.sqrt(np.mean(err[:, 3] ** 2))), 5),
        "empirical_par_bias_mas": round(float(np.mean(err[:, 0])), 5),
        "bias_to_crlb_ratio": round(abs(emp_bias_av) / max(crlb_av, 1e-12), 4),
        "coverage_90_av": round(cov90_av, 5),
        "coverage_90_parallax": round(cov90_par, 5),
    }


def run_cp2_sweep(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    master_rng = np.random.default_rng(np.random.PCG64(int(seed)))
    if not isinstance(master_rng.bit_generator, np.random.PCG64):
        raise RuntimeError("Expected PCG64 bit generator.")

    n_snr = len(SNR_GRID)
    n_eps = len(EPS_GRID)
    cell_seeds = master_rng.integers(10_000, 9_999_999, size=(n_snr, n_eps), dtype=np.int64)

    crlb_av_mat: list[list[float]] = []
    crlb_par_mat: list[list[float]] = []
    analytic_bias_mat: list[list[float]] = []
    empirical_bias_mat: list[list[float]] = []
    empirical_rmse_mat: list[list[float]] = []
    bias_to_crlb_mat: list[list[float]] = []
    cov90_av_mat: list[list[float]] = []
    cov90_par_mat: list[list[float]] = []
    teff_av_corr_mat: list[list[float]] = []
    cells: list[dict[str, Any]] = []

    for i_s, snr_s in enumerate(SNR_GRID):
        r_crlb_av: list[float] = []
        r_crlb_par: list[float] = []
        r_ana_bias: list[float] = []
        r_emp_bias: list[float] = []
        r_emp_rmse: list[float] = []
        r_b2c: list[float] = []
        r_cov_av: list[float] = []
        r_cov_par: list[float] = []
        r_corr: list[float] = []

        for j_e, eps in enumerate(EPS_GRID):
            c_seed = int(cell_seeds[i_s, j_e])
            batch = generate_astrophysical_batch(
                seed=c_seed,
                n_targets=N_TARGETS_CELL,
                snr_scale=snr_s,
                misspec_eps=eps,
            )
            cm = _evaluate_cell_fast(batch)

            r_crlb_av.append(cm["crlb_av_mag"])
            r_crlb_par.append(cm["crlb_parallax_mas"])
            r_ana_bias.append(cm["analytic_alias_av_bias"])
            r_emp_bias.append(cm["empirical_av_bias"])
            r_emp_rmse.append(cm["empirical_av_rmse"])
            r_b2c.append(cm["bias_to_crlb_ratio"])
            r_cov_av.append(cm["coverage_90_av"])
            r_cov_par.append(cm["coverage_90_parallax"])
            r_corr.append(cm["teff_av_corr"])

            cells.append(
                {
                    "snr_scale": round(snr_s, 4),
                    "misspec_eps": round(eps, 4),
                    "cell_seed": c_seed,
                    **cm,
                }
            )

        crlb_av_mat.append(r_crlb_av)
        crlb_par_mat.append(r_crlb_par)
        analytic_bias_mat.append(r_ana_bias)
        empirical_bias_mat.append(r_emp_bias)
        empirical_rmse_mat.append(r_emp_rmse)
        bias_to_crlb_mat.append(r_b2c)
        cov90_av_mat.append(r_cov_av)
        cov90_par_mat.append(r_cov_par)
        teff_av_corr_mat.append(r_corr)

    clean_cells = [c for c in cells if c["misspec_eps"] == 0.0]
    hi_snr_cells = [c for c in cells if c["snr_scale"] >= 2.4 and c["misspec_eps"] > 0.0]

    def _cell(s: float, e: float) -> dict[str, Any]:
        return next(
            c
            for c in cells
            if abs(c["snr_scale"] - s) < 1e-6 and abs(c["misspec_eps"] - e) < 1e-6
        )

    c_s05_e00 = _cell(0.5, 0.00)
    c_s36_e00 = _cell(3.6, 0.00)
    c_s05_e35 = _cell(0.5, 0.35)
    c_s16_e21 = _cell(1.6, 0.21)
    c_s36_e14 = _cell(3.6, 0.14)
    c_s36_e35 = _cell(3.6, 0.35)

    headline = {
        "n_grid_cells": len(cells),
        "n_targets_per_cell": N_TARGETS_CELL,
        "min_snr_scale": round(min(SNR_GRID), 2),
        "max_snr_scale": round(max(SNR_GRID), 2),
        "max_misspec_eps": round(max(EPS_GRID), 2),
        "clean_s05_crlb_av": c_s05_e00["crlb_av_mag"],
        "clean_s05_emp_bias_av": c_s05_e00["empirical_av_bias"],
        "clean_s05_b2c": c_s05_e00["bias_to_crlb_ratio"],
        "clean_s05_cov90_av": c_s05_e00["coverage_90_av"],
        "clean_s36_crlb_av": c_s36_e00["crlb_av_mag"],
        "clean_s36_emp_bias_av": c_s36_e00["empirical_av_bias"],
        "clean_s36_b2c": c_s36_e00["bias_to_crlb_ratio"],
        "clean_s36_cov90_av": c_s36_e00["coverage_90_av"],
        "clean_s05_crlb_par": c_s05_e00["crlb_parallax_mas"],
        "clean_s36_crlb_par": c_s36_e00["crlb_parallax_mas"],
        "clean_mean_cov90_av": round(float(np.mean([c["coverage_90_av"] for c in clean_cells])), 5),
        "clean_mean_cov90_par": round(float(np.mean([c["coverage_90_parallax"] for c in clean_cells])), 5),
        "s05_e35_crlb_av": c_s05_e35["crlb_av_mag"],
        "s05_e35_ana_bias_av": c_s05_e35["analytic_alias_av_bias"],
        "s05_e35_emp_bias_av": c_s05_e35["empirical_av_bias"],
        "s05_e35_cov90_av": c_s05_e35["coverage_90_av"],
        "s05_e35_b2c": c_s05_e35["bias_to_crlb_ratio"],
        "s16_e21_crlb_av": c_s16_e21["crlb_av_mag"],
        "s16_e21_ana_bias_av": c_s16_e21["analytic_alias_av_bias"],
        "s16_e21_emp_bias_av": c_s16_e21["empirical_av_bias"],
        "s16_e21_cov90_av": c_s16_e21["coverage_90_av"],
        "s16_e21_b2c": c_s16_e21["bias_to_crlb_ratio"],
        "s36_e14_crlb_av": c_s36_e14["crlb_av_mag"],
        "s36_e14_ana_bias_av": c_s36_e14["analytic_alias_av_bias"],
        "s36_e14_emp_bias_av": c_s36_e14["empirical_av_bias"],
        "s36_e14_cov90_av": c_s36_e14["coverage_90_av"],
        "s36_e14_b2c": c_s36_e14["bias_to_crlb_ratio"],
        "s36_e35_crlb_av": c_s36_e35["crlb_av_mag"],
        "s36_e35_ana_bias_av": c_s36_e35["analytic_alias_av_bias"],
        "s36_e35_emp_bias_av": c_s36_e35["empirical_av_bias"],
        "s36_e35_cov90_av": c_s36_e35["coverage_90_av"],
        "s36_e35_b2c": c_s36_e35["bias_to_crlb_ratio"],
        "max_bias_to_crlb_ratio": round(max(c["bias_to_crlb_ratio"] for c in cells), 4),
        "max_abs_emp_bias_av": round(max(abs(c["empirical_av_bias"]) for c in cells), 5),
        "max_abs_ana_bias_av": round(max(abs(c["analytic_alias_av_bias"]) for c in cells), 5),
        "mean_hi_snr_tangent_err_mag": round(
            float(
                np.mean(
                    [abs(c["empirical_av_bias"] - c["analytic_alias_av_bias"]) for c in hi_snr_cells]
                )
            ),
            5,
        ),
        "min_realized_cov90_av": round(min(c["coverage_90_av"] for c in cells), 5),
        "cells_below_50pct_cov": int(sum(1 for c in cells if c["coverage_90_av"] < 0.50)),
        "cells_bias_gt_crlb": int(sum(1 for c in cells if c["bias_to_crlb_ratio"] > 1.0)),
    }

    payload: dict[str, Any] = {
        "project": "Parallax",
        "division": "Division 15 — Astrophysics Research",
        "stage": "CP2_PHASE_SWEEP",
        "seed": int(seed),
        "rng": "PCG64",
        "synthetic_only": True,
        "parameters": {
            "n_targets_per_cell": N_TARGETS_CELL,
            "nominal_coverage": 0.90,
            "assumed_rv": 3.1,
        },
        "axes": {
            "snr_scale": list(SNR_GRID),
            "misspec_eps": list(EPS_GRID),
        },
        "headline": headline,
        "matrices": {
            "crlb_av_mag": crlb_av_mat,
            "crlb_parallax_mas": crlb_par_mat,
            "analytic_alias_av_bias": analytic_bias_mat,
            "empirical_av_bias": empirical_bias_mat,
            "empirical_av_rmse": empirical_rmse_mat,
            "bias_to_crlb_ratio": bias_to_crlb_mat,
            "coverage_90_av": cov90_av_mat,
            "coverage_90_parallax": cov90_par_mat,
            "teff_av_corr": teff_av_corr_mat,
        },
        "cells": cells,
    }
    payload["payload_sha256"] = compute_payload_sha256(payload)
    return payload


def main() -> int:
    payload = run_cp2_sweep(seed=DEFAULT_SEED)
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cp2_sweep.json"
    blob = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(blob)
    file_sha = hashlib.sha256(blob).hexdigest()
    (out_dir / "cp2_sweep.json.sha256").write_text(f"{file_sha}  {out_path.name}\n", encoding="utf-8")
    h = payload["headline"]
    print(
        f"Wrote {out_path.relative_to(ROOT)} | cells={h['n_grid_cells']} | "
        f"max_b2c={h['max_bias_to_crlb_ratio']:.4f} | min_cov90={h['min_realized_cov90_av']:.5f} | "
        f"sha256={payload['payload_sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
