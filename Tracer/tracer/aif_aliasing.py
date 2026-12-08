"""Fisher-CRLB variance vs structural AIF/sampling-lag bias decomposition for DCE-MRI."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from .pk_forward import (
    PKParams,
    extended_tofts_concentration,
    parker_population_aif,
    simulate_dce_curve,
)


@dataclass(frozen=True)
class ScenarioResult:
    """Bias-variance and Fisher-CRLB decomposition for one acquisition/AIF scenario."""

    name: str
    dt_s: float
    bat_offset_s: float
    dispersion_tau_s: float
    crlb_ktrans_sd: float
    crlb_ve_sd: float
    ktrans_bias: float
    ktrans_bias_pct: float
    ktrans_noise_sd: float
    ktrans_rmse: float
    structural_mse_share_pct: float
    ve_bias_pct: float
    ve_rmse: float


def compute_pk_crlb(
    t_s: np.ndarray,
    cp_assumed: np.ndarray,
    params: PKParams,
    noise_sd: float,
) -> np.ndarray:
    """Compute 3x3 CRLB covariance for (Ktrans, ve, vp) under additive Gaussian noise."""
    eps = np.array([1e-5, 1e-5, 1e-5], dtype=np.float64)
    base = np.array([params.ktrans_per_min, params.ve, params.vp], dtype=np.float64)
    jac = np.empty((len(t_s), 3), dtype=np.float64)

    for j in range(3):
        p_plus = base.copy()
        p_minus = base.copy()
        p_plus[j] += eps[j]
        p_minus[j] = max(1e-6, p_minus[j] - eps[j])
        step = p_plus[j] - p_minus[j]
        c_plus = extended_tofts_concentration(
            t_s, cp_assumed, PKParams(float(p_plus[0]), float(p_plus[1]), float(p_plus[2]))
        )
        c_minus = extended_tofts_concentration(
            t_s, cp_assumed, PKParams(float(p_minus[0]), float(p_minus[1]), float(p_minus[2]))
        )
        jac[:, j] = (c_plus - c_minus) / step

    fim = (jac.T @ jac) / (noise_sd**2)
    return np.linalg.inv(fim)


def fit_extended_tofts(
    t_s: np.ndarray,
    ct_obs: np.ndarray,
    cp_assumed: np.ndarray,
    x0: tuple[float, float, float] = (0.20, 0.25, 0.02),
) -> PKParams:
    """Bounded nonlinear least-squares Extended-Tofts estimator on sampled grid t_s."""

    def resid(theta: np.ndarray) -> np.ndarray:
        pred = extended_tofts_concentration(
            t_s,
            cp_assumed,
            PKParams(float(theta[0]), float(theta[1]), float(theta[2])),
        )
        return pred - ct_obs

    res = least_squares(
        resid,
        x0=np.array(x0, dtype=np.float64),
        bounds=([1e-4, 0.02, 0.0], [2.5, 0.95, 0.35]),
        method="trf",
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=120,
    )
    return PKParams(
        ktrans_per_min=float(res.x[0]),
        ve=float(res.x[1]),
        vp=float(res.x[2]),
    )


def evaluate_scenario(
    name: str,
    dt_s: float,
    true_params: PKParams,
    rng: np.random.Generator,
    bat_true_s: float = 15.0,
    bat_assumed_s: float = 15.0,
    dispersion_tau_s: float = 0.0,
    noise_sd: float = 0.015,
    n_trials: int = 40,
    duration_s: float = 300.0,
) -> ScenarioResult:
    """Quantify CRLB floor vs structural bias aliasing and noise variance for a DCE-MRI scenario."""
    t_samp, ct_clean, _ = simulate_dce_curve(
        dt_s=dt_s,
        params=true_params,
        duration_s=duration_s,
        bat_s=bat_true_s,
        dispersion_tau_s=dispersion_tau_s,
        noise_sd=0.0,
    )
    cp_assumed = parker_population_aif(t_samp, bat_s=bat_assumed_s)
    crlb = compute_pk_crlb(t_samp, cp_assumed, true_params, noise_sd=noise_sd)
    crlb_ktrans_sd = float(np.sqrt(crlb[0, 0]))
    crlb_ve_sd = float(np.sqrt(crlb[1, 1]))

    est_k = np.empty(n_trials, dtype=np.float64)
    est_ve = np.empty(n_trials, dtype=np.float64)
    for i in range(n_trials):
        ct_noisy = ct_clean + rng.normal(0.0, noise_sd, size=len(t_samp))
        fit = fit_extended_tofts(t_samp, ct_noisy, cp_assumed)
        est_k[i] = fit.ktrans_per_min
        est_ve[i] = fit.ve

    k_bias = float(np.mean(est_k) - true_params.ktrans_per_min)
    k_var = float(np.var(est_k, ddof=1))
    k_sd = float(np.sqrt(k_var))
    k_mse = k_bias**2 + k_var
    k_rmse = float(np.sqrt(k_mse))
    struct_share = 100.0 * (k_bias**2) / max(k_mse, 1e-12)

    ve_bias = float(np.mean(est_ve) - true_params.ve)
    ve_rmse = float(np.sqrt(np.mean((est_ve - true_params.ve) ** 2)))

    return ScenarioResult(
        name=name,
        dt_s=dt_s,
        bat_offset_s=float(bat_true_s - bat_assumed_s),
        dispersion_tau_s=dispersion_tau_s,
        crlb_ktrans_sd=crlb_ktrans_sd,
        crlb_ve_sd=crlb_ve_sd,
        ktrans_bias=k_bias,
        ktrans_bias_pct=100.0 * k_bias / true_params.ktrans_per_min,
        ktrans_noise_sd=k_sd,
        ktrans_rmse=k_rmse,
        structural_mse_share_pct=struct_share,
        ve_bias_pct=100.0 * ve_bias / true_params.ve,
        ve_rmse=ve_rmse,
    )


def compute_payload_sha256(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_cp1_study(n_trials: int = 40, seed: int = 42) -> dict[str, Any]:
    """Run deterministic Tracer CP1 study separating structural aliasing from noise variance."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    true_params = PKParams(ktrans_per_min=0.25, ve=0.30, vp=0.03)
    noise_sd = 0.015

    configs = (
        ("matched_1s", 1.0, 15.0, 15.0, 0.0),
        ("undersampled_10s", 10.0, 15.0, 15.0, 0.0),
        ("undersampled_15s", 15.0, 15.0, 15.0, 0.0),
        ("bat_delay_5s", 2.0, 20.0, 15.0, 0.0),
        ("dispersed_aif", 2.0, 18.0, 15.0, 6.0),
    )

    scenarios: dict[str, dict[str, float]] = {}
    for name, dt_s, bat_true, bat_assumed, tau_d in configs:
        res = evaluate_scenario(
            name=name,
            dt_s=dt_s,
            true_params=true_params,
            rng=rng,
            bat_true_s=bat_true,
            bat_assumed_s=bat_assumed,
            dispersion_tau_s=tau_d,
            noise_sd=noise_sd,
            n_trials=n_trials,
        )
        scenarios[name] = {
            "dt_s": float(res.dt_s),
            "bat_offset_s": float(res.bat_offset_s),
            "dispersion_tau_s": float(res.dispersion_tau_s),
            "crlb_ktrans_sd": round(res.crlb_ktrans_sd, 5),
            "crlb_ve_sd": round(res.crlb_ve_sd, 5),
            "ktrans_bias": round(res.ktrans_bias, 5),
            "ktrans_bias_abs_pct": round(abs(res.ktrans_bias_pct), 2),
            "ktrans_noise_sd": round(res.ktrans_noise_sd, 5),
            "ktrans_rmse": round(res.ktrans_rmse, 5),
            "structural_mse_share_pct": round(res.structural_mse_share_pct, 2),
            "ve_bias_abs_pct": round(abs(res.ve_bias_pct), 2),
            "ve_rmse": round(res.ve_rmse, 5),
        }

    m1 = scenarios["matched_1s"]
    u15 = scenarios["undersampled_15s"]
    bat = scenarios["bat_delay_5s"]
    disp = scenarios["dispersed_aif"]

    payload: dict[str, Any] = {
        "project": "Tracer",
        "seed": int(seed),
        "n_trials": int(n_trials),
        "true_ktrans": true_params.ktrans_per_min,
        "true_ve": true_params.ve,
        "true_vp": true_params.vp,
        "noise_sd": noise_sd,
        "headline": {
            "matched_crlb_ktrans": m1["crlb_ktrans_sd"],
            "matched_ktrans_sd": m1["ktrans_noise_sd"],
            "matched_ktrans_bias_abs_pct": m1["ktrans_bias_abs_pct"],
            "matched_struct_mse_pct": m1["structural_mse_share_pct"],
            "undersampled15_crlb_ktrans": u15["crlb_ktrans_sd"],
            "undersampled15_ktrans_bias_abs_pct": u15["ktrans_bias_abs_pct"],
            "undersampled15_struct_mse_pct": u15["structural_mse_share_pct"],
            "bat5_ktrans_bias_abs_pct": bat["ktrans_bias_abs_pct"],
            "bat5_struct_mse_pct": bat["structural_mse_share_pct"],
            "dispersed_ktrans_bias_abs_pct": disp["ktrans_bias_abs_pct"],
            "dispersed_ve_bias_abs_pct": disp["ve_bias_abs_pct"],
            "dispersed_ktrans_rmse": disp["ktrans_rmse"],
            "dispersed_crlb_ktrans": disp["crlb_ktrans_sd"],
            "dispersed_struct_mse_pct": disp["structural_mse_share_pct"],
        },
        "scenarios": scenarios,
    }
    digest = compute_payload_sha256(payload)
    return {**payload, "payload_sha256": digest}
