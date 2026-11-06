"""
sextant-core/sextant/segmented.py

Two-step segmented IVIM fitting and contextual (D, f) summary statistics
for the NMR in Biomedicine revision (Reviewer 1 Major 1; Reviewer 2 Specific 1).
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from typing import Dict, Any, Tuple


def fit_segmented_voxel(
    bvals: np.ndarray,
    signal: np.ndarray,
    b_thresh: float = 200.0,
    bounds_D: Tuple[float, float] = (1e-4, 5e-3),
    bounds_f: Tuple[float, float] = (0.0, 0.7),
    bounds_Dstar: Tuple[float, float] = (3e-3, 0.05),
) -> Tuple[float, float, float]:
    """
    Standard two-step segmented IVIM fit on a single voxel.

    Step 1: Fit mono-exponential decay S(b) = S_int * exp(-b * D) for b >= b_thresh
            via clipped log-linear least squares; compute f = 1 - S_int / S(b_min).
    Step 2: Fix D and f, and fit D* via bounded NLLS (trust-region reflective)
            over all b-values.

    Returns:
        (D_hat, Dstar_hat, f_hat)
    """
    bvals = np.asarray(bvals, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)

    # Normalise by lowest available b-value (b=0 for OSIPI & LIHC-4b; b=50 for LIHC-3b)
    min_idx = int(np.argmin(bvals))
    s0 = max(float(signal[min_idx]), 1e-12)
    y = np.clip(signal / s0, 1e-9, None)

    # --- Step 1: High-b mono-exponential fit for D and f ---
    high_mask = bvals >= b_thresh
    if np.sum(high_mask) < 2:
        # Fallback if a protocol has fewer than 2 points >= b_thresh
        sorted_idx = np.argsort(bvals)
        high_mask = np.zeros_like(bvals, dtype=bool)
        high_mask[sorted_idx[-2:]] = True

    b_high = bvals[high_mask]
    log_y_high = np.log(y[high_mask])

    # Linear regression: log(y) = log_S_int - b * D
    A = np.vstack([np.ones_like(b_high), -b_high]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, log_y_high, rcond=None)
    log_s_int, d_raw = float(coeffs[0]), float(coeffs[1])

    d_hat = float(np.clip(d_raw, bounds_D[0], bounds_D[1]))
    s_int = np.exp(log_s_int)
    f_raw = 1.0 - s_int
    f_hat = float(np.clip(f_raw, bounds_f[0], bounds_f[1]))

    # --- Step 2: 1D bounded NLLS fit for D* holding (d_hat, f_hat) fixed ---
    dstar_lo, dstar_hi = bounds_Dstar
    # Enforce physiological separation D* >= D
    effective_lo = max(dstar_lo, d_hat)
    if effective_lo >= dstar_hi:
        return d_hat, dstar_hi, f_hat

    dstar_init = float(np.clip(0.015, effective_lo + 1e-5, dstar_hi - 1e-5))
    tail = (1.0 - f_hat) * np.exp(-bvals * d_hat)

    def residuals(p: np.ndarray) -> np.ndarray:
        dstar = p[0]
        pred = tail + f_hat * np.exp(-bvals * dstar)
        return pred - y

    res = least_squares(
        residuals,
        x0=np.array([dstar_init], dtype=np.float64),
        bounds=([effective_lo], [dstar_hi]),
        method="trf",
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
        max_nfev=200,
    )
    dstar_hat = float(res.x[0])
    return d_hat, dstar_hat, f_hat


def _seg_chunk_worker(args):
    bvals, signals, b_thresh, bounds_D, bounds_f, bounds_Dstar = args
    n = signals.shape[0]
    D_arr = np.empty(n, dtype=np.float64)
    Dstar_arr = np.empty(n, dtype=np.float64)
    f_arr = np.empty(n, dtype=np.float64)
    for i in range(n):
        D_arr[i], Dstar_arr[i], f_arr[i] = fit_segmented_voxel(
            bvals=bvals,
            signal=signals[i],
            b_thresh=b_thresh,
            bounds_D=bounds_D,
            bounds_f=bounds_f,
            bounds_Dstar=bounds_Dstar,
        )
    return D_arr, Dstar_arr, f_arr


def fit_segmented_cohort(
    bvals: np.ndarray,
    signals: np.ndarray,
    b_thresh: float = 200.0,
    bounds_D: Tuple[float, float] = (1e-4, 5e-3),
    bounds_f: Tuple[float, float] = (0.0, 0.7),
    bounds_Dstar: Tuple[float, float] = (3e-3, 0.05),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fits an array of voxel signals (N_voxels, N_bvals) using two-step segmented IVIM.
    """
    n_vox = signals.shape[0]
    if n_vox >= 1000:
        import hashlib
        import multiprocessing as mp
        import os
        from pathlib import Path
        cache_dir = Path(__file__).resolve().parents[2] / "data" / ".fit_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        n_workers = max(2, min(os.cpu_count() or 2, 4))
        block_size = 5000
        d_blocks, ds_blocks, f_blocks = [], [], []
        cfg_bytes = f"{b_thresh}_{bounds_D}_{bounds_f}_{bounds_Dstar}".encode()
        for start in range(0, n_vox, block_size):
            blk = signals[start:start + block_size]
            h = hashlib.sha256(
                np.ascontiguousarray(bvals).tobytes()
                + np.ascontiguousarray(blk).tobytes()
                + cfg_bytes
            ).hexdigest()[:20]
            cfile = cache_dir / f"seg_{h}.npy"
            if cfile.exists():
                arr = np.load(cfile)
                d_blocks.append(arr[:, 0])
                ds_blocks.append(arr[:, 1])
                f_blocks.append(arr[:, 2])
                continue
            try:
                ctx = mp.get_context("fork")
                chunks = np.array_split(blk, n_workers * 2)
                with ctx.Pool(n_workers) as pool:
                    parts = pool.map(
                        _seg_chunk_worker,
                        [(bvals, c, b_thresh, bounds_D, bounds_f, bounds_Dstar) for c in chunks if len(c) > 0],
                    )
                d_b = np.concatenate([p[0] for p in parts])
                ds_b = np.concatenate([p[1] for p in parts])
                f_b = np.concatenate([p[2] for p in parts])
            except Exception:
                d_b, ds_b, f_b = _seg_chunk_worker((bvals, blk, b_thresh, bounds_D, bounds_f, bounds_Dstar))
            np.save(cfile, np.column_stack([d_b, ds_b, f_b]))
            d_blocks.append(d_b)
            ds_blocks.append(ds_b)
            f_blocks.append(f_b)
        return np.concatenate(d_blocks), np.concatenate(ds_blocks), np.concatenate(f_blocks)
    return _seg_chunk_worker((bvals, signals, b_thresh, bounds_D, bounds_f, bounds_Dstar))


def classify_railing(
    dstar: np.ndarray,
    bounds_Dstar: Tuple[float, float] = (3e-3, 0.05),
    rel_tol: float = 1e-2,
) -> Dict[str, np.ndarray]:
    """
    Flags lower-bound and upper-bound railed voxels within tolerance eps.
    """
    lo, hi = bounds_Dstar
    span = hi - lo
    eps = rel_tol * span
    lower_mask = np.abs(dstar - lo) <= eps
    upper_mask = np.abs(dstar - hi) <= eps
    railed_mask = lower_mask | upper_mask
    return {
        "railed_mask": railed_mask,
        "lower_mask": lower_mask,
        "upper_mask": upper_mask,
    }


def bootstrap_railing_ci(
    railed_mask: np.ndarray,
    n_boot: int = 5000,
    seed: int = 20260613,
) -> Tuple[float, float, float]:
    """
    Voxel-level bootstrap 95% confidence interval for the railing percentage.
    """
    rng = np.random.default_rng(seed)
    n = len(railed_mask)
    point_pct = 100.0 * float(np.mean(railed_mask))
    # Binomial count resampling is exact and O(n_boot) fast for binary masks
    k_samples = rng.binomial(n=n, p=point_pct / 100.0, size=n_boot)
    boot_pcts = 100.0 * (k_samples / float(n))
    ci_low, ci_high = np.percentile(boot_pcts, [2.5, 97.5])
    return point_pct, float(ci_low), float(ci_high)


def summarize_df_context(
    D_arr: np.ndarray,
    f_arr: np.ndarray,
    railed_mask: np.ndarray,
) -> Dict[str, Any]:
    """
    Computes median and IQR for D (x 10^-3 mm^2/s) and f (%) across all,
    railed, and non-railed voxels (Reviewer 2 Specific 1).
    """
    def _med_iqr(arr: np.ndarray, scale: float) -> Dict[str, float]:
        if arr.size == 0:
            return {"median": float("nan"), "q25": float("nan"), "q75": float("nan")}
        scaled = arr * scale
        q25, med, q75 = np.percentile(scaled, [25.0, 50.0, 75.0])
        return {"median": float(med), "q25": float(q25), "q75": float(q75)}

    non_railed = ~railed_mask
    return {
        "all": {
            "D_1e3": _med_iqr(D_arr, 1e3),
            "f_pct": _med_iqr(f_arr, 100.0),
        },
        "railed": {
            "D_1e3": _med_iqr(D_arr[railed_mask], 1e3),
            "f_pct": _med_iqr(f_arr[railed_mask], 100.0),
        },
        "interior": {
            "D_1e3": _med_iqr(D_arr[non_railed], 1e3),
            "f_pct": _med_iqr(f_arr[non_railed], 100.0),
        },
    }
