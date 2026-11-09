"""
sextant-core/sextant/segmented.py

Two-step segmented IVIM fitting and contextual (D, f) summary statistics
for the NMR in Biomedicine revision (Reviewer 1 Major 1; Reviewer 2 Specific 1).
Decoupled from local filesystem paths; accepts standard NumPy arrays (bvals, signal)
and optional NIfTI images.
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np

from sextant_core.fitting import (
    _bounded_lm_1d,
    _load_image_or_array,
    classify_railing as _core_classify_railing,
    fit_segmented_voxel as _core_fit_segmented_voxel,
)


def fit_segmented_voxel(
    bvals: np.ndarray | Sequence[float],
    signal: np.ndarray | Sequence[float],
    b_thresh: float = 200.0,
    bounds_D: Tuple[float, float] = (1e-4, 5e-3),
    bounds_f: Tuple[float, float] = (0.0, 0.7),
    bounds_Dstar: Tuple[float, float] = (3e-3, 0.05),
) -> Tuple[float, float, float]:
    """Standard two-step segmented IVIM fit on a single voxel.

    Parameters
    ----------
    bvals : np.ndarray or Sequence[float]
        1D array of diffusion b-values (s/mm^2) with shape ``(N_b,)``.
    signal : np.ndarray or Sequence[float]
        1D array of measured DWI signal intensities with shape ``(N_b,)``.
    b_thresh : float, default=200.0
        Threshold b-value (s/mm^2) separating high-b tissue diffusion from
        low-b microvascular pseudo-diffusion.
    bounds_D : tuple of (float, float), default=(1e-4, 5e-3)
        Optimization bounds for tissue diffusivity D (mm^2/s).
    bounds_f : tuple of (float, float), default=(0.0, 0.7)
        Optimization bounds for perfusion fraction f (dimensionless).
    bounds_Dstar : tuple of (float, float), default=(3e-3, 0.05)
        Optimization bounds for pseudo-diffusion coefficient D* (mm^2/s).

    Returns
    -------
    tuple of (float, float, float)
        Fitted ``(D_hat, Dstar_hat, f_hat)``.
    """
    return _core_fit_segmented_voxel(
        bvals=bvals,
        signal=signal,
        b_thresh=b_thresh,
        bounds_D=bounds_D,
        bounds_f=bounds_f,
        bounds_D_star=bounds_Dstar,
    )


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
    bvals: np.ndarray | Sequence[float],
    signals: np.ndarray | Any,
    b_thresh: float = 200.0,
    bounds_D: Tuple[float, float] = (1e-4, 5e-3),
    bounds_f: Tuple[float, float] = (0.0, 0.7),
    bounds_Dstar: Tuple[float, float] = (3e-3, 0.05),
    cache_dir: str | Path | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit an array or NIfTI volume of voxel signals using two-step segmented IVIM.

    Parameters
    ----------
    bvals : np.ndarray or Sequence[float]
        1D array of diffusion b-values (s/mm^2) with shape ``(N_b,)``.
    signals : np.ndarray or nibabel.Nifti1Image
        Array of voxel signals with shape ``(N_voxels, N_b)`` or spatial volume
        ``(..., N_b)`` (or NIfTI image).
    b_thresh : float, default=200.0
        Threshold b-value (s/mm^2) for the Step 1 mono-exponential tissue fit.
    bounds_D : tuple of (float, float), default=(1e-4, 5e-3)
        Bounds on tissue diffusivity D (mm^2/s).
    bounds_f : tuple of (float, float), default=(0.0, 0.7)
        Bounds on perfusion fraction f (dimensionless).
    bounds_Dstar : tuple of (float, float), default=(3e-3, 0.05)
        Bounds on pseudo-diffusion coefficient D* (mm^2/s).
    cache_dir : str, Path, or None, default=None
        Optional directory for caching large batch fits. By default ``None``
        (no filesystem I/O).

    Returns
    -------
    tuple of (np.ndarray, np.ndarray, np.ndarray)
        Tuple of ``(D_arr, Dstar_arr, f_arr)`` matching ``signals.shape[:-1]``.
    """
    bvals_arr = np.asarray(bvals, dtype=np.float64)
    sig_arr, _ = _load_image_or_array(signals)
    orig_shape = sig_arr.shape[:-1]
    flat_signals = sig_arr.reshape(-1, bvals_arr.size)
    n_vox = flat_signals.shape[0]

    if n_vox >= 1000 and cache_dir is not None:
        cpath = Path(cache_dir)
        cpath.mkdir(parents=True, exist_ok=True)
        n_workers = max(2, min(os.cpu_count() or 2, 4))
        block_size = 5000
        d_blocks, ds_blocks, f_blocks = [], [], []
        cfg_bytes = f"{b_thresh}_{bounds_D}_{bounds_f}_{bounds_Dstar}".encode()
        for start in range(0, n_vox, block_size):
            blk = flat_signals[start : start + block_size]
            h = hashlib.sha256(
                np.ascontiguousarray(bvals_arr).tobytes()
                + np.ascontiguousarray(blk).tobytes()
                + cfg_bytes
            ).hexdigest()[:20]
            cfile = cpath / f"seg_{h}.npy"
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
                        [
                            (bvals_arr, c, b_thresh, bounds_D, bounds_f, bounds_Dstar)
                            for c in chunks
                            if len(c) > 0
                        ],
                    )
                d_b = np.concatenate([p[0] for p in parts])
                ds_b = np.concatenate([p[1] for p in parts])
                f_b = np.concatenate([p[2] for p in parts])
            except Exception:
                d_b, ds_b, f_b = _seg_chunk_worker(
                    (bvals_arr, blk, b_thresh, bounds_D, bounds_f, bounds_Dstar)
                )
            np.save(cfile, np.column_stack([d_b, ds_b, f_b]))
            d_blocks.append(d_b)
            ds_blocks.append(ds_b)
            f_blocks.append(f_b)
        d_out = np.concatenate(d_blocks).reshape(orig_shape)
        ds_out = np.concatenate(ds_blocks).reshape(orig_shape)
        f_out = np.concatenate(f_blocks).reshape(orig_shape)
        return d_out, ds_out, f_out

    d_out, ds_out, f_out = _seg_chunk_worker(
        (bvals_arr, flat_signals, b_thresh, bounds_D, bounds_f, bounds_Dstar)
    )
    return d_out.reshape(orig_shape), ds_out.reshape(orig_shape), f_out.reshape(orig_shape)


def classify_railing(
    dstar: np.ndarray,
    bounds_Dstar: Tuple[float, float] = (3e-3, 0.05),
    rel_tol: float = 1e-2,
) -> Dict[str, np.ndarray]:
    """Flag lower-bound and upper-bound railed voxels within tolerance eps."""
    res = _core_classify_railing(dstar, bounds_D_star=bounds_Dstar, rel_tol=rel_tol)
    return {
        "railed_mask": np.asarray(res["railed_mask"], dtype=bool),
        "lower_mask": np.asarray(res["lower_mask"], dtype=bool),
        "upper_mask": np.asarray(res["upper_mask"], dtype=bool),
    }


def bootstrap_railing_ci(
    railed_mask: np.ndarray,
    n_boot: int = 5000,
    seed: int = 20260613,
) -> Tuple[float, float, float]:
    """Voxel-level bootstrap 95% confidence interval for the railing percentage."""
    rng = np.random.default_rng(seed)
    n = len(railed_mask)
    point_pct = 100.0 * float(np.mean(railed_mask))
    k_samples = rng.binomial(n=n, p=point_pct / 100.0, size=n_boot)
    boot_pcts = 100.0 * (k_samples / float(n))
    ci_low, ci_high = np.percentile(boot_pcts, [2.5, 97.5])
    return point_pct, float(ci_low), float(ci_high)


def summarize_df_context(
    D_arr: np.ndarray,
    f_arr: np.ndarray,
    railed_mask: np.ndarray,
) -> Dict[str, Any]:
    """Compute median and IQR for D (x 10^-3 mm^2/s) and f (%) across all, railed, and interior voxels."""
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
