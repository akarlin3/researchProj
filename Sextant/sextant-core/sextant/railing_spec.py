"""Pinned standalone boundary-railing specification for Sextant.

Provides the canonical 10-point OSIPI b-value scheme, SNR floor, D* rail
thresholds, bounded bi-exponential NLLS solver, wide-bounds sensitivity solver,
and NIfTI voxel loader.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from sextant_core.fitting import _bounded_lm_3d

try:  # nibabel only needed by load_voxels (NIfTI cohorts)
    import nibabel as nib
except Exception:  # pragma: no cover - exercised only without nibabel
    nib = None


_railing_ns: dict | None = None
_wide_ns: dict | None = None


def _standalone_railing_ns() -> dict:
    target_bvals = np.array([0, 10, 20, 30, 50, 75, 100, 150, 400, 600], dtype=float)

    def fit_biexp_nlls(bvals, signal, s0=1.0):
        lo = np.array([0.2e-3, 3.0e-3, 0.0], dtype=float)
        hi = np.array([3.0e-3, 0.15, 0.5], dtype=float)
        x0 = np.array([1.6e-3, 50e-3, 0.2], dtype=float)
        return _bounded_lm_3d(np.asarray(bvals, float), np.asarray(signal, float), x0, lo, hi, s0=s0)

    def iqr(x):
        return np.percentile(x, 75) - np.percentile(x, 25)

    def load_voxels(img_path, mask_path, bval_path):
        if nib is None:
            raise ImportError("nibabel is required for load_voxels")
        bvals_raw = np.loadtxt(bval_path)
        img = nib.load(img_path).get_fdata()
        mask = nib.load(mask_path).get_fdata()
        coords = np.argwhere(mask > 0)
        unique_raw = np.unique(bvals_raw)
        fit_signals, snrs = [], []
        for coord in coords:
            sig = img[coord[0], coord[1], coord[2], :]
            s0 = np.mean(sig[bvals_raw == 0])
            vars_rep = [
                np.var(sig[bvals_raw == v], ddof=1)
                for v in unique_raw
                if v != 0 and len(sig[bvals_raw == v]) > 1
            ]
            if vars_rep and s0 > 0:
                sigma = np.sqrt(np.mean(vars_rep))
                snr = s0 / sigma if sigma > 0 else 30.0
            else:
                snr = 30.0
            snrs.append(snr)
            sub = np.array([np.mean(sig[bvals_raw == b]) for b in target_bvals])
            fit_signals.append(sub / s0 if s0 > 0 else np.zeros_like(target_bvals))
        return img, mask, coords, bvals_raw, np.array(fit_signals), np.array(snrs)

    return {
        "TARGET_BVALS": target_bvals,
        "SNR_FLOOR": 8.0,
        "DSTAR_LOWER_RAIL": 0.0033,
        "DSTAR_UPPER_RAIL": 0.1485,
        "fit_biexp_nlls": fit_biexp_nlls,
        "iqr": iqr,
        "load_voxels": load_voxels,
        "__sextant_source__": "standalone",
    }


def _standalone_wide_ns() -> dict:
    wide_low = np.array([0.05e-3, 1.0e-3, 0.0], dtype=float)
    wide_high = np.array([5.0e-3, 0.5, 0.8], dtype=float)
    rail_tol = 1e-3

    def fit_biexp_wide(bvals: np.ndarray, signal: np.ndarray, S0: float = 1.0) -> np.ndarray:
        x0 = np.array([1.6e-3, 50e-3, 0.2], dtype=float)
        return _bounded_lm_3d(
            np.asarray(bvals, float), np.asarray(signal, float), x0, wide_low, wide_high, s0=S0
        )

    def _rail_fraction(fits: np.ndarray, p_idx: int) -> float:
        col = fits[:, p_idx]
        col = col[np.isfinite(col)]
        if col.size == 0:
            return np.nan
        span = wide_high[p_idx] - wide_low[p_idx]
        near_low = np.abs(col - wide_low[p_idx]) < rail_tol * span
        near_high = np.abs(col - wide_high[p_idx]) < rail_tol * span
        return float(np.mean(near_low | near_high))

    return {
        "WIDE_LOW": wide_low,
        "WIDE_HIGH": wide_high,
        "_RAIL_TOL": rail_tol,
        "fit_biexp_wide": fit_biexp_wide,
        "_rail_fraction": _rail_fraction,
        "__sextant_source__": "standalone",
    }


def load_railing() -> dict:
    """Return Sextant's pinned railing namespace (constants + ``fit_biexp_nlls`` + ``load_voxels``)."""
    global _railing_ns
    if _railing_ns is None:
        _railing_ns = _standalone_railing_ns()
    return _railing_ns


def load_wide() -> dict:
    """Return Sextant's wide-bounds sensitivity namespace (``fit_biexp_wide`` etc.)."""
    global _wide_ns
    if _wide_ns is None:
        _wide_ns = _standalone_wide_ns()
    return _wide_ns
