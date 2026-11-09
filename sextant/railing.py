"""Boundary-railing — the primary, assumption-free diagnostic.

A conventional bi-exponential IVIM fit is a bounded NLLS problem. When the
pseudo-diffusion coefficient D* is weakly identifiable (the IVIM perfusion
regime), the optimiser frequently terminates *on* a parameter bound rather than
at an interior minimum. The fraction of high-SNR voxels whose NLLS D* estimate
rails to a bound is a property of the optimiser + data, requiring no ground truth
and no calibration-trust argument — it cannot be "overextended".
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from sextant_core.fitting import _load_image_or_array
from .fashion_reuse import load_railing, load_wide
from .seeding import GLOBAL_SEED, make_rng

# Default SNR strata for the "when does it rail" characterisation.
SNR_STRATA = [(8.0, 15.0), (15.0, 30.0), (30.0, 60.0), (60.0, np.inf)]

# Cap on per-cohort NLLS fits; above it we seeded-subsample the high-SNR voxels
# (a 40k subsample estimates the railed fraction to <0.5pp). Logged, never silent.
MAX_HIGH_SNR = 40_000


def _fit_chunk_worker(args):
    b, chunk, wide = args
    if wide:
        fit = load_wide()["fit_biexp_wide"]
    else:
        fit = load_railing()["fit_biexp_nlls"]
    return np.array([fit(b, chunk[i]) for i in range(len(chunk))], dtype=float)


def fit_params(
    fit_signals: np.ndarray | Any,
    bvals: np.ndarray | Sequence[float] | None = None,
    wide: bool = False,
    cache_dir: str | Path | None = None,
) -> np.ndarray:
    """Return per-voxel NLLS ``(D, D*, f)`` estimates for ``fit_signals`` at ``bvals``.

    Parameters
    ----------
    fit_signals : np.ndarray or nibabel.Nifti1Image
        Array of voxel signal decay curves of shape ``(N_voxels, N_b)`` or
        ``(N_b,)`` (or a NIfTI image).
    bvals : np.ndarray or Sequence[float], optional
        1D array of diffusion b-values (s/mm^2). Defaults to ``TARGET_BVALS``.
    wide : bool, default=False
        If ``True``, uses wide parameter bounds instead of tight prior-box bounds.
    cache_dir : str, Path, or None, default=None
        Optional cache directory for large batch fits. Defaults to ``None``
        (no filesystem I/O).

    Returns
    -------
    np.ndarray
        Fitted parameter array of shape ``(N_voxels, 3)`` with columns ``[D, D*, f]``.
    """
    R = load_railing()
    b = R["TARGET_BVALS"] if bvals is None else np.asarray(bvals, float)
    sig_arr, _ = _load_image_or_array(fit_signals)
    if sig_arr.ndim == 1 and sig_arr.size == b.size:
        sig_arr = sig_arr[None, :]
    elif sig_arr.ndim > 2:
        sig_arr = sig_arr.reshape(-1, b.size)

    if len(sig_arr) == 0:
        return np.empty((0, 3), dtype=float)
    if len(sig_arr) >= 1000 and cache_dir is not None:
        cpath = Path(cache_dir)
        cpath.mkdir(parents=True, exist_ok=True)
        n_workers = max(2, min(os.cpu_count() or 2, 4))
        block_size = 5000
        out_blocks = []
        for start in range(0, len(sig_arr), block_size):
            blk = sig_arr[start : start + block_size]
            h = hashlib.sha256(
                np.ascontiguousarray(b).tobytes()
                + np.ascontiguousarray(blk).tobytes()
                + (b"wide" if wide else b"tight")
            ).hexdigest()[:20]
            cfile = cpath / f"sim_{h}.npy"
            if cfile.exists():
                out_blocks.append(np.load(cfile))
                continue
            try:
                ctx = mp.get_context("fork")
                chunks = np.array_split(blk, n_workers * 2)
                with ctx.Pool(n_workers) as pool:
                    parts = pool.map(
                        _fit_chunk_worker, [(b, c, wide) for c in chunks if len(c) > 0]
                    )
                res_blk = np.vstack(parts)
            except Exception:
                res_blk = _fit_chunk_worker((b, blk, wide))
            np.save(cfile, res_blk)
            out_blocks.append(res_blk)
        return np.vstack(out_blocks)
    return _fit_chunk_worker((b, sig_arr, wide))


def fit_dstar(
    fit_signals: np.ndarray | Any,
    bvals: np.ndarray | Sequence[float] | None = None,
    wide: bool = False,
) -> np.ndarray:
    """Return per-voxel NLLS D* estimates (mm^2/s) at the cohort's b-scheme."""
    return fit_params(fit_signals, bvals=bvals, wide=wide)[:, 1]


def rail_mask(dstar: np.ndarray, lower: float, upper: float):
    """Boolean rail mask plus separate lower/upper rail masks (NaNs -> not railed)."""
    d = np.asarray(dstar, float)
    finite = np.isfinite(d)
    lo = finite & (d <= lower)
    hi = finite & (d >= upper)
    return (lo | hi), lo, hi


@dataclass
class RailingResult:
    cohort: str
    n_voxels: int
    n_high_snr: int
    snr_floor: float
    bounds: str               # "tight" or "wide"
    lower_rail: float
    upper_rail: float
    frac_railed: float
    frac_lower: float
    frac_upper: float
    n_railed: int
    by_snr: list = field(default_factory=list)
    n_analyzed: int = 0
    subsampled: bool = False

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _strata(snr_hi, railed, lower, upper, dstar_hi):
    out = []
    for lo, hi in SNR_STRATA:
        sel = (snr_hi >= lo) & (snr_hi < hi)
        n = int(sel.sum())
        if n == 0:
            out.append(
                {
                    "lo": lo,
                    "hi": (None if np.isinf(hi) else hi),
                    "n": 0,
                    "frac_railed": None,
                    "frac_lower": None,
                    "frac_upper": None,
                }
            )
            continue
        d = dstar_hi[sel]
        m, ml, mu = rail_mask(d, lower, upper)
        out.append(
            {
                "lo": lo,
                "hi": (None if np.isinf(hi) else hi),
                "n": n,
                "frac_railed": float(np.mean(m)),
                "frac_lower": float(np.mean(ml)),
                "frac_upper": float(np.mean(mu)),
            }
        )
    return out


def analyze_cohort(
    cohort,
    *,
    bounds: str = "tight",
    max_high_snr: int | None = MAX_HIGH_SNR,
    seed: int = GLOBAL_SEED,
) -> RailingResult:
    """Compute the railing diagnostic for one cohort (see :class:`RailingResult`)."""
    R = load_railing()
    snr_floor = float(R["SNR_FLOOR"])
    snrs = np.asarray(cohort.snrs, float)
    roi_idx = np.flatnonzero(snrs >= snr_floor)
    n_total = int(roi_idx.size)

    subsampled = False
    if max_high_snr is not None and n_total > max_high_snr:
        roi_idx = np.sort(make_rng(seed).choice(roi_idx, size=max_high_snr, replace=False))
        subsampled = True

    wide = bounds == "wide"
    signals_hi = cohort.fit_signals[roi_idx]
    params_hi = fit_params(signals_hi, bvals=cohort.bvals, wide=wide)
    d_hi = params_hi[:, 0]
    dstar_hi = params_hi[:, 1]
    f_hi = params_hi[:, 2]
    snr_hi = snrs[roi_idx]

    if wide:
        W = load_wide()
        lower = float(
            W["WIDE_LOW"][1] + W["_RAIL_TOL"] * (W["WIDE_HIGH"][1] - W["WIDE_LOW"][1])
        )
        upper = float(
            W["WIDE_HIGH"][1] - W["_RAIL_TOL"] * (W["WIDE_HIGH"][1] - W["WIDE_LOW"][1])
        )
    else:
        lower = float(R["DSTAR_LOWER_RAIL"])
        upper = float(R["DSTAR_UPPER_RAIL"])

    m, ml, mu = rail_mask(dstar_hi, lower, upper)
    res = RailingResult(
        cohort=cohort.name,
        n_voxels=int(cohort.n_voxels),
        n_high_snr=n_total,
        snr_floor=snr_floor,
        bounds=bounds,
        lower_rail=lower,
        upper_rail=upper,
        frac_railed=float(np.mean(m)),
        frac_lower=float(np.mean(ml)),
        frac_upper=float(np.mean(mu)),
        n_railed=int(np.sum(m)),
        by_snr=_strata(snr_hi, m, lower, upper, dstar_hi),
        n_analyzed=int(roi_idx.size),
        subsampled=subsampled,
    )
    res.railed_hi = m
    res.lower_hi = ml
    res.upper_hi = mu
    res.d_hi = d_hi
    res.dstar_hi = dstar_hi
    res.f_hi = f_hi
    res.snr_hi = snr_hi
    res.signals_hi = signals_hi
    res.roi_idx = roi_idx
    return res
