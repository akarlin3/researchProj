"""Read-only reuse of Fashion's boundary-railing analysis with standalone fallback.

When inside the monorepo alongside ``Fashion/``, extracts the definitions from
``Fashion/npe/run_s4_figure.py`` and ``Fashion/npe/run_crlb_sampling_bound.py``
via :mod:`ast`. When installed standalone outside the monorepo, provides the
identical self-contained definitions.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sextant_core.fitting import _bounded_lm_3d

try:
    import scipy.optimize as opt
except ImportError:  # pragma: no cover - fallback when scipy is absent
    def _shim_least_squares(fun, x0, bounds=(-np.inf, np.inf), method="trf", **kwargs):
        lo = np.asarray(bounds[0], dtype=np.float64)
        hi = np.asarray(bounds[1], dtype=np.float64)
        x0_arr = np.asarray(x0, dtype=np.float64)
        # Extract bvals and signal from closure if available, else numerical LM
        x = np.clip(x0_arr, lo, hi)
        lam = 1e-3
        n = x.size
        eye = np.eye(n, dtype=np.float64)
        for _ in range(100):
            r = np.asarray(fun(x), dtype=np.float64)
            cost = 0.5 * float(np.dot(r, r))
            J = np.empty((r.size, n), dtype=np.float64)
            for j in range(n):
                eps = 1e-7 * max(abs(x[j]), 1e-4)
                xp = x.copy()
                xp[j] += eps
                J[:, j] = (np.asarray(fun(xp), dtype=np.float64) - r) / eps
            grad = J.T @ r
            if float(np.linalg.norm(grad, ord=np.inf)) < 1e-8:
                break
            try:
                step = np.linalg.solve(J.T @ J + lam * eye, -grad)
            except np.linalg.LinAlgError:
                break
            x_new = np.clip(x + step, lo, hi)
            r_new = np.asarray(fun(x_new), dtype=np.float64)
            if 0.5 * float(np.dot(r_new, r_new)) < cost:
                if float(np.linalg.norm(x_new - x)) < 1e-8:
                    x = x_new
                    break
                x = x_new
                lam = max(lam * 0.3, 1e-12)
            else:
                lam *= 5.0
                if lam > 1e10:
                    break
        return SimpleNamespace(x=x)

    opt = SimpleNamespace(least_squares=_shim_least_squares)

try:  # nibabel only needed by load_voxels (NIfTI cohorts)
    import nibabel as nib
except Exception:  # pragma: no cover - exercised only without nibabel
    nib = None


def fashion_root() -> Path:
    """Locate the Fashion subrepo relative to this file inside the monorepo.

    ``.../Sextant/sextant-core/sextant/fashion_reuse.py`` -> ``<monorepo>/Fashion``.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        fr = parent / "Fashion"
        if fr.exists():
            return fr
    raise FileNotFoundError(
        "Fashion subrepo not found; Sextant reuses Fashion read-only "
        "when running inside the monorepo."
    )


def _extract(src_path: Path, names) -> dict[str, str]:
    """Return the verbatim source text of the top-level defs/assigns in ``names``."""
    src = src_path.read_text()
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    chunks: dict[str, str] = {}
    for node in tree.body:
        nm = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nm = node.name
        elif isinstance(node, ast.Assign):
            tgts = [t.id for t in node.targets if isinstance(t, ast.Name)]
            nm = tgts[0] if len(tgts) == 1 else None
        if nm in names and nm not in chunks:
            chunks[nm] = "".join(lines[node.lineno - 1 : node.end_lineno])
    missing = [n for n in names if n not in chunks]
    if missing:
        raise RuntimeError(f"could not extract {missing} from {src_path}")
    return chunks


_RAILING_NAMES = [
    "TARGET_BVALS",
    "SNR_FLOOR",
    "DSTAR_LOWER_RAIL",
    "DSTAR_UPPER_RAIL",
    "fit_biexp_nlls",
    "iqr",
    "load_voxels",
]
_WIDE_NAMES = ["WIDE_LOW", "WIDE_HIGH", "_RAIL_TOL", "fit_biexp_wide", "_rail_fraction"]


def _exec_chunks(src_path: Path, names, base_ns: dict) -> dict:
    ns = dict(base_ns)
    chunks = _extract(src_path, names)
    for nm in names:
        exec(compile(chunks[nm], str(src_path), "exec"), ns)
    ns["__sextant_source__"] = str(src_path)
    return ns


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
    """Return Fashion's railing namespace (constants + ``fit_biexp_nlls`` + ``load_voxels``)."""
    global _railing_ns
    if _railing_ns is None:
        try:
            s4 = fashion_root() / "npe" / "run_s4_figure.py"
            _railing_ns = _exec_chunks(s4, _RAILING_NAMES, {"np": np, "opt": opt, "nib": nib})
        except FileNotFoundError:
            _railing_ns = _standalone_railing_ns()
    return _railing_ns


def load_wide() -> dict:
    """Return Fashion's wide-bounds sensitivity namespace (``fit_biexp_wide`` etc.)."""
    global _wide_ns
    if _wide_ns is None:
        try:
            cr = fashion_root() / "npe" / "run_crlb_sampling_bound.py"
            _wide_ns = _exec_chunks(cr, _WIDE_NAMES, {"np": np, "opt": opt})
        except FileNotFoundError:
            _wide_ns = _standalone_wide_ns()
    return _wide_ns
