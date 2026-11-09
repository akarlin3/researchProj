"""The calibration "ruler" — demoted to a scoped secondary diagnostic.

Sextant keeps the ruler, reused **read-only** from ``Fashion/uq/calib.py``, but
scopes it sharply: the ruler is *only meaningful where ground truth exists*
(synthetic / digital-reference data). It cannot be applied to the real
human-abdominal scan, which has no ground-truth (D, D*, f).
"""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace
import numpy as np

from .fashion_reuse import fashion_root

_calib = None

_DEFAULT_LEVELS = np.array([0.50, 0.68, 0.80, 0.90, 0.95], dtype=float)
_Z_BY_LEVEL = {
    0.50: 0.6744897501960817,
    0.68: 0.994457883209753,
    0.80: 1.2815515655446004,
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
}


def _standalone_calib():
    def _z_for_level(lv: float) -> float:
        for k, z in _Z_BY_LEVEL.items():
            if abs(float(lv) - k) < 1e-6:
                return z
        try:
            from scipy.stats import norm
            return float(norm.ppf(0.5 + 0.5 * float(lv)))
        except ImportError:
            return 1.959963984540054

    def _coverage(estimates, truth, sigma, levels=_DEFAULT_LEVELS):
        est = np.asarray(estimates, dtype=float)
        z_err = np.abs(est - truth) / sigma
        return {float(lv): float(np.mean(z_err <= _z_for_level(float(lv)))) for lv in levels}

    def _ece(cov: dict) -> float:
        return float(np.mean([abs(emp - nom) for nom, emp in cov.items()]))

    def _sharpness_rel(sigma, truth, level: float = 0.95) -> float:
        z = _z_for_level(level)
        return float(np.mean(z * np.asarray(sigma, float) / np.maximum(np.abs(truth), 1e-12)))

    return SimpleNamespace(
        LEVELS=_DEFAULT_LEVELS,
        coverage=_coverage,
        ece=_ece,
        sharpness_rel=_sharpness_rel,
    )


def _load_calib():
    global _calib
    if _calib is None:
        try:
            path = fashion_root() / "uq" / "calib.py"
            spec = importlib.util.spec_from_file_location("fashion_uq_calib", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # numpy + scipy.stats only; read-only
            _calib = mod
        except Exception:
            _calib = _standalone_calib()
    return _calib


def requires_ground_truth() -> bool:
    """The ruler scores estimates against TRUTH; without truth it is undefined."""
    return True


def coverage(estimates, truth, sigma, levels=None):
    """Empirical central-interval coverage (Fashion ``uq.calib.coverage``)."""
    c = _load_calib()
    return (
        c.coverage(estimates, truth, sigma)
        if levels is None
        else c.coverage(estimates, truth, sigma, levels)
    )


def ece(cov):
    """Expected calibration error from a coverage dict (Fashion ``uq.calib.ece``)."""
    return _load_calib().ece(cov)


def sharpness_rel(sigma, truth, level: float = 0.95):
    """Relative interval half-width (Fashion ``uq.calib.sharpness_rel``)."""
    return _load_calib().sharpness_rel(sigma, truth, level)


def levels():
    return _load_calib().LEVELS
