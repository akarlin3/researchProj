"""Evaluation metrics for point accuracy, probabilistic scoring, coverage, and calibration."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ledger.data import AlignedForecastRecord, assert_no_lookahead


def _validate_equal_length(a: Sequence[float], b: Sequence[float], label: str) -> int:
    if len(a) != len(b):
        raise ValueError(f"{label}: sequence lengths differ ({len(a)} vs {len(b)}).")
    if len(a) == 0:
        raise ValueError(f"{label}: sequences must be non-empty.")
    return len(a)


def _validate_binary_probs(
    y_binary: Sequence[int], probs: Sequence[float]
) -> Tuple[List[int], List[float]]:
    _validate_equal_length(y_binary, probs, "probabilistic_scoring")
    ys: List[int] = []
    ps: List[float] = []
    for y, p in zip(y_binary, probs):
        if y not in (0, 1):
            raise ValueError(f"Binary targets must be 0 or 1, got {y!r}.")
        pf = float(p)
        if not (0.0 <= pf <= 1.0) or math.isnan(pf):
            raise ValueError(f"Probabilities must lie in [0, 1], got {p!r}.")
        ys.append(int(y))
        ps.append(pf)
    return ys, ps


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean Absolute Error (percentage points)."""
    n = _validate_equal_length(y_true, y_pred, "mae")
    return sum(abs(float(t) - float(p)) for t, p in zip(y_true, y_pred)) / n


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Root Mean Squared Error (percentage points)."""
    n = _validate_equal_length(y_true, y_pred, "rmse")
    mse = sum((float(t) - float(p)) ** 2 for t, p in zip(y_true, y_pred)) / n
    return math.sqrt(mse)


def bias(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean signed forecast error ``mean(y_pred - y_true)``."""
    n = _validate_equal_length(y_true, y_pred, "bias")
    return sum(float(p) - float(t) for t, p in zip(y_true, y_pred)) / n


def brier_score(y_binary: Sequence[int], probs: Sequence[float]) -> float:
    """Strictly proper Brier score for binary threshold events."""
    ys, ps = _validate_binary_probs(y_binary, probs)
    return sum((p - y) ** 2 for y, p in zip(ys, ps)) / len(ys)


def log_loss(
    y_binary: Sequence[int], probs: Sequence[float], eps: float = 1e-12
) -> float:
    """Strictly proper binary log loss (cross-entropy)."""
    ys, ps = _validate_binary_probs(y_binary, probs)
    total = 0.0
    for y, p in zip(ys, ps):
        pc = min(max(p, eps), 1.0 - eps)
        total += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
    return total / len(ys)


def brier_decomposition(
    y_binary: Sequence[int], probs: Sequence[float], n_bins: int = 10
) -> Dict[str, float]:
    """Murphy decomposition of binned Brier score into reliability, resolution, uncertainty.

    For bin-averaged probabilities ``p_k``:
    ``brier_binned = reliability - resolution + uncertainty``.
    When probabilities are discrete and each unique value falls in its own bin,
    ``brier == brier_binned == reliability - resolution + uncertainty`` exactly.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    ys, ps = _validate_binary_probs(y_binary, probs)
    n = len(ys)
    base_rate = sum(ys) / n
    uncertainty = base_rate * (1.0 - base_rate)

    bins: List[List[Tuple[int, float]]] = [[] for _ in range(n_bins)]
    for y, p in zip(ys, ps):
        idx = min(int(p * n_bins), n_bins - 1)
        bins[idx].append((y, p))

    reliability = 0.0
    resolution = 0.0
    brier_binned = 0.0
    for bucket in bins:
        if not bucket:
            continue
        nk = len(bucket)
        p_bar = sum(p for _, p in bucket) / nk
        o_bar = sum(y for y, _ in bucket) / nk
        reliability += (nk / n) * (p_bar - o_bar) ** 2
        resolution += (nk / n) * (o_bar - base_rate) ** 2
        brier_binned += sum((p_bar - y) ** 2 for y, _ in bucket) / n

    raw_brier = brier_score(ys, ps)
    return {
        "brier": raw_brier,
        "brier_binned": brier_binned,
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
    }


@dataclass(frozen=True)
class CoverageResult:
    """Empirical prediction-interval coverage and Winkler score summary."""

    nominal_level: float
    empirical_coverage: float
    coverage_gap: float
    mean_width: float
    winkler_score: float
    count: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def interval_coverage(
    y_true: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    nominal_level: float,
) -> CoverageResult:
    """Evaluate empirical interval coverage against ``nominal_level`` and Winkler score.

    The Winkler (interval) score for a central ``(1 - alpha)`` interval ``[l, u]`` is:
    ``(u - l) + (2 / alpha) * max(l - y, 0) + (2 / alpha) * max(y - u, 0)``.
    Lower Winkler score is better; it is a strictly proper scoring rule for quantiles.
    """
    n = _validate_equal_length(y_true, lower, "interval_coverage(lower)")
    _validate_equal_length(y_true, upper, "interval_coverage(upper)")
    if not (0.0 < nominal_level < 1.0):
        raise ValueError(f"nominal_level must lie in (0, 1), got {nominal_level}.")

    alpha = 1.0 - nominal_level
    covered = 0
    total_width = 0.0
    total_winkler = 0.0

    for y, lo, hi in zip(y_true, lower, upper):
        yf, lof, hif = float(y), float(lo), float(hi)
        if lof > hif:
            raise ValueError(f"Invalid interval [{lof}, {hif}]: lower > upper.")
        width = hif - lof
        total_width += width
        if lof <= yf <= hif:
            covered += 1
            penalty = 0.0
        elif yf < lof:
            penalty = (2.0 / alpha) * (lof - yf)
        else:
            penalty = (2.0 / alpha) * (yf - hif)
        total_winkler += width + penalty

    emp_cov = covered / n
    return CoverageResult(
        nominal_level=nominal_level,
        empirical_coverage=emp_cov,
        coverage_gap=emp_cov - nominal_level,
        mean_width=total_width / n,
        winkler_score=total_winkler / n,
        count=n,
    )


@dataclass(frozen=True)
class CalibrationBin:
    """Single probability calibration bin."""

    bin_index: int
    lower: float
    upper: float
    count: int
    mean_predicted: float
    empirical_rate: float
    abs_gap: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationResult:
    """Expected and Maximum Calibration Error summary."""

    ece: float
    mce: float
    count: int
    bins: Tuple[CalibrationBin, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "ece": self.ece,
            "mce": self.mce,
            "count": self.count,
            "bins": [b.to_dict() for b in self.bins],
        }


def expected_calibration_error(
    y_binary: Sequence[int], probs: Sequence[float], n_bins: int = 10
) -> CalibrationResult:
    """Compute uniform-bin Expected Calibration Error (ECE) and Maximum Calibration Error."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    ys, ps = _validate_binary_probs(y_binary, probs)
    n = len(ys)

    buckets: List[List[Tuple[int, float]]] = [[] for _ in range(n_bins)]
    for y, p in zip(ys, ps):
        idx = min(int(p * n_bins), n_bins - 1)
        buckets[idx].append((y, p))

    ece = 0.0
    mce = 0.0
    bin_summaries: List[CalibrationBin] = []
    for idx, bucket in enumerate(buckets):
        if not bucket:
            continue
        nk = len(bucket)
        mean_p = sum(p for _, p in bucket) / nk
        emp_r = sum(y for y, _ in bucket) / nk
        gap = abs(mean_p - emp_r)
        ece += (nk / n) * gap
        mce = max(mce, gap)
        bin_summaries.append(
            CalibrationBin(
                bin_index=idx,
                lower=idx / n_bins,
                upper=(idx + 1) / n_bins,
                count=nk,
                mean_predicted=mean_p,
                empirical_rate=emp_r,
                abs_gap=gap,
            )
        )

    return CalibrationResult(ece=ece, mce=mce, count=n, bins=tuple(bin_summaries))


def _summarize_slice(
    records: Sequence[AlignedForecastRecord], n_bins: int = 10
) -> Dict[str, object]:
    """Compute full point, probabilistic, interval, and calibration metrics on a slice."""
    y_true = [rec.realized_target_pct for rec in records]
    y_pred = [rec.expectation.point_forecast for rec in records]
    y_bin = [rec.realized_above_threshold for rec in records]
    probs = [rec.expectation.prob_above_threshold for rec in records]
    lowers = [rec.expectation.lower_bound for rec in records]
    uppers = [rec.expectation.upper_bound for rec in records]
    nominal = records[0].expectation.nominal_level

    cov = interval_coverage(y_true, lowers, uppers, nominal_level=nominal)
    cal = expected_calibration_error(y_bin, probs, n_bins=n_bins)
    decomp = brier_decomposition(y_bin, probs, n_bins=n_bins)

    return {
        "count": len(records),
        "mae": round(mae(y_true, y_pred), 6),
        "rmse": round(rmse(y_true, y_pred), 6),
        "bias": round(bias(y_true, y_pred), 6),
        "brier_score": round(brier_score(y_bin, probs), 6),
        "log_loss": round(log_loss(y_bin, probs), 6),
        "brier_reliability": round(decomp["reliability"], 6),
        "brier_resolution": round(decomp["resolution"], 6),
        "brier_uncertainty": round(decomp["uncertainty"], 6),
        "nominal_level": round(cov.nominal_level, 6),
        "empirical_coverage": round(cov.empirical_coverage, 6),
        "coverage_gap": round(cov.coverage_gap, 6),
        "mean_interval_width": round(cov.mean_width, 6),
        "winkler_score": round(cov.winkler_score, 6),
        "ece": round(cal.ece, 6),
        "mce": round(cal.mce, 6),
        "event_base_rate": round(sum(y_bin) / len(y_bin), 6),
    }


def _build_regime_horizon_diagnostics(
    by_origin_regime: Mapping[str, Mapping[str, object]],
    by_horizon: Mapping[str, Mapping[str, object]],
) -> Dict[str, object]:
    """Compute cross-regime and cross-horizon calibration contrast diagnostics."""
    diagnostics: Dict[str, object] = {}

    if by_origin_regime:
        min_mae_reg = min(by_origin_regime, key=lambda r: float(by_origin_regime[r]["mae"]))
        max_mae_reg = max(by_origin_regime, key=lambda r: float(by_origin_regime[r]["mae"]))
        min_cov_reg = min(
            by_origin_regime,
            key=lambda r: float(by_origin_regime[r]["empirical_coverage"]),
        )
        max_cov_reg = max(
            by_origin_regime,
            key=lambda r: float(by_origin_regime[r]["empirical_coverage"]),
        )
        diagnostics["regime_mae_range"] = {
            "min_regime": min_mae_reg,
            "min_mae": float(by_origin_regime[min_mae_reg]["mae"]),
            "max_regime": max_mae_reg,
            "max_mae": float(by_origin_regime[max_mae_reg]["mae"]),
            "spread": round(
                float(by_origin_regime[max_mae_reg]["mae"])
                - float(by_origin_regime[min_mae_reg]["mae"]),
                6,
            ),
        }
        diagnostics["regime_coverage_range"] = {
            "min_regime": min_cov_reg,
            "min_coverage": float(by_origin_regime[min_cov_reg]["empirical_coverage"]),
            "worst_coverage_gap": float(by_origin_regime[min_cov_reg]["coverage_gap"]),
            "max_regime": max_cov_reg,
            "max_coverage": float(by_origin_regime[max_cov_reg]["empirical_coverage"]),
        }

        if "anchored_low" in by_origin_regime and "surge" in by_origin_regime:
            anch = by_origin_regime["anchored_low"]
            surg = by_origin_regime["surge"]
            anch_mae = float(anch["mae"])
            anch_rmse = float(anch["rmse"])
            diagnostics["anchored_vs_surge"] = {
                "mae_ratio": round(
                    float(surg["mae"]) / anch_mae if anch_mae > 0.0 else 0.0, 6
                ),
                "rmse_ratio": round(
                    float(surg["rmse"]) / anch_rmse if anch_rmse > 0.0 else 0.0, 6
                ),
                "coverage_drop": round(
                    float(surg["empirical_coverage"])
                    - float(anch["empirical_coverage"]),
                    6,
                ),
                "brier_diff": round(
                    float(surg["brier_score"]) - float(anch["brier_score"]), 6
                ),
                "log_loss_diff": round(
                    float(surg["log_loss"]) - float(anch["log_loss"]), 6
                ),
            }

    if by_horizon:
        min_h_cov = min(
            by_horizon, key=lambda h: float(by_horizon[h]["empirical_coverage"])
        )
        max_h_cov = max(
            by_horizon, key=lambda h: float(by_horizon[h]["empirical_coverage"])
        )
        diagnostics["horizon_coverage_range"] = {
            "min_horizon": min_h_cov,
            "min_coverage": float(by_horizon[min_h_cov]["empirical_coverage"]),
            "max_horizon": max_h_cov,
            "max_coverage": float(by_horizon[max_h_cov]["empirical_coverage"]),
        }

    return diagnostics


def _threshold_view(summary: Mapping[str, object]) -> Dict[str, object]:
    """Extract threshold-probability calibration fields from a slice summary."""
    return {
        "count": int(summary["count"]),
        "brier_score": float(summary["brier_score"]),
        "log_loss": float(summary["log_loss"]),
        "brier_reliability": float(summary["brier_reliability"]),
        "brier_resolution": float(summary["brier_resolution"]),
        "brier_uncertainty": float(summary["brier_uncertainty"]),
        "ece": float(summary["ece"]),
        "mce": float(summary["mce"]),
        "event_base_rate": float(summary["event_base_rate"]),
    }


def _slice_delta(
    lhs: Mapping[str, object], rhs: Mapping[str, object]
) -> Dict[str, float]:
    """Compute ``lhs - rhs`` comparison deltas across core calibration metrics."""
    return {
        "mae_diff": round(float(lhs["mae"]) - float(rhs["mae"]), 6),
        "rmse_diff": round(float(lhs["rmse"]) - float(rhs["rmse"]), 6),
        "coverage_diff": round(
            float(lhs["empirical_coverage"]) - float(rhs["empirical_coverage"]), 6
        ),
        "brier_diff": round(float(lhs["brier_score"]) - float(rhs["brier_score"]), 6),
        "log_loss_diff": round(float(lhs["log_loss"]) - float(rhs["log_loss"]), 6),
        "ece_diff": round(float(lhs["ece"]) - float(rhs["ece"]), 6),
    }


def _build_cross_slice_comparisons(
    overall: Mapping[str, object],
    by_source_type: Mapping[str, Mapping[str, object]],
    by_origin_regime: Mapping[str, Mapping[str, object]],
    by_horizon: Mapping[str, Mapping[str, object]],
    by_source_type_regime: Mapping[str, Mapping[str, object]],
    by_source_type_horizon: Mapping[str, Mapping[str, object]],
    by_slice_regime_horizon: Mapping[str, Mapping[str, object]],
) -> Dict[str, object]:
    """Build structured comparisons across market, survey, and threshold slices."""
    slices: Dict[str, object] = {}
    for st in ("market", "survey"):
        if st in by_source_type:
            slices[st] = {
                "overall": dict(by_source_type[st]),
                "by_origin_regime": {
                    k.split("__", 1)[1]: dict(v)
                    for k, v in sorted(by_source_type_regime.items())
                    if k.startswith(f"{st}__")
                },
                "by_horizon": {
                    k.split("__", 1)[1]: dict(v)
                    for k, v in sorted(
                        by_source_type_horizon.items(),
                        key=lambda kv: int(kv[0].split("__", 1)[1].rstrip("Y")),
                    )
                    if k.startswith(f"{st}__")
                },
            }

    slices["threshold"] = {
        "overall": _threshold_view(overall),
        "by_origin_regime": {
            reg: _threshold_view(val) for reg, val in sorted(by_origin_regime.items())
        },
        "by_horizon": {
            hor: _threshold_view(val) for hor, val in by_horizon.items()
        },
    }

    market_vs_survey: Dict[str, object] = {}
    if "market" in by_source_type and "survey" in by_source_type:
        market_vs_survey["overall"] = _slice_delta(
            by_source_type["market"], by_source_type["survey"]
        )
        m_regs = slices["market"]["by_origin_regime"]
        s_regs = slices["survey"]["by_origin_regime"]
        shared_regs = sorted(set(m_regs.keys()) & set(s_regs.keys()))
        market_vs_survey["by_origin_regime"] = {
            reg: _slice_delta(m_regs[reg], s_regs[reg]) for reg in shared_regs
        }
        m_hors = slices["market"]["by_horizon"]
        s_hors = slices["survey"]["by_horizon"]
        shared_hors = sorted(
            set(m_hors.keys()) & set(s_hors.keys()),
            key=lambda h: int(h.rstrip("Y")),
        )
        market_vs_survey["by_horizon"] = {
            hor: _slice_delta(m_hors[hor], s_hors[hor]) for hor in shared_hors
        }

    return {
        "slices": slices,
        "market_vs_survey": market_vs_survey,
        "by_slice_regime_horizon": dict(by_slice_regime_horizon),
    }


def evaluate_records(
    records: Sequence[AlignedForecastRecord], n_bins: int = 10
) -> Dict[str, object]:
    """Evaluate aligned forecast records overall, by horizon, source, source_type, regime, and transition."""
    if not records:
        raise ValueError("Cannot evaluate an empty record sequence.")

    by_horizon: Dict[str, List[AlignedForecastRecord]] = {}
    by_source: Dict[str, List[AlignedForecastRecord]] = {}
    by_source_type: Dict[str, List[AlignedForecastRecord]] = {}
    by_regime: Dict[str, List[AlignedForecastRecord]] = {}
    by_regime_horizon: Dict[str, List[AlignedForecastRecord]] = {}
    by_source_type_regime: Dict[str, List[AlignedForecastRecord]] = {}
    by_source_type_horizon: Dict[str, List[AlignedForecastRecord]] = {}
    by_slice_regime_horizon: Dict[str, List[AlignedForecastRecord]] = {}
    by_transition: Dict[str, List[AlignedForecastRecord]] = {}
    by_transition_horizon: Dict[str, List[AlignedForecastRecord]] = {}

    for rec in records:
        h_key = rec.expectation.horizon_label
        s_key = rec.expectation.source_id
        st_key = rec.expectation.source_type
        r_key = rec.origin_regime or "unlabeled"
        t_key = "regime_transition" if rec.is_regime_transition else "steady_regime"
        by_horizon.setdefault(h_key, []).append(rec)
        by_source.setdefault(s_key, []).append(rec)
        by_source_type.setdefault(st_key, []).append(rec)
        by_regime.setdefault(r_key, []).append(rec)
        by_regime_horizon.setdefault(f"{r_key}__{h_key}", []).append(rec)
        by_source_type_regime.setdefault(f"{st_key}__{r_key}", []).append(rec)
        by_source_type_horizon.setdefault(f"{st_key}__{h_key}", []).append(rec)
        by_slice_regime_horizon.setdefault(
            f"{st_key}__{r_key}__{h_key}", []
        ).append(rec)
        by_transition.setdefault(t_key, []).append(rec)
        by_transition_horizon.setdefault(f"{t_key}__{h_key}", []).append(rec)

    overall_summary = _summarize_slice(records, n_bins=n_bins)
    source_type_summary = {
        key: _summarize_slice(by_source_type[key], n_bins=n_bins)
        for key in sorted(by_source_type.keys())
    }
    horizon_summary = {
        key: _summarize_slice(by_horizon[key], n_bins=n_bins)
        for key in sorted(by_horizon.keys(), key=lambda s: int(s.rstrip("Y")))
    }
    regime_summary = {
        key: _summarize_slice(by_regime[key], n_bins=n_bins)
        for key in sorted(by_regime.keys())
    }
    source_type_regime_summary = {
        key: _summarize_slice(by_source_type_regime[key], n_bins=n_bins)
        for key in sorted(by_source_type_regime.keys())
    }
    source_type_horizon_summary = {
        key: _summarize_slice(by_source_type_horizon[key], n_bins=n_bins)
        for key in sorted(by_source_type_horizon.keys())
    }
    slice_regime_horizon_summary = {
        key: _summarize_slice(by_slice_regime_horizon[key], n_bins=n_bins)
        for key in sorted(by_slice_regime_horizon.keys())
    }
    transition_summary = {
        key: _summarize_slice(by_transition[key], n_bins=n_bins)
        for key in sorted(by_transition.keys())
    }
    transition_horizon_summary = {
        key: _summarize_slice(by_transition_horizon[key], n_bins=n_bins)
        for key in sorted(by_transition_horizon.keys())
    }

    diagnostics = _build_regime_horizon_diagnostics(regime_summary, horizon_summary)
    if (
        "regime_transition" in transition_summary
        and "steady_regime" in transition_summary
    ):
        diagnostics["transition_vs_steady"] = _slice_delta(
            transition_summary["regime_transition"],
            transition_summary["steady_regime"],
        )

    return {
        "overall": overall_summary,
        "by_source_type": source_type_summary,
        "by_horizon": horizon_summary,
        "by_source": {
            key: _summarize_slice(by_source[key], n_bins=n_bins)
            for key in sorted(by_source.keys())
        },
        "by_origin_regime": regime_summary,
        "by_regime_and_horizon": {
            key: _summarize_slice(by_regime_horizon[key], n_bins=n_bins)
            for key in sorted(by_regime_horizon.keys())
        },
        "by_source_type_and_regime": source_type_regime_summary,
        "by_source_type_and_horizon": source_type_horizon_summary,
        "by_transition_status": transition_summary,
        "by_transition_and_horizon": transition_horizon_summary,
        "cross_slice_comparisons": _build_cross_slice_comparisons(
            overall=overall_summary,
            by_source_type=source_type_summary,
            by_origin_regime=regime_summary,
            by_horizon=horizon_summary,
            by_source_type_regime=source_type_regime_summary,
            by_source_type_horizon=source_type_horizon_summary,
            by_slice_regime_horizon=slice_regime_horizon_summary,
        ),
        "diagnostics": diagnostics,
    }


def _normal_cdf_local(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def evaluate_threshold_cutoffs(
    records: Sequence[AlignedForecastRecord],
    thresholds: Sequence[float] = (2.0, 3.0, 4.0),
    n_bins: int = 10,
) -> Dict[str, Dict[str, object]]:
    """Evaluate proper binary threshold scoring & Murphy decomposition across multiple inflation cutoffs.

    For a record whose stored ``threshold_pct`` matches ``thr`` within ``1e-9``, uses
    ``prob_above_threshold`` verbatim; otherwise computes the Gaussian exceedance
    probability implied by ``(point_forecast, uncertainty_std)``.
    """
    if not records:
        raise ValueError("Cannot evaluate threshold cutoffs on an empty sequence.")
    out: Dict[str, Dict[str, object]] = {}
    for thr in thresholds:
        thr_f = float(thr)
        ys: List[int] = []
        ps: List[float] = []
        for rec in records:
            ys.append(int(rec.realized_target_pct > thr_f))
            if math.isclose(rec.expectation.threshold_pct, thr_f, abs_tol=1e-9):
                p = rec.expectation.prob_above_threshold
            else:
                z = (thr_f - rec.expectation.point_forecast) / rec.expectation.uncertainty_std
                p = min(max(1.0 - _normal_cdf_local(z), 1e-4), 1.0 - 1e-4)
            ps.append(p)
        decomp = brier_decomposition(ys, ps, n_bins=n_bins)
        cal = expected_calibration_error(ys, ps, n_bins=n_bins)
        unc = decomp["uncertainty"]
        bss = (1.0 - decomp["brier"] / unc) if unc > 0.0 else 0.0
        key = f"gt_{thr_f:.1f}pct"
        out[key] = {
            "threshold_pct": thr_f,
            "count": len(records),
            "event_base_rate": round(sum(ys) / len(ys), 6),
            "brier_score": round(decomp["brier"], 6),
            "brier_binned": round(decomp["brier_binned"], 6),
            "brier_reliability": round(decomp["reliability"], 6),
            "brier_resolution": round(decomp["resolution"], 6),
            "brier_uncertainty": round(unc, 6),
            "brier_skill_score": round(bss, 6),
            "log_loss": round(log_loss(ys, ps), 6),
            "ece": round(cal.ece, 6),
            "mce": round(cal.mce, 6),
        }
    return out


CANONICAL_HISTORICAL_EPISODES: Tuple[Tuple[str, str, str, str], ...] = (
    ("volcker_1978_1984", "Volcker Disinflation (1978--1984)", "1978-01", "1984-12"),
    ("great_moderation_1985_2007", "Great Moderation (1985--2007)", "1985-01", "2007-12"),
    ("gfc_2008_2010", "GFC & Recovery (2008--2010)", "2008-01", "2010-12"),
    ("low_inflation_2011_2019", "Low-Inflation Decade (2011--2019)", "2011-01", "2019-12"),
    ("pandemic_surge_2020_2022", "Pandemic & Inflation Surge (2020--2022)", "2020-01", "2022-12"),
    ("surge_2021_2022", "2021--2022 Inflation Surge", "2021-01", "2022-12"),
    ("disinflation_2023_2024", "2023--2024 Disinflation", "2023-01", "2024-12"),
)


def evaluate_historical_episodes(
    records: Sequence[AlignedForecastRecord],
    n_bins: int = 10,
) -> Dict[str, Dict[str, object]]:
    """Evaluate aligned forecast records across canonical US macroeconomic episodes."""
    out: Dict[str, Dict[str, object]] = {}
    for key, label, start_p, end_p in CANONICAL_HISTORICAL_EPISODES:
        subset = [
            rec
            for rec in records
            if start_p <= rec.expectation.origin_period <= end_p
        ]
        if not subset:
            continue
        summary = _summarize_slice(subset, n_bins=n_bins)
        horizons = sorted(
            {rec.expectation.horizon_label for rec in subset},
            key=lambda h: int(h.rstrip("Y")),
        )
        out[key] = {
            "label": label,
            "start_period": start_p,
            "end_period": end_p,
            "horizons_present": horizons,
            **summary,
        }
    return out


def evaluate_asymmetric_decision_loss(
    records: Sequence[AlignedForecastRecord],
    quantiles: Sequence[float] = (0.25, 0.50, 0.75),
    cost_loss_ratios: Sequence[float] = (0.10, 0.25, 0.50),
) -> Dict[str, object]:
    """Compute asymmetric tick (pinball) loss and binary cost-loss economic value (Murphy 1977)."""
    if not records:
        raise ValueError("Cannot compute decision loss on an empty sequence.")
    n = len(records)

    tick_loss: Dict[str, float] = {}
    for tau in quantiles:
        tau_f = float(tau)
        total = 0.0
        for rec in records:
            err = rec.realized_target_pct - rec.expectation.point_forecast
            total += (tau_f * err) if err >= 0.0 else ((tau_f - 1.0) * err)
        tick_loss[f"tau_{int(round(tau_f * 100)):02d}"] = round(total / n, 6)

    # Cost-loss decision framework on >threshold_pct event:
    # Act whenever prob_above_threshold >= r = C/L.
    # Expense(forecast) = mean(r * I(p>=r) + (1 - I(p>=r)) * y)
    # Expense(climatology) = min(r, base_rate)
    # Expense(perfect) = r * base_rate
    # Economic Value V(r) = (E_clim - E_fcst) / (E_clim - E_perf)
    ys = [rec.realized_above_threshold for rec in records]
    ps = [rec.expectation.prob_above_threshold for rec in records]
    base_rate = sum(ys) / n
    cost_loss: Dict[str, Dict[str, float]] = {}
    for ratio in cost_loss_ratios:
        r = float(ratio)
        e_fcst = sum((r if p >= r else float(y)) for y, p in zip(ys, ps)) / n
        e_clim = min(r, base_rate)
        e_perf = r * base_rate
        denom = e_clim - e_perf
        value = ((e_clim - e_fcst) / denom) if denom > 1e-12 else 0.0
        cost_loss[f"ratio_{int(round(r * 100)):02d}"] = {
            "cost_loss_ratio": r,
            "mean_expense": round(e_fcst, 6),
            "climatology_expense": round(e_clim, 6),
            "perfect_expense": round(e_perf, 6),
            "economic_value": round(value, 6),
        }

    return {
        "count": n,
        "tick_loss": tick_loss,
        "cost_loss": cost_loss,
    }


def _find_non_finite(obj: object, prefix: str = "") -> List[str]:
    """Recursively collect keys containing NaN or +/-inf floats."""
    bad: List[str] = []
    if isinstance(obj, bool):
        return bad
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            bad.append(f"{prefix}={obj!r}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            bad.extend(_find_non_finite(v, path))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            bad.extend(_find_non_finite(item, f"{prefix}[{idx}]"))
    return bad


def verify_consistency(
    records: Sequence[AlignedForecastRecord],
    metrics_or_payload: Mapping[str, object],
    n_bins: int = 10,
    tol: float = 1e-4,
    raise_on_error: bool = True,
) -> Dict[str, object]:
    """Verify summary metrics match underlying observations with zero NaN/inf and zero look-ahead.

    Checks performed:
    1. ``finite_values``: no NaN or +/-inf anywhere in the metrics payload.
    2. ``count_conservation``: every stratified partition sums to ``len(records)``.
    3. ``partition_weighted_aggregation``: weighted averages of linear metrics
       (MAE, bias, Brier, log loss, coverage, width, Winkler, base rate) and
       quadratic RMSE across each partition reconstruct ``overall`` within ``tol``,
       and ``coverage_gap == empirical_coverage - nominal_level`` on every slice.
    4. ``per_observation_match``: recomputing ``overall`` directly from ``records``
       matches ``metrics["overall"]`` within ``tol``.
    5. ``causal_vintage_alignment``: every record satisfies
       ``known_release_date <= as_of_date < target_end_release_date``.
    """
    metrics = (
        metrics_or_payload["metrics"]
        if "metrics" in metrics_or_payload
        and isinstance(metrics_or_payload["metrics"], Mapping)
        else metrics_or_payload
    )

    errors: List[str] = []

    # 1. Finite numeric check
    non_finite = _find_non_finite(metrics, "metrics")
    if non_finite:
        errors.append(f"Non-finite values detected: {', '.join(non_finite[:5])}")

    # 2. Count conservation across all partitions
    overall = metrics.get("overall")
    if not isinstance(overall, Mapping):
        errors.append("Missing 'overall' summary dictionary.")
        overall = {}

    expected_n = len(records)
    if overall.get("count") != expected_n:
        errors.append(
            f"Count mismatch: overall.count={overall.get('count')} != len(records)={expected_n}."
        )

    partition_names = (
        "by_source_type",
        "by_horizon",
        "by_source",
        "by_origin_regime",
        "by_regime_and_horizon",
        "by_source_type_and_regime",
        "by_source_type_and_horizon",
        "by_transition_status",
        "by_transition_and_horizon",
    )
    count_ok = overall.get("count") == expected_n
    for pname in partition_names:
        part = metrics.get(pname)
        if not isinstance(part, Mapping):
            continue
        part_sum = sum(int(s["count"]) for s in part.values())
        if part_sum != expected_n:
            count_ok = False
            errors.append(
                f"Partition {pname} count sum {part_sum} != expected {expected_n}."
            )

    # 3. Weighted aggregation & coverage-gap identity across partitions
    agg_ok = True
    linear_keys = (
        "mae",
        "bias",
        "brier_score",
        "log_loss",
        "empirical_coverage",
        "mean_interval_width",
        "winkler_score",
        "event_base_rate",
    )
    for pname in (
        "by_source_type",
        "by_horizon",
        "by_source",
        "by_origin_regime",
        "by_transition_status",
    ):
        part = metrics.get(pname)
        if not isinstance(part, Mapping) or not part or expected_n == 0:
            continue
        for slice_name, s in part.items():
            gap_err = abs(
                (float(s["empirical_coverage"]) - float(s["nominal_level"]))
                - float(s["coverage_gap"])
            )
            if gap_err > tol:
                agg_ok = False
                errors.append(
                    f"Coverage gap identity mismatch in {pname}.{slice_name}: err={gap_err:.6g}"
                )
        for mkey in linear_keys:
            if mkey not in overall:
                continue
            weighted = sum(
                int(s["count"]) * float(s[mkey]) for s in part.values()
            ) / expected_n
            if abs(weighted - float(overall[mkey])) > tol:
                agg_ok = False
                errors.append(
                    f"Weighted {mkey} mismatch for {pname}: {weighted:.6f} vs overall {float(overall[mkey]):.6f}"
                )
        if "rmse" in overall:
            weighted_mse = sum(
                int(s["count"]) * (float(s["rmse"]) ** 2) for s in part.values()
            ) / expected_n
            recon_rmse = math.sqrt(max(weighted_mse, 0.0))
            if abs(recon_rmse - float(overall["rmse"])) > tol:
                agg_ok = False
                errors.append(
                    f"Weighted rmse mismatch for {pname}: {recon_rmse:.6f} vs overall {float(overall['rmse']):.6f}"
                )

    # 4. Direct per-observation recomputation match
    obs_ok = True
    if records and overall:
        recomputed = _summarize_slice(records, n_bins=n_bins)
        for mkey in (
            "mae",
            "rmse",
            "bias",
            "brier_score",
            "log_loss",
            "empirical_coverage",
            "coverage_gap",
            "winkler_score",
            "ece",
        ):
            if mkey in overall and abs(
                float(recomputed[mkey]) - float(overall[mkey])
            ) > tol:
                obs_ok = False
                errors.append(
                    f"Per-observation {mkey} mismatch: recomputed={recomputed[mkey]} vs reported={overall[mkey]}"
                )

    # 5. Strict causal vintage alignment on every record
    causal_ok = True
    for idx, rec in enumerate(records):
        if rec.expectation.as_of_date >= rec.target_end_release_date:
            causal_ok = False
            errors.append(
                f"Record {idx} target look-ahead: as_of={rec.expectation.as_of_date} >= target_release={rec.target_end_release_date}"
            )
            break
        if rec.known_release_date is not None:
            try:
                assert_no_lookahead(rec.expectation.as_of_date, rec.known_release_date)
            except ValueError as exc:
                causal_ok = False
                errors.append(f"Record {idx} vintage look-ahead: {exc}")
                break

    # 6. Cross-slice comparison consistency (market, survey, threshold)
    cross_ok = True
    cross = metrics.get("cross_slice_comparisons")
    if isinstance(cross, Mapping):
        by_srh = cross.get("by_slice_regime_horizon")
        if isinstance(by_srh, Mapping):
            srh_sum = sum(int(s["count"]) for s in by_srh.values())
            if srh_sum != expected_n:
                cross_ok = False
                errors.append(
                    f"cross_slice_comparisons.by_slice_regime_horizon count sum {srh_sum} != {expected_n}."
                )

        slices_map = cross.get("slices")
        if isinstance(slices_map, Mapping):
            thresh = slices_map.get("threshold")
            if isinstance(thresh, Mapping) and isinstance(thresh.get("overall"), Mapping):
                if int(thresh["overall"]["count"]) != expected_n:
                    cross_ok = False
                    errors.append(
                        f"threshold slice count {thresh['overall']['count']} != {expected_n}."
                    )
                for mkey in ("brier_score", "log_loss", "ece"):
                    if mkey in overall and abs(
                        float(thresh["overall"][mkey]) - float(overall[mkey])
                    ) > tol:
                        cross_ok = False
                        errors.append(
                            f"threshold.{mkey} mismatch vs overall."
                        )

            mvs = cross.get("market_vs_survey")
            if (
                isinstance(mvs, Mapping)
                and "market" in slices_map
                and "survey" in slices_map
            ):
                m_slice = slices_map["market"]
                s_slice = slices_map["survey"]
                if isinstance(mvs.get("overall"), Mapping):
                    expected_delta = _slice_delta(m_slice["overall"], s_slice["overall"])
                    for dkey, dval in expected_delta.items():
                        if abs(float(mvs["overall"][dkey]) - dval) > tol:
                            cross_ok = False
                            errors.append(
                                f"market_vs_survey.overall.{dkey} mismatch: {mvs['overall'][dkey]} vs {dval}"
                            )
                if isinstance(mvs.get("by_origin_regime"), Mapping):
                    for reg, rdelta in mvs["by_origin_regime"].items():
                        exp_r = _slice_delta(
                            m_slice["by_origin_regime"][reg],
                            s_slice["by_origin_regime"][reg],
                        )
                        for dkey, dval in exp_r.items():
                            if abs(float(rdelta[dkey]) - dval) > tol:
                                cross_ok = False
                                errors.append(
                                    f"market_vs_survey.by_origin_regime.{reg}.{dkey} mismatch."
                                )
                if isinstance(mvs.get("by_horizon"), Mapping):
                    for hor, hdelta in mvs["by_horizon"].items():
                        exp_h = _slice_delta(
                            m_slice["by_horizon"][hor],
                            s_slice["by_horizon"][hor],
                        )
                        for dkey, dval in exp_h.items():
                            if abs(float(hdelta[dkey]) - dval) > tol:
                                cross_ok = False
                                errors.append(
                                    f"market_vs_survey.by_horizon.{hor}.{dkey} mismatch."
                                )

    # 7. Out-of-sample 3-way baseline consistency (when full payload is passed)
    oos_ok = True
    oos = (
        metrics_or_payload.get("out_of_sample_comparison")
        if isinstance(metrics_or_payload, Mapping)
        else None
    )
    if isinstance(oos, Mapping):
        oos_non_finite = _find_non_finite(oos, "out_of_sample_comparison")
        if oos_non_finite:
            oos_ok = False
            errors.append(
                f"Non-finite values in out_of_sample_comparison: {', '.join(oos_non_finite[:5])}"
            )
        oos_n = int(oos.get("oos_record_count", -1))
        baselines = oos.get("baselines")
        if isinstance(baselines, Mapping):
            for bname in ("unadjusted", "causal_regime_calibrated", "causal_historical"):
                if bname not in baselines:
                    oos_ok = False
                    errors.append(f"Missing out-of-sample baseline {bname!r}.")
                    continue
                bobj = baselines[bname]
                if int(bobj["overall"]["count"]) != oos_n:
                    oos_ok = False
                    errors.append(
                        f"OOS baseline {bname} count {bobj['overall']['count']} != {oos_n}."
                    )
                if not bobj.get("consistency_passed", False):
                    oos_ok = False
                    errors.append(f"OOS baseline {bname} failed internal consistency gate.")

    report: Dict[str, object] = {
        "passed": len(errors) == 0,
        "record_count": expected_n,
        "tolerance": tol,
        "checks": {
            "finite_values": len(non_finite) == 0,
            "count_conservation": count_ok,
            "partition_weighted_aggregation": agg_ok,
            "per_observation_match": obs_ok,
            "causal_vintage_alignment": causal_ok,
            "cross_slice_consistency": cross_ok,
            "out_of_sample_consistency": oos_ok,
        },
        "errors": errors,
    }

    if errors and raise_on_error:
        raise ValueError(
            "Ledger consistency verification failed: " + "; ".join(errors)
        )
    return report


# ---------------------------------------------------------------------------
# Causal Regime-Aware Calibration Baseline (Zero Look-Ahead)
# ---------------------------------------------------------------------------


def _empirical_quantile(values: Sequence[float], q: float) -> float:
    """Finite-sample conformal quantile (ceil((n+1)*q)/n order statistic)."""
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence.")
    idx = min(n - 1, max(0, int(math.ceil((n + 1) * q)) - 1))
    return ordered[idx]


def _logit(p: float, eps: float = 1e-4) -> float:
    pc = min(max(p, eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def apply_causal_regime_calibration(
    records: Sequence[AlignedForecastRecord],
    min_history: int = 12,
    shrinkage_strength: float = 10.0,
    bias_damping: float = 0.50,
    prob_damping: float = 0.50,
) -> List[AlignedForecastRecord]:
    """Apply a strictly causal regime-aware conformal & threshold calibration baseline.

    For each record ``rec`` forecast at ``as_of_date``, the calibration pool consists
    exclusively of prior same-horizon observations whose realized target was already
    publicly released strictly before ``as_of_date``
    (``hist.target_end_release_date < rec.expectation.as_of_date``), verified via
    ``assert_no_lookahead``.

    Adjustments (blending same-regime history with horizon-wide history via
    Empirical Bayes shrinkage ``w = n_reg / (n_reg + shrinkage_strength)``):
    1. Damped causal bias correction on ``point_forecast``.
    2. Conformal standardized-residual scaling of prediction intervals targeting
       ``nominal_level``.
    3. Damped causal log-odds recalibration of ``prob_above_threshold``.
    """
    calibrated: List[AlignedForecastRecord] = []

    for rec in records:
        as_of = rec.expectation.as_of_date
        horizon = rec.expectation.horizon_years
        regime = rec.origin_regime

        # Strictly causal pool: realized target must be publicly released before as_of_date.
        hist_all = [
            h
            for h in records
            if h.expectation.horizon_years == horizon
            and h.target_end_release_date < as_of
        ]
        if len(hist_all) < min_history:
            calibrated.append(rec)
            continue

        for h in hist_all:
            assert_no_lookahead(as_of, h.target_end_release_date)

        hist_reg = [h for h in hist_all if h.origin_regime == regime]
        w_reg = len(hist_reg) / (len(hist_reg) + shrinkage_strength) if hist_reg else 0.0

        # 1. Damped causal bias estimate: mean(pred - realized)
        bias_all = sum(
            h.expectation.point_forecast - h.realized_target_pct for h in hist_all
        ) / len(hist_all)
        bias_reg = (
            sum(h.expectation.point_forecast - h.realized_target_pct for h in hist_reg)
            / len(hist_reg)
            if hist_reg
            else bias_all
        )
        est_bias = w_reg * bias_reg + (1.0 - w_reg) * bias_all
        adj_point = rec.expectation.point_forecast - bias_damping * est_bias

        # 2. Conformal standardized-residual quantile scaling targeting nominal_level
        res_all = [
            abs(
                h.realized_target_pct
                - (h.expectation.point_forecast - bias_damping * bias_all)
            )
            / h.expectation.uncertainty_std
            for h in hist_all
        ]
        q_all = _empirical_quantile(res_all, rec.expectation.nominal_level)
        if len(hist_reg) >= 4:
            res_reg = [
                abs(
                    h.realized_target_pct
                    - (h.expectation.point_forecast - bias_damping * bias_reg)
                )
                / h.expectation.uncertainty_std
                for h in hist_reg
            ]
            q_reg = _empirical_quantile(res_reg, rec.expectation.nominal_level)
        else:
            q_reg = q_all
        q_scale = max(0.5, min(6.0, w_reg * q_reg + (1.0 - w_reg) * q_all))
        half_width = q_scale * rec.expectation.uncertainty_std
        adj_lower = adj_point - half_width
        adj_upper = adj_point + half_width

        # 3. Damped causal log-odds recalibration for threshold probability
        emp_rate_all = (
            sum(h.realized_above_threshold for h in hist_all) + 0.5
        ) / (len(hist_all) + 1.0)
        mean_p_all = sum(h.expectation.prob_above_threshold for h in hist_all) / len(
            hist_all
        )
        shift_all = _logit(emp_rate_all) - _logit(mean_p_all)

        if len(hist_reg) >= 4:
            emp_rate_reg = (
                sum(h.realized_above_threshold for h in hist_reg) + 0.5
            ) / (len(hist_reg) + 1.0)
            mean_p_reg = sum(
                h.expectation.prob_above_threshold for h in hist_reg
            ) / len(hist_reg)
            shift_reg = _logit(emp_rate_reg) - _logit(mean_p_reg)
        else:
            shift_reg = shift_all

        logit_shift = w_reg * shift_reg + (1.0 - w_reg) * shift_all
        adj_prob = _sigmoid(
            _logit(rec.expectation.prob_above_threshold) + prob_damping * logit_shift
        )
        adj_prob = min(max(adj_prob, 1e-4), 1.0 - 1e-4)

        adj_exp = replace(
            rec.expectation,
            point_forecast=round(adj_point, 6),
            lower_bound=round(adj_lower, 6),
            upper_bound=round(adj_upper, 6),
            prob_above_threshold=round(adj_prob, 6),
        )
        calibrated.append(replace(rec, expectation=adj_exp))

    return calibrated


def _calibration_delta(
    unadj: Mapping[str, object], cal: Mapping[str, object]
) -> Dict[str, float]:
    """Compute ``calibrated - unadjusted`` deltas plus absolute coverage-gap reduction."""
    abs_gap_unadj = abs(float(unadj["coverage_gap"]))
    abs_gap_cal = abs(float(cal["coverage_gap"]))
    return {
        "mae_diff": round(float(cal["mae"]) - float(unadj["mae"]), 6),
        "rmse_diff": round(float(cal["rmse"]) - float(unadj["rmse"]), 6),
        "coverage_diff": round(
            float(cal["empirical_coverage"]) - float(unadj["empirical_coverage"]), 6
        ),
        "abs_coverage_gap_change": round(abs_gap_cal - abs_gap_unadj, 6),
        "winkler_diff": round(
            float(cal["winkler_score"]) - float(unadj["winkler_score"]), 6
        ),
        "brier_diff": round(
            float(cal["brier_score"]) - float(unadj["brier_score"]), 6
        ),
        "log_loss_diff": round(
            float(cal["log_loss"]) - float(unadj["log_loss"]), 6
        ),
        "ece_diff": round(float(cal["ece"]) - float(unadj["ece"]), 6),
    }


def compare_calibration_baselines(
    unadjusted_records: Sequence[AlignedForecastRecord],
    calibrated_records: Sequence[AlignedForecastRecord],
    n_bins: int = 10,
) -> Dict[str, object]:
    """Compare unadjusted expectations against the causal regime-aware calibration baseline."""
    if len(unadjusted_records) != len(calibrated_records):
        raise ValueError("unadjusted_records and calibrated_records must have equal length.")

    unadj_eval = evaluate_records(unadjusted_records, n_bins=n_bins)
    cal_eval = evaluate_records(calibrated_records, n_bins=n_bins)

    by_regime: Dict[str, object] = {}
    for reg in sorted(unadj_eval["by_origin_regime"].keys()):
        by_regime[reg] = {
            "unadjusted": unadj_eval["by_origin_regime"][reg],
            "calibrated": cal_eval["by_origin_regime"][reg],
            "delta": _calibration_delta(
                unadj_eval["by_origin_regime"][reg],
                cal_eval["by_origin_regime"][reg],
            ),
        }

    by_horizon: Dict[str, object] = {}
    for hor in unadj_eval["by_horizon"].keys():
        by_horizon[hor] = {
            "unadjusted": unadj_eval["by_horizon"][hor],
            "calibrated": cal_eval["by_horizon"][hor],
            "delta": _calibration_delta(
                unadj_eval["by_horizon"][hor],
                cal_eval["by_horizon"][hor],
            ),
        }

    by_transition: Dict[str, object] = {}
    for tkey in sorted(unadj_eval["by_transition_status"].keys()):
        by_transition[tkey] = {
            "unadjusted": unadj_eval["by_transition_status"][tkey],
            "calibrated": cal_eval["by_transition_status"][tkey],
            "delta": _calibration_delta(
                unadj_eval["by_transition_status"][tkey],
                cal_eval["by_transition_status"][tkey],
            ),
        }

    return {
        "method": "causal_regime_conformal_and_logit_recalibration",
        "record_count": len(unadjusted_records),
        "unadjusted_overall": unadj_eval["overall"],
        "calibrated_overall": cal_eval["overall"],
        "overall_delta": _calibration_delta(
            unadj_eval["overall"], cal_eval["overall"]
        ),
        "by_origin_regime": by_regime,
        "by_horizon": by_horizon,
        "by_transition_status": by_transition,
    }


def apply_causal_historical_baseline(
    records: Sequence[AlignedForecastRecord],
    min_history: int = 12,
    rolling_window: int = 60,
) -> List[AlignedForecastRecord]:
    """Construct a simple causal rolling/expanding historical unconditional benchmark.

    For each record ``rec`` at ``as_of_date``, uses strictly prior same-horizon
    realized targets whose ``target_end_release_date < as_of_date`` (verified via
    ``assert_no_lookahead``), capped to the most recent ``rolling_window`` prints:
    - ``point_forecast`` = historical mean of realized targets
    - ``lower_bound`` / ``upper_bound`` = empirical central ``nominal_level`` quantiles
    - ``prob_above_threshold`` = Laplace-smoothed historical exceedance rate
    """
    historical_recs: List[AlignedForecastRecord] = []

    for rec in records:
        as_of = rec.expectation.as_of_date
        horizon = rec.expectation.horizon_years

        hist_all = [
            h
            for h in records
            if h.expectation.horizon_years == horizon
            and h.target_end_release_date < as_of
        ]
        if len(hist_all) < min_history:
            historical_recs.append(rec)
            continue

        hist_all.sort(key=lambda h: (h.target_end_release_date, h.expectation.origin_period))
        window = hist_all[-rolling_window:] if rolling_window > 0 else hist_all
        for h in window:
            assert_no_lookahead(as_of, h.target_end_release_date)

        targets = [h.realized_target_pct for h in window]
        n = len(targets)
        mean_y = sum(targets) / n
        var_y = sum((y - mean_y) ** 2 for y in targets) / n
        std_y = max(0.25, math.sqrt(var_y))

        alpha = 1.0 - rec.expectation.nominal_level
        ordered = sorted(targets)
        lo_idx = max(0, min(n - 1, int(math.floor((alpha / 2.0) * n))))
        hi_idx = max(lo_idx, min(n - 1, int(math.ceil((1.0 - alpha / 2.0) * n)) - 1))
        lo_val = ordered[lo_idx]
        hi_val = ordered[hi_idx]
        if lo_val > hi_val:
            lo_val, hi_val = hi_val, lo_val

        prob_above = (sum(h.realized_above_threshold for h in window) + 0.5) / (n + 1.0)
        prob_above = min(max(prob_above, 1e-4), 1.0 - 1e-4)

        hist_exp = replace(
            rec.expectation,
            point_forecast=round(mean_y, 6),
            uncertainty_std=round(std_y, 6),
            lower_bound=round(lo_val, 6),
            upper_bound=round(hi_val, 6),
            prob_above_threshold=round(prob_above, 6),
        )
        historical_recs.append(replace(rec, expectation=hist_exp))

    return historical_recs


def _compact_baseline_report(
    records: Sequence[AlignedForecastRecord], n_bins: int = 10
) -> Dict[str, object]:
    """Evaluate a baseline record set and attach its internal consistency gate status."""
    ev = evaluate_records(records, n_bins=n_bins)
    gate = verify_consistency(records, ev, n_bins=n_bins, raise_on_error=True)
    return {
        "consistency_passed": bool(gate["passed"]),
        "overall": ev["overall"],
        "by_source_type": ev["by_source_type"],
        "by_horizon": ev["by_horizon"],
        "by_origin_regime": ev["by_origin_regime"],
        "by_transition_status": ev["by_transition_status"],
        "threshold": ev["cross_slice_comparisons"]["slices"]["threshold"],
    }


def evaluate_out_of_sample_baselines(
    records: Sequence[AlignedForecastRecord],
    min_history: int = 12,
    rolling_window: int = 60,
    n_bins: int = 10,
) -> Dict[str, object]:
    """Run a strictly out-of-sample 3-way baseline comparison on a common causal evaluation set.

    Only records with at least ``min_history`` strictly prior same-horizon realized
    targets (``target_end_release_date < as_of_date``) are included in the OOS slice,
    ensuring an apples-to-apples comparison across:
    1. ``unadjusted``: raw market/survey expectations and threshold probabilities.
    2. ``causal_regime_calibrated``: causal regime-aware conformal & logit recalibration.
    3. ``causal_historical``: rolling/expanding historical mean, empirical quantile
       interval, and smoothed exceedance-rate benchmark.
    """
    oos_indices: List[int] = []
    for idx, rec in enumerate(records):
        as_of = rec.expectation.as_of_date
        horizon = rec.expectation.horizon_years
        prior_count = sum(
            1
            for h in records
            if h.expectation.horizon_years == horizon
            and h.target_end_release_date < as_of
        )
        if prior_count >= min_history:
            oos_indices.append(idx)

    if not oos_indices:
        raise ValueError(
            f"No records have at least min_history={min_history} strictly prior observations."
        )

    cal_all = apply_causal_regime_calibration(records, min_history=min_history)
    hist_all = apply_causal_historical_baseline(
        records, min_history=min_history, rolling_window=rolling_window
    )

    oos_unadj = [records[i] for i in oos_indices]
    oos_cal = [cal_all[i] for i in oos_indices]
    oos_hist = [hist_all[i] for i in oos_indices]

    rep_unadj = _compact_baseline_report(oos_unadj, n_bins=n_bins)
    rep_cal = _compact_baseline_report(oos_cal, n_bins=n_bins)
    rep_hist = _compact_baseline_report(oos_hist, n_bins=n_bins)

    return {
        "evaluation_mode": "strict_causal_rolling_expanding_oos",
        "min_history": min_history,
        "rolling_window": rolling_window,
        "total_record_count": len(records),
        "oos_record_count": len(oos_indices),
        "evaluated_horizons": sorted(
            {r.expectation.horizon_label for r in oos_unadj},
            key=lambda h: int(h.rstrip("Y")),
        ),
        "baselines": {
            "unadjusted": rep_unadj,
            "causal_regime_calibrated": rep_cal,
            "causal_historical": rep_hist,
        },
        "deltas_vs_unadjusted": {
            "causal_regime_calibrated": _calibration_delta(
                rep_unadj["overall"], rep_cal["overall"]
            ),
            "causal_historical": _calibration_delta(
                rep_unadj["overall"], rep_hist["overall"]
            ),
        },
    }


# ---------------------------------------------------------------------------
# Artifact Parity Gate (JSON Metrics <-> Markdown Summary <-> LaTeX Paper)
# ---------------------------------------------------------------------------


def expected_paper_macros(payload: Mapping[str, object]) -> Dict[str, str]:
    """Compute canonical LaTeX macro string values directly from ``ledger_metrics.json``."""
    metrics = payload["metrics"]
    overall = metrics["overall"]
    by_st = metrics["by_source_type"]
    by_reg = metrics["by_origin_regime"]
    by_hor = metrics["by_horizon"]
    by_trans = metrics["by_transition_status"]
    by_st_hor = metrics.get("by_source_type_and_horizon", {})
    by_st_reg = metrics.get("by_source_type_and_regime", {})
    by_src = metrics.get("by_source", {})
    oos = payload["out_of_sample_comparison"]
    oos_b = oos["baselines"]
    dataset_meta = payload.get("dataset", {})

    macros: Dict[str, str] = {
        "LedgerSeed": str(payload["seed"]),
        "LedgerDataSource": str(payload["data_source"]).replace("_", r"\_"),
        "LedgerTotalN": f"{int(overall['count']):,}",
        "LedgerOosN": f"{int(oos['oos_record_count']):,}",
        "LedgerOverallMAE": f"{float(overall['mae']):.4f}",
        "LedgerOverallRMSE": f"{float(overall['rmse']):.4f}",
        "LedgerOverallBias": f"{float(overall['bias']):+.4f}",
        "LedgerOverallBrier": f"{float(overall['brier_score']):.4f}",
        "LedgerOverallLogLoss": f"{float(overall['log_loss']):.4f}",
        "LedgerOverallCov": f"{float(overall['empirical_coverage']):.4f}",
        "LedgerOverallWinkler": f"{float(overall['winkler_score']):.4f}",
        "LedgerOverallECE": f"{float(overall['ece']):.4f}",
        "LedgerOverallRel": f"{float(overall['brier_reliability']):.4f}",
        "LedgerOverallRes": f"{float(overall['brier_resolution']):.4f}",
        "LedgerOverallUnc": f"{float(overall['brier_uncertainty']):.4f}",
        "LedgerMarketCount": f"{int(by_st['market']['count']):,}",
        "LedgerMarketMAE": f"{float(by_st['market']['mae']):.4f}",
        "LedgerMarketRMSE": f"{float(by_st['market']['rmse']):.4f}",
        "LedgerMarketBrier": f"{float(by_st['market']['brier_score']):.4f}",
        "LedgerMarketCov": f"{float(by_st['market']['empirical_coverage']):.4f}",
        "LedgerMarketECE": f"{float(by_st['market']['ece']):.4f}",
        "LedgerSurveyCount": f"{int(by_st['survey']['count']):,}",
        "LedgerSurveyMAE": f"{float(by_st['survey']['mae']):.4f}",
        "LedgerSurveyRMSE": f"{float(by_st['survey']['rmse']):.4f}",
        "LedgerSurveyBrier": f"{float(by_st['survey']['brier_score']):.4f}",
        "LedgerSurveyCov": f"{float(by_st['survey']['empirical_coverage']):.4f}",
        "LedgerSurveyECE": f"{float(by_st['survey']['ece']):.4f}",
        "LedgerAnchoredCount": f"{int(by_reg['anchored_low']['count']):,}",
        "LedgerAnchoredMAE": f"{float(by_reg['anchored_low']['mae']):.4f}",
        "LedgerAnchoredRMSE": f"{float(by_reg['anchored_low']['rmse']):.4f}",
        "LedgerAnchoredBrier": f"{float(by_reg['anchored_low']['brier_score']):.4f}",
        "LedgerAnchoredCov": f"{float(by_reg['anchored_low']['empirical_coverage']):.4f}",
        "LedgerAnchoredECE": f"{float(by_reg['anchored_low']['ece']):.4f}",
        "LedgerDisinflationCount": f"{int(by_reg['disinflation']['count']):,}",
        "LedgerDisinflationMAE": f"{float(by_reg['disinflation']['mae']):.4f}",
        "LedgerDisinflationRMSE": f"{float(by_reg['disinflation']['rmse']):.4f}",
        "LedgerDisinflationBrier": f"{float(by_reg['disinflation']['brier_score']):.4f}",
        "LedgerDisinflationCov": f"{float(by_reg['disinflation']['empirical_coverage']):.4f}",
        "LedgerDisinflationECE": f"{float(by_reg['disinflation']['ece']):.4f}",
        "LedgerPivotCount": f"{int(by_reg['policy_pivot']['count']):,}",
        "LedgerPivotMAE": f"{float(by_reg['policy_pivot']['mae']):.4f}",
        "LedgerPivotRMSE": f"{float(by_reg['policy_pivot']['rmse']):.4f}",
        "LedgerPivotBrier": f"{float(by_reg['policy_pivot']['brier_score']):.4f}",
        "LedgerPivotCov": f"{float(by_reg['policy_pivot']['empirical_coverage']):.4f}",
        "LedgerPivotECE": f"{float(by_reg['policy_pivot']['ece']):.4f}",
        "LedgerSurgeCount": f"{int(by_reg['surge']['count']):,}",
        "LedgerSurgeMAE": f"{float(by_reg['surge']['mae']):.4f}",
        "LedgerSurgeRMSE": f"{float(by_reg['surge']['rmse']):.4f}",
        "LedgerSurgeBrier": f"{float(by_reg['surge']['brier_score']):.4f}",
        "LedgerSurgeCov": f"{float(by_reg['surge']['empirical_coverage']):.4f}",
        "LedgerSurgeECE": f"{float(by_reg['surge']['ece']):.4f}",
        "LedgerSteadyCount": f"{int(by_trans['steady_regime']['count']):,}",
        "LedgerSteadyMAE": f"{float(by_trans['steady_regime']['mae']):.4f}",
        "LedgerSteadyRMSE": f"{float(by_trans['steady_regime']['rmse']):.4f}",
        "LedgerSteadyCov": f"{float(by_trans['steady_regime']['empirical_coverage']):.4f}",
        "LedgerSteadyBrier": f"{float(by_trans['steady_regime']['brier_score']):.4f}",
        "LedgerSteadyECE": f"{float(by_trans['steady_regime']['ece']):.4f}",
        "LedgerTransitionCount": f"{int(by_trans['regime_transition']['count']):,}",
        "LedgerTransitionMAE": f"{float(by_trans['regime_transition']['mae']):.4f}",
        "LedgerTransitionRMSE": f"{float(by_trans['regime_transition']['rmse']):.4f}",
        "LedgerTransitionCov": f"{float(by_trans['regime_transition']['empirical_coverage']):.4f}",
        "LedgerTransitionBrier": f"{float(by_trans['regime_transition']['brier_score']):.4f}",
        "LedgerTransitionECE": f"{float(by_trans['regime_transition']['ece']):.4f}",
    }

    if "aligned_origin_start" in dataset_meta:
        macros["LedgerOriginStart"] = str(dataset_meta["aligned_origin_start"])
    if "aligned_origin_end" in dataset_meta:
        macros["LedgerOriginEnd"] = str(dataset_meta["aligned_origin_end"])

    # Horizon-by-horizon full-sample macros
    h_names = (("1Y", "OneY"), ("3Y", "ThreeY"), ("5Y", "FiveY"), ("10Y", "TenY"))
    for hkey, hname in h_names:
        if hkey in by_hor:
            row = by_hor[hkey]
            macros[f"LedgerHor{hname}Count"] = f"{int(row['count']):,}"
            macros[f"LedgerHor{hname}MAE"] = f"{float(row['mae']):.4f}"
            macros[f"LedgerHor{hname}RMSE"] = f"{float(row['rmse']):.4f}"
            macros[f"LedgerHor{hname}Brier"] = f"{float(row['brier_score']):.4f}"
            macros[f"LedgerHor{hname}Cov"] = f"{float(row['empirical_coverage']):.4f}"
            macros[f"LedgerHor{hname}ECE"] = f"{float(row['ece']):.4f}"

        for st, stname in (("market", "Market"), ("survey", "Survey")):
            ckey = f"{st}__{hkey}"
            if ckey in by_st_hor:
                row = by_st_hor[ckey]
                macros[f"Ledger{stname}{hname}Count"] = f"{int(row['count']):,}"
                macros[f"Ledger{stname}{hname}MAE"] = f"{float(row['mae']):.4f}"
                macros[f"Ledger{stname}{hname}Cov"] = f"{float(row['empirical_coverage']):.4f}"
                macros[f"Ledger{stname}{hname}Brier"] = f"{float(row['brier_score']):.4f}"

    # Channel x Regime macros
    reg_names = (
        ("anchored_low", "Anchored"),
        ("disinflation", "Disinflation"),
        ("policy_pivot", "Pivot"),
        ("surge", "Surge"),
    )
    for rkey, rname in reg_names:
        for st, stname in (("market", "Market"), ("survey", "Survey")):
            ckey = f"{st}__{rkey}"
            if ckey in by_st_reg:
                row = by_st_reg[ckey]
                macros[f"Ledger{stname}{rname}Count"] = f"{int(row['count']):,}"
                macros[f"Ledger{stname}{rname}MAE"] = f"{float(row['mae']):.4f}"
                macros[f"Ledger{stname}{rname}Cov"] = f"{float(row['empirical_coverage']):.4f}"
                macros[f"Ledger{stname}{rname}Brier"] = f"{float(row['brier_score']):.4f}"

    # Per-source macros (when present)
    src_map = (
        ("EXPINF1YR", "SrcExpInfOne"),
        ("EXPINF3YR", "SrcExpInfThree"),
        ("EXPINF5YR", "SrcExpInfFive"),
        ("EXPINF10YR", "SrcExpInfTen"),
        ("T5YIE", "SrcTFiveIE"),
        ("T10YIE", "SrcTTenIE"),
        ("T5YIFR", "SrcTFiveIFR"),
        ("MICH", "SrcMich"),
        ("SCE1YR", "SrcSceOne"),
        ("SCE3YR", "SrcSceThree"),
        ("SPF1YR", "SrcSpfOne"),
        ("SPF5YR", "SrcSpfFive"),
        ("SPF10YR", "SrcSpfTen"),
    )
    for skey, sname in src_map:
        if skey in by_src:
            row = by_src[skey]
            macros[f"Ledger{sname}Count"] = f"{int(row['count']):,}"
            macros[f"Ledger{sname}MAE"] = f"{float(row['mae']):.4f}"
            macros[f"Ledger{sname}RMSE"] = f"{float(row['rmse']):.4f}"
            macros[f"Ledger{sname}Cov"] = f"{float(row['empirical_coverage']):.4f}"
            macros[f"Ledger{sname}Brier"] = f"{float(row['brier_score']):.4f}"

    # OOS 3-way overall and horizon-stratified macros
    for prefix, bkey in (
        ("LedgerOosUnadj", "unadjusted"),
        ("LedgerOosCal", "causal_regime_calibrated"),
        ("LedgerOosHist", "causal_historical"),
    ):
        row = oos_b[bkey]["overall"]
        macros[f"{prefix}MAE"] = f"{float(row['mae']):.4f}"
        macros[f"{prefix}RMSE"] = f"{float(row['rmse']):.4f}"
        macros[f"{prefix}Brier"] = f"{float(row['brier_score']):.4f}"
        macros[f"{prefix}LogLoss"] = f"{float(row['log_loss']):.4f}"
        macros[f"{prefix}Cov"] = f"{float(row['empirical_coverage']):.4f}"
        macros[f"{prefix}Winkler"] = f"{float(row['winkler_score']):.4f}"
        macros[f"{prefix}ECE"] = f"{float(row['ece']):.4f}"

        bh = oos_b[bkey].get("by_horizon", {})
        for hkey, hname in h_names:
            if hkey in bh:
                hrow = bh[hkey]
                macros[f"{prefix}{hname}Count"] = f"{int(hrow['count']):,}"
                macros[f"{prefix}{hname}MAE"] = f"{float(hrow['mae']):.4f}"
                macros[f"{prefix}{hname}Cov"] = f"{float(hrow['empirical_coverage']):.4f}"
                macros[f"{prefix}{hname}Brier"] = f"{float(hrow['brier_score']):.4f}"
                macros[f"{prefix}{hname}Winkler"] = f"{float(hrow['winkler_score']):.4f}"

    # Threshold sensitivity (>2.0%, >3.0%, >4.0%) Murphy decomposition macros
    thr_sens = payload.get("threshold_sensitivity")
    if isinstance(thr_sens, Mapping):
        for tkey, tname in (
            ("gt_2.0pct", "ThrTwo"),
            ("gt_3.0pct", "ThrThree"),
            ("gt_4.0pct", "ThrFour"),
        ):
            if tkey in thr_sens:
                trow = thr_sens[tkey]
                macros[f"Ledger{tname}BaseRate"] = f"{float(trow['event_base_rate']):.4f}"
                macros[f"Ledger{tname}Brier"] = f"{float(trow['brier_score']):.4f}"
                macros[f"Ledger{tname}Rel"] = f"{float(trow['brier_reliability']):.4f}"
                macros[f"Ledger{tname}Res"] = f"{float(trow['brier_resolution']):.4f}"
                macros[f"Ledger{tname}Unc"] = f"{float(trow['brier_uncertainty']):.4f}"
                macros[f"Ledger{tname}BSS"] = f"{float(trow['brier_skill_score']):+.4f}"
                macros[f"Ledger{tname}LogLoss"] = f"{float(trow['log_loss']):.4f}"
                macros[f"Ledger{tname}ECE"] = f"{float(trow['ece']):.4f}"

    # Historical episodes macros (when present)
    episodes = payload.get("historical_episodes")
    if isinstance(episodes, Mapping):
        ep_map = (
            ("volcker_1978_1984", "EpVolcker"),
            ("great_moderation_1985_2007", "EpGreatMod"),
            ("gfc_2008_2010", "EpGFC"),
            ("low_inflation_2011_2019", "EpLowInfl"),
            ("pandemic_surge_2020_2022", "EpPandemic"),
            ("surge_2021_2022", "EpSurgeTwoOne"),
            ("disinflation_2023_2024", "EpDisinflTwoThree"),
        )
        for ekey, ename in ep_map:
            if ekey in episodes:
                erow = episodes[ekey]
                macros[f"Ledger{ename}Count"] = f"{int(erow['count']):,}"
                macros[f"Ledger{ename}MAE"] = f"{float(erow['mae']):.4f}"
                macros[f"Ledger{ename}RMSE"] = f"{float(erow['rmse']):.4f}"
                macros[f"Ledger{ename}Bias"] = f"{float(erow['bias']):+.4f}"
                macros[f"Ledger{ename}Cov"] = f"{float(erow['empirical_coverage']):.4f}"
                macros[f"Ledger{ename}Brier"] = f"{float(erow['brier_score']):.4f}"

    # Economic decision loss macros (when present)
    dec = payload.get("economic_decision_loss")
    if isinstance(dec, Mapping):
        for dkey, dname in (
            ("overall", "DecAll"),
            ("oos_unadjusted", "DecOosUnadj"),
            ("oos_causal_regime_calibrated", "DecOosCal"),
            ("oos_causal_historical", "DecOosHist"),
        ):
            if dkey in dec:
                drow = dec[dkey]
                tl = drow["tick_loss"]
                cl = drow["cost_loss"]
                macros[f"Ledger{dname}TickLow"] = f"{float(tl['tau_25']):.4f}"
                macros[f"Ledger{dname}TickSym"] = f"{float(tl['tau_50']):.4f}"
                macros[f"Ledger{dname}TickHigh"] = f"{float(tl['tau_75']):.4f}"
                macros[f"Ledger{dname}ValTen"] = f"{float(cl['ratio_10']['economic_value']):+.4f}"
                macros[f"Ledger{dname}ValTwoFive"] = f"{float(cl['ratio_25']['economic_value']):+.4f}"
                macros[f"Ledger{dname}ValFifty"] = f"{float(cl['ratio_50']['economic_value']):+.4f}"

    return macros


def verify_artifact_parity(
    payload: Mapping[str, object],
    summary_path: Optional[Path | str] = None,
    paper_path: Optional[Path | str] = None,
    raise_on_error: bool = True,
) -> Dict[str, object]:
    """Verify metric parity across ``ledger_metrics.json`` and ``ledger_summary.md``."""
    errors: List[str] = []
    checks: Dict[str, bool] = {}

    non_finite = _find_non_finite(payload, "payload")
    checks["json_finite_values"] = len(non_finite) == 0
    if non_finite:
        errors.append(f"Non-finite JSON entries: {', '.join(non_finite[:5])}")

    gate = payload.get("consistency_gate")
    gate_ok = isinstance(gate, Mapping) and bool(gate.get("passed", False))
    checks["json_consistency_gate"] = gate_ok
    if not gate_ok:
        errors.append("payload['consistency_gate']['passed'] is not True.")

    macros = expected_paper_macros(payload)
    macro_pattern = re.compile(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}")

    if summary_path is not None:
        s_path = Path(summary_path)
        s_ok = True
        if not s_path.exists():
            s_ok = False
            errors.append(f"Summary file missing: {s_path}")
        else:
            s_text = s_path.read_text(encoding="utf-8")
            for token in ("NaN", "TODO", "TBD"):
                if token in s_text:
                    s_ok = False
                    errors.append(f"Summary contains forbidden token {token!r}.")
            required_summary_vals = (
                macros["LedgerSeed"],
                str(payload["data_source"]),
                macros["LedgerOverallMAE"],
                macros["LedgerOverallRMSE"],
                macros["LedgerOverallBrier"],
                macros["LedgerOverallCov"],
                macros["LedgerTransitionMAE"],
                macros["LedgerSteadyMAE"],
                macros["LedgerOosUnadjMAE"],
                macros["LedgerOosCalMAE"],
                macros["LedgerOosHistMAE"],
            )
            for val in required_summary_vals:
                if val not in s_text:
                    s_ok = False
                    errors.append(f"Summary missing expected metric value {val!r}.")
        checks["summary_parity"] = s_ok

    if paper_path is not None:
        p_path = Path(paper_path)
        p_ok = True
        if not p_path.exists():
            p_ok = False
            errors.append(f"Document file missing: {p_path}")
        else:
            p_text = p_path.read_text(encoding="utf-8")
            for token in ("TODO", "TBD", "NaN"):
                if token in p_text:
                    p_ok = False
                    errors.append(f"Document contains forbidden token {token!r}.")
            found_macros = dict(macro_pattern.findall(p_text))
            for mname, expected_val in macros.items():
                if mname not in found_macros:
                    p_ok = False
                    errors.append(f"Document missing macro \\{mname} (expected {expected_val!r}).")
                elif found_macros[mname] != expected_val:
                    p_ok = False
                    errors.append(
                        f"Document macro \\{mname} mismatch: found {found_macros[mname]!r} != expected {expected_val!r}."
                    )
        checks["paper_parity"] = p_ok

    report: Dict[str, object] = {
        "passed": len(errors) == 0,
        "macro_count": len(macros),
        "checks": checks,
        "errors": errors,
    }
    if errors and raise_on_error:
        raise ValueError("Artifact parity verification failed: " + "; ".join(errors))
    return report




