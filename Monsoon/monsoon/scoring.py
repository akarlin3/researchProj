"""Proper scoring rules, multi-source ensemble reliability, causal interval & z>=1.35 tail calibration, and consistency gate."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from monsoon.data import (
    DEFAULT_NOMINAL_LEVEL,
    AlignedHydroRecord,
    assert_no_lookahead,
    horizon_bucket,
)


@dataclass(frozen=True)
class CoverageSummary:
    """Prediction interval coverage, sharpness (mean width), and proper Winkler score."""

    nominal_level: float
    empirical_coverage: float
    coverage_gap: float
    undercoverage_gap: float
    mean_width: float
    winkler_score: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationBin:
    """Single probability bin for reliability and Expected Calibration Error (ECE)."""

    bin_index: int
    lower: float
    upper: float
    count: int
    mean_pred: float
    empirical_rate: float
    abs_gap: float


@dataclass(frozen=True)
class CalibrationSummary:
    """Binary extreme-tail calibration error summary."""

    ece: float
    mce: float
    n_bins: int
    bins: tuple[CalibrationBin, ...]


@dataclass(frozen=True)
class EnsembleDiagnostics:
    """Multi-member and multi-source error correlation, effective ensemble size ``n_eff``, and spread-skill."""

    n_members: int
    mean_error_correlation: float
    n_eff: float
    effective_ensemble_size: float
    effective_dof_ratio: float
    n_sources: int
    multi_source_error_correlation: float
    source_n_eff: float
    spread_skill_ratio: float
    rank_uniformity_l1: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(40.0, z))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(-40.0, z))
    return ez / (1.0 + ez)


def _logit(p: float) -> float:
    pc = min(1.0 - 1e-6, max(1e-6, p))
    return math.log(pc / (1.0 - pc))


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean Absolute Error."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length.")
    return sum(abs(yt - yp) for yt, yp in zip(y_true, y_pred)) / len(y_true)


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Root Mean Squared Error."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length.")
    mse = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / len(y_true)
    return math.sqrt(mse)


def signed_point_bias(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Signed mean point error ``mean(y_pred - y_true)``."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length.")
    return sum(yp - yt for yt, yp in zip(y_true, y_pred)) / len(y_true)


def interval_coverage(
    y_true: Sequence[float],
    lowers: Sequence[float],
    uppers: Sequence[float],
    nominal_level: float = DEFAULT_NOMINAL_LEVEL,
) -> CoverageSummary:
    """Compute empirical interval coverage, sharpness (width), and proper Winkler score."""
    n = len(y_true)
    if n == 0 or len(lowers) != n or len(uppers) != n:
        raise ValueError("y_true, lowers, and uppers must be non-empty and equal length.")
    if not (0.0 < nominal_level < 1.0):
        raise ValueError("nominal_level must lie strictly in (0, 1).")

    alpha = 1.0 - nominal_level
    hits = 0
    widths: list[float] = []
    winkler_vals: list[float] = []

    for y, lo, hi in zip(y_true, lowers, uppers):
        if hi < lo:
            raise ValueError(f"Inverted interval bounds: lower={lo} > upper={hi}")
        w = hi - lo
        widths.append(w)
        if lo <= y <= hi:
            hits += 1
            winkler_vals.append(w)
        elif y < lo:
            winkler_vals.append(w + (2.0 / alpha) * (lo - y))
        else:
            winkler_vals.append(w + (2.0 / alpha) * (y - hi))

    emp_cov = hits / n
    gap = emp_cov - nominal_level
    undercov = max(0.0, nominal_level - emp_cov)
    return CoverageSummary(
        nominal_level=nominal_level,
        empirical_coverage=emp_cov,
        coverage_gap=gap,
        undercoverage_gap=undercov,
        mean_width=sum(widths) / n,
        winkler_score=sum(winkler_vals) / n,
    )


def brier_score(y_bin: Sequence[int], probs: Sequence[float]) -> float:
    """Strictly proper Brier score ``mean((p - y)^2)`` for binary tail exceedance."""
    if len(y_bin) != len(probs) or not y_bin:
        raise ValueError("y_bin and probs must be non-empty and equal length.")
    for y, p in zip(y_bin, probs):
        if y not in (0, 1):
            raise ValueError(f"Binary outcome must be 0 or 1; got {y!r}")
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"Forecast probability must lie in [0, 1]; got {p!r}")
    return sum((p - float(y)) ** 2 for y, p in zip(y_bin, probs)) / len(y_bin)


def log_loss(y_bin: Sequence[int], probs: Sequence[float], eps: float = 1e-12) -> float:
    """Strictly proper Bernoulli log loss (cross-entropy) with probability clipping."""
    if len(y_bin) != len(probs) or not y_bin:
        raise ValueError("y_bin and probs must be non-empty and equal length.")
    total = 0.0
    for y, p in zip(y_bin, probs):
        if y not in (0, 1):
            raise ValueError(f"Binary outcome must be 0 or 1; got {y!r}")
        pc = min(1.0 - eps, max(eps, float(p)))
        total += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
    return total / len(y_bin)


def signed_probability_bias(y_bin: Sequence[int], probs: Sequence[float]) -> float:
    """Signed tail probability bias ``mean(p - y)`` (positive = over-forecasting tail)."""
    if len(y_bin) != len(probs) or not y_bin:
        raise ValueError("y_bin and probs must be non-empty and equal length.")
    return sum(float(p) - float(y) for y, p in zip(y_bin, probs)) / len(y_bin)


def expected_calibration_error(
    y_bin: Sequence[int],
    probs: Sequence[float],
    n_bins: int = 10,
) -> CalibrationSummary:
    """Compute Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)."""
    if len(y_bin) != len(probs) or not y_bin:
        raise ValueError("y_bin and probs must be non-empty and equal length.")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")

    n_total = len(y_bin)
    buckets_y: list[list[int]] = [[] for _ in range(n_bins)]
    buckets_p: list[list[float]] = [[] for _ in range(n_bins)]

    for y, p in zip(y_bin, probs):
        idx = min(n_bins - 1, max(0, int(math.floor(float(p) * n_bins))))
        buckets_y[idx].append(int(y))
        buckets_p[idx].append(float(p))

    ece = 0.0
    mce = 0.0
    bins_out: list[CalibrationBin] = []

    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        cnt = len(buckets_y[b])
        if cnt == 0:
            bins_out.append(
                CalibrationBin(
                    bin_index=b,
                    lower=lo,
                    upper=hi,
                    count=0,
                    mean_pred=0.0,
                    empirical_rate=0.0,
                    abs_gap=0.0,
                )
            )
            continue
        mp = sum(buckets_p[b]) / cnt
        er = sum(buckets_y[b]) / cnt
        gap = abs(mp - er)
        ece += (cnt / n_total) * gap
        if gap > mce:
            mce = gap
        bins_out.append(
            CalibrationBin(
                bin_index=b,
                lower=lo,
                upper=hi,
                count=cnt,
                mean_pred=mp,
                empirical_rate=er,
                abs_gap=gap,
            )
        )

    return CalibrationSummary(ece=ece, mce=mce, n_bins=n_bins, bins=tuple(bins_out))


def brier_decomposition(
    y_bin: Sequence[int],
    probs: Sequence[float],
    n_bins: int = 10,
) -> dict[str, float]:
    """Murphy (1973) binned Brier decomposition into reliability, resolution, and uncertainty."""
    cal = expected_calibration_error(y_bin, probs, n_bins=n_bins)
    n_total = len(y_bin)
    base_rate = sum(y_bin) / n_total
    uncertainty = base_rate * (1.0 - base_rate)

    reliability = 0.0
    resolution = 0.0
    for b in cal.bins:
        if b.count == 0:
            continue
        w = b.count / n_total
        reliability += w * ((b.mean_pred - b.empirical_rate) ** 2)
        resolution += w * ((b.empirical_rate - base_rate) ** 2)

    return {
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "brier_binned": reliability - resolution + uncertainty,
    }


def compute_effective_ensemble_size_from_errors(
    member_errors: Sequence[Sequence[float]],
) -> tuple[float, float]:
    """Compute ``(mean_pairwise_error_corr, n_eff)`` from an ``[N, M]`` error matrix."""
    if not member_errors or not member_errors[0]:
        raise ValueError("member_errors must be a non-empty 2D sequence.")
    n_obs = len(member_errors)
    n_members = len(member_errors[0])
    if n_members == 1:
        return 1.0, 1.0
    if n_obs < 3:
        return 0.0, float(n_members)

    means = [sum(member_errors[t][m] for t in range(n_obs)) / n_obs for m in range(n_members)]
    centered = [
        [member_errors[t][m] - means[m] for t in range(n_obs)] for m in range(n_members)
    ]
    norms = [math.sqrt(sum(v * v for v in col)) for col in centered]

    pair_corrs: list[float] = []
    for i in range(n_members):
        for j in range(i + 1, n_members):
            denom = norms[i] * norms[j]
            if denom < 1e-12:
                same = all(
                    abs(member_errors[t][i] - member_errors[t][j]) < 1e-12 for t in range(n_obs)
                )
                pair_corrs.append(1.0 if same else 0.0)
            else:
                dot = sum(centered[i][t] * centered[j][t] for t in range(n_obs))
                pair_corrs.append(max(-1.0, min(1.0, dot / denom)))

    rho_bar = sum(pair_corrs) / len(pair_corrs) if pair_corrs else 0.0
    rho_eff = max(0.0, min(1.0, rho_bar))
    n_eff = n_members / (1.0 + (n_members - 1) * rho_eff)
    return rho_bar, n_eff


def compute_ensemble_diagnostics(
    records: Sequence[AlignedHydroRecord],
) -> EnsembleDiagnostics:
    """Evaluate multi-member and multi-source error correlation, ``n_eff``, and spread-skill."""
    if not records:
        raise ValueError("records must be non-empty.")

    n_members = len(records[0].forecast.ensemble_members)
    sources = records[0].forecast.member_sources
    unique_sources = list(dict.fromkeys(sources))

    errors_matrix: list[list[float]] = []
    source_errors_matrix: list[list[float]] = []
    rank_counts = [0 for _ in range(n_members + 1)]

    for rec in records:
        members = rec.forecast.ensemble_members
        if len(members) != n_members:
            raise ValueError("All records must share identical ensemble member count.")
        y = rec.realized_runoff_z
        errors_matrix.append([m - y for m in members])

        src_row: list[float] = []
        for s_name in unique_sources:
            s_vals = [m for m, sn in zip(members, rec.forecast.member_sources) if sn == s_name]
            src_row.append((sum(s_vals) / len(s_vals)) - y)
        source_errors_matrix.append(src_row)

        rank = sum(1 for m in members if m < y)
        rank_counts[rank] += 1

    rho_bar, n_eff = compute_effective_ensemble_size_from_errors(errors_matrix)
    if len(unique_sources) >= 2:
        src_rho, src_neff = compute_effective_ensemble_size_from_errors(source_errors_matrix)
    else:
        src_rho, src_neff = 1.0, 1.0

    rms_spread = math.sqrt(
        sum(rec.forecast.ensemble_std ** 2 for rec in records) / len(records)
    )
    ens_rmse = rmse(
        [rec.realized_runoff_z for rec in records],
        [rec.forecast.point_forecast for rec in records],
    )
    ssr = rms_spread / max(1e-8, ens_rmse)

    uniform_prob = 1.0 / (n_members + 1)
    rank_l1 = sum(abs((c / len(records)) - uniform_prob) for c in rank_counts)

    return EnsembleDiagnostics(
        n_members=n_members,
        mean_error_correlation=round(rho_bar, 6),
        n_eff=round(n_eff, 6),
        effective_ensemble_size=round(n_eff, 6),
        effective_dof_ratio=round(n_eff / n_members, 6),
        n_sources=len(unique_sources),
        multi_source_error_correlation=round(src_rho, 6),
        source_n_eff=round(src_neff, 6),
        spread_skill_ratio=round(ssr, 6),
        rank_uniformity_l1=round(rank_l1, 6),
    )


def conformal_quantile(scores: Sequence[float], level: float) -> float:
    """Finite-sample split-conformal quantile at ``ceil((n + 1) * level) / n``."""
    if not scores:
        raise ValueError("scores must be non-empty.")
    if not (0.0 < level < 1.0):
        raise ValueError("level must lie strictly in (0, 1).")
    ordered = sorted(float(s) for s in scores)
    n = len(ordered)
    idx = min(n - 1, max(0, int(math.ceil((n + 1) * level)) - 1))
    return ordered[idx]


def _tail_feature(rec: AlignedHydroRecord) -> float:
    """Standardized distance above/below the extreme-tail runoff threshold ``z_tail``."""
    fc = rec.forecast
    return (fc.point_forecast - fc.tail_threshold_z) / max(0.08, fc.ensemble_std)


def _fit_causal_platt_logistic(
    xs: Sequence[float],
    ys: Sequence[int],
    l2_slope: float = 1.25,
    n_iter: int = 8,
) -> tuple[float, float]:
    """Fit monotone Platt logistic calibration ``sigma(a + b * x)`` with unpenalized intercept ``a``.

    Leaving intercept ``a`` unpenalized ensures ``mean(p_hat) == mean(y)`` on the causal
    history, eliminating systematic signed probability bias while regularizing slope ``b >= 0``.
    """
    n = len(xs)
    pos = sum(ys)
    base_p = (pos + 0.15) / (n + 0.30)
    a = _logit(base_p)
    b = 0.75

    for _ in range(n_iter):
        g_a = 0.0
        g_b = l2_slope * (b - 0.65)
        h_aa = 1e-6
        h_ab = 0.0
        h_bb = l2_slope

        for x, y in zip(xs, ys):
            p = _sigmoid(a + b * x)
            diff = p - float(y)
            w = max(1e-6, p * (1.0 - p))
            g_a += diff
            g_b += diff * x
            h_aa += w
            h_ab += w * x
            h_bb += w * x * x

        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (h_aa * g_b - h_ab * g_a) / det
        a -= max(-1.5, min(1.5, da))
        b = max(0.02, min(4.5, b - max(-1.5, min(1.5, db))))
        if abs(da) + abs(db) < 1e-6:
            break

    # Final 2-step pure intercept polish so mean predicted probability matches causal base rate
    target_sum = float(pos) if 0 < pos < n else n * base_p
    for _ in range(3):
        preds = [_sigmoid(a + b * x) for x in xs]
        err = sum(preds) - target_sum
        slope_a = sum(max(1e-6, p * (1.0 - p)) for p in preds)
        a -= max(-1.0, min(1.0, err / max(1e-6, slope_a)))

    return a, b


def _predict_causal_isotonic_pav(
    xs: Sequence[float],
    ys: Sequence[int],
    x_query: float,
) -> float:
    """Pool-Adjacent-Violators (PAV) monotone probability fit with piecewise-linear interpolation."""
    pairs = sorted(zip(xs, ys), key=lambda item: item[0])
    # Each block: [sum_y, count, sum_x]
    blocks: list[list[float]] = [[float(y), 1.0, float(x)] for x, y in pairs]
    idx = 0
    while idx < len(blocks) - 1:
        if blocks[idx][0] / blocks[idx][1] > blocks[idx + 1][0] / blocks[idx + 1][1]:
            blocks[idx][0] += blocks[idx + 1][0]
            blocks[idx][1] += blocks[idx + 1][1]
            blocks[idx][2] += blocks[idx + 1][2]
            blocks.pop(idx + 1)
            if idx > 0:
                idx -= 1
        else:
            idx += 1

    knots = [(blk[2] / blk[1], blk[0] / blk[1]) for blk in blocks]
    if len(knots) == 1:
        return knots[0][1]
    if x_query <= knots[0][0]:
        return knots[0][1]
    if x_query >= knots[-1][0]:
        return knots[-1][1]
    for (x0, p0), (x1, p1) in zip(knots[:-1], knots[1:]):
        if x0 <= x_query <= x1:
            if abs(x1 - x0) < 1e-9:
                return 0.5 * (p0 + p1)
            w = (x_query - x0) / (x1 - x0)
            return p0 + w * (p1 - p0)
    return knots[-1][1]


def _recalibrate_single_record(
    rec: AlignedHydroRecord,
    window: Sequence[AlignedHydroRecord],
    conservative_guard: bool,
) -> AlignedHydroRecord:
    """Apply conformal interval scaling and empirical-Gaussian tail probability recalibration."""
    fc = rec.forecast
    for h in window:
        assert_no_lookahead(fc.as_of_date, h.realized_release_date, context="causal_recalibration")

    std_scores = [
        abs(h.realized_runoff_z - h.forecast.point_forecast)
        / max(1e-6, h.forecast.ensemble_std)
        for h in window
    ]
    q_hat = conformal_quantile(std_scores, fc.nominal_level)
    raw_half = 0.5 * (fc.upper_bound - fc.lower_bound)
    new_half = q_hat * fc.ensemble_std
    if conservative_guard:
        new_half = max(raw_half, new_half)

    signed_residuals = [h.realized_runoff_z - h.forecast.point_forecast for h in window]
    mean_under_pred = sum(signed_residuals) / len(signed_residuals)
    rms_scale = math.sqrt(
        sum(
            (
                (h.realized_runoff_z - h.forecast.point_forecast - mean_under_pred)
                / max(1e-6, h.forecast.ensemble_std)
            )
            ** 2
            for h in window
        )
        / len(window)
    )
    eff_std = max(0.08, fc.ensemble_std * max(0.75, rms_scale))
    debiased_center = fc.point_forecast + mean_under_pred
    gauss_prob = 1.0 - _normal_cdf((fc.tail_threshold_z - debiased_center) / eff_std)

    needed_std_resid = (fc.tail_threshold_z - fc.point_forecast) / max(1e-6, fc.ensemble_std)
    emp_exceed_count = sum(
        1
        for h in window
        if ((h.realized_runoff_z - h.forecast.point_forecast) / max(1e-6, h.forecast.ensemble_std))
        >= needed_std_resid
    )
    emp_prob = emp_exceed_count / len(window)
    cal_prob = min(0.995, max(0.002, 0.35 * emp_prob + 0.65 * gauss_prob))

    adj_fc = replace(
        fc,
        lower_bound=round(fc.point_forecast - new_half, 6),
        upper_bound=round(fc.point_forecast + new_half, 6),
        prob_exceed_tail=round(cal_prob, 6),
    )
    return replace(rec, forecast=adj_fc)


def apply_causal_pooled_recalibration(
    records: Sequence[AlignedHydroRecord],
    min_history: int = 12,
    rolling_window: int = 48,
) -> list[AlignedHydroRecord]:
    """Horizon-specific rolling causal recalibration without regime conditioning."""
    adjusted: list[AlignedHydroRecord] = []
    for rec in records:
        as_of = rec.forecast.as_of_date
        horizon = rec.forecast.horizon_months
        hist = [
            h
            for h in records
            if h.forecast.basin_id == rec.forecast.basin_id
            and h.forecast.horizon_months == horizon
            and h.realized_release_date <= as_of
        ]
        if len(hist) < min_history:
            adjusted.append(rec)
            continue
        hist.sort(key=lambda h: (h.realized_release_date, h.forecast.origin_period))
        win = hist[-rolling_window:] if rolling_window > 0 else hist
        adjusted.append(_recalibrate_single_record(rec, win, conservative_guard=False))
    return adjusted


def apply_causal_regime_recalibration(
    records: Sequence[AlignedHydroRecord],
    min_history: int = 12,
    regime_min_history: int = 8,
    rolling_window: int = 48,
    conservative_transition_guard: bool = True,
) -> list[AlignedHydroRecord]:
    """Strictly causal regime-aware recalibration under multi-season delayed feedback."""
    adjusted: list[AlignedHydroRecord] = []
    for rec in records:
        as_of = rec.forecast.as_of_date
        horizon = rec.forecast.horizon_months
        hist = [
            h
            for h in records
            if h.forecast.basin_id == rec.forecast.basin_id
            and h.forecast.horizon_months == horizon
            and h.realized_release_date <= as_of
        ]
        if len(hist) < min_history:
            adjusted.append(rec)
            continue

        hist.sort(key=lambda h: (h.realized_release_date, h.forecast.origin_period))
        pooled_win = hist[-rolling_window:] if rolling_window > 0 else hist

        regime_hist = [h for h in hist if h.origin_regime == rec.origin_regime]
        if len(regime_hist) >= regime_min_history:
            reg_win = regime_hist[-rolling_window:] if rolling_window > 0 else regime_hist
        else:
            reg_win = pooled_win

        guard = conservative_transition_guard and (
            rec.is_transition_window or rec.origin_regime == "whiplash_transition"
        )
        cand_reg = _recalibrate_single_record(rec, reg_win, conservative_guard=guard)

        if guard:
            cand_pool = _recalibrate_single_record(rec, pooled_win, conservative_guard=True)
            reg_w = cand_reg.forecast.upper_bound - cand_reg.forecast.lower_bound
            pool_w = cand_pool.forecast.upper_bound - cand_pool.forecast.lower_bound
            blended_prob = round(
                0.5 * cand_reg.forecast.prob_exceed_tail
                + 0.5 * cand_pool.forecast.prob_exceed_tail,
                6,
            )
            if pool_w > reg_w:
                adj_fc = replace(
                    cand_reg.forecast,
                    lower_bound=cand_pool.forecast.lower_bound,
                    upper_bound=cand_pool.forecast.upper_bound,
                    prob_exceed_tail=blended_prob,
                )
            else:
                adj_fc = replace(cand_reg.forecast, prob_exceed_tail=blended_prob)
            cand_reg = replace(cand_reg, forecast=adj_fc)

        adjusted.append(cand_reg)

    return adjusted


def _emos_tail_prob(
    point_forecast: float,
    ensemble_std: float,
    tail_threshold_z: float,
    alpha: float,
    beta: float,
    mse_res: float,
    scale_ratio: float,
) -> float:
    eff_sd = max(0.10, 0.55 * math.sqrt(mse_res) + 0.45 * ensemble_std * scale_ratio)
    z = (tail_threshold_z - (alpha + beta * point_forecast)) / eff_sd
    return min(0.995, max(0.002, 1.0 - _normal_cdf(z)))


def apply_causal_tail_probability_recalibration(
    records: Sequence[AlignedHydroRecord],
    min_history: int = 12,
    regime_min_history: int = 8,
    interval_rolling_window: int = 48,
    tail_rolling_window: int = 120,
) -> list[AlignedHydroRecord]:
    """Strictly causal regime- and horizon-aware extreme-tail (``z >= 1.35``) & 80% interval calibrator.

    Combines:
    1. Causal regime-aware conformal 80% prediction intervals (preserving ~80%-85% OOS coverage).
    2. Causal online proper-score aggregation (exponentially weighted hedge on strictly causal
       historical Brier + log-loss) over three hydrological tail probability experts:
       - Smooth raw ensemble Gaussian exceedance,
       - Causal error-scale & bias-corrected Gaussian exceedance, and
       - Causal regime-conditioned heteroskedastic EMOS (Gneiting et al. 2005) with Bayesian
         slope shrinkage and log-odds mean calibration.
       Every historical calibration record strictly satisfies ``realized_release_date <= as_of_date``.
    """
    by_bh: dict[tuple[str, int], list[AlignedHydroRecord]] = {}
    for rec in records:
        by_bh.setdefault((rec.forecast.basin_id, rec.forecast.horizon_months), []).append(rec)
    for key in by_bh:
        by_bh[key].sort(key=lambda h: (h.realized_release_date, h.forecast.origin_period))

    adjusted: list[AlignedHydroRecord] = []
    for rec in records:
        fc = rec.forecast
        as_of = fc.as_of_date
        candidates = by_bh[(fc.basin_id, fc.horizon_months)]
        hist = [h for h in candidates if h.realized_release_date <= as_of]

        if len(hist) < min_history:
            adjusted.append(rec)
            continue

        for h in hist:
            assert_no_lookahead(as_of, h.realized_release_date, context="causal_tail_calibrator")

        # 1. Causal 80% interval conformal calibration (sharp ~81%-85% coverage)
        int_pool = hist[-interval_rolling_window:] if interval_rolling_window > 0 else hist
        reg_int_pool = [h for h in int_pool if h.origin_regime == rec.origin_regime]

        pool_scores = [
            abs(h.realized_runoff_z - h.forecast.point_forecast) / max(1e-6, h.forecast.ensemble_std)
            for h in int_pool
        ]
        q_pool = conformal_quantile(pool_scores, fc.nominal_level)

        if len(reg_int_pool) >= regime_min_history:
            reg_scores = [
                abs(h.realized_runoff_z - h.forecast.point_forecast)
                / max(1e-6, h.forecast.ensemble_std)
                for h in reg_int_pool
            ]
            q_reg = conformal_quantile(reg_scores, fc.nominal_level)
            if rec.is_transition_window or rec.origin_regime == "whiplash_transition":
                q_use = max(q_pool, 0.5 * (q_reg + q_pool))
            else:
                q_use = 0.65 * q_reg + 0.35 * q_pool
        else:
            q_use = q_pool

        raw_half = 0.5 * (fc.upper_bound - fc.lower_bound)
        new_half = q_use * fc.ensemble_std
        if rec.origin_regime == "whiplash_transition":
            new_half = max(raw_half, new_half)

        # 2. Dedicated causal horizon- & regime-aware extreme-tail probability calibration
        tail_win = hist[-tail_rolling_window:] if tail_rolling_window > 0 else hist
        xs = [h.forecast.point_forecast for h in tail_win]
        ys = [h.realized_runoff_z for h in tail_win]
        yb = [int(h.realized_exceed_tail) for h in tail_win]
        ss = [max(0.06, h.forecast.ensemble_std) for h in tail_win]

        # Expert 1: Smooth unadjusted ensemble Gaussian tail
        def exp1(pt: float, sd: float, thresh: float) -> float:
            return min(0.995, max(0.002, 1.0 - _normal_cdf((thresh - pt) / max(0.06, sd))))

        # Expert 2: Causal error-scale & signed-bias corrected Gaussian tail
        raw_errs = [y - x for x, y in zip(xs, ys)]
        mean_bias = sum(raw_errs) / len(raw_errs)
        std_scale = math.sqrt(
            sum(((y - x - mean_bias) / s) ** 2 for x, y, s in zip(xs, ys, ss)) / len(xs)
        )

        def exp2(pt: float, sd: float, thresh: float) -> float:
            eff_s = max(0.08, sd * max(0.85, std_scale))
            return min(0.995, max(0.002, 1.0 - _normal_cdf((thresh - (pt + 0.5 * mean_bias)) / eff_s)))

        # Expert 3: Causal Bayesian-shrunk heteroskedastic EMOS + damped log-odds mean calibration
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        vx = sum((x - mx) ** 2 for x in xs)
        cov_xy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        prior_b = math.exp(-0.07 * fc.horizon_months)
        lam_b = 2.5
        beta = max(0.10, min(1.25, (cov_xy + lam_b * prior_b) / (vx + lam_b)))
        alpha = (len(xs) * (my - beta * mx)) / (len(xs) + 8.0)

        r_win = [h for h in tail_win if h.origin_regime == rec.origin_regime]
        if len(r_win) >= regime_min_history:
            r_res = [
                h.realized_runoff_z - (alpha + beta * h.forecast.point_forecast)
                for h in r_win
            ]
            alpha_reg = sum(r_res) / (len(r_win) + 20.0)
        else:
            alpha_reg = 0.0

        emos_resids = [y - (alpha + beta * x) for x, y in zip(xs, ys)]
        mse_res = sum(r * r for r in emos_resids) / max(1, len(emos_resids) - 1)
        mean_ens_var = sum(s * s for s in ss) / len(ss)
        scale_ratio = math.sqrt(mse_res / max(1e-4, mean_ens_var))

        past_emos_p = [
            _emos_tail_prob(h.forecast.point_forecast, h.forecast.ensemble_std, h.forecast.tail_threshold_z, alpha, beta, mse_res, scale_ratio)
            for h in tail_win
        ]
        emp_rate = sum(yb) / len(yb)
        mean_emos_p = sum(past_emos_p) / len(past_emos_p)
        w_cal = len(yb) / (len(yb) + 24.0)
        tgt_p = w_cal * emp_rate + (1.0 - w_cal) * mean_emos_p
        lo_shift = 0.0
        for _ in range(4):
            adj_ps = [_sigmoid(_logit(p) + lo_shift) for p in past_emos_p]
            diff = (sum(adj_ps) / len(adj_ps)) - tgt_p
            slope = sum(p * (1.0 - p) for p in adj_ps) / len(adj_ps) + 0.025
            lo_shift -= max(-0.7, min(0.7, diff / slope))

        def exp3(pt: float, sd: float, thresh: float, a_extra: float = 0.0) -> float:
            p0 = _emos_tail_prob(pt, sd, thresh, alpha + a_extra, beta, mse_res, scale_ratio)
            return min(0.995, max(0.002, _sigmoid(_logit(p0) + lo_shift)))

        # Evaluate strictly causal proper-score losses on tail_win to weight the 3 experts
        def _combo_loss(preds: Sequence[float]) -> float:
            bs = sum((p - float(y)) ** 2 for p, y in zip(preds, yb)) / len(yb)
            ll = sum(
                -(y * math.log(max(1e-6, p)) + (1 - y) * math.log(max(1e-6, 1.0 - p)))
                for p, y in zip(preds, yb)
            ) / len(yb)
            return 2.5 * bs + 0.35 * ll

        p1_hist = [exp1(h.forecast.point_forecast, h.forecast.ensemble_std, h.forecast.tail_threshold_z) for h in tail_win]
        p2_hist = [exp2(h.forecast.point_forecast, h.forecast.ensemble_std, h.forecast.tail_threshold_z) for h in tail_win]
        p3_hist = [exp3(h.forecast.point_forecast, h.forecast.ensemble_std, h.forecast.tail_threshold_z, 0.0) for h in tail_win]

        losses = [_combo_loss(p1_hist), _combo_loss(p2_hist), _combo_loss(p3_hist)]
        min_l = min(losses)
        eta = min(18.0, 0.35 * len(tail_win))
        raw_w = [math.exp(-eta * (l_val - min_l)) for l_val in losses]
        sum_w = sum(raw_w)
        weights = [w / sum_w for w in raw_w]

        c1 = exp1(fc.point_forecast, fc.ensemble_std, fc.tail_threshold_z)
        c2 = exp2(fc.point_forecast, fc.ensemble_std, fc.tail_threshold_z)
        c3 = exp3(fc.point_forecast, fc.ensemble_std, fc.tail_threshold_z, alpha_reg)
        p_cal = min(0.995, max(0.001, weights[0] * c1 + weights[1] * c2 + weights[2] * c3))

        adj_fc = replace(
            fc,
            lower_bound=round(fc.point_forecast - new_half, 6),
            upper_bound=round(fc.point_forecast + new_half, 6),
            prob_exceed_tail=round(p_cal, 6),
        )
        adjusted.append(replace(rec, forecast=adj_fc))

    return adjusted


def _summarize_record_slice(
    records: Sequence[AlignedHydroRecord],
    n_bins: int = 10,
) -> dict[str, Any]:
    y_true = [r.realized_runoff_z for r in records]
    y_pred = [r.forecast.point_forecast for r in records]
    lowers = [r.forecast.lower_bound for r in records]
    uppers = [r.forecast.upper_bound for r in records]
    y_bin = [r.realized_exceed_tail for r in records]
    probs = [r.forecast.prob_exceed_tail for r in records]
    nominal = records[0].forecast.nominal_level

    cov = interval_coverage(y_true, lowers, uppers, nominal_level=nominal)
    cal = expected_calibration_error(y_bin, probs, n_bins=n_bins)
    decomp = brier_decomposition(y_bin, probs, n_bins=n_bins)
    ens = compute_ensemble_diagnostics(records)

    return {
        "count": len(records),
        "mae": round(mae(y_true, y_pred), 6),
        "rmse": round(rmse(y_true, y_pred), 6),
        "signed_point_bias": round(signed_point_bias(y_true, y_pred), 6),
        "nominal_level": round(cov.nominal_level, 6),
        "empirical_coverage": round(cov.empirical_coverage, 6),
        "coverage_gap": round(cov.coverage_gap, 6),
        "undercoverage_gap": round(cov.undercoverage_gap, 6),
        "mean_interval_width": round(cov.mean_width, 6),
        "winkler_score": round(cov.winkler_score, 6),
        "tail_base_rate": round(sum(y_bin) / len(y_bin), 6),
        "brier_score": round(brier_score(y_bin, probs), 6),
        "log_loss": round(log_loss(y_bin, probs), 6),
        "signed_probability_bias": round(signed_probability_bias(y_bin, probs), 6),
        "ece": round(cal.ece, 6),
        "mce": round(cal.mce, 6),
        "brier_reliability": round(decomp["reliability"], 6),
        "brier_resolution": round(decomp["resolution"], 6),
        "n_eff": ens.n_eff,
        "effective_ensemble_size": ens.effective_ensemble_size,
        "mean_error_correlation": ens.mean_error_correlation,
        "n_sources": ens.n_sources,
        "multi_source_error_correlation": ens.multi_source_error_correlation,
        "source_n_eff": ens.source_n_eff,
        "spread_skill_ratio": ens.spread_skill_ratio,
        "rank_uniformity_l1": ens.rank_uniformity_l1,
    }


def evaluate_hydro_records(
    records: Sequence[AlignedHydroRecord],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute overall and stratified hydrological forecast, ensemble, and calibration metrics."""
    if not records:
        raise ValueError("Cannot evaluate empty AlignedHydroRecord sequence.")

    by_basin: dict[str, list[AlignedHydroRecord]] = {}
    by_horizon: dict[str, list[AlignedHydroRecord]] = {}
    by_bucket: dict[str, list[AlignedHydroRecord]] = {}
    by_regime: dict[str, list[AlignedHydroRecord]] = {}
    by_transition: dict[str, list[AlignedHydroRecord]] = {}

    for rec in records:
        by_basin.setdefault(rec.forecast.basin_id, []).append(rec)
        by_horizon.setdefault(rec.forecast.horizon_label, []).append(rec)
        by_bucket.setdefault(horizon_bucket(rec.forecast.horizon_months), []).append(rec)
        by_regime.setdefault(rec.origin_regime or "unlabeled", []).append(rec)
        t_key = "transition_window" if rec.is_transition_window else "steady_regime"
        by_transition.setdefault(t_key, []).append(rec)

    return {
        "overall": _summarize_record_slice(records, n_bins=n_bins),
        "by_basin": {
            k: _summarize_record_slice(by_basin[k], n_bins=n_bins)
            for k in sorted(by_basin.keys())
        },
        "by_horizon": {
            k: _summarize_record_slice(by_horizon[k], n_bins=n_bins)
            for k in sorted(by_horizon.keys(), key=lambda s: int(s.rstrip("M")))
        },
        "by_horizon_bucket": {
            k: _summarize_record_slice(by_bucket[k], n_bins=n_bins)
            for k in sorted(by_bucket.keys())
        },
        "by_regime": {
            k: _summarize_record_slice(by_regime[k], n_bins=n_bins)
            for k in sorted(by_regime.keys())
        },
        "by_transition_status": {
            k: _summarize_record_slice(by_transition[k], n_bins=n_bins)
            for k in sorted(by_transition.keys())
        },
    }


def evaluate_delayed_feedback_baselines(
    records: Sequence[AlignedHydroRecord],
    min_history: int = 12,
    regime_min_history: int = 8,
    rolling_window: int = 48,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compare raw ensemble vs. causal pooled, causal regime-aware, and dedicated tail-calibrated arms on common OOS."""
    counts_by_bh: dict[tuple[str, int], list[str]] = {}
    for r in records:
        counts_by_bh.setdefault((r.forecast.basin_id, r.forecast.horizon_months), []).append(
            r.realized_release_date
        )
    for k in counts_by_bh:
        counts_by_bh[k].sort()

    oos_indices: list[int] = []
    for idx, rec in enumerate(records):
        rel_dates = counts_by_bh[(rec.forecast.basin_id, rec.forecast.horizon_months)]
        avail = sum(1 for d in rel_dates if d <= rec.forecast.as_of_date)
        if avail >= min_history:
            oos_indices.append(idx)

    if not oos_indices:
        raise ValueError("No eligible out-of-sample records satisfy min_history.")

    pooled_all = apply_causal_pooled_recalibration(
        records, min_history=min_history, rolling_window=rolling_window
    )
    regime_all = apply_causal_regime_recalibration(
        records,
        min_history=min_history,
        regime_min_history=regime_min_history,
        rolling_window=rolling_window,
        conservative_transition_guard=True,
    )
    tail_cal_all = apply_causal_tail_probability_recalibration(
        records,
        min_history=min_history,
        regime_min_history=regime_min_history,
        interval_rolling_window=rolling_window,
        tail_rolling_window=max(96, 2 * rolling_window),
    )

    arms = {
        "unadjusted_ensemble": [records[i] for i in oos_indices],
        "causal_pooled_conformal": [pooled_all[i] for i in oos_indices],
        "causal_regime_aware": [regime_all[i] for i in oos_indices],
        "causal_tail_calibrated": [tail_cal_all[i] for i in oos_indices],
    }

    arm_reports: dict[str, Any] = {}
    for arm_name, arm_recs in arms.items():
        ev = evaluate_hydro_records(arm_recs, n_bins=n_bins)
        gate = verify_consistency(arm_recs, ev, n_bins=n_bins, raise_on_error=True)
        arm_reports[arm_name] = {
            "consistency_passed": bool(gate["passed"]),
            "overall": ev["overall"],
            "by_basin": ev["by_basin"],
            "by_horizon": ev["by_horizon"],
            "by_horizon_bucket": ev["by_horizon_bucket"],
            "by_regime": ev["by_regime"],
            "by_transition_status": ev["by_transition_status"],
        }

    raw_h = arm_reports["unadjusted_ensemble"]["by_horizon"]
    reg_h = arm_reports["causal_regime_aware"]["by_horizon"]
    tail_h = arm_reports["causal_tail_calibrated"]["by_horizon"]
    feedback_by_horizon: dict[str, Any] = {}
    for h_label in raw_h:
        feedback_by_horizon[h_label] = {
            "unadjusted_coverage": raw_h[h_label]["empirical_coverage"],
            "regime_aware_coverage": reg_h[h_label]["empirical_coverage"],
            "tail_calibrated_coverage": tail_h[h_label]["empirical_coverage"],
            "unadjusted_width": raw_h[h_label]["mean_interval_width"],
            "regime_aware_width": reg_h[h_label]["mean_interval_width"],
            "tail_calibrated_width": tail_h[h_label]["mean_interval_width"],
            "undercoverage_reduction": round(
                raw_h[h_label]["undercoverage_gap"] - tail_h[h_label]["undercoverage_gap"], 6
            ),
            "brier_improvement_regime_aware": round(
                raw_h[h_label]["brier_score"] - reg_h[h_label]["brier_score"], 6
            ),
            "brier_improvement_tail_calibrated": round(
                raw_h[h_label]["brier_score"] - tail_h[h_label]["brier_score"], 6
            ),
            "log_loss_improvement_tail_calibrated": round(
                raw_h[h_label]["log_loss"] - tail_h[h_label]["log_loss"], 6
            ),
            "ece_improvement_tail_calibrated": round(
                raw_h[h_label]["ece"] - tail_h[h_label]["ece"], 6
            ),
        }

    raw_b = arm_reports["unadjusted_ensemble"]["by_horizon_bucket"]
    reg_b = arm_reports["causal_regime_aware"]["by_horizon_bucket"]
    tail_b = arm_reports["causal_tail_calibrated"]["by_horizon_bucket"]
    feedback_by_bucket: dict[str, Any] = {}
    for b_label in raw_b:
        feedback_by_bucket[b_label] = {
            "unadjusted_coverage": raw_b[b_label]["empirical_coverage"],
            "regime_aware_coverage": reg_b[b_label]["empirical_coverage"],
            "tail_calibrated_coverage": tail_b[b_label]["empirical_coverage"],
            "unadjusted_width": raw_b[b_label]["mean_interval_width"],
            "tail_calibrated_width": tail_b[b_label]["mean_interval_width"],
            "undercoverage_reduction": round(
                raw_b[b_label]["undercoverage_gap"] - tail_b[b_label]["undercoverage_gap"], 6
            ),
            "brier_improvement_regime_aware": round(
                raw_b[b_label]["brier_score"] - reg_b[b_label]["brier_score"], 6
            ),
            "brier_improvement_tail_calibrated": round(
                raw_b[b_label]["brier_score"] - tail_b[b_label]["brier_score"], 6
            ),
            "log_loss_improvement_tail_calibrated": round(
                raw_b[b_label]["log_loss"] - tail_b[b_label]["log_loss"], 6
            ),
            "abs_prob_bias_reduction_tail_calibrated": round(
                abs(raw_b[b_label]["signed_probability_bias"])
                - abs(tail_b[b_label]["signed_probability_bias"]),
                6,
            ),
            "ece_improvement_tail_calibrated": round(
                raw_b[b_label]["ece"] - tail_b[b_label]["ece"], 6
            ),
        }

    return {
        "total_aligned_records": len(records),
        "oos_evaluated_records": len(oos_indices),
        "min_history": min_history,
        "nominal_level": records[0].forecast.nominal_level,
        "tail_threshold_z": records[0].forecast.tail_threshold_z,
        "strategies": arm_reports,
        "delayed_feedback_by_horizon": feedback_by_horizon,
        "delayed_feedback_by_horizon_bucket": feedback_by_bucket,
    }


def _find_non_finite(obj: Any, prefix: str = "") -> list[str]:
    bad: list[str] = []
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
    records: Sequence[AlignedHydroRecord],
    metrics_or_payload: Mapping[str, Any],
    n_bins: int = 10,
    tol: float = 1e-5,
    summary_path: str | Path | None = None,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Verify finiteness, zero look-ahead causality, partition conservation, and metric/summary parity."""
    metrics = (
        metrics_or_payload["metrics"]
        if "metrics" in metrics_or_payload and isinstance(metrics_or_payload["metrics"], Mapping)
        else metrics_or_payload
    )

    errors: list[str] = []
    if not records:
        errors.append("records sequence is empty.")
    else:
        non_finite = _find_non_finite(metrics_or_payload, "payload")
        if non_finite:
            errors.append(f"Non-finite values detected: {', '.join(non_finite[:5])}")

        for idx, rec in enumerate(records):
            if rec.realized_release_date <= rec.forecast.as_of_date:
                errors.append(
                    f"Look-ahead violation at record[{idx}]: realized_release_date="
                    f"{rec.realized_release_date!r} <= as_of_date={rec.forecast.as_of_date!r}"
                )
                break
            if rec.forecast.upper_bound < rec.forecast.lower_bound:
                errors.append(
                    f"Inverted interval at record[{idx}]: "
                    f"[{rec.forecast.lower_bound}, {rec.forecast.upper_bound}]"
                )
                break

        overall = metrics.get("overall")
        if not isinstance(overall, Mapping):
            errors.append("Missing 'overall' metrics mapping.")
        else:
            expected_n = len(records)
            if int(overall.get("count", -1)) != expected_n:
                errors.append(
                    f"overall.count={overall.get('count')} != len(records)={expected_n}"
                )

            for part_key in (
                "by_basin",
                "by_horizon",
                "by_horizon_bucket",
                "by_regime",
                "by_transition_status",
            ):
                part = metrics.get(part_key)
                if not isinstance(part, Mapping):
                    errors.append(f"Missing partition mapping {part_key!r}.")
                    continue
                part_sum = sum(int(v.get("count", 0)) for v in part.values() if isinstance(v, Mapping))
                if part_sum != expected_n:
                    errors.append(
                        f"Partition {part_key!r} count sum={part_sum} != {expected_n}"
                    )

            recomputed = _summarize_record_slice(records, n_bins=n_bins)
            checked_fields = (
                "mae",
                "rmse",
                "signed_point_bias",
                "empirical_coverage",
                "mean_interval_width",
                "winkler_score",
                "brier_score",
                "log_loss",
                "signed_probability_bias",
                "ece",
                "n_eff",
                "effective_ensemble_size",
                "mean_error_correlation",
                "multi_source_error_correlation",
                "source_n_eff",
            )
            for field in checked_fields:
                got = float(overall.get(field, float("nan")))
                exp = float(recomputed[field])
                if not math.isfinite(got) or abs(got - exp) > tol:
                    errors.append(
                        f"Metric parity mismatch on overall.{field}: got={got!r}, expected={exp!r}"
                    )

            n_members = len(records[0].forecast.ensemble_members)
            if float(overall.get("rmse", -1.0)) + tol < float(overall.get("mae", 0.0)):
                errors.append("Mathematical invariant violated: rmse < mae.")
            eff_m = float(overall.get("n_eff", 0.0))
            if not (1.0 - tol <= eff_m <= n_members + tol):
                errors.append(f"n_eff={eff_m} outside [1, {n_members}].")

            if summary_path is not None:
                sp = Path(summary_path)
                if not sp.is_file():
                    errors.append(f"Summary markdown file missing: {sp}")
                else:
                    text = sp.read_text(encoding="utf-8")
                    cov_pct = f"{float(overall['empirical_coverage']) * 100:.2f}%"
                    brier_str = f"{float(overall['brier_score']):.4f}"
                    if cov_pct not in text or brier_str not in text:
                        errors.append(
                            f"Summary parity mismatch in {sp.name}: expected {cov_pct!r} and {brier_str!r}."
                        )

    passed = len(errors) == 0
    if not passed and raise_on_error:
        raise ValueError("Monsoon consistency gate failed: " + "; ".join(errors))

    return {
        "passed": passed,
        "checked_records": len(records),
        "tolerance": tol,
        "errors": errors,
    }
