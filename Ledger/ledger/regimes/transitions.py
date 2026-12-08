"""Stride: Regime segmentation, transition-window summaries, and causal transition audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Mapping, Optional, Sequence

from ledger.data import AlignedForecastRecord, add_months
from ledger.regimes.classifier import (
    MacroRegime,
    RegimeConfig,
    _is_causal_transition_period,
    classify_regime_series,
    label_records_with_regimes,
)


@dataclass(frozen=True)
class RegimeEpisode:
    """Contiguous monthly run spent in a single ``MacroRegime``."""

    regime: str
    start_period: str
    end_period: str
    length_months: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TransitionWindowSummary:
    """Counts and transition shares across macro regimes."""

    total_records: int
    transition_records: int
    steady_records: int
    transition_share: float
    by_origin_regime: Dict[str, Dict[str, object]]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def is_causal_transition_period(
    period: Optional[str],
    regime_by_period: Mapping[str, MacroRegime],
    transition_window_months: int = 3,
) -> bool:
    """Public causal check: True iff a regime change occurred in the trailing window ending at ``period``."""
    return _is_causal_transition_period(
        period,
        regime_by_period,
        transition_window_months=transition_window_months,
    )


def segment_regime_episodes(
    regime_by_period: Mapping[str, MacroRegime],
) -> List[RegimeEpisode]:
    """Segment a chronologically ordered regime map into contiguous ``RegimeEpisode`` runs."""
    periods = sorted(regime_by_period.keys())
    if not periods:
        return []

    episodes: List[RegimeEpisode] = []
    cur_reg = regime_by_period[periods[0]].value
    cur_start = periods[0]
    cur_end = periods[0]
    cur_len = 1

    for p in periods[1:]:
        reg_val = regime_by_period[p].value
        if reg_val == cur_reg and p == add_months(cur_end, 1):
            cur_end = p
            cur_len += 1
        else:
            episodes.append(
                RegimeEpisode(
                    regime=cur_reg,
                    start_period=cur_start,
                    end_period=cur_end,
                    length_months=cur_len,
                )
            )
            cur_reg = reg_val
            cur_start = p
            cur_end = p
            cur_len = 1

    episodes.append(
        RegimeEpisode(
            regime=cur_reg,
            start_period=cur_start,
            end_period=cur_end,
            length_months=cur_len,
        )
    )
    return episodes


def summarize_transition_windows(
    records: Sequence[AlignedForecastRecord],
) -> TransitionWindowSummary:
    """Summarize transition vs. steady-state counts overall and by ``origin_regime``."""
    total = len(records)
    trans = sum(1 for r in records if r.is_regime_transition)
    steady = total - trans

    by_reg_raw: Dict[str, List[AlignedForecastRecord]] = {}
    for rec in records:
        r_key = rec.origin_regime or MacroRegime.ANCHORED_LOW.value
        by_reg_raw.setdefault(r_key, []).append(rec)

    by_reg: Dict[str, Dict[str, object]] = {}
    for r_key in sorted(by_reg_raw.keys()):
        bucket = by_reg_raw[r_key]
        n_r = len(bucket)
        n_t = sum(1 for r in bucket if r.is_regime_transition)
        by_reg[r_key] = {
            "count": n_r,
            "transition_count": n_t,
            "steady_count": n_r - n_t,
            "transition_share": round(n_t / n_r, 6) if n_r > 0 else 0.0,
        }

    return TransitionWindowSummary(
        total_records=total,
        transition_records=trans,
        steady_records=steady,
        transition_share=round(trans / total, 6) if total > 0 else 0.0,
        by_origin_regime=by_reg,
    )


def audit_transition_causality(
    records: Sequence[AlignedForecastRecord],
    regime_by_period: Mapping[str, MacroRegime],
    transition_window_months: int = 3,
    raise_on_error: bool = True,
) -> Dict[str, object]:
    """Verify every record's ``is_regime_transition`` matches its strictly causal trailing window."""
    mismatches: List[str] = []
    for idx, rec in enumerate(records):
        expected = is_causal_transition_period(
            rec.known_realized_period,
            regime_by_period,
            transition_window_months=transition_window_months,
        )
        if rec.is_regime_transition != expected:
            mismatches.append(
                f"index={idx} ({rec.expectation.origin_period}): got {rec.is_regime_transition}, expected {expected}"
            )
        if rec.known_release_date is not None and rec.known_release_date > rec.expectation.as_of_date:
            mismatches.append(
                f"index={idx} ({rec.expectation.origin_period}): known_release_date > as_of_date"
            )

    report = {
        "passed": len(mismatches) == 0,
        "checked_count": len(records),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:5],
    }
    if mismatches and raise_on_error:
        raise ValueError("Stride transition causality audit failed: " + "; ".join(mismatches[:3]))
    return report


def stress_test_policy_pivot_sensitivity(
    realized_by_period: Mapping[str, float],
    policy_rate_by_period: Mapping[str, float],
    pivot_thresholds_pp: Sequence[float] = (0.50, 0.75, 1.00, 1.50),
    transition_window_months: int = 3,
) -> Dict[str, object]:
    """Sweep ``RegimeConfig.policy_pivot_pp`` and verify causal regime/episode sensitivity.

    Increasing ``policy_pivot_pp`` strictly tightens the ``policy_pivot`` trigger, so
    ``policy_pivot`` month counts must be monotonically non-increasing across sorted
    thresholds.
    """
    if not pivot_thresholds_pp:
        raise ValueError("pivot_thresholds_pp must be non-empty.")

    ordered_thresholds = sorted(float(t) for t in pivot_thresholds_pp)
    by_threshold: Dict[str, Dict[str, object]] = {}
    prev_pivot_months: Optional[int] = None
    monotone_ok = True

    for thr in ordered_thresholds:
        if thr <= 0.0:
            raise ValueError(f"policy_pivot_pp threshold must be > 0, got {thr}.")
        cfg = RegimeConfig(policy_pivot_pp=thr)
        regimes = classify_regime_series(
            realized_by_period=realized_by_period,
            policy_rate_by_period=policy_rate_by_period,
            config=cfg,
        )
        episodes = segment_regime_episodes(regimes)
        counts: Dict[str, int] = {r.value: 0 for r in MacroRegime}
        for reg in regimes.values():
            counts[reg.value] += 1

        trans_months = sum(
            1
            for p in regimes
            if is_causal_transition_period(
                p, regimes, transition_window_months=transition_window_months
            )
        )
        pivot_months = counts[MacroRegime.POLICY_PIVOT.value]
        if prev_pivot_months is not None and pivot_months > prev_pivot_months:
            monotone_ok = False
        prev_pivot_months = pivot_months

        key = f"pivot_{thr:.2f}pp"
        by_threshold[key] = {
            "policy_pivot_pp": thr,
            "total_months": len(regimes),
            "episode_count": len(episodes),
            "regime_month_counts": counts,
            "policy_pivot_months": pivot_months,
            "transition_months": trans_months,
            "transition_month_share": round(trans_months / len(regimes), 6)
            if regimes
            else 0.0,
        }

    return {
        "thresholds_pp": ordered_thresholds,
        "transition_window_months": transition_window_months,
        "pivot_count_monotone_non_increasing": monotone_ok,
        "by_threshold": by_threshold,
    }


def stress_test_transition_window_sweep(
    records: Sequence[AlignedForecastRecord],
    regime_by_period: Mapping[str, MacroRegime],
    window_widths: Sequence[int] = (1, 3, 6),
) -> Dict[str, object]:
    """Sweep trailing transition-window widths and verify monotone transition share & causality."""
    if not window_widths:
        raise ValueError("window_widths must be non-empty.")

    ordered = sorted(int(w) for w in window_widths)
    by_window: Dict[str, Dict[str, object]] = {}
    prev_trans: Optional[int] = None
    monotone_ok = True
    causality_all_passed = True

    for width in ordered:
        if width < 1:
            raise ValueError(f"transition_window_months must be >= 1, got {width}.")
        labeled = label_records_with_regimes(
            records, regime_by_period, transition_window_months=width
        )
        audit = audit_transition_causality(
            labeled,
            regime_by_period,
            transition_window_months=width,
            raise_on_error=True,
        )
        summary = summarize_transition_windows(labeled)
        if not audit["passed"]:
            causality_all_passed = False
        if prev_trans is not None and summary.transition_records < prev_trans:
            monotone_ok = False
        prev_trans = summary.transition_records

        by_window[f"window_{width}m"] = {
            "window_months": width,
            "causality_passed": bool(audit["passed"]),
            **summary.to_dict(),
        }

    return {
        "window_widths": ordered,
        "transition_count_monotone_non_decreasing": monotone_ok,
        "causality_all_passed": causality_all_passed,
        "by_window": by_window,
    }
