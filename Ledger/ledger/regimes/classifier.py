"""Explicit macroeconomic regime definitions and regime-stratified split utilities.

Regime classification is strictly causal: the regime assigned to period ``t``
depends exclusively on realized inflation and policy-rate history up to and
including period ``t`` (never ``t + 1`` or later). When tagging aligned forecast
records, ``origin_regime`` uses the latest period whose ``release_date <= as_of_date``
so zero look-ahead leakage occurs.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from enum import Enum
from typing import Dict, List, Mapping, Optional, Sequence

from ledger.data import AlignedForecastRecord, add_months


class MacroRegime(str, Enum):
    """Explicit macroeconomic inflation & policy regimes."""

    ANCHORED_LOW = "anchored_low"
    SURGE = "surge"
    DISINFLATION = "disinflation"
    POLICY_PIVOT = "policy_pivot"


@dataclass(frozen=True)
class RegimeConfig:
    """Thresholds for causal macroeconomic regime classification.

    All thresholds are expressed in percentage points (pp).
    """

    lookback_months: int = 6
    surge_level_pct: float = 3.8
    surge_high_level_pct: float = 5.0
    surge_momentum_pp: float = 0.5
    disinflation_drop_pp: float = 1.0
    disinflation_from_level_pct: float = 2.8
    low_inflation_floor_pct: float = 1.0
    policy_pivot_pp: float = 0.75


# Type alias for immutable record collections inside splits
TupleList = tuple[AlignedForecastRecord, ...]


@dataclass(frozen=True)
class RegimeSplit:
    """Named train/test split over aligned forecast records."""

    name: str
    train: TupleList
    test: TupleList
    metadata: Dict[str, object]


def classify_regime_series(
    realized_by_period: Mapping[str, float],
    policy_rate_by_period: Optional[Mapping[str, float]] = None,
    config: Optional[RegimeConfig] = None,
) -> Dict[str, MacroRegime]:
    """Causally assign a ``MacroRegime`` to every period in ``realized_by_period``.

    Precedence at period ``t`` (using trailing ``L = config.lookback_months``):
    1. ``SURGE``: inflation >= ``surge_level_pct`` with rising trailing momentum
       (``delta_pi >= surge_momentum_pp``), OR elevated inflation
       (>= ``surge_high_level_pct``) that is not sharply disinflating.
    2. ``DISINFLATION``: sharp trailing drop (``delta_pi <= -disinflation_drop_pp``)
       from an elevated prior level (>= ``disinflation_from_level_pct``), OR
       below-floor inflation (< ``low_inflation_floor_pct``) with negative momentum.
    3. ``POLICY_PIVOT``: material trailing policy-rate move
       (``|delta_r| >= policy_pivot_pp``) outside surge/disinflation episodes.
    4. ``ANCHORED_LOW``: low/moderate stable inflation otherwise.
    """
    cfg = config or RegimeConfig()
    periods = sorted(realized_by_period.keys())
    regimes: Dict[str, MacroRegime] = {}

    for period in periods:
        pi_t = float(realized_by_period[period])
        prev_period = add_months(period, -cfg.lookback_months)
        pi_prev = realized_by_period.get(prev_period)
        delta_pi = (pi_t - float(pi_prev)) if pi_prev is not None else 0.0

        delta_r = 0.0
        if policy_rate_by_period is not None and period in policy_rate_by_period:
            r_prev = policy_rate_by_period.get(prev_period)
            if r_prev is not None:
                delta_r = float(policy_rate_by_period[period]) - float(r_prev)

        if (pi_t >= cfg.surge_level_pct and delta_pi >= cfg.surge_momentum_pp) or (
            pi_t >= cfg.surge_high_level_pct and delta_pi > -cfg.disinflation_drop_pp
        ):
            regime = MacroRegime.SURGE
        elif (
            pi_prev is not None
            and float(pi_prev) >= cfg.disinflation_from_level_pct
            and delta_pi <= -cfg.disinflation_drop_pp
        ) or (pi_t < cfg.low_inflation_floor_pct and delta_pi < 0.0):
            regime = MacroRegime.DISINFLATION
        elif abs(delta_r) >= cfg.policy_pivot_pp:
            regime = MacroRegime.POLICY_PIVOT
        else:
            regime = MacroRegime.ANCHORED_LOW

        regimes[period] = regime

    return regimes


def _is_causal_transition_period(
    period: Optional[str],
    regime_by_period: Mapping[str, MacroRegime],
    transition_window_months: int = 3,
) -> bool:
    """Return True if a regime change occurred at or within ``transition_window_months`` ending at ``period``."""
    if period is None or period not in regime_by_period:
        return False
    for lag in range(max(1, transition_window_months)):
        curr = add_months(period, -lag)
        prev = add_months(curr, -1)
        if curr in regime_by_period and prev in regime_by_period:
            if regime_by_period[curr] != regime_by_period[prev]:
                return True
    return False


def label_records_with_regimes(
    records: Sequence[AlignedForecastRecord],
    regime_by_period: Mapping[str, MacroRegime],
    transition_window_months: int = 3,
) -> List[AlignedForecastRecord]:
    """Attach vintage-safe ``origin_regime``, ``is_regime_transition``, and ex-post ``realized_regime``.

    Both ``origin_regime`` and ``is_regime_transition`` are computed strictly from
    ``record.known_realized_period`` and earlier periods (all with
    ``release_date <= as_of_date``), guaranteeing zero look-ahead leakage.
    ``realized_regime`` records the regime at ``record.target_end_period`` purely
    for ex-post diagnostic auditing.
    """
    labeled: List[AlignedForecastRecord] = []
    for rec in records:
        origin_reg = (
            regime_by_period[rec.known_realized_period].value
            if rec.known_realized_period in regime_by_period
            else MacroRegime.ANCHORED_LOW.value
        )
        realized_reg = (
            regime_by_period[rec.target_end_period].value
            if rec.target_end_period in regime_by_period
            else None
        )
        is_trans = _is_causal_transition_period(
            rec.known_realized_period,
            regime_by_period,
            transition_window_months=transition_window_months,
        )
        labeled.append(
            replace(
                rec,
                origin_regime=origin_reg,
                realized_regime=realized_reg,
                is_regime_transition=is_trans,
            )
        )
    return labeled


def stratified_regime_split(
    records: Sequence[AlignedForecastRecord],
    train_frac: float = 0.70,
    seed: int = 20261127,
) -> RegimeSplit:
    """Deterministically split records into train/test while preserving regime mix."""
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must lie in (0, 1), got {train_frac}.")

    rng = random.Random(seed)
    by_regime: Dict[str, List[AlignedForecastRecord]] = {}
    for rec in records:
        key = rec.origin_regime or MacroRegime.ANCHORED_LOW.value
        by_regime.setdefault(key, []).append(rec)

    train: List[AlignedForecastRecord] = []
    test: List[AlignedForecastRecord] = []
    regime_counts: Dict[str, Dict[str, int]] = {}

    for regime_name in sorted(by_regime.keys()):
        bucket = list(by_regime[regime_name])
        rng.shuffle(bucket)
        n_total = len(bucket)
        if n_total == 1:
            n_train = 1
        else:
            n_train = max(1, min(n_total - 1, int(round(n_total * train_frac))))
        train.extend(bucket[:n_train])
        test.extend(bucket[n_train:])
        regime_counts[regime_name] = {
            "train": n_train,
            "test": n_total - n_train,
        }

    return RegimeSplit(
        name="stratified_regime_split",
        train=tuple(train),
        test=tuple(test),
        metadata={
            "train_frac": train_frac,
            "seed": seed,
            "regime_counts": regime_counts,
        },
    )


def rolling_origin_regime_splits(
    records: Sequence[AlignedForecastRecord],
    min_train_periods: int = 36,
    test_window_periods: int = 12,
    step_periods: int = 12,
    purge_horizon: bool = True,
) -> List[RegimeSplit]:
    """Generate walk-forward temporal splits with optional horizon purging.

    When ``purge_horizon=True``, any training record whose realized target was not
    yet publicly released before the earliest test ``as_of_date``
    (``train_rec.target_end_release_date >= min_test_as_of_date``) is purged from
    the training set. This guarantees zero temporal or multi-horizon target leakage.
    """
    unique_origins = sorted({rec.expectation.origin_period for rec in records})
    splits: List[RegimeSplit] = []

    cursor = min_train_periods
    fold = 0
    while cursor + test_window_periods <= len(unique_origins):
        test_origins = set(unique_origins[cursor : cursor + test_window_periods])
        test_records = [
            rec for rec in records if rec.expectation.origin_period in test_origins
        ]
        if not test_records:
            cursor += step_periods
            continue

        min_test_as_of = min(rec.expectation.as_of_date for rec in test_records)
        train_candidates = [
            rec for rec in records if rec.expectation.as_of_date < min_test_as_of
        ]
        if purge_horizon:
            train_records = [
                rec
                for rec in train_candidates
                if rec.target_end_release_date < min_test_as_of
            ]
        else:
            train_records = train_candidates

        if train_records:
            fold += 1
            test_regimes = sorted(
                {rec.origin_regime or MacroRegime.ANCHORED_LOW.value for rec in test_records}
            )
            splits.append(
                RegimeSplit(
                    name=f"walk_forward_fold_{fold:02d}",
                    train=tuple(train_records),
                    test=tuple(test_records),
                    metadata={
                        "fold": fold,
                        "purge_horizon": purge_horizon,
                        "min_test_as_of_date": min_test_as_of.isoformat(),
                        "test_start_period": min(test_origins),
                        "test_end_period": max(test_origins),
                        "train_count": len(train_records),
                        "test_count": len(test_records),
                        "test_regimes": test_regimes,
                    },
                )
            )
        cursor += step_periods

    return splits


def leave_one_regime_out_splits(
    records: Sequence[AlignedForecastRecord],
) -> List[RegimeSplit]:
    """Create out-of-regime splits holding out each observed ``origin_regime``."""
    regimes_present = sorted(
        {rec.origin_regime or MacroRegime.ANCHORED_LOW.value for rec in records}
    )
    splits: List[RegimeSplit] = []
    for held_out in regimes_present:
        test = tuple(
            rec
            for rec in records
            if (rec.origin_regime or MacroRegime.ANCHORED_LOW.value) == held_out
        )
        train = tuple(
            rec
            for rec in records
            if (rec.origin_regime or MacroRegime.ANCHORED_LOW.value) != held_out
        )
        if train and test:
            splits.append(
                RegimeSplit(
                    name=f"loro_holdout_{held_out}",
                    train=train,
                    test=test,
                    metadata={
                        "held_out_regime": held_out,
                        "train_count": len(train),
                        "test_count": len(test),
                    },
                )
            )
    return splits
