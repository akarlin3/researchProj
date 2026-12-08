"""Data schemas, vintage-aware loaders, horizon alignment, and synthetic fixtures.

All time alignment in Project Ledger is deterministic and strictly vintage-aware:
- Realized inflation prints carry both a monthly reference ``period`` (``YYYY-MM``)
  and a public ``release_date`` (``datetime.date``) plus ``vintage_id``.
- Market and survey expectations carry an ``as_of_date`` and forecast horizon
  (``1Y``, ``5Y``, ``10Y``).
- Any realized observation attached as a conditioning feature must satisfy
  ``release_date <= as_of_date`` (zero look-ahead leakage).
- Target realized inflation for a horizon of ``H`` years starting from
  ``origin_period`` is computed over the exact forward window
  ``[origin_period + 1m, ..., origin_period + 12*H m]``.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import random
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

HORIZONS_YEARS: Tuple[int, ...] = (1, 3, 5, 10)
FRED_GRAPH_CSV_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv"

PUBLIC_SERIES_SCHEMA: Dict[str, Dict[str, object]] = {
    "CPIAUCSL": {
        "name": "Consumer Price Index for All Urban Consumers (All Items)",
        "provider": "BLS / FRED",
        "category": "realized_inflation",
        "fred_id": "CPIAUCSL",
        "value_kind": "index_level",
        "frequency": "monthly",
        "units": "yoy_pct",
        "typical_release_lag_days": 14,
        "revisable": True,
    },
    "CPILFESL": {
        "name": "Consumer Price Index for All Urban Consumers (Core, Ex Food & Energy)",
        "provider": "BLS / FRED",
        "category": "realized_inflation",
        "fred_id": "CPILFESL",
        "value_kind": "index_level",
        "frequency": "monthly",
        "units": "yoy_pct",
        "typical_release_lag_days": 14,
        "revisable": True,
    },
    "PCEPI": {
        "name": "Personal Consumption Expenditures Price Index",
        "provider": "BEA / FRED",
        "category": "realized_inflation",
        "fred_id": "PCEPI",
        "value_kind": "index_level",
        "frequency": "monthly",
        "units": "yoy_pct",
        "typical_release_lag_days": 28,
        "revisable": True,
    },
    "PCEPILFE": {
        "name": "Personal Consumption Expenditures Excluding Food and Energy (Core PCE)",
        "provider": "BEA / FRED",
        "category": "realized_inflation",
        "fred_id": "PCEPILFE",
        "value_kind": "index_level",
        "frequency": "monthly",
        "units": "yoy_pct",
        "typical_release_lag_days": 28,
        "revisable": True,
    },
    "T5YIE": {
        "name": "5-Year Breakeven Inflation Rate",
        "provider": "FRED / Treasury TIPS",
        "category": "market_expectation",
        "fred_id": "T5YIE",
        "value_kind": "rate_pct",
        "frequency": "monthly_eop",
        "horizon_years": 5,
        "units": "annualized_pct",
        "typical_release_lag_days": 0,
        "revisable": False,
    },
    "T10YIE": {
        "name": "10-Year Breakeven Inflation Rate",
        "provider": "FRED / Treasury TIPS",
        "category": "market_expectation",
        "fred_id": "T10YIE",
        "value_kind": "rate_pct",
        "frequency": "monthly_eop",
        "horizon_years": 10,
        "units": "annualized_pct",
        "typical_release_lag_days": 0,
        "revisable": False,
    },
    "T5YIFR": {
        "name": "5-Year, 5-Year Forward Inflation Expectation Rate",
        "provider": "FRED / Treasury TIPS",
        "category": "market_expectation",
        "fred_id": "T5YIFR",
        "value_kind": "rate_pct",
        "frequency": "monthly_eop",
        "horizon_years": 5,
        "units": "annualized_pct",
        "typical_release_lag_days": 0,
        "revisable": False,
    },
    "MICH": {
        "name": "University of Michigan 1-Year Inflation Expectation",
        "provider": "University of Michigan / FRED",
        "category": "survey_expectation",
        "fred_id": "MICH",
        "value_kind": "rate_pct",
        "frequency": "monthly",
        "horizon_years": 1,
        "units": "annualized_pct",
        "typical_release_lag_days": 0,
        "revisable": True,
    },
    "SCE1YR": {
        "name": "NY Fed Survey of Consumer Expectations 1-Year Ahead Inflation",
        "provider": "Federal Reserve Bank of New York",
        "category": "survey_expectation",
        "fred_id": None,
        "value_kind": "rate_pct",
        "frequency": "monthly",
        "horizon_years": 1,
        "units": "annualized_pct",
        "typical_release_lag_days": 10,
        "revisable": False,
    },
    "SCE3YR": {
        "name": "NY Fed Survey of Consumer Expectations 3-Year Ahead Inflation",
        "provider": "Federal Reserve Bank of New York",
        "category": "survey_expectation",
        "fred_id": None,
        "value_kind": "rate_pct",
        "frequency": "monthly",
        "horizon_years": 3,
        "units": "annualized_pct",
        "typical_release_lag_days": 10,
        "revisable": False,
    },
    "SPF1YR": {
        "name": "Survey of Professional Forecasters 1-Year CPI Inflation",
        "provider": "Federal Reserve Bank of Philadelphia",
        "category": "survey_expectation",
        "fred_id": None,
        "value_kind": "rate_pct",
        "frequency": "quarterly",
        "horizon_years": 1,
        "units": "annualized_pct",
        "typical_release_lag_days": 15,
        "revisable": False,
    },
    "SPF5YR": {
        "name": "Survey of Professional Forecasters 5-Year CPI Inflation",
        "provider": "Federal Reserve Bank of Philadelphia",
        "category": "survey_expectation",
        "fred_id": None,
        "value_kind": "rate_pct",
        "frequency": "quarterly",
        "horizon_years": 5,
        "units": "annualized_pct",
        "typical_release_lag_days": 15,
        "revisable": False,
    },
    "SPF10YR": {
        "name": "Survey of Professional Forecasters 10-Year CPI Inflation",
        "provider": "Federal Reserve Bank of Philadelphia",
        "category": "survey_expectation",
        "fred_id": None,
        "value_kind": "rate_pct",
        "frequency": "quarterly",
        "horizon_years": 10,
        "units": "annualized_pct",
        "typical_release_lag_days": 15,
        "revisable": False,
    },
    "EXPINF1YR": {
        "name": "Cleveland Fed 1-Year Expected Inflation",
        "provider": "Federal Reserve Bank of Cleveland / FRED",
        "category": "model_market_expectation",
        "fred_id": "EXPINF1YR",
        "value_kind": "rate_pct",
        "frequency": "monthly",
        "horizon_years": 1,
        "units": "annualized_pct",
        "typical_release_lag_days": 0,
        "revisable": False,
    },
    "EXPINF3YR": {
        "name": "Cleveland Fed 3-Year Expected Inflation",
        "provider": "Federal Reserve Bank of Cleveland / FRED",
        "category": "model_market_expectation",
        "fred_id": "EXPINF3YR",
        "value_kind": "rate_pct",
        "frequency": "monthly",
        "horizon_years": 3,
        "units": "annualized_pct",
        "typical_release_lag_days": 0,
        "revisable": False,
    },
    "EXPINF5YR": {
        "name": "Cleveland Fed 5-Year Expected Inflation",
        "provider": "Federal Reserve Bank of Cleveland / FRED",
        "category": "model_market_expectation",
        "fred_id": "EXPINF5YR",
        "value_kind": "rate_pct",
        "frequency": "monthly",
        "horizon_years": 5,
        "units": "annualized_pct",
        "typical_release_lag_days": 0,
        "revisable": False,
    },
    "EXPINF10YR": {
        "name": "Cleveland Fed 10-Year Expected Inflation",
        "provider": "Federal Reserve Bank of Cleveland / FRED",
        "category": "model_market_expectation",
        "fred_id": "EXPINF10YR",
        "value_kind": "rate_pct",
        "frequency": "monthly",
        "horizon_years": 10,
        "units": "annualized_pct",
        "typical_release_lag_days": 0,
        "revisable": False,
    },
    "FEDFUNDS": {
        "name": "Effective Federal Funds Rate",
        "provider": "Federal Reserve Board / FRED",
        "category": "policy_rate",
        "fred_id": "FEDFUNDS",
        "value_kind": "rate_pct",
        "frequency": "monthly",
        "units": "pct",
        "typical_release_lag_days": 1,
        "revisable": False,
    },
}


def parse_period(period: str) -> Tuple[int, int]:
    """Parse ``YYYY-MM`` string into ``(year, month)``."""
    parts = period.split("-")
    if len(parts) != 2:
        raise ValueError(f"Invalid period format {period!r}; expected YYYY-MM.")
    year, month = int(parts[0]), int(parts[1])
    if not (1 <= month <= 12):
        raise ValueError(f"Invalid month in period {period!r}.")
    return year, month


def format_period(year: int, month: int) -> str:
    """Format ``(year, month)`` as ``YYYY-MM``."""
    return f"{year:04d}-{month:02d}"


def add_months(period: str, offset: int) -> str:
    """Shift a ``YYYY-MM`` period by ``offset`` months."""
    year, month = parse_period(period)
    total = year * 12 + (month - 1) + offset
    new_year, rem = divmod(total, 12)
    return format_period(new_year, rem + 1)


def period_end_date(period: str) -> dt.date:
    """Return the calendar last day of ``period`` (``YYYY-MM``)."""
    next_period = add_months(period, 1)
    y, m = parse_period(next_period)
    return dt.date(y, m, 1) - dt.timedelta(days=1)


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@dataclass(frozen=True)
class RealizedInflationPoint:
    """Single vintage-tagged realized inflation observation."""

    series_id: str
    period: str
    release_date: dt.date
    vintage_id: str
    yoy_pct: float
    mom_saar_pct: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["release_date"] = self.release_date.isoformat()
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "RealizedInflationPoint":
        return cls(
            series_id=str(payload["series_id"]),
            period=str(payload["period"]),
            release_date=dt.date.fromisoformat(str(payload["release_date"])),
            vintage_id=str(payload["vintage_id"]),
            yoy_pct=float(payload["yoy_pct"]),
            mom_saar_pct=(
                None
                if payload.get("mom_saar_pct") in (None, "")
                else float(payload["mom_saar_pct"])
            ),
        )


@dataclass(frozen=True)
class ExpectationPoint:
    """Single market or survey inflation expectation observation."""

    source_id: str
    source_type: str
    as_of_date: dt.date
    origin_period: str
    horizon_years: int
    point_forecast: float
    uncertainty_std: float
    lower_bound: float
    upper_bound: float
    nominal_level: float
    prob_above_threshold: float
    threshold_pct: float = 3.0

    def __post_init__(self) -> None:
        if self.horizon_years not in HORIZONS_YEARS:
            raise ValueError(
                f"horizon_years must be one of {HORIZONS_YEARS}, got {self.horizon_years}."
            )
        if self.uncertainty_std <= 0.0:
            raise ValueError("uncertainty_std must be strictly positive.")
        if self.lower_bound > self.upper_bound:
            raise ValueError("lower_bound must be <= upper_bound.")
        if not (0.0 < self.nominal_level < 1.0):
            raise ValueError("nominal_level must lie in (0, 1).")
        if not (0.0 <= self.prob_above_threshold <= 1.0):
            raise ValueError("prob_above_threshold must lie in [0, 1].")

    @property
    def horizon_label(self) -> str:
        return f"{self.horizon_years}Y"

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["as_of_date"] = self.as_of_date.isoformat()
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ExpectationPoint":
        return cls(
            source_id=str(payload["source_id"]),
            source_type=str(payload["source_type"]),
            as_of_date=dt.date.fromisoformat(str(payload["as_of_date"])),
            origin_period=str(payload["origin_period"]),
            horizon_years=int(payload["horizon_years"]),
            point_forecast=float(payload["point_forecast"]),
            uncertainty_std=float(payload["uncertainty_std"]),
            lower_bound=float(payload["lower_bound"]),
            upper_bound=float(payload["upper_bound"]),
            nominal_level=float(payload["nominal_level"]),
            prob_above_threshold=float(payload["prob_above_threshold"]),
            threshold_pct=float(payload.get("threshold_pct", 3.0)),
        )


@dataclass(frozen=True)
class AlignedForecastRecord:
    """Deterministic pairing of an expectation with its forward realized target.

    ``known_realized_*`` fields are strictly filtered by ``release_date <= as_of_date``
    so no future print or future vintage revision can leak into origin-time state.
    """

    expectation: ExpectationPoint
    realized_series_id: str
    target_start_period: str
    target_end_period: str
    target_end_release_date: dt.date
    realized_target_pct: float
    realized_above_threshold: int
    known_realized_period: Optional[str]
    known_release_date: Optional[dt.date]
    known_realized_yoy: Optional[float]
    origin_regime: Optional[str] = None
    realized_regime: Optional[str] = None
    is_regime_transition: bool = False


@dataclass(frozen=True)
class MacroDataset:
    """Container for realized inflation vintages, policy rates, and expectations."""

    realized: Tuple[RealizedInflationPoint, ...]
    expectations: Tuple[ExpectationPoint, ...]
    policy_rates: Dict[str, float]
    metadata: Dict[str, object]


def _coerce_date(value: dt.date | str) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value))


def assert_no_lookahead(
    forecast_date: dt.date | str,
    vintage_or_realized_date: dt.date | str,
) -> None:
    """Enforce strict causal alignment: historical vintage must be available on or before forecast_date.

    Raises ``ValueError`` if ``vintage_or_realized_date > forecast_date``.
    """
    f_date = _coerce_date(forecast_date)
    v_date = _coerce_date(vintage_or_realized_date)
    if v_date > f_date:
        raise ValueError(
            f"Look-ahead violation: vintage/realized date {v_date.isoformat()} "
            f"is after forecast date {f_date.isoformat()}."
        )


def select_vintage_as_of(
    observations: Iterable[RealizedInflationPoint],
    series_id: str,
    period: str,
    as_of_date: dt.date,
) -> Optional[RealizedInflationPoint]:
    """Return the latest released vintage for ``(series_id, period)`` on or before ``as_of_date``."""
    eligible = [
        obs
        for obs in observations
        if obs.series_id == series_id
        and obs.period == period
        and obs.release_date <= as_of_date
    ]
    if not eligible:
        return None
    eligible.sort(key=lambda obs: (obs.release_date, obs.vintage_id))
    return eligible[-1]


def latest_known_realized_as_of(
    observations: Iterable[RealizedInflationPoint],
    series_id: str,
    as_of_date: dt.date,
) -> Optional[RealizedInflationPoint]:
    """Return the most recent reference period known on or before ``as_of_date``."""
    eligible = [
        obs
        for obs in observations
        if obs.series_id == series_id and obs.release_date <= as_of_date
    ]
    if not eligible:
        return None
    eligible.sort(key=lambda obs: (obs.period, obs.release_date, obs.vintage_id))
    return eligible[-1]


def _index_realized_by_period(
    observations: Sequence[RealizedInflationPoint],
    series_id: str,
    target_vintage: str = "final",
) -> Dict[str, RealizedInflationPoint]:
    """Select one target observation per period according to ``target_vintage``."""
    grouped: Dict[str, List[RealizedInflationPoint]] = {}
    for obs in observations:
        if obs.series_id != series_id:
            continue
        grouped.setdefault(obs.period, []).append(obs)

    selected: Dict[str, RealizedInflationPoint] = {}
    for period, items in grouped.items():
        items.sort(key=lambda o: (o.release_date, o.vintage_id))
        if target_vintage == "final":
            selected[period] = items[-1]
        elif target_vintage == "initial":
            selected[period] = items[0]
        else:
            matching = [o for o in items if o.vintage_id == target_vintage]
            if matching:
                selected[period] = matching[-1]
    return selected


def align_expectations_with_realized(
    expectations: Sequence[ExpectationPoint],
    realized_observations: Sequence[RealizedInflationPoint],
    realized_series_id: str = "CPIAUCSL",
    target_vintage: str = "final",
    strict_no_lookahead: bool = True,
) -> List[AlignedForecastRecord]:
    """Align each expectation with its exact forward realized inflation horizon.

    For a forecast at ``origin_period`` with horizon ``H`` years (``12 * H`` months),
    the realized target is the average annualized inflation over the forward months
    ``origin_period + 1`` through ``origin_period + 12 * H``. For ``H = 1``, the
    average of the 12 forward monthly annualized rates equals the 12-month realized
    inflation over the forecast year; if ``mom_saar_pct`` is unavailable, the mean of
    monthly ``yoy_pct`` over the forward window is used consistently.
    """
    target_by_period = _index_realized_by_period(
        realized_observations,
        series_id=realized_series_id,
        target_vintage=target_vintage,
    )
    series_obs = [
        obs for obs in realized_observations if obs.series_id == realized_series_id
    ]

    aligned: List[AlignedForecastRecord] = []
    for exp in sorted(
        expectations,
        key=lambda e: (e.as_of_date, e.origin_period, e.horizon_years, e.source_id),
    ):
        n_months = 12 * exp.horizon_years
        target_periods = [add_months(exp.origin_period, k) for k in range(1, n_months + 1)]
        if not all(p in target_by_period for p in target_periods):
            continue

        target_points = [target_by_period[p] for p in target_periods]
        target_end_point = target_points[-1]

        if strict_no_lookahead and exp.as_of_date >= target_end_point.release_date:
            raise ValueError(
                f"Look-ahead violation: expectation as_of_date {exp.as_of_date} "
                f">= target_end_release_date {target_end_point.release_date} "
                f"for {exp.source_id} at {exp.origin_period} ({exp.horizon_label})."
            )

        if exp.horizon_years == 1:
            realized_target = target_end_point.yoy_pct
        else:
            if all(pt.mom_saar_pct is not None for pt in target_points):
                realized_target = sum(
                    float(pt.mom_saar_pct) for pt in target_points
                ) / len(target_points)
            else:
                realized_target = sum(pt.yoy_pct for pt in target_points) / len(
                    target_points
                )

        known_obs = latest_known_realized_as_of(
            series_obs, series_id=realized_series_id, as_of_date=exp.as_of_date
        )
        if strict_no_lookahead and known_obs is not None:
            assert_no_lookahead(exp.as_of_date, known_obs.release_date)

        aligned.append(
            AlignedForecastRecord(
                expectation=exp,
                realized_series_id=realized_series_id,
                target_start_period=target_periods[0],
                target_end_period=target_periods[-1],
                target_end_release_date=target_end_point.release_date,
                realized_target_pct=realized_target,
                realized_above_threshold=int(realized_target > exp.threshold_pct),
                known_realized_period=(
                    known_obs.period if known_obs is not None else None
                ),
                known_release_date=(
                    known_obs.release_date if known_obs is not None else None
                ),
                known_realized_yoy=(
                    known_obs.yoy_pct if known_obs is not None else None
                ),
            )
        )

    return aligned


def generate_synthetic_macro_dataset(
    seed: int = 20261127,
    start_year: int = 2000,
    n_months: int = 300,
    nominal_level: float = 0.80,
    threshold_pct: float = 3.0,
) -> MacroDataset:
    """Generate a deterministic, vintage-aware synthetic macro inflation panel.

    Covers ``n_months`` monthly periods (default 25 years: 2000-01 through 2024-12)
    spanning anchored low inflation, a GFC-like disinflation dip, a sharp inflation
    surge, aggressive policy tightening/shifting, and subsequent disinflation.
    Includes both ``initial`` and ``revised`` vintages for ``CPIAUCSL`` and ``PCEPI``,
    plus ``1Y``, ``5Y``, and ``10Y`` market and survey expectations.
    """
    rng = random.Random(seed)
    z_crit = 1.2815515655446004 if math.isclose(nominal_level, 0.80) else 1.6448536269514722

    periods = [add_months(format_period(start_year, 1), i) for i in range(n_months)]

    # Latent monthly annualized inflation path (mom_saar_pct) with distinct regimes.
    mom_true: List[float] = []
    policy_rates: Dict[str, float] = {}
    state = 2.0
    policy = 2.5

    for idx, period in enumerate(periods):
        frac = idx / max(n_months - 1, 1)
        if frac < 0.32:
            # Anchored low-inflation regime
            target_pi = 2.1
            target_r = 2.75
            vol = 0.55
        elif frac < 0.40:
            # Mild disinflation / recessionary dip + easing policy shift
            target_pi = 0.6
            target_r = 0.25
            vol = 0.70
        elif frac < 0.76:
            # Long anchored low-inflation expansion with gradual normalization
            target_pi = 1.9
            target_r = 1.25 if frac < 0.65 else 2.25
            vol = 0.45
        elif frac < 0.84:
            # Inflation surge regime
            target_pi = 7.4
            target_r = 1.50 if frac < 0.80 else 4.25
            vol = 1.15
        elif frac < 0.92:
            # Tight policy shift + disinflation transition
            target_pi = 3.4
            target_r = 5.35
            vol = 0.80
        else:
            # Late disinflation / re-anchoring
            target_pi = 2.3
            target_r = 4.25
            vol = 0.55

        state = 0.78 * state + 0.22 * target_pi + rng.gauss(0.0, vol)
        policy = 0.84 * policy + 0.16 * target_r + rng.gauss(0.0, 0.06)
        policy = max(0.05, policy)
        mom_true.append(state)
        policy_rates[period] = round(policy, 3)

    # Convert monthly annualized series into trailing 12-month YoY realized inflation.
    yoy_true: List[float] = []
    for i in range(n_months):
        window_start = max(0, i - 11)
        yoy_true.append(sum(mom_true[window_start : i + 1]) / (i - window_start + 1))

    realized: List[RealizedInflationPoint] = []
    for i, period in enumerate(periods):
        end_dt = period_end_date(period)
        cpi_final = yoy_true[i]
        cpi_mom_final = mom_true[i]
        cpi_rev_noise = rng.gauss(0.0, 0.09)
        cpi_initial = cpi_final + cpi_rev_noise

        # CPIAUCSL initial release (+14 days) and revised benchmark (+45 days)
        realized.append(
            RealizedInflationPoint(
                series_id="CPIAUCSL",
                period=period,
                release_date=end_dt + dt.timedelta(days=14),
                vintage_id="initial",
                yoy_pct=round(cpi_initial, 4),
                mom_saar_pct=round(cpi_mom_final + cpi_rev_noise, 4),
            )
        )
        realized.append(
            RealizedInflationPoint(
                series_id="CPIAUCSL",
                period=period,
                release_date=end_dt + dt.timedelta(days=45),
                vintage_id="revised",
                yoy_pct=round(cpi_final, 4),
                mom_saar_pct=round(cpi_mom_final, 4),
            )
        )

        # PCEPI runs ~0.25 pp below CPI on average with a 28-day publication lag
        pce_wedge = -0.25 + rng.gauss(0.0, 0.08)
        pce_final = cpi_final + pce_wedge
        pce_rev_noise = rng.gauss(0.0, 0.12)
        realized.append(
            RealizedInflationPoint(
                series_id="PCEPI",
                period=period,
                release_date=end_dt + dt.timedelta(days=28),
                vintage_id="initial",
                yoy_pct=round(pce_final + pce_rev_noise, 4),
                mom_saar_pct=round(cpi_mom_final + pce_wedge + pce_rev_noise, 4),
            )
        )
        realized.append(
            RealizedInflationPoint(
                series_id="PCEPI",
                period=period,
                release_date=end_dt + dt.timedelta(days=60),
                vintage_id="revised",
                yoy_pct=round(pce_final, 4),
                mom_saar_pct=round(cpi_mom_final + pce_wedge, 4),
            )
        )

    # Build vintage-respecting expectations:
    # - Market breakevens across 1Y, 5Y, 10Y horizons
    # - Survey expectations across 1Y, 3Y, 5Y horizons
    # Start after 12 warm-up months so trailing inflation is well-defined.
    cpi_obs = [obs for obs in realized if obs.series_id == "CPIAUCSL"]
    sources = (
        ("TIPS_BREAKEVEN", "market", (1, 5, 10), 0.52, 0.48, 0.12, 0.85),
        ("SPF_MEDIAN", "survey", (1, 3, 5), 0.38, 0.62, 0.08, 0.95),
        ("MICH_SURVEY", "survey", (1, 3, 5), 0.65, 0.35, 0.25, 0.72),
    )

    expectations: List[ExpectationPoint] = []
    for i in range(12, n_months):
        origin_period = periods[i]
        as_of_date = period_end_date(origin_period)
        known = latest_known_realized_as_of(cpi_obs, "CPIAUCSL", as_of_date)
        known_yoy = known.yoy_pct if known is not None else 2.0

        # Compute trailing 6-month volatility from strictly known prints only.
        trailing_vals = [
            obs.yoy_pct
            for obs in cpi_obs
            if obs.release_date <= as_of_date and obs.period >= add_months(origin_period, -7)
        ]
        if len(trailing_vals) >= 2:
            mean_t = sum(trailing_vals) / len(trailing_vals)
            trailing_vol = math.sqrt(
                sum((v - mean_t) ** 2 for v in trailing_vals) / len(trailing_vals)
            )
        else:
            trailing_vol = 0.4

        for (
            source_id,
            source_type,
            src_horizons,
            weight_recent,
            weight_anchor,
            bias_shift,
            disp_scale,
        ) in sources:
            for horizon_years in src_horizons:
                # Longer horizons anchor more strongly toward 2.0%
                anchor_boost = {1: 0.0, 3: 0.16, 5: 0.25, 10: 0.40}[horizon_years]
                w_a = min(0.92, weight_anchor + anchor_boost)
                w_r = 1.0 - w_a
                point = (
                    w_r * known_yoy
                    + w_a * 2.05
                    + bias_shift * (1.0 if horizon_years == 1 else 0.4)
                    + rng.gauss(0.0, 0.14 / math.sqrt(horizon_years))
                )

                # Uncertainty scales with horizon and trailing volatility,
                # but under-reacts slightly during sudden surges (realistic miscalibration).
                base_std = {1: 0.85, 3: 0.72, 5: 0.65, 10: 0.55}[horizon_years]
                std = max(0.20, disp_scale * (base_std + 0.30 * trailing_vol))
                half_width = z_crit * std
                prob_above = 1.0 - _normal_cdf((threshold_pct - point) / std)
                prob_above = min(max(prob_above, 1e-4), 1.0 - 1e-4)

                expectations.append(
                    ExpectationPoint(
                        source_id=source_id,
                        source_type=source_type,
                        as_of_date=as_of_date,
                        origin_period=origin_period,
                        horizon_years=horizon_years,
                        point_forecast=round(point, 4),
                        uncertainty_std=round(std, 4),
                        lower_bound=round(point - half_width, 4),
                        upper_bound=round(point + half_width, 4),
                        nominal_level=nominal_level,
                        prob_above_threshold=round(prob_above, 6),
                        threshold_pct=threshold_pct,
                    )
                )

    return MacroDataset(
        realized=tuple(realized),
        expectations=tuple(expectations),
        policy_rates=policy_rates,
        metadata={
            "generator": "ledger.data.generate_synthetic_macro_dataset",
            "seed": seed,
            "start_period": periods[0],
            "end_period": periods[-1],
            "n_months": n_months,
            "nominal_level": nominal_level,
            "threshold_pct": threshold_pct,
            "horizons_years": list(HORIZONS_YEARS),
            "realized_series": ["CPIAUCSL", "PCEPI"],
            "expectation_sources": [s[0] for s in sources],
        },
    )


def load_realized_csv(path: Path | str) -> List[RealizedInflationPoint]:
    """Load realized inflation observations from a CSV matching the Ledger schema."""
    rows: List[RealizedInflationPoint] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(RealizedInflationPoint.from_dict(row))
    return rows


def load_expectations_csv(path: Path | str) -> List[ExpectationPoint]:
    """Load market/survey expectations from a CSV matching the Ledger schema."""
    rows: List[ExpectationPoint] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(ExpectationPoint.from_dict(row))
    return rows


def save_dataset_json(dataset: MacroDataset, path: Path | str) -> None:
    """Serialize a ``MacroDataset`` deterministically to JSON."""
    payload = {
        "metadata": dataset.metadata,
        "policy_rates": dataset.policy_rates,
        "realized": [obs.to_dict() for obs in dataset.realized],
        "expectations": [exp.to_dict() for exp in dataset.expectations],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_dataset_json(path: Path | str) -> MacroDataset:
    """Load a ``MacroDataset`` from a JSON file created by ``save_dataset_json``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return MacroDataset(
        realized=tuple(
            RealizedInflationPoint.from_dict(row) for row in payload["realized"]
        ),
        expectations=tuple(
            ExpectationPoint.from_dict(row) for row in payload["expectations"]
        ),
        policy_rates={str(k): float(v) for k, v in payload["policy_rates"].items()},
        metadata=dict(payload.get("metadata", {})),
    )


# ---------------------------------------------------------------------------
# Public FRED / ALFRED & Survey CSV Ingestion (with Vintage Lag Discipline)
# ---------------------------------------------------------------------------


def fred_csv_url(
    series_id: str, vintage_date: Optional[dt.date | str] = None
) -> str:
    """Construct the public FRED (or ALFRED vintage) CSV download URL."""
    url = f"{FRED_GRAPH_CSV_BASE}?id={series_id}"
    if vintage_date is not None:
        v_str = _coerce_date(vintage_date).isoformat()
        url = f"{url}&vintage_date={v_str}"
    return url


def parse_fred_csv(csv_text: str) -> List[Tuple[dt.date, float]]:
    """Parse a two-column FRED/ALFRED CSV into chronologically sorted ``(date, value)`` pairs.

    Accepts either ``DATE`` or ``observation_date`` in column 0 and skips missing
    entries encoded as ``.`` or empty strings.
    """
    rows: List[Tuple[dt.date, float]] = []
    reader = csv.reader(io.StringIO(csv_text.strip()))
    header = next(reader, None)
    if header is None or len(header) < 2:
        return rows

    for raw in reader:
        if len(raw) < 2:
            continue
        date_str = raw[0].strip()
        val_str = raw[1].strip()
        if not date_str or not val_str or val_str == ".":
            continue
        try:
            obs_date = dt.date.fromisoformat(date_str)
            val = float(val_str)
        except ValueError:
            continue
        if math.isfinite(val):
            rows.append((obs_date, val))

    rows.sort(key=lambda item: item[0])
    return rows


def fetch_fred_series(
    series_id: str,
    cache_dir: Optional[Path | str] = None,
    timeout: float = 10.0,
    vintage_date: Optional[dt.date | str] = None,
    force_refresh: bool = False,
    allow_network: bool = True,
) -> Tuple[List[Tuple[dt.date, float]], str]:
    """Fetch a public FRED/ALFRED series with optional local CSV caching.

    Returns ``(observations, origin)`` where ``origin`` is ``"cache"`` or ``"network"``.
    Raises ``RuntimeError`` if neither cache nor network yields valid observations.
    """
    cache_path: Optional[Path] = None
    if cache_dir is not None:
        suffix = (
            f"_{_coerce_date(vintage_date).isoformat()}"
            if vintage_date is not None
            else ""
        )
        cache_path = Path(cache_dir) / f"{series_id}{suffix}.csv"
        if cache_path.exists() and not force_refresh:
            text = cache_path.read_text(encoding="utf-8")
            parsed = parse_fred_csv(text)
            if parsed:
                return parsed, "cache"

    if not allow_network:
        raise RuntimeError(
            f"Series {series_id!r} not found in cache and allow_network=False."
        )

    url = fred_csv_url(series_id, vintage_date=vintage_date)
    req = urllib.request.Request(
        url,
        headers={"Accept": "text/csv,*/*"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Failed to fetch FRED series {series_id!r}: {exc}") from exc

    parsed = parse_fred_csv(text)
    if not parsed:
        raise RuntimeError(f"No valid observations parsed for FRED series {series_id!r}.")

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")

    return parsed, "network"


NYFED_SCE_XLSX_URL = (
    "https://www.newyorkfed.org/medialibrary/Interactives/sce/sce/downloads/data/FRBNY-SCE-Data.xlsx"
)
PHILLY_SPF_INFLATION_XLSX_URL = (
    "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
    "survey-of-professional-forecasters/historical-data/Inflation.xlsx"
)
PHILLY_SPF_CPI5YR_XLSX_URL = (
    "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
    "survey-of-professional-forecasters/data-files/files/Median_CPI5YR_Level.xlsx"
)
PHILLY_SPF_CPI10YR_XLSX_URL = (
    "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
    "survey-of-professional-forecasters/data-files/files/Median_CPI10_Level.xlsx"
)


def _write_two_col_csv(
    path: Path, series_id: str, observations: Sequence[Tuple[dt.date, float]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"observation_date,{series_id}"]
    for obs_date, val in sorted(observations, key=lambda x: x[0]):
        lines.append(f"{obs_date.isoformat()},{val:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_xlsx_sheet_indexed(xlsx_bytes: bytes, sheet_name: str) -> List[Dict[str, str]]:
    """Parse a worksheet from an ``.xlsx`` payload using only the Python standard library.

    Returns a list of ``{col_letters: cell_str}`` dictionaries preserving exact column
    letters even when cells are blank.
    """
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as zf:
        strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root:
                if si.tag.endswith("}si"):
                    strings.append(
                        "".join(t.text or "" for t in si.iter() if t.tag.endswith("}t"))
                    )
        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {
            el.attrib["Id"]: el.attrib["Target"]
            for el in rels_root
            if el.tag.endswith("}Relationship")
        }
        target: Optional[str] = None
        for el in wb_root.iter():
            if el.tag.endswith("}sheet") and el.attrib.get("name") == sheet_name:
                rid = next(v for k, v in el.attrib.items() if k.endswith("}id"))
                target = rel_map[rid]
                break
        if target is None:
            raise RuntimeError(f"Worksheet {sheet_name!r} not found in XLSX payload.")
        if not target.startswith("xl/"):
            target = "xl/" + target.lstrip("/")
        ws_root = ET.fromstring(zf.read(target))

    rows: List[Dict[str, str]] = []
    for row_el in ws_root.iter():
        if not row_el.tag.endswith("}row"):
            continue
        rmap: Dict[str, str] = {}
        for cell in row_el:
            ref = cell.attrib.get("r", "")
            col = re.sub(r"[0-9]+", "", ref)
            ctype = cell.attrib.get("t")
            v_el = next((ch for ch in cell if ch.tag.endswith("}v")), None)
            if v_el is None or v_el.text is None:
                continue
            rmap[col] = strings[int(v_el.text)] if ctype == "s" else v_el.text
        if rmap:
            rows.append(rmap)
    return rows


def _download_bytes(url: str, timeout: float = 15.0) -> bytes:
    req = urllib.request.Request(url, headers={"Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc


def fetch_nyfed_sce_series(
    cache_dir: Optional[Path | str] = None,
    timeout: float = 15.0,
    force_refresh: bool = False,
    allow_network: bool = True,
) -> Dict[str, Tuple[List[Tuple[dt.date, float]], str]]:
    """Fetch/cache NY Fed SCE median 1Y (``SCE1YR``) and 3Y (``SCE3YR``) survey series."""
    targets = (("SCE1YR", "B"), ("SCE3YR", "C"))
    out: Dict[str, Tuple[List[Tuple[dt.date, float]], str]] = {}

    if cache_dir is not None and not force_refresh:
        all_cached = True
        for sid, _ in targets:
            cpath = Path(cache_dir) / f"{sid}.csv"
            if cpath.exists():
                parsed = parse_fred_csv(cpath.read_text(encoding="utf-8"))
                if parsed:
                    out[sid] = (parsed, "cache")
                    continue
            all_cached = False
        if all_cached:
            return out

    if not allow_network:
        return out

    raw_bytes = _download_bytes(NYFED_SCE_XLSX_URL, timeout=timeout)
    rows = _read_xlsx_sheet_indexed(raw_bytes, "Inflation expectations")

    extracted: Dict[str, List[Tuple[dt.date, float]]] = {sid: [] for sid, _ in targets}
    for rmap in rows:
        ym = rmap.get("A", "").strip()
        if not re.fullmatch(r"\d{6}", ym):
            continue
        year, month = int(ym[:4]), int(ym[4:])
        if not (1 <= month <= 12):
            continue
        obs_date = dt.date(year, month, 1)
        for sid, col in targets:
            val_str = rmap.get(col, "").strip()
            if not val_str:
                continue
            try:
                val = float(val_str)
            except ValueError:
                continue
            if math.isfinite(val):
                extracted[sid].append((obs_date, val))

    for sid, obs in extracted.items():
        obs.sort(key=lambda x: x[0])
        if obs:
            if cache_dir is not None:
                _write_two_col_csv(Path(cache_dir) / f"{sid}.csv", sid, obs)
            out[sid] = (obs, "network")
    return out


def _parse_spf_quarterly_sheet(
    rows: Sequence[Mapping[str, str]], value_header: str
) -> List[Tuple[dt.date, float]]:
    """Extract quarterly SPF observations mapping Q1/Q2/Q3/Q4 to mid-quarter release months (Feb/May/Aug/Nov)."""
    header_idx: Optional[int] = None
    year_col = quarter_col = val_col = None
    for idx, rmap in enumerate(rows):
        inv = {v.strip().upper(): k for k, v in rmap.items()}
        if "YEAR" in inv and "QUARTER" in inv and value_header.upper() in inv:
            header_idx = idx
            year_col = inv["YEAR"]
            quarter_col = inv["QUARTER"]
            val_col = inv[value_header.upper()]
            break
    if header_idx is None or year_col is None or quarter_col is None or val_col is None:
        return []

    q_to_month = {1: 2, 2: 5, 3: 8, 4: 11}
    obs: List[Tuple[dt.date, float]] = []
    for rmap in rows[header_idx + 1 :]:
        y_str = rmap.get(year_col, "").strip()
        q_str = rmap.get(quarter_col, "").strip()
        v_str = rmap.get(val_col, "").strip()
        if not y_str or not q_str or not v_str or v_str.upper().startswith("#"):
            continue
        try:
            year = int(round(float(y_str)))
            quarter = int(round(float(q_str)))
            val = float(v_str)
        except ValueError:
            continue
        if quarter in q_to_month and math.isfinite(val):
            obs.append((dt.date(year, q_to_month[quarter], 1), val))
    obs.sort(key=lambda x: x[0])
    return obs


def fetch_philly_spf_series(
    cache_dir: Optional[Path | str] = None,
    timeout: float = 15.0,
    force_refresh: bool = False,
    allow_network: bool = True,
) -> Dict[str, Tuple[List[Tuple[dt.date, float]], str]]:
    """Fetch/cache Philadelphia Fed SPF median CPI inflation forecasts (``SPF1YR``, ``SPF5YR``, ``SPF10YR``)."""
    specs = (
        ("SPF1YR", PHILLY_SPF_INFLATION_XLSX_URL, "INFLATION", "INFCPI1YR"),
        ("SPF5YR", PHILLY_SPF_CPI5YR_XLSX_URL, "Median_Level", "CPI5YR"),
        ("SPF10YR", PHILLY_SPF_CPI10YR_XLSX_URL, "Median_Level", "CPI10"),
    )
    out: Dict[str, Tuple[List[Tuple[dt.date, float]], str]] = {}
    url_cache: Dict[str, bytes] = {}

    for sid, url, sheet_name, col_header in specs:
        if cache_dir is not None and not force_refresh:
            cpath = Path(cache_dir) / f"{sid}.csv"
            if cpath.exists():
                parsed = parse_fred_csv(cpath.read_text(encoding="utf-8"))
                if parsed:
                    out[sid] = (parsed, "cache")
                    continue
        if not allow_network:
            continue
        try:
            if url not in url_cache:
                url_cache[url] = _download_bytes(url, timeout=timeout)
            rows = _read_xlsx_sheet_indexed(url_cache[url], sheet_name)
            obs = _parse_spf_quarterly_sheet(rows, col_header)
            if obs:
                if cache_dir is not None:
                    _write_two_col_csv(Path(cache_dir) / f"{sid}.csv", sid, obs)
                out[sid] = (obs, "network")
        except RuntimeError:
            continue
    return out


def _collapse_to_monthly_eop(
    observations: Sequence[Tuple[dt.date, float]]
) -> Dict[str, Tuple[dt.date, float]]:
    """Collapse daily or monthly observations to the latest value per ``YYYY-MM`` period."""
    monthly: Dict[str, Tuple[dt.date, float]] = {}
    for obs_date, val in sorted(observations, key=lambda x: x[0]):
        period = format_period(obs_date.year, obs_date.month)
        monthly[period] = (obs_date, val)
    return monthly


def index_levels_to_realized_inflation(
    series_id: str,
    observations: Sequence[Tuple[dt.date, float]],
    release_lag_days: Optional[int] = None,
    vintage_id: str = "public_fred",
) -> List[RealizedInflationPoint]:
    """Convert monthly price-index levels into vintage-lagged realized inflation prints.

    Explicitly assigns ``release_date = period_end_date(period) + release_lag_days``
    so that publication lag is always enforced relative to the reference period.
    """
    if release_lag_days is None:
        meta = PUBLIC_SERIES_SCHEMA.get(series_id, {})
        release_lag_days = int(meta.get("typical_release_lag_days", 14))
    if release_lag_days < 1:
        raise ValueError("release_lag_days must be >= 1 for realized macro prints.")

    monthly = _collapse_to_monthly_eop(observations)
    periods = sorted(monthly.keys())
    points: List[RealizedInflationPoint] = []

    for period in periods:
        prev_12 = add_months(period, -12)
        if prev_12 not in monthly:
            continue
        level_now = monthly[period][1]
        level_12 = monthly[prev_12][1]
        if level_12 <= 0.0 or level_now <= 0.0:
            continue

        yoy_pct = 100.0 * (level_now / level_12 - 1.0)
        prev_1 = add_months(period, -1)
        mom_saar: Optional[float] = None
        if prev_1 in monthly and monthly[prev_1][1] > 0.0:
            mom_saar = 100.0 * ((level_now / monthly[prev_1][1]) ** 12 - 1.0)

        release_date = period_end_date(period) + dt.timedelta(days=release_lag_days)
        points.append(
            RealizedInflationPoint(
                series_id=series_id,
                period=period,
                release_date=release_date,
                vintage_id=vintage_id,
                yoy_pct=round(yoy_pct, 6),
                mom_saar_pct=(round(mom_saar, 6) if mom_saar is not None else None),
            )
        )

    return points


def rate_series_to_expectations(
    source_id: str,
    source_type: str,
    horizon_years: int,
    observations: Sequence[Tuple[dt.date, float]],
    trailing_realized: Sequence[RealizedInflationPoint] = (),
    nominal_level: float = 0.80,
    threshold_pct: float = 3.0,
) -> List[ExpectationPoint]:
    """Convert a public rate series into vintage-safe ``ExpectationPoint`` records.

    Predictive uncertainty (``uncertainty_std``) is estimated strictly causally
    from realized prints whose ``release_date <= as_of_date`` (verified with
    ``assert_no_lookahead``), avoiding any future volatility leakage.
    """
    if horizon_years not in HORIZONS_YEARS:
        raise ValueError(f"Unsupported horizon_years={horizon_years}.")

    z_crit = (
        1.2815515655446004
        if math.isclose(nominal_level, 0.80)
        else 1.6448536269514722
    )
    base_std = {1: 0.85, 3: 0.72, 5: 0.65, 10: 0.55}[horizon_years]
    monthly = _collapse_to_monthly_eop(observations)

    points: List[ExpectationPoint] = []
    for period in sorted(monthly.keys()):
        _, point_val = monthly[period]
        as_of_date = period_end_date(period)

        # Strictly causal trailing volatility over the last 12 known prints.
        known_window: List[float] = []
        min_period = add_months(period, -13)
        for obs in trailing_realized:
            if obs.release_date <= as_of_date and obs.period >= min_period:
                assert_no_lookahead(as_of_date, obs.release_date)
                known_window.append(obs.yoy_pct)

        if len(known_window) >= 2:
            mean_k = sum(known_window) / len(known_window)
            vol = math.sqrt(
                sum((v - mean_k) ** 2 for v in known_window) / len(known_window)
            )
        else:
            vol = 0.45

        std = max(0.25, base_std + 0.30 * vol)
        half_width = z_crit * std
        prob_above = 1.0 - _normal_cdf((threshold_pct - point_val) / std)
        prob_above = min(max(prob_above, 1e-4), 1.0 - 1e-4)

        points.append(
            ExpectationPoint(
                source_id=source_id,
                source_type=source_type,
                as_of_date=as_of_date,
                origin_period=period,
                horizon_years=horizon_years,
                point_forecast=round(point_val, 6),
                uncertainty_std=round(std, 6),
                lower_bound=round(point_val - half_width, 6),
                upper_bound=round(point_val + half_width, 6),
                nominal_level=nominal_level,
                prob_above_threshold=round(prob_above, 6),
                threshold_pct=threshold_pct,
            )
        )

    return points


DEFAULT_PUBLIC_REALIZED_SERIES: Tuple[str, ...] = (
    "CPIAUCSL",
    "CPILFESL",
    "PCEPI",
    "PCEPILFE",
)

DEFAULT_PUBLIC_EXPECTATION_SERIES: Tuple[Tuple[str, str, int], ...] = (
    ("T5YIE", "market", 5),
    ("T10YIE", "market", 10),
    ("T5YIFR", "market", 5),
    ("MICH", "survey", 1),
    ("EXPINF1YR", "market", 1),
    ("EXPINF3YR", "market", 3),
    ("EXPINF5YR", "market", 5),
    ("EXPINF10YR", "market", 10),
)

DEFAULT_PUBLIC_SURVEY_SERIES: Tuple[Tuple[str, str, int], ...] = (
    ("SCE1YR", "survey", 1),
    ("SCE3YR", "survey", 3),
    ("SPF1YR", "survey", 1),
    ("SPF5YR", "survey", 5),
    ("SPF10YR", "survey", 10),
)


def load_public_macro_dataset(
    cache_dir: Optional[Path | str] = None,
    allow_network: bool = True,
    fallback_seed: int = 20261127,
    timeout: float = 10.0,
    nominal_level: float = 0.80,
    threshold_pct: float = 3.0,
) -> Tuple[MacroDataset, str]:
    """Load public FRED/survey inflation series from cache/network with fixture fallback.

    Returns ``(dataset, data_source)`` where ``data_source`` is one of:
    - ``"live_public"``: at least one series fetched live over the network
    - ``"cached_public"``: all required public series loaded from ``cache_dir``
    - ``"live_fallback_to_fixture"``: public ingestion unavailable; deterministic
      synthetic fixture (``fallback_seed``) returned cleanly.
    """
    realized_all: List[RealizedInflationPoint] = []
    origins: List[str] = []
    loaded_series: List[str] = []
    missing_series: List[str] = []

    for series_id in DEFAULT_PUBLIC_REALIZED_SERIES:
        try:
            obs, origin = fetch_fred_series(
                series_id,
                cache_dir=cache_dir,
                timeout=timeout,
                allow_network=allow_network,
            )
            realized_all.extend(index_levels_to_realized_inflation(series_id, obs))
            origins.append(origin)
            loaded_series.append(series_id)
        except RuntimeError:
            missing_series.append(series_id)

    cpi_realized = [r for r in realized_all if r.series_id == "CPIAUCSL"]
    if not cpi_realized:
        fallback = generate_synthetic_macro_dataset(
            seed=fallback_seed,
            nominal_level=nominal_level,
            threshold_pct=threshold_pct,
        )
        return fallback, "live_fallback_to_fixture"

    expectations_all: List[ExpectationPoint] = []
    for series_id, source_type, horizon_years in DEFAULT_PUBLIC_EXPECTATION_SERIES:
        try:
            obs, origin = fetch_fred_series(
                series_id,
                cache_dir=cache_dir,
                timeout=timeout,
                allow_network=allow_network,
            )
            expectations_all.extend(
                rate_series_to_expectations(
                    source_id=series_id,
                    source_type=source_type,
                    horizon_years=horizon_years,
                    observations=obs,
                    trailing_realized=cpi_realized,
                    nominal_level=nominal_level,
                    threshold_pct=threshold_pct,
                )
            )
            origins.append(origin)
            loaded_series.append(series_id)
        except RuntimeError:
            missing_series.append(series_id)

    # Load public NY Fed SCE (1Y, 3Y) and Philadelphia Fed SPF (1Y, 5Y, 10Y) surveys
    survey_map: Dict[str, Tuple[List[Tuple[dt.date, float]], str]] = {}
    try:
        survey_map.update(
            fetch_nyfed_sce_series(
                cache_dir=cache_dir,
                timeout=timeout,
                allow_network=allow_network,
            )
        )
    except RuntimeError:
        pass
    try:
        survey_map.update(
            fetch_philly_spf_series(
                cache_dir=cache_dir,
                timeout=timeout,
                allow_network=allow_network,
            )
        )
    except RuntimeError:
        pass

    for series_id, source_type, horizon_years in DEFAULT_PUBLIC_SURVEY_SERIES:
        if series_id in survey_map:
            obs, origin = survey_map[series_id]
            expectations_all.extend(
                rate_series_to_expectations(
                    source_id=series_id,
                    source_type=source_type,
                    horizon_years=horizon_years,
                    observations=obs,
                    trailing_realized=cpi_realized,
                    nominal_level=nominal_level,
                    threshold_pct=threshold_pct,
                )
            )
            origins.append(origin)
            loaded_series.append(series_id)
        else:
            missing_series.append(series_id)

    if not expectations_all:
        fallback = generate_synthetic_macro_dataset(
            seed=fallback_seed,
            nominal_level=nominal_level,
            threshold_pct=threshold_pct,
        )
        return fallback, "live_fallback_to_fixture"

    policy_rates: Dict[str, float] = {}
    try:
        ff_obs, origin = fetch_fred_series(
            "FEDFUNDS",
            cache_dir=cache_dir,
            timeout=timeout,
            allow_network=allow_network,
        )
        for period, (_, val) in _collapse_to_monthly_eop(ff_obs).items():
            policy_rates[period] = round(val, 4)
        origins.append(origin)
        loaded_series.append("FEDFUNDS")
    except RuntimeError:
        missing_series.append("FEDFUNDS")

    data_source = "live_public" if "network" in origins else "cached_public"
    cpi_periods = sorted({r.period for r in cpi_realized})
    dataset = MacroDataset(
        realized=tuple(realized_all),
        expectations=tuple(expectations_all),
        policy_rates=policy_rates,
        metadata={
            "generator": "ledger.data.load_public_macro_dataset",
            "data_source": data_source,
            "start_period": cpi_periods[0],
            "end_period": cpi_periods[-1],
            "n_months": len(cpi_periods),
            "nominal_level": nominal_level,
            "threshold_pct": threshold_pct,
            "loaded_series": sorted(set(loaded_series)),
            "missing_series": sorted(set(missing_series)),
        },
    )
    return dataset, data_source

