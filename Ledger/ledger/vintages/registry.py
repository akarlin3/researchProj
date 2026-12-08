"""Chronicle: Typed macroeconomic/survey series registry, publication lags, and vintage resolution."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

from ledger.data import add_months, period_end_date


@dataclass(frozen=True)
class ReleaseLagRule:
    """Publication-lag rule governing when a reference period becomes publicly visible."""

    initial_lag_days: int
    revision_lag_days: Optional[int] = None
    revisable: bool = True

    def __post_init__(self) -> None:
        if self.initial_lag_days < 0:
            raise ValueError("initial_lag_days must be >= 0.")
        if self.revision_lag_days is not None and self.revision_lag_days < self.initial_lag_days:
            raise ValueError("revision_lag_days must be >= initial_lag_days.")

    def initial_release_date(self, period: str) -> dt.date:
        """Compute deterministic initial public release date for monthly ``YYYY-MM`` period."""
        return period_end_date(period) + dt.timedelta(days=self.initial_lag_days)

    def revision_release_date(self, period: str) -> Optional[dt.date]:
        """Compute deterministic revision release date if the series is revisable."""
        if not self.revisable or self.revision_lag_days is None:
            return None
        return period_end_date(period) + dt.timedelta(days=self.revision_lag_days)


@dataclass(frozen=True)
class SeriesSpec:
    """Typed schema for a registered macroeconomic, market, or survey series."""

    series_id: str
    name: str
    provider: str
    category: str  # realized_inflation | market_expectation | survey_expectation | policy_rate
    frequency: str  # monthly | monthly_eop | quarterly
    units: str
    lag_rule: ReleaseLagRule
    horizon_years: Optional[int] = None
    fred_id: Optional[str] = None
    value_kind: str = "rate_pct"  # index_level | rate_pct


@dataclass(frozen=True)
class VintageRecord:
    """Single vintage-stamped observation in Chronicle."""

    series_id: str
    period: str
    release_date: dt.date
    vintage_id: str
    value: float


def _default_series_specs() -> Tuple[SeriesSpec, ...]:
    return (
        SeriesSpec(
            series_id="CPIAUCSL",
            name="Consumer Price Index for All Urban Consumers (All Items)",
            provider="BLS / FRED",
            category="realized_inflation",
            frequency="monthly",
            units="yoy_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=14, revision_lag_days=45, revisable=True),
            fred_id="CPIAUCSL",
            value_kind="index_level",
        ),
        SeriesSpec(
            series_id="CPILFESL",
            name="Consumer Price Index for All Urban Consumers (Core, Ex Food & Energy)",
            provider="BLS / FRED",
            category="realized_inflation",
            frequency="monthly",
            units="yoy_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=14, revision_lag_days=45, revisable=True),
            fred_id="CPILFESL",
            value_kind="index_level",
        ),
        SeriesSpec(
            series_id="PCEPI",
            name="Personal Consumption Expenditures Price Index",
            provider="BEA / FRED",
            category="realized_inflation",
            frequency="monthly",
            units="yoy_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=28, revision_lag_days=60, revisable=True),
            fred_id="PCEPI",
            value_kind="index_level",
        ),
        SeriesSpec(
            series_id="PCEPILFE",
            name="Core Personal Consumption Expenditures Price Index",
            provider="BEA / FRED",
            category="realized_inflation",
            frequency="monthly",
            units="yoy_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=28, revision_lag_days=60, revisable=True),
            fred_id="PCEPILFE",
            value_kind="index_level",
        ),
        SeriesSpec(
            series_id="T5YIE",
            name="5-Year Breakeven Inflation Rate",
            provider="FRED / Treasury TIPS",
            category="market_expectation",
            frequency="monthly_eop",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=0, revision_lag_days=None, revisable=False),
            horizon_years=5,
            fred_id="T5YIE",
        ),
        SeriesSpec(
            series_id="T10YIE",
            name="10-Year Breakeven Inflation Rate",
            provider="FRED / Treasury TIPS",
            category="market_expectation",
            frequency="monthly_eop",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=0, revision_lag_days=None, revisable=False),
            horizon_years=10,
            fred_id="T10YIE",
        ),
        SeriesSpec(
            series_id="T5YIFR",
            name="5-Year, 5-Year Forward Inflation Expectation Rate",
            provider="FRED / Treasury TIPS",
            category="market_expectation",
            frequency="monthly_eop",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=0, revision_lag_days=None, revisable=False),
            horizon_years=5,
            fred_id="T5YIFR",
        ),
        SeriesSpec(
            series_id="EXPINF1YR",
            name="Cleveland Fed 1-Year Expected Inflation",
            provider="Federal Reserve Bank of Cleveland / FRED",
            category="market_expectation",
            frequency="monthly",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=0, revision_lag_days=None, revisable=False),
            horizon_years=1,
            fred_id="EXPINF1YR",
        ),
        SeriesSpec(
            series_id="EXPINF3YR",
            name="Cleveland Fed 3-Year Expected Inflation",
            provider="Federal Reserve Bank of Cleveland / FRED",
            category="market_expectation",
            frequency="monthly",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=0, revision_lag_days=None, revisable=False),
            horizon_years=3,
            fred_id="EXPINF3YR",
        ),
        SeriesSpec(
            series_id="EXPINF5YR",
            name="Cleveland Fed 5-Year Expected Inflation",
            provider="Federal Reserve Bank of Cleveland / FRED",
            category="market_expectation",
            frequency="monthly",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=0, revision_lag_days=None, revisable=False),
            horizon_years=5,
            fred_id="EXPINF5YR",
        ),
        SeriesSpec(
            series_id="EXPINF10YR",
            name="Cleveland Fed 10-Year Expected Inflation",
            provider="Federal Reserve Bank of Cleveland / FRED",
            category="market_expectation",
            frequency="monthly",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=0, revision_lag_days=None, revisable=False),
            horizon_years=10,
            fred_id="EXPINF10YR",
        ),
        SeriesSpec(
            series_id="MICH",
            name="University of Michigan 1-Year Inflation Expectation",
            provider="University of Michigan / FRED",
            category="survey_expectation",
            frequency="monthly",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=0, revision_lag_days=14, revisable=True),
            horizon_years=1,
            fred_id="MICH",
        ),
        SeriesSpec(
            series_id="SCE1YR",
            name="NY Fed Survey of Consumer Expectations 1-Year Ahead Inflation",
            provider="Federal Reserve Bank of New York",
            category="survey_expectation",
            frequency="monthly",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=10, revision_lag_days=None, revisable=False),
            horizon_years=1,
            fred_id=None,
        ),
        SeriesSpec(
            series_id="SCE3YR",
            name="NY Fed Survey of Consumer Expectations 3-Year Ahead Inflation",
            provider="Federal Reserve Bank of New York",
            category="survey_expectation",
            frequency="monthly",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=10, revision_lag_days=None, revisable=False),
            horizon_years=3,
            fred_id=None,
        ),
        SeriesSpec(
            series_id="SPF1YR",
            name="Survey of Professional Forecasters 1-Year CPI Inflation",
            provider="Federal Reserve Bank of Philadelphia",
            category="survey_expectation",
            frequency="quarterly",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=15, revision_lag_days=None, revisable=False),
            horizon_years=1,
            fred_id=None,
        ),
        SeriesSpec(
            series_id="SPF5YR",
            name="Survey of Professional Forecasters 5-Year CPI Inflation",
            provider="Federal Reserve Bank of Philadelphia",
            category="survey_expectation",
            frequency="quarterly",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=15, revision_lag_days=None, revisable=False),
            horizon_years=5,
            fred_id=None,
        ),
        SeriesSpec(
            series_id="SPF10YR",
            name="Survey of Professional Forecasters 10-Year CPI Inflation",
            provider="Federal Reserve Bank of Philadelphia",
            category="survey_expectation",
            frequency="quarterly",
            units="annualized_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=15, revision_lag_days=None, revisable=False),
            horizon_years=10,
            fred_id=None,
        ),
        SeriesSpec(
            series_id="FEDFUNDS",
            name="Effective Federal Funds Rate",
            provider="Federal Reserve Board / FRED",
            category="policy_rate",
            frequency="monthly",
            units="pct",
            lag_rule=ReleaseLagRule(initial_lag_days=1, revision_lag_days=None, revisable=False),
            fred_id="FEDFUNDS",
        ),
    )


class ChronicleRegistry:
    """Deterministic registry for macro/survey series specs, release lags, and cutoff checks."""

    def __init__(self, specs: Optional[Sequence[SeriesSpec]] = None) -> None:
        items = specs if specs is not None else _default_series_specs()
        self._specs: Dict[str, SeriesSpec] = {spec.series_id: spec for spec in items}

    def get(self, series_id: str) -> SeriesSpec:
        if series_id not in self._specs:
            raise KeyError(f"Unknown series_id {series_id!r} in ChronicleRegistry.")
        return self._specs[series_id]

    def register(self, spec: SeriesSpec) -> None:
        self._specs[spec.series_id] = spec

    def list_series(
        self,
        category: Optional[str] = None,
        horizon_years: Optional[int] = None,
    ) -> Tuple[SeriesSpec, ...]:
        out = []
        for sid in sorted(self._specs.keys()):
            spec = self._specs[sid]
            if category is not None and spec.category != category:
                continue
            if horizon_years is not None and spec.horizon_years != horizon_years:
                continue
            out.append(spec)
        return tuple(out)

    def resolve_release_date(
        self, series_id: str, period: str, vintage: str = "initial"
    ) -> dt.date:
        """Deterministically resolve the public release date for ``(series_id, period, vintage)``."""
        spec = self.get(series_id)
        if vintage == "initial":
            return spec.lag_rule.initial_release_date(period)
        if vintage == "revised":
            rev_dt = spec.lag_rule.revision_release_date(period)
            return rev_dt if rev_dt is not None else spec.lag_rule.initial_release_date(period)
        raise ValueError(f"Unsupported vintage={vintage!r}; expected 'initial' or 'revised'.")

    def is_visible_as_of(
        self,
        series_id: str,
        period: str,
        as_of_date: dt.date,
        vintage: str = "initial",
    ) -> bool:
        """Return True iff ``(series_id, period, vintage)`` was publicly released on or before ``as_of_date``."""
        return self.resolve_release_date(series_id, period, vintage=vintage) <= as_of_date

    def target_release_date(
        self,
        realized_series_id: str,
        origin_period: str,
        horizon_years: int,
        vintage: str = "revised",
    ) -> dt.date:
        """Resolve the release date of the terminal target period ``origin_period + 12*H``."""
        target_end = add_months(origin_period, 12 * horizon_years)
        return self.resolve_release_date(realized_series_id, target_end, vintage=vintage)


DEFAULT_CHRONICLE = ChronicleRegistry()


def resolve_release_date(
    series_id: str,
    period: str,
    vintage: str = "initial",
    registry: ChronicleRegistry = DEFAULT_CHRONICLE,
) -> dt.date:
    """Resolve deterministic release date using ``registry`` (defaults to ``DEFAULT_CHRONICLE``)."""
    return registry.resolve_release_date(series_id, period, vintage=vintage)


def resolve_vintage_as_of(
    records: Iterable[VintageRecord],
    series_id: str,
    period: str,
    as_of_date: dt.date,
) -> Optional[VintageRecord]:
    """Return the latest vintage of ``(series_id, period)`` released on or before ``as_of_date``."""
    eligible = [
        r
        for r in records
        if r.series_id == series_id
        and r.period == period
        and r.release_date <= as_of_date
    ]
    if not eligible:
        return None
    eligible.sort(key=lambda r: (r.release_date, r.vintage_id))
    return eligible[-1]
