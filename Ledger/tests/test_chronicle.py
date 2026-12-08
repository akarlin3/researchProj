"""Unit and property tests for Chronicle (ledger.vintages)."""

from __future__ import annotations

import datetime as dt
import sys
from dataclasses import replace
from pathlib import Path

import pytest

LEDGER_ROOT = Path(__file__).resolve().parent.parent
if str(LEDGER_ROOT) not in sys.path:
    sys.path.insert(0, str(LEDGER_ROOT))

from ledger.data import (  # noqa: E402
    align_expectations_with_realized,
    generate_synthetic_macro_dataset,
)
from ledger.vintages import (  # noqa: E402
    DEFAULT_CHRONICLE,
    ChronicleRegistry,
    ReleaseLagRule,
    SeriesSpec,
    VintageRecord,
    assert_no_lookahead,
    audit_aligned_records,
    audit_vintage_visibility,
    resolve_release_date,
    resolve_vintage_as_of,
)


def test_default_chronicle_registry_covers_macro_market_and_survey_horizons() -> None:
    """DEFAULT_CHRONICLE registers canonical macro, TIPS, and 1Y/3Y/5Y/10Y survey series."""
    required = {
        "CPIAUCSL",
        "CPILFESL",
        "PCEPI",
        "PCEPILFE",
        "T5YIE",
        "T10YIE",
        "T5YIFR",
        "MICH",
        "SCE3YR",
        "SPF5YR",
        "SPF10YR",
        "FEDFUNDS",
    }
    registered = {spec.series_id for spec in DEFAULT_CHRONICLE.list_series()}
    assert required.issubset(registered)

    survey_horizons = {
        spec.horizon_years
        for spec in DEFAULT_CHRONICLE.list_series(category="survey_expectation")
    }
    assert survey_horizons == {1, 3, 5, 10}


@pytest.mark.parametrize(
    ("series_id", "period", "expected_initial", "expected_revised"),
    [
        ("CPIAUCSL", "2023-05", dt.date(2023, 6, 14), dt.date(2023, 7, 15)),
        ("PCEPI", "2023-05", dt.date(2023, 6, 28), dt.date(2023, 7, 30)),
        ("T5YIE", "2023-05", dt.date(2023, 5, 31), dt.date(2023, 5, 31)),
        ("SCE3YR", "2023-05", dt.date(2023, 6, 10), dt.date(2023, 6, 10)),
    ],
)
def test_publication_lag_and_boundary_date_visibility(
    series_id: str,
    period: str,
    expected_initial: dt.date,
    expected_revised: dt.date,
) -> None:
    """Verify exact initial/revised release dates and boundary-day visibility."""
    assert resolve_release_date(series_id, period, vintage="initial") == expected_initial
    assert resolve_release_date(series_id, period, vintage="revised") == expected_revised

    # Day before initial release: invisible; exact release day: visible
    assert not DEFAULT_CHRONICLE.is_visible_as_of(
        series_id, period, expected_initial - dt.timedelta(days=1), vintage="initial"
    )
    assert DEFAULT_CHRONICLE.is_visible_as_of(
        series_id, period, expected_initial, vintage="initial"
    )


def test_vintage_revision_resolution_at_boundary_dates() -> None:
    """resolve_vintage_as_of returns None -> initial -> revised strictly by release_date."""
    records = [
        VintageRecord("CPIAUCSL", "2022-06", dt.date(2022, 7, 14), "initial", 9.1),
        VintageRecord("CPIAUCSL", "2022-06", dt.date(2022, 8, 14), "revised", 9.0),
    ]

    assert resolve_vintage_as_of(records, "CPIAUCSL", "2022-06", dt.date(2022, 7, 13)) is None
    v_init = resolve_vintage_as_of(records, "CPIAUCSL", "2022-06", dt.date(2022, 7, 14))
    assert v_init is not None and v_init.vintage_id == "initial" and v_init.value == 9.1

    v_pre_rev = resolve_vintage_as_of(records, "CPIAUCSL", "2022-06", dt.date(2022, 8, 13))
    assert v_pre_rev is not None and v_pre_rev.vintage_id == "initial"

    v_rev = resolve_vintage_as_of(records, "CPIAUCSL", "2022-06", dt.date(2022, 8, 14))
    assert v_rev is not None and v_rev.vintage_id == "revised" and v_rev.value == 9.0


def test_batch_vintage_and_aligned_record_audits_detect_lookahead() -> None:
    """audit_vintage_visibility and audit_aligned_records pass on clean data and catch leaks."""
    clean_batch = [
        VintageRecord("CPIAUCSL", "2023-01", dt.date(2023, 2, 14), "initial", 6.4),
        VintageRecord("PCEPI", "2023-01", dt.date(2023, 2, 28), "initial", 5.4),
    ]
    ok = audit_vintage_visibility(dt.date(2023, 2, 28), clean_batch, raise_on_violation=True)
    assert ok.passed is True and ok.checked_count == 2 and ok.violation_count == 0

    # One day earlier -> PCEPI leaks
    with pytest.raises(ValueError, match="Chronicle vintage visibility audit failed"):
        audit_vintage_visibility(dt.date(2023, 2, 27), clean_batch, raise_on_violation=True)

    # Full synthetic aligned dataset passes audit_aligned_records
    ds = generate_synthetic_macro_dataset(seed=20261127, n_months=144)
    aligned = align_expectations_with_realized(
        ds.expectations, ds.realized, "CPIAUCSL", strict_no_lookahead=True
    )
    rep = audit_aligned_records(aligned, raise_on_violation=True)
    assert rep.passed is True and rep.checked_count == len(aligned)

    # Inject a 1-day look-ahead leak on known_release_date
    leaky = list(aligned)
    leaky[0] = replace(
        leaky[0],
        known_release_date=leaky[0].expectation.as_of_date + dt.timedelta(days=1),
    )
    bad_rep = audit_aligned_records(leaky, raise_on_violation=False)
    assert bad_rep.passed is False and bad_rep.violation_count == 1

    # Custom registration & target release ordering across horizons
    reg = ChronicleRegistry()
    reg.register(
        SeriesSpec(
            series_id="CUSTOM_CPI",
            name="Custom CPI",
            provider="Test",
            category="realized_inflation",
            frequency="monthly",
            units="yoy_pct",
            lag_rule=ReleaseLagRule(initial_lag_days=15, revision_lag_days=45, revisable=True),
        )
    )
    d1 = reg.target_release_date("CUSTOM_CPI", "2020-01", 1)
    d3 = reg.target_release_date("CUSTOM_CPI", "2020-01", 3)
    d5 = reg.target_release_date("CUSTOM_CPI", "2020-01", 5)
    d10 = reg.target_release_date("CUSTOM_CPI", "2020-01", 10)
    assert d1 < d3 < d5 < d10
    assert_no_lookahead(d10, d1)
