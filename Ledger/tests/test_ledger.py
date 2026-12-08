"""Unit and property tests for Project Ledger."""

from __future__ import annotations

import copy
import datetime as dt
import math
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest

LEDGER_ROOT = Path(__file__).resolve().parent.parent
if str(LEDGER_ROOT) not in sys.path:
    sys.path.insert(0, str(LEDGER_ROOT))

from ledger.data import (  # noqa: E402
    HORIZONS_YEARS,
    PUBLIC_SERIES_SCHEMA,
    ExpectationPoint,
    RealizedInflationPoint,
    add_months,
    align_expectations_with_realized,
    assert_no_lookahead,
    fred_csv_url,
    generate_synthetic_macro_dataset,
    index_levels_to_realized_inflation,
    latest_known_realized_as_of,
    load_dataset_json,
    load_public_macro_dataset,
    parse_fred_csv,
    period_end_date,
    rate_series_to_expectations,
    save_dataset_json,
    select_vintage_as_of,
)
from ledger.regimes import (  # noqa: E402
    MacroRegime,
    classify_regime_series,
    label_records_with_regimes,
    leave_one_regime_out_splits,
    rolling_origin_regime_splits,
    stratified_regime_split,
    stress_test_policy_pivot_sensitivity,
    stress_test_transition_window_sweep,
)
from ledger.scoring import (  # noqa: E402
    DEFAULT_COUNTRY_STRESS_PROFILES,
    CountryStressProfile,
    apply_causal_historical_baseline,
    apply_causal_regime_calibration,
    bias,
    brier_decomposition,
    brier_score,
    compare_calibration_baselines,
    evaluate_out_of_sample_baselines,
    evaluate_records,
    expected_calibration_error,
    interval_coverage,
    log_loss,
    mae,
    rmse,
    run_multi_country_calibration_stress,
    verify_artifact_parity,
    verify_consistency,
)
from ledger.cli import main as cli_main  # noqa: E402
from scripts.make_figures import generate_figures  # noqa: E402
from scripts.run_baseline import SEED, run_baseline  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Regime Labeling & Causality Tests
# ---------------------------------------------------------------------------


def test_regime_classification_covers_all_four_regimes() -> None:
    """Explicit synthetic trajectory triggers ANCHORED_LOW, SURGE, DISINFLATION, POLICY_PIVOT."""
    periods = [add_months("2020-01", i) for i in range(30)]
    # Months 0-9: stable 2.0% inflation, flat 2.0% policy rate -> ANCHORED_LOW
    # Months 10-15: stable 2.1% inflation, rapid policy hike +1.5 pp -> POLICY_PIVOT
    # Months 16-22: inflation jumps to 6.5% -> SURGE
    # Months 23-29: inflation drops sharply from 6.5% to 2.2% -> DISINFLATION
    realized = {}
    policy = {}
    for i, p in enumerate(periods):
        if i <= 9:
            realized[p] = 2.0
            policy[p] = 2.0
        elif i <= 15:
            realized[p] = 2.1
            policy[p] = 2.0 + 0.30 * (i - 9)
        elif i <= 22:
            realized[p] = 2.5 + 0.75 * (i - 15)
            policy[p] = 4.0
        else:
            realized[p] = max(2.2, 6.8 - 0.85 * (i - 22))
            policy[p] = 4.5

    regimes = classify_regime_series(realized, policy_rate_by_period=policy)
    observed = set(regimes.values())

    assert MacroRegime.ANCHORED_LOW in observed
    assert MacroRegime.POLICY_PIVOT in observed
    assert MacroRegime.SURGE in observed
    assert MacroRegime.DISINFLATION in observed

    assert regimes[periods[6]] == MacroRegime.ANCHORED_LOW
    assert regimes[periods[14]] == MacroRegime.POLICY_PIVOT
    assert regimes[periods[20]] == MacroRegime.SURGE
    assert regimes[periods[27]] == MacroRegime.DISINFLATION


def test_regime_classification_is_strictly_causal() -> None:
    """Perturbing future inflation or policy rates must never change past regime labels."""
    dataset = generate_synthetic_macro_dataset(seed=SEED, n_months=180)
    base_cpi = {
        obs.period: obs.yoy_pct
        for obs in dataset.realized
        if obs.series_id == "CPIAUCSL" and obs.vintage_id == "revised"
    }
    base_regimes = classify_regime_series(base_cpi, dataset.policy_rates)

    cutoff_period = "2008-06"
    perturbed_cpi = dict(base_cpi)
    perturbed_policy = dict(dataset.policy_rates)
    for period in list(perturbed_cpi.keys()):
        if period > cutoff_period:
            perturbed_cpi[period] = 12.5
            perturbed_policy[period] = 9.0

    perturbed_regimes = classify_regime_series(perturbed_cpi, perturbed_policy)
    for period, label in base_regimes.items():
        if period <= cutoff_period:
            assert perturbed_regimes[period] == label


# ---------------------------------------------------------------------------
# 2. Horizon Alignment & Vintage Awareness Tests
# ---------------------------------------------------------------------------


def test_horizon_alignment_exact_1y_5y_10y_windows() -> None:
    """Verify exact forward window start/end periods and realized target calculations."""
    # Construct 132 months (11 years) of known linear inflation so 1Y, 5Y, 10Y all align.
    periods = [add_months("2010-01", i) for i in range(132)]
    realized = []
    for i, period in enumerate(periods):
        val = 1.5 + 0.02 * i
        realized.append(
            RealizedInflationPoint(
                series_id="CPIAUCSL",
                period=period,
                release_date=period_end_date(period) + dt.timedelta(days=14),
                vintage_id="revised",
                yoy_pct=val,
                mom_saar_pct=val,
            )
        )

    origin = "2010-12"
    as_of = period_end_date(origin)
    expectations = [
        ExpectationPoint(
            source_id="SPF_MEDIAN",
            source_type="survey",
            as_of_date=as_of,
            origin_period=origin,
            horizon_years=h,
            point_forecast=2.5,
            uncertainty_std=0.5,
            lower_bound=1.8,
            upper_bound=3.2,
            nominal_level=0.80,
            prob_above_threshold=0.25,
            threshold_pct=3.0,
        )
        for h in HORIZONS_YEARS
    ]
    # Add an expectation near the end whose 5Y horizon is incomplete -> must be dropped.
    expectations.append(
        ExpectationPoint(
            source_id="SPF_MEDIAN",
            source_type="survey",
            as_of_date=period_end_date("2018-01"),
            origin_period="2018-01",
            horizon_years=5,
            point_forecast=2.5,
            uncertainty_std=0.5,
            lower_bound=1.8,
            upper_bound=3.2,
            nominal_level=0.80,
            prob_above_threshold=0.25,
            threshold_pct=3.0,
        )
    )

    aligned = align_expectations_with_realized(expectations, realized, "CPIAUCSL")
    assert len(aligned) == 4

    by_h = {rec.expectation.horizon_years: rec for rec in aligned}
    assert by_h[1].target_start_period == "2011-01"
    assert by_h[1].target_end_period == "2011-12"
    assert by_h[3].target_start_period == "2011-01"
    assert by_h[3].target_end_period == "2013-12"
    assert by_h[5].target_start_period == "2011-01"
    assert by_h[5].target_end_period == "2015-12"
    assert by_h[10].target_start_period == "2011-01"
    assert by_h[10].target_end_period == "2020-12"

    # Check exact numerical target for 1Y (index 23 -> 1.5 + 0.02*23 = 1.96)
    assert math.isclose(by_h[1].realized_target_pct, 1.5 + 0.02 * 23, rel_tol=1e-9)
    # Check exact numerical target for 3Y (mean of indices 12..47)
    expected_3y = sum(1.5 + 0.02 * k for k in range(12, 48)) / 36.0
    assert math.isclose(by_h[3].realized_target_pct, expected_3y, rel_tol=1e-9)
    # Check exact numerical target for 5Y (mean of indices 12..71)
    expected_5y = sum(1.5 + 0.02 * k for k in range(12, 72)) / 60.0
    assert math.isclose(by_h[5].realized_target_pct, expected_5y, rel_tol=1e-9)
    # Check exact numerical target for 10Y (mean of indices 12..131)
    expected_10y = sum(1.5 + 0.02 * k for k in range(12, 132)) / 120.0
    assert math.isclose(by_h[10].realized_target_pct, expected_10y, rel_tol=1e-9)


def test_assert_no_lookahead_helper() -> None:
    """assert_no_lookahead permits vintage <= forecast_date and rejects vintage > forecast_date."""
    assert_no_lookahead(dt.date(2023, 6, 30), dt.date(2023, 6, 14))
    assert_no_lookahead("2023-06-30", "2023-06-30")
    with pytest.raises(ValueError, match="Look-ahead violation"):
        assert_no_lookahead(dt.date(2023, 6, 30), dt.date(2023, 7, 1))
    with pytest.raises(ValueError, match="Look-ahead violation"):
        assert_no_lookahead("2023-06-30", "2023-07-15")


def test_zero_lookahead_vintage_selection_and_alignment() -> None:
    """Revisions released after as_of_date must never leak into earlier evaluations."""
    obs = [
        RealizedInflationPoint(
            series_id="CPIAUCSL",
            period="2022-05",
            release_date=dt.date(2022, 6, 14),
            vintage_id="initial",
            yoy_pct=8.6,
            mom_saar_pct=8.6,
        ),
        RealizedInflationPoint(
            series_id="CPIAUCSL",
            period="2022-05",
            release_date=dt.date(2022, 7, 15),
            vintage_id="revised",
            yoy_pct=8.5,
            mom_saar_pct=8.5,
        ),
    ]

    # Before initial release: unknown
    assert select_vintage_as_of(obs, "CPIAUCSL", "2022-05", dt.date(2022, 6, 13)) is None
    # Between initial and revised: strictly initial vintage
    mid = select_vintage_as_of(obs, "CPIAUCSL", "2022-05", dt.date(2022, 6, 30))
    assert mid is not None and mid.vintage_id == "initial" and mid.yoy_pct == 8.6
    # On/after revised release: revised vintage
    post = select_vintage_as_of(obs, "CPIAUCSL", "2022-05", dt.date(2022, 7, 15))
    assert post is not None and post.vintage_id == "revised" and post.yoy_pct == 8.5

    # latest_known_realized_as_of must respect release_date <= as_of_date
    known_june = latest_known_realized_as_of(obs, "CPIAUCSL", dt.date(2022, 6, 30))
    assert known_june is not None and known_june.vintage_id == "initial"


def test_alignment_rejects_backdated_lookahead_expectation() -> None:
    """strict_no_lookahead=True must raise when as_of_date >= target_end_release_date."""
    periods = [add_months("2020-01", i) for i in range(18)]
    realized = [
        RealizedInflationPoint(
            series_id="CPIAUCSL",
            period=p,
            release_date=period_end_date(p) + dt.timedelta(days=14),
            vintage_id="revised",
            yoy_pct=2.0,
            mom_saar_pct=2.0,
        )
        for p in periods
    ]
    bad_exp = ExpectationPoint(
        source_id="LEAKY_MODEL",
        source_type="survey",
        as_of_date=dt.date(2022, 1, 1),  # After 2021-01 target release!
        origin_period="2020-01",
        horizon_years=1,
        point_forecast=2.0,
        uncertainty_std=0.5,
        lower_bound=1.4,
        upper_bound=2.6,
        nominal_level=0.80,
        prob_above_threshold=0.10,
    )
    with pytest.raises(ValueError, match="Look-ahead violation"):
        align_expectations_with_realized([bad_exp], realized, "CPIAUCSL", strict_no_lookahead=True)


def test_full_dataset_and_purged_walk_forward_zero_leakage() -> None:
    """Every aligned record and every purged walk-forward split has zero temporal leakage."""
    dataset = generate_synthetic_macro_dataset(seed=SEED)
    aligned = align_expectations_with_realized(
        dataset.expectations, dataset.realized, "CPIAUCSL", strict_no_lookahead=True
    )
    assert len(aligned) > 0

    for rec in aligned:
        assert rec.expectation.as_of_date < rec.target_end_release_date
        if rec.known_release_date is not None:
            assert rec.known_release_date <= rec.expectation.as_of_date

    cpi_final = {
        obs.period: obs.yoy_pct
        for obs in dataset.realized
        if obs.series_id == "CPIAUCSL" and obs.vintage_id == "revised"
    }
    regimes = classify_regime_series(cpi_final, dataset.policy_rates)
    labeled = label_records_with_regimes(aligned, regimes)

    splits = rolling_origin_regime_splits(
        [r for r in labeled if r.expectation.horizon_years == 1],
        min_train_periods=36,
        test_window_periods=12,
        step_periods=24,
        purge_horizon=True,
    )
    assert len(splits) >= 3
    for split in splits:
        min_test_as_of = min(r.expectation.as_of_date for r in split.test)
        for tr in split.train:
            assert tr.expectation.as_of_date < min_test_as_of
            assert tr.target_end_release_date < min_test_as_of


# ---------------------------------------------------------------------------
# 3. Proper Scoring Rule & Calibration Property Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("true_p", [0.15, 0.35, 0.50, 0.75, 0.90])
def test_brier_and_log_loss_strict_propriety(true_p: float) -> None:
    """Expected Brier score and log loss are strictly minimized at q == true_p."""
    # Exact analytical expectation via weighted integer counts (n = 1000)
    n = 1000
    n_pos = int(round(n * true_p))
    y = [1] * n_pos + [0] * (n - n_pos)
    p_exact = n_pos / n

    brier_opt = brier_score(y, [p_exact] * n)
    ll_opt = log_loss(y, [p_exact] * n)

    for delta in (-0.12, -0.05, 0.05, 0.12):
        q = min(max(p_exact + delta, 0.01), 0.99)
        if math.isclose(q, p_exact):
            continue
        assert brier_score(y, [q] * n) > brier_opt
        assert log_loss(y, [q] * n) > ll_opt


def test_brier_murphy_decomposition_identity() -> None:
    """Verify exact Murphy decomposition: brier == reliability - resolution + uncertainty."""
    y = [0, 0, 0, 1, 0, 1, 1, 1, 1, 1]
    # Discrete probabilities placed cleanly in separate bins
    p = [0.15, 0.15, 0.15, 0.15, 0.55, 0.55, 0.85, 0.85, 0.85, 0.85]
    decomp = brier_decomposition(y, p, n_bins=10)

    reconstructed = decomp["reliability"] - decomp["resolution"] + decomp["uncertainty"]
    assert math.isclose(decomp["brier_binned"], reconstructed, abs_tol=1e-12)
    assert math.isclose(decomp["brier"], reconstructed, abs_tol=1e-12)
    assert 0.0 <= decomp["brier"] <= 1.0


def test_interval_coverage_winkler_and_calibration_properties() -> None:
    """Check empirical coverage, Winkler score propriety, and ECE monotonicity."""
    rng = random.Random(20261127)
    n = 4000
    y_true = [rng.gauss(2.0, 1.0) for _ in range(n)]
    z80 = 1.2815515655446004

    # Well-calibrated 80% interval vs. too-narrow and too-wide intervals
    cov_cal = interval_coverage(
        y_true, [2.0 - z80] * n, [2.0 + z80] * n, nominal_level=0.80
    )
    cov_narrow = interval_coverage(
        y_true, [2.0 - 0.5 * z80] * n, [2.0 + 0.5 * z80] * n, nominal_level=0.80
    )
    cov_wide = interval_coverage(
        y_true, [2.0 - 2.0 * z80] * n, [2.0 + 2.0 * z80] * n, nominal_level=0.80
    )

    assert abs(cov_cal.coverage_gap) < 0.02
    assert cov_narrow.empirical_coverage < 0.65
    assert cov_wide.empirical_coverage > 0.95
    assert cov_cal.winkler_score < cov_narrow.winkler_score
    assert cov_cal.winkler_score < cov_wide.winkler_score

    # Perfect calibration yields ECE == 0; shifted probs yield strictly larger ECE.
    y_bin = [0, 0, 0, 0, 1, 0, 1, 1, 1, 1]
    p_perf = [0.2, 0.2, 0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8, 0.8]
    p_bad = [0.85, 0.85, 0.85, 0.85, 0.85, 0.15, 0.15, 0.15, 0.15, 0.15]
    assert math.isclose(expected_calibration_error(y_bin, p_perf, n_bins=5).ece, 0.0, abs_tol=1e-12)
    assert expected_calibration_error(y_bin, p_bad, n_bins=5).ece > 0.50

    # Point error sanity & non-negativity
    assert math.isclose(mae([2.0, 3.0], [2.5, 2.5]), 0.5)
    assert math.isclose(rmse([2.0, 3.0], [2.5, 2.5]), 0.5)
    assert math.isclose(bias([2.0, 3.0], [2.5, 2.5]), 0.0)
    assert mae(y_true, [2.0] * n) >= 0.0
    assert rmse(y_true, [2.0] * n) >= mae(y_true, [2.0] * n) >= 0.0
    assert brier_score(y_bin, p_perf) >= 0.0
    assert log_loss(y_bin, p_perf) >= 0.0


# ---------------------------------------------------------------------------
# 4. End-to-End Serialization, Splits & Determinism Tests
# ---------------------------------------------------------------------------


def test_dataset_json_roundtrip_and_public_schema(tmp_path: Path) -> None:
    """Verify public schema registry and lossless JSON dataset roundtrip."""
    assert {"CPIAUCSL", "PCEPI", "T5YIE", "T10YIE", "MICH", "SCE3YR", "FEDFUNDS"}.issubset(
        PUBLIC_SERIES_SCHEMA.keys()
    )
    ds = generate_synthetic_macro_dataset(seed=SEED, n_months=48)
    out = tmp_path / "macro_dataset.json"
    save_dataset_json(ds, out)
    loaded = load_dataset_json(out)
    assert loaded.realized == ds.realized
    assert loaded.expectations == ds.expectations
    assert loaded.policy_rates == ds.policy_rates


def test_stratified_and_loro_splits_and_baseline_determinism(tmp_path: Path) -> None:
    """Running baseline twice with seed=20261127 yields identical metrics."""
    out1 = tmp_path / "m1.json"
    out2 = tmp_path / "m2.json"
    res1 = run_baseline(seed=SEED, output_path=out1, summary_path=None)
    res2 = run_baseline(seed=SEED, output_path=out2, summary_path=None)

    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    assert res1["seed"] == SEED
    assert set(res1["metrics"]["by_horizon"].keys()) == {"1Y", "3Y", "5Y", "10Y"}
    assert set(res1["metrics"]["by_source_type"].keys()) == {"market", "survey"}
    assert len(res1["metrics"]["by_origin_regime"]) >= 3

    # Verify stratified split preserves non-empty disjoint partitions
    ds = generate_synthetic_macro_dataset(seed=SEED, n_months=180)
    aligned = align_expectations_with_realized(ds.expectations, ds.realized, "CPIAUCSL")
    cpi_final = {
        o.period: o.yoy_pct
        for o in ds.realized
        if o.series_id == "CPIAUCSL" and o.vintage_id == "revised"
    }
    labeled = label_records_with_regimes(
        aligned, classify_regime_series(cpi_final, ds.policy_rates)
    )
    strat = stratified_regime_split(labeled, train_frac=0.70, seed=SEED)
    assert len(strat.train) + len(strat.test) == len(labeled)
    assert len(leave_one_regime_out_splits(labeled)) >= 2
    eval_out = evaluate_records(labeled)
    assert "overall" in eval_out and "by_origin_regime" in eval_out and "by_source_type" in eval_out


# ---------------------------------------------------------------------------
# 5. Public FRED/ALFRED Ingestion, Publication Lag & Offline Fallback Tests
# ---------------------------------------------------------------------------


def test_fred_csv_url_and_parser() -> None:
    """Verify FRED/ALFRED URL formatting and CSV parsing with missing '.' values."""
    assert fred_csv_url("CPIAUCSL") == "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"
    assert (
        fred_csv_url("CPIAUCSL", vintage_date="2023-07-15")
        == "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL&vintage_date=2023-07-15"
    )

    sample = (
        "observation_date,CPIAUCSL\n"
        "2020-01-01,258.687\n"
        "2020-02-01,.\n"
        "2020-03-01,258.115\n"
    )
    parsed = parse_fred_csv(sample)
    assert parsed == [
        (dt.date(2020, 1, 1), 258.687),
        (dt.date(2020, 3, 1), 258.115),
    ]


def test_index_levels_to_realized_inflation_lag_and_math() -> None:
    """Converting price levels enforces release_date > period_end_date and exact YoY math."""
    # Constant +2% annual growth: monthly factor r = 1.02**(1/12)
    monthly_factor = 1.02 ** (1.0 / 12.0)
    obs = []
    level = 100.0
    for i in range(24):
        p = add_months("2015-01", i)
        y, m = int(p[:4]), int(p[5:])
        obs.append((dt.date(y, m, 1), level))
        level *= monthly_factor

    realized = index_levels_to_realized_inflation("CPIAUCSL", obs, release_lag_days=14)
    assert len(realized) == 12
    for pt in realized:
        assert math.isclose(pt.yoy_pct, 2.0, abs_tol=1e-4)
        assert pt.mom_saar_pct is not None and math.isclose(pt.mom_saar_pct, 2.0, abs_tol=1e-4)
        assert pt.release_date == period_end_date(pt.period) + dt.timedelta(days=14)
        assert pt.release_date > period_end_date(pt.period)


def test_cached_public_dataset_and_offline_fallback(tmp_path: Path) -> None:
    """Verify cached public FRED CSV loading (1Y/3Y/5Y/10Y) and graceful offline fallback."""
    # 1. Empty cache + allow_network=False -> graceful fallback to deterministic fixture
    empty_cache = tmp_path / "empty_cache"
    ds_fb, mode_fb = load_public_macro_dataset(
        cache_dir=empty_cache, allow_network=False, fallback_seed=SEED
    )
    assert mode_fb == "live_fallback_to_fixture"
    assert len(ds_fb.expectations) > 0

    out_fb = tmp_path / "fallback_metrics.json"
    res_fb = run_baseline(
        seed=SEED,
        output_path=out_fb,
        summary_path=None,
        source="live",
        cache_dir=empty_cache,
        allow_network=False,
    )
    assert res_fb["requested_source"] == "live"
    assert res_fb["data_source"] == "live_fallback_to_fixture"

    # 2. Populate local cache with FRED-formatted CSVs spanning 14 years (168 months)
    pop_cache = tmp_path / "pop_cache"
    pop_cache.mkdir(parents=True, exist_ok=True)
    n_months = 168
    cpi_lines = ["observation_date,CPIAUCSL"]
    t5_lines = ["observation_date,T5YIE"]
    t10_lines = ["observation_date,T10YIE"]
    mich_lines = ["observation_date,MICH"]
    sce3_lines = ["observation_date,SCE3YR"]
    ff_lines = ["observation_date,FEDFUNDS"]

    level = 200.0
    for i in range(n_months):
        p = add_months("2010-01", i)
        date_str = f"{p}-01"
        ann_rate = 0.022 if i < 120 else (0.060 if i < 144 else 0.028)
        level *= (1.0 + ann_rate) ** (1.0 / 12.0)
        cpi_lines.append(f"{date_str},{level:.4f}")
        t5_lines.append(f"{date_str},{2.1 if i < 120 else 2.8:.3f}")
        t10_lines.append(f"{date_str},{2.2 if i < 120 else 2.5:.3f}")
        mich_lines.append(f"{date_str},{2.6 if i < 120 else 4.2:.3f}")
        sce3_lines.append(f"{date_str},{2.4 if i < 120 else 3.3:.3f}")
        ff_lines.append(f"{date_str},{0.5 if i < 120 else 4.75:.2f}")

    (pop_cache / "CPIAUCSL.csv").write_text("\n".join(cpi_lines) + "\n", encoding="utf-8")
    (pop_cache / "T5YIE.csv").write_text("\n".join(t5_lines) + "\n", encoding="utf-8")
    (pop_cache / "T10YIE.csv").write_text("\n".join(t10_lines) + "\n", encoding="utf-8")
    (pop_cache / "MICH.csv").write_text("\n".join(mich_lines) + "\n", encoding="utf-8")
    (pop_cache / "SCE3YR.csv").write_text("\n".join(sce3_lines) + "\n", encoding="utf-8")
    (pop_cache / "FEDFUNDS.csv").write_text("\n".join(ff_lines) + "\n", encoding="utf-8")

    ds_pub, mode_pub = load_public_macro_dataset(
        cache_dir=pop_cache, allow_network=False, fallback_seed=SEED
    )
    assert mode_pub == "cached_public"
    aligned = align_expectations_with_realized(
        ds_pub.expectations, ds_pub.realized, "CPIAUCSL", strict_no_lookahead=True
    )
    assert len(aligned) > 0
    horizons_present = {rec.expectation.horizon_years for rec in aligned}
    assert horizons_present == {1, 3, 5, 10}
    for rec in aligned:
        if rec.known_release_date is not None:
            assert_no_lookahead(rec.expectation.as_of_date, rec.known_release_date)

    out_pub = tmp_path / "cached_public_metrics.json"
    res_pub = run_baseline(
        seed=SEED,
        output_path=out_pub,
        summary_path=None,
        source="live",
        cache_dir=pop_cache,
        allow_network=False,
    )
    assert res_pub["data_source"] == "cached_public"
    assert set(res_pub["metrics"]["by_source_type"].keys()) == {"market", "survey"}
    assert res_pub["consistency_gate"]["passed"] is True


# ---------------------------------------------------------------------------
# 6. Regime-Stratified Diagnostics & Consistency Verification Tests
# ---------------------------------------------------------------------------


def test_regime_stratified_aggregation_and_interval_coverage_accounting() -> None:
    """Verify exact count conservation, weighted coverage accounting, and diagnostics."""
    ds = generate_synthetic_macro_dataset(seed=SEED)
    aligned = align_expectations_with_realized(
        ds.expectations, ds.realized, "CPIAUCSL", strict_no_lookahead=True
    )
    cpi_final = {
        o.period: o.yoy_pct
        for o in ds.realized
        if o.series_id == "CPIAUCSL" and o.vintage_id == "revised"
    }
    labeled = label_records_with_regimes(
        aligned, classify_regime_series(cpi_final, ds.policy_rates)
    )
    metrics = evaluate_records(labeled, n_bins=10)

    n = len(labeled)
    assert metrics["overall"]["count"] == n

    # Exact count conservation across every stratified breakdown
    for part_name in (
        "by_source_type",
        "by_horizon",
        "by_source",
        "by_origin_regime",
        "by_regime_and_horizon",
        "by_source_type_and_regime",
        "by_source_type_and_horizon",
    ):
        part = metrics[part_name]
        assert sum(s["count"] for s in part.values()) == n

    # Exact weighted interval coverage & quadratic RMSE reconstruction across regimes
    reg_slices = metrics["by_origin_regime"].values()
    weighted_cov = sum(s["count"] * s["empirical_coverage"] for s in reg_slices) / n
    weighted_mae = sum(s["count"] * s["mae"] for s in reg_slices) / n
    weighted_rmse = math.sqrt(
        sum(s["count"] * (s["rmse"] ** 2) for s in reg_slices) / n
    )
    assert math.isclose(weighted_cov, metrics["overall"]["empirical_coverage"], abs_tol=1e-5)
    assert math.isclose(weighted_mae, metrics["overall"]["mae"], abs_tol=1e-5)
    assert math.isclose(weighted_rmse, metrics["overall"]["rmse"], abs_tol=1e-5)

    # Diagnostics capture anchored_low vs surge degradation clearly
    diag = metrics["diagnostics"]
    assert "anchored_vs_surge" in diag
    assert diag["anchored_vs_surge"]["mae_ratio"] > 1.0
    assert diag["anchored_vs_surge"]["coverage_drop"] < 0.0

    # Consistency gate passes cleanly on uncorrupted metrics
    gate = verify_consistency(labeled, metrics, n_bins=10, raise_on_error=True)
    assert gate["passed"] is True
    assert all(gate["checks"].values())


def test_verify_consistency_catches_nan_count_mismatch_and_lookahead() -> None:
    """verify_consistency must reject NaN/inf, count corruption, metric drift, and look-ahead."""
    ds = generate_synthetic_macro_dataset(seed=SEED, n_months=120)
    aligned = align_expectations_with_realized(
        ds.expectations, ds.realized, "CPIAUCSL", strict_no_lookahead=True
    )
    cpi_final = {
        o.period: o.yoy_pct
        for o in ds.realized
        if o.series_id == "CPIAUCSL" and o.vintage_id == "revised"
    }
    labeled = label_records_with_regimes(
        aligned, classify_regime_series(cpi_final, ds.policy_rates)
    )
    metrics = evaluate_records(labeled, n_bins=10)

    # 1. NaN anomaly
    bad_nan = copy.deepcopy(metrics)
    bad_nan["overall"]["ece"] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        verify_consistency(labeled, bad_nan, raise_on_error=True)

    # 2. Partition count mismatch
    bad_count = copy.deepcopy(metrics)
    first_reg = next(iter(bad_count["by_origin_regime"]))
    bad_count["by_origin_regime"][first_reg]["count"] += 1
    with pytest.raises(ValueError, match="count sum"):
        verify_consistency(labeled, bad_count, raise_on_error=True)

    # 3. Corrupted overall MAE vs per-observation/partition values
    bad_mae = copy.deepcopy(metrics)
    bad_mae["overall"]["mae"] = round(float(bad_mae["overall"]["mae"]) + 0.25, 6)
    with pytest.raises(ValueError, match="mismatch"):
        verify_consistency(labeled, bad_mae, raise_on_error=True)

    # 4. Vintage look-ahead violation on a record
    leaky_records = list(labeled)
    leaky_records[0] = replace(
        leaky_records[0],
        known_release_date=leaky_records[0].expectation.as_of_date + dt.timedelta(days=5),
    )
    report = verify_consistency(leaky_records, metrics, raise_on_error=False)
    assert report["passed"] is False
    assert report["checks"]["causal_vintage_alignment"] is False

    # 5. Corrupted cross_slice_comparisons market_vs_survey delta
    bad_cross = copy.deepcopy(metrics)
    bad_cross["cross_slice_comparisons"]["market_vs_survey"]["overall"]["mae_diff"] += 0.5
    with pytest.raises(ValueError, match="market_vs_survey"):
        verify_consistency(labeled, bad_cross, raise_on_error=True)


def test_cross_slice_comparisons_and_figure_generation_smoke(tmp_path: Path) -> None:
    """Verify market/survey/threshold cross-slice summaries and deterministic SVG figures."""
    metrics_path = tmp_path / "ledger_metrics.json"
    res = run_baseline(seed=SEED, output_path=metrics_path, summary_path=None)
    cross = res["metrics"]["cross_slice_comparisons"]

    assert set(cross["slices"].keys()) == {"market", "survey", "threshold"}
    assert set(cross["market_vs_survey"]["by_horizon"].keys()) == {"1Y", "5Y"}
    assert set(cross["market_vs_survey"]["by_origin_regime"].keys()) == {
        "anchored_low",
        "disinflation",
        "policy_pivot",
        "surge",
    }
    assert res["consistency_gate"]["checks"]["cross_slice_consistency"] is True

    fig_dir = tmp_path / "figures"
    outputs = generate_figures(metrics_path=metrics_path, figures_dir=fig_dir)
    assert set(outputs.keys()) == {
        "fig1_regime_error_coverage",
        "fig2_horizon_threshold_calibration",
        "fig3_transition_stress_and_calibration",
        "fig4_oos_baseline_comparison",
    }

    fig1_svg = outputs["fig1_regime_error_coverage"].read_text(encoding="utf-8")
    fig2_svg = outputs["fig2_horizon_threshold_calibration"].read_text(encoding="utf-8")
    fig3_svg = outputs["fig3_transition_stress_and_calibration"].read_text(encoding="utf-8")
    fig4_svg = outputs["fig4_oos_baseline_comparison"].read_text(encoding="utf-8")
    for svg in (fig1_svg, fig2_svg, fig3_svg, fig4_svg):
        assert svg.startswith("<svg ")
        assert svg.strip().endswith("</svg>")
        assert len(svg) > 1000

    assert "anchored low" in fig1_svg and "surge" in fig1_svg
    assert "1Y" in fig2_svg and "3Y" in fig2_svg and "5Y" in fig2_svg and "10Y" in fig2_svg
    assert "Regime Transition" in fig3_svg and "Steady Regime" in fig3_svg
    assert "Causal Rolling Historical" in fig4_svg and "Unadjusted Expectations" in fig4_svg


# ---------------------------------------------------------------------------
# 7. Regime-Transition Stress & Causal Calibration Baseline Tests
# ---------------------------------------------------------------------------


def test_regime_transition_tagging_is_causal_and_partitions_records() -> None:
    """is_regime_transition is strictly causal and partitions records with steady_regime."""
    ds = generate_synthetic_macro_dataset(seed=SEED, n_months=240)
    aligned = align_expectations_with_realized(
        ds.expectations, ds.realized, "CPIAUCSL", strict_no_lookahead=True
    )
    cpi_final = {
        o.period: o.yoy_pct
        for o in ds.realized
        if o.series_id == "CPIAUCSL" and o.vintage_id == "revised"
    }
    base_regimes = classify_regime_series(cpi_final, ds.policy_rates)
    labeled = label_records_with_regimes(aligned, base_regimes, transition_window_months=3)

    metrics = evaluate_records(labeled, n_bins=10)
    by_trans = metrics["by_transition_status"]
    assert set(by_trans.keys()) == {"regime_transition", "steady_regime"}
    assert by_trans["regime_transition"]["count"] + by_trans["steady_regime"]["count"] == len(labeled)
    assert "transition_vs_steady" in metrics["diagnostics"]

    # Perturbing future regime labels after cutoff must never change earlier transition tags.
    cutoff = "2012-06"
    perturbed_regimes = dict(base_regimes)
    for p in list(perturbed_regimes.keys()):
        if p > cutoff:
            perturbed_regimes[p] = MacroRegime.SURGE

    perturbed_labeled = label_records_with_regimes(
        aligned, perturbed_regimes, transition_window_months=3
    )
    for base_rec, pert_rec in zip(labeled, perturbed_labeled):
        if base_rec.known_realized_period is not None and base_rec.known_realized_period <= cutoff:
            assert pert_rec.is_regime_transition == base_rec.is_regime_transition


def test_causal_regime_calibration_zero_lookahead_and_parity(tmp_path: Path) -> None:
    """Perturbing future realized targets must not change calibrated forecasts at earlier dates."""
    ds = generate_synthetic_macro_dataset(seed=SEED, n_months=180)
    aligned = align_expectations_with_realized(
        ds.expectations, ds.realized, "CPIAUCSL", strict_no_lookahead=True
    )
    cpi_final = {
        o.period: o.yoy_pct
        for o in ds.realized
        if o.series_id == "CPIAUCSL" and o.vintage_id == "revised"
    }
    labeled = label_records_with_regimes(
        aligned, classify_regime_series(cpi_final, ds.policy_rates)
    )

    cal_base = apply_causal_regime_calibration(labeled)
    hist_base = apply_causal_historical_baseline(labeled)
    assert len(cal_base) == len(labeled) == len(hist_base)

    # Corrupt realized_target_pct on all records released on/after cutoff_date
    cutoff_date = dt.date(2009, 12, 31)
    perturbed = [
        replace(rec, realized_target_pct=25.0, realized_above_threshold=1)
        if rec.target_end_release_date >= cutoff_date
        else rec
        for rec in labeled
    ]
    cal_pert = apply_causal_regime_calibration(perturbed)
    hist_pert = apply_causal_historical_baseline(perturbed)

    # Every forecast formed on/before cutoff_date must be completely unaffected
    checked = 0
    for r_base, r_pert, h_base, h_pert in zip(cal_base, cal_pert, hist_base, hist_pert):
        if r_base.expectation.as_of_date <= cutoff_date:
            assert r_pert.expectation == r_base.expectation
            assert h_pert.expectation == h_base.expectation
            checked += 1
    assert checked > 0

    # End-to-end baseline comparison and consistency gates pass cleanly
    comp = compare_calibration_baselines(labeled, cal_base, n_bins=10)
    assert comp["record_count"] == len(labeled)
    assert set(comp["by_transition_status"].keys()) == {"regime_transition", "steady_regime"}
    cal_metrics = evaluate_records(cal_base, n_bins=10)
    gate = verify_consistency(cal_base, cal_metrics, n_bins=10, raise_on_error=True)
    assert gate["passed"] is True

    out_path = tmp_path / "metrics.json"
    summary_path = tmp_path / "summary.md"
    res = run_baseline(seed=SEED, output_path=out_path, summary_path=summary_path)
    assert res["consistency_gate"]["passed"] is True
    assert res["consistency_gate"]["checks"]["out_of_sample_consistency"] is True
    assert res["calibrated_consistency_gate"]["passed"] is True
    assert "calibration_comparison" in res
    assert "out_of_sample_comparison" in res


def test_out_of_sample_three_way_baselines_and_summary_traceability(tmp_path: Path) -> None:
    """Verify strict 3-way OOS baseline parity and exact traceability in ledger_summary.md."""
    out_path = tmp_path / "ledger_metrics.json"
    summary_path = tmp_path / "ledger_summary.md"
    res = run_baseline(seed=SEED, output_path=out_path, summary_path=summary_path)

    oos = res["out_of_sample_comparison"]
    assert 0 < oos["oos_record_count"] <= oos["total_record_count"]
    assert set(oos["baselines"].keys()) == {
        "unadjusted",
        "causal_regime_calibrated",
        "causal_historical",
    }
    for bname, bobj in oos["baselines"].items():
        assert bobj["consistency_passed"] is True
        assert bobj["overall"]["count"] == oos["oos_record_count"]
        assert set(bobj["by_source_type"].keys()) == {"market", "survey"}

    md = summary_path.read_text(encoding="utf-8")
    overall = res["metrics"]["overall"]
    assert f"{overall['mae']:.4f}" in md
    assert f"{overall['brier_score']:.4f}" in md
    assert f"{oos['oos_record_count']}" in md
    assert f"{oos['baselines']['causal_historical']['overall']['mae']:.4f}" in md
    assert "fig4_oos_baseline_comparison.svg" in md


def test_cli_evaluate_and_artifact_parity(tmp_path: Path) -> None:
    """Verify standalone ledger-eval CLI and JSON/Summary parity gate."""
    cli_out = tmp_path / "cli_metrics.json"
    rc = cli_main(["evaluate", "--source", "fixture", "--seed", str(SEED), "--output", str(cli_out)])
    assert rc == 0
    assert cli_out.exists()

    metrics_file = LEDGER_ROOT / "results" / "ledger_metrics.json"
    summary_file = LEDGER_ROOT / "results" / "ledger_summary.md"
    rc_ver = cli_main(
        [
            "verify",
            "--metrics",
            str(metrics_file),
            "--summary",
            str(summary_file),
        ]
    )
    assert rc_ver == 0


def test_threshold_cutoffs_episodes_and_decision_loss() -> None:
    """Verify multi-threshold Murphy decomposition, historical episodes, and asymmetric decision loss."""
    from ledger.scoring import (
        evaluate_asymmetric_decision_loss,
        evaluate_historical_episodes,
        evaluate_threshold_cutoffs,
    )

    ds = generate_synthetic_macro_dataset(seed=SEED, n_months=180)
    aligned = align_expectations_with_realized(
        ds.expectations, ds.realized, "CPIAUCSL", strict_no_lookahead=True
    )
    cpi_final = {
        o.period: o.yoy_pct
        for o in ds.realized
        if o.series_id == "CPIAUCSL" and o.vintage_id == "revised"
    }
    labeled = label_records_with_regimes(
        aligned, classify_regime_series(cpi_final, ds.policy_rates)
    )

    thr = evaluate_threshold_cutoffs(labeled, thresholds=(2.0, 3.0, 4.0), n_bins=10)
    assert set(thr.keys()) == {"gt_2.0pct", "gt_3.0pct", "gt_4.0pct"}
    assert thr["gt_2.0pct"]["event_base_rate"] >= thr["gt_3.0pct"]["event_base_rate"]
    assert thr["gt_3.0pct"]["event_base_rate"] >= thr["gt_4.0pct"]["event_base_rate"]
    for row in thr.values():
        recon = row["brier_reliability"] - row["brier_resolution"] + row["brier_uncertainty"]
        assert math.isclose(row["brier_binned"], recon, abs_tol=1e-5)

    eps = evaluate_historical_episodes(labeled, n_bins=10)
    assert len(eps) >= 1
    for erow in eps.values():
        assert erow["count"] > 0 and erow["mae"] >= 0.0

    dec = evaluate_asymmetric_decision_loss(labeled)
    assert dec["count"] == len(labeled)
    assert set(dec["tick_loss"].keys()) == {"tau_25", "tau_50", "tau_75"}
    assert set(dec["cost_loss"].keys()) == {"ratio_10", "ratio_25", "ratio_50"}
    assert all(v >= 0.0 for v in dec["tick_loss"].values())


# ---------------------------------------------------------------------------
# 8. Policy-Rate Pivot, Transition-Window & Multi-Country Stress Tests
# ---------------------------------------------------------------------------


def test_policy_pivot_sensitivity_monotone_and_hike_cut_symmetric() -> None:
    """Increasing policy_pivot_pp non-increases policy_pivot months; hikes and cuts trigger symmetrically."""
    periods = [add_months("2018-01", i) for i in range(36)]
    realized = {p: 2.0 for p in periods}
    # Hike episode (+1.2 pp over 6m) followed by cut episode (-1.2 pp over 6m)
    policy_hike = {}
    policy_cut = {}
    for i, p in enumerate(periods):
        if i < 10:
            policy_hike[p] = 2.0
            policy_cut[p] = 4.0
        elif i < 20:
            policy_hike[p] = 2.0 + 0.25 * (i - 9)
            policy_cut[p] = 4.0 - 0.25 * (i - 9)
        else:
            policy_hike[p] = 4.5
            policy_cut[p] = 1.5

    rep_hike = stress_test_policy_pivot_sensitivity(
        realized, policy_hike, pivot_thresholds_pp=(0.40, 0.75, 1.25, 2.00)
    )
    rep_cut = stress_test_policy_pivot_sensitivity(
        realized, policy_cut, pivot_thresholds_pp=(0.40, 0.75, 1.25, 2.00)
    )

    assert rep_hike["pivot_count_monotone_non_increasing"] is True
    assert rep_cut["pivot_count_monotone_non_increasing"] is True
    assert rep_hike["by_threshold"]["pivot_0.40pp"]["policy_pivot_months"] > 0
    for key in rep_hike["by_threshold"]:
        assert (
            rep_hike["by_threshold"][key]["policy_pivot_months"]
            == rep_cut["by_threshold"][key]["policy_pivot_months"]
        )


def test_transition_window_sweep_monotone_and_strictly_causal() -> None:
    """Widening transition_window_months from 1m -> 3m -> 6m monotonically expands transition counts."""
    ds = generate_synthetic_macro_dataset(seed=SEED, n_months=180)
    aligned = align_expectations_with_realized(
        ds.expectations, ds.realized, "CPIAUCSL", strict_no_lookahead=True
    )
    cpi_final = {
        o.period: o.yoy_pct
        for o in ds.realized
        if o.series_id == "CPIAUCSL" and o.vintage_id == "revised"
    }
    regimes = classify_regime_series(cpi_final, ds.policy_rates)

    sweep = stress_test_transition_window_sweep(aligned, regimes, window_widths=(1, 3, 6))
    assert sweep["causality_all_passed"] is True
    assert sweep["transition_count_monotone_non_decreasing"] is True
    w1 = sweep["by_window"]["window_1m"]["transition_records"]
    w3 = sweep["by_window"]["window_3m"]["transition_records"]
    w6 = sweep["by_window"]["window_6m"]["transition_records"]
    assert 0 < w1 <= w3 <= w6 <= len(aligned)


def test_multi_country_calibration_stress_determinism_and_monotonicity() -> None:
    """Multi-country stress test is deterministic, vintage-safe, and reflects shock severity."""
    res1 = run_multi_country_calibration_stress(seed=SEED, n_months=180)
    res2 = run_multi_country_calibration_stress(seed=SEED, n_months=180)
    assert res1 == res2
    assert res1["all_gates_passed"] is True
    assert set(res1["countries"]) == set(DEFAULT_COUNTRY_STRESS_PROFILES.keys())

    for code, c_rep in res1["by_country"].items():
        assert c_rep["consistency_passed"] is True
        assert c_rep["transition_causality_passed"] is True
        assert c_rep["record_count"] > 0
        assert 0.0 <= c_rep["overall"]["empirical_coverage"] <= 1.0
        assert c_rep["overall"]["mae"] > 0.0

    # Controlled shock monotonicity: higher surge amplitude degrades MAE vs calm country
    calm = CountryStressProfile(
        country_code="CALM",
        anchored_target_pct=2.0,
        surge_target_pct=2.8,
        volatility_scale=0.6,
        policy_reaction_speed=0.20,
        policy_peak_pct=2.8,
    )
    severe = CountryStressProfile(
        country_code="SEVERE",
        anchored_target_pct=2.0,
        surge_target_pct=10.5,
        volatility_scale=1.4,
        policy_reaction_speed=0.12,
        policy_peak_pct=6.5,
    )
    comp = run_multi_country_calibration_stress(
        profiles=[calm, severe], seed=SEED, n_months=180
    )
    assert comp["all_gates_passed"] is True
    assert comp["by_country"]["SEVERE"]["overall"]["mae"] > comp["by_country"]["CALM"]["overall"]["mae"]
    assert (
        comp["by_country"]["SEVERE"]["overall"]["empirical_coverage"]
        < comp["by_country"]["CALM"]["overall"]["empirical_coverage"]
    )






