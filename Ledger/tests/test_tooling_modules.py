"""Unit tests for Stride (ledger.regimes), Plumb (ledger.scoring), and Press (ledger.reporting)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

LEDGER_ROOT = Path(__file__).resolve().parent.parent
if str(LEDGER_ROOT) not in sys.path:
    sys.path.insert(0, str(LEDGER_ROOT))

from ledger.data import (  # noqa: E402
    align_expectations_with_realized,
    generate_synthetic_macro_dataset,
)
from ledger.regimes import (  # noqa: E402
    audit_transition_causality,
    classify_regime_series,
    label_records_with_regimes,
    segment_regime_episodes,
    summarize_transition_windows,
)
from ledger.reporting import (  # noqa: E402
    render_markdown_summary,
    render_markdown_table,
    write_metrics_json,
)
from ledger.scoring.calibration import (  # noqa: E402
    apply_causal_historical_baseline,
    apply_causal_regime_calibration,
    evaluate_out_of_sample_baselines,
)
from ledger.scoring.metrics import (  # noqa: E402
    evaluate_records,
    verify_consistency,
)


def test_stride_episodes_transitions_and_causality_audit() -> None:
    """Stride segments contiguous regime episodes and audits transition causality."""
    ds = generate_synthetic_macro_dataset(seed=20261127, n_months=180)
    aligned = align_expectations_with_realized(
        ds.expectations, ds.realized, "CPIAUCSL", strict_no_lookahead=True
    )
    cpi_final = {
        o.period: o.yoy_pct
        for o in ds.realized
        if o.series_id == "CPIAUCSL" and o.vintage_id == "revised"
    }
    regimes = classify_regime_series(cpi_final, ds.policy_rates)
    episodes = segment_regime_episodes(regimes)
    assert len(episodes) >= 2
    assert sum(ep.length_months for ep in episodes) == len(regimes)

    labeled = label_records_with_regimes(aligned, regimes, transition_window_months=3)
    summary = summarize_transition_windows(labeled)
    assert summary.total_records == len(labeled)
    assert summary.transition_records + summary.steady_records == len(labeled)

    audit = audit_transition_causality(
        labeled, regimes, transition_window_months=3, raise_on_error=True
    )
    assert audit["passed"] is True and audit["mismatch_count"] == 0


def test_plumb_and_press_modular_pipeline(tmp_path: Path) -> None:
    """Plumb (metrics + calibration) and Press (JSON + Markdown) integrate cleanly."""
    ds = generate_synthetic_macro_dataset(seed=20261127, n_months=180)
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
    cal = apply_causal_regime_calibration(labeled)
    hist = apply_causal_historical_baseline(labeled)
    assert len(cal) == len(hist) == len(labeled)

    oos = evaluate_out_of_sample_baselines(labeled, min_history=12, rolling_window=36)
    payload = {
        "project": "Ledger",
        "seed": 20261127,
        "data_source": "fixture",
        "metrics": metrics,
        "out_of_sample_comparison": oos,
    }
    payload["consistency_gate"] = verify_consistency(labeled, payload, raise_on_error=True)

    json_path = write_metrics_json(payload, tmp_path / "m.json")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["consistency_gate"]["passed"] is True

    md = render_markdown_summary(loaded)
    assert "# Ledger Summary Report" in md
    assert f"{metrics['overall']['count']}" in md
    tbl = render_markdown_table(["A", "B"], [["x", 1]])
    assert "| A | B |" in tbl
