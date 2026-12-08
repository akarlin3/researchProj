"""Standalone CLI entrypoint for Project Ledger (``ledger-eval`` / ``python3 -m ledger.cli``).

Supports:
- ``evaluate``: Run vintage-safe horizon alignment, causal regime & transition
  tagging, proper scoring, and optional out-of-sample 3-way baseline evaluation
  on built-in fixtures, live/cached FRED series, or custom CSV tables.
- ``verify``: Check consistency and metric parity across ``ledger_metrics.json``
  and ``ledger_summary.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ledger.data import (
    align_expectations_with_realized,
    generate_synthetic_macro_dataset,
    load_expectations_csv,
    load_public_macro_dataset,
    load_realized_csv,
)
from ledger.regimes import classify_regime_series, label_records_with_regimes
from ledger.scoring import (
    evaluate_out_of_sample_baselines,
    evaluate_records,
    verify_artifact_parity,
    verify_consistency,
)


def _evaluate_command(args: argparse.Namespace) -> int:
    if args.realized_csv and args.expectations_csv:
        realized = load_realized_csv(args.realized_csv)
        expectations = load_expectations_csv(args.expectations_csv)
        policy_rates: Optional[Dict[str, float]] = None
        data_source = "custom_csv"
        meta: Dict[str, object] = {
            "realized_csv": str(args.realized_csv),
            "expectations_csv": str(args.expectations_csv),
            "realized_series_id": args.series_id,
        }
    elif args.source == "live":
        ds, data_source = load_public_macro_dataset(
            cache_dir=args.cache_dir,
            allow_network=not args.offline,
            fallback_seed=args.seed,
        )
        realized = list(ds.realized)
        expectations = list(ds.expectations)
        policy_rates = ds.policy_rates or None
        meta = dict(ds.metadata)
    else:
        ds = generate_synthetic_macro_dataset(seed=args.seed)
        realized = list(ds.realized)
        expectations = list(ds.expectations)
        policy_rates = ds.policy_rates
        data_source = "fixture"
        meta = dict(ds.metadata)

    aligned = align_expectations_with_realized(
        expectations=expectations,
        realized_observations=realized,
        realized_series_id=args.series_id,
        target_vintage="final",
        strict_no_lookahead=True,
    )
    if not aligned:
        raise ValueError("No aligned forecast records produced for the supplied inputs.")

    series_obs = sorted(
        (obs for obs in realized if obs.series_id == args.series_id),
        key=lambda o: (o.period, o.release_date, o.vintage_id),
    )
    realized_by_period = {obs.period: obs.yoy_pct for obs in series_obs}
    regime_series = classify_regime_series(
        realized_by_period=realized_by_period,
        policy_rate_by_period=policy_rates,
    )
    labeled = label_records_with_regimes(
        aligned,
        regime_series,
        transition_window_months=args.transition_window,
    )

    metrics = evaluate_records(labeled, n_bins=args.n_bins)
    payload: Dict[str, object] = {
        "project": "Ledger",
        "seed": args.seed,
        "data_source": data_source,
        "dataset": {**meta, "aligned_record_count": len(labeled)},
        "metrics": metrics,
    }

    if args.include_oos:
        try:
            payload["out_of_sample_comparison"] = evaluate_out_of_sample_baselines(
                labeled,
                min_history=args.min_history,
                rolling_window=args.rolling_window,
                n_bins=args.n_bins,
            )
        except ValueError:
            payload["out_of_sample_comparison"] = None

    payload["consistency_gate"] = verify_consistency(
        labeled, payload, n_bins=args.n_bins, raise_on_error=True
    )

    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
        overall = metrics["overall"]
        print(
            f"ledger-eval complete (data_source={data_source}, N={overall['count']}, "
            f"MAE={overall['mae']:.4f}, RMSE={overall['rmse']:.4f}, "
            f"Brier={overall['brier_score']:.4f}, Cov={overall['empirical_coverage']:.3f}) -> {args.output}"
        )
    else:
        print(serialized)
    return 0


def _verify_command(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    report = verify_artifact_parity(
        payload,
        summary_path=args.summary,
        paper_path=args.paper,
        raise_on_error=True,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ledger-eval",
        description="Project Ledger: Vintage-safe macro & inflation uncertainty-calibration CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Evaluate macro/inflation forecast calibration.")
    p_eval.add_argument("--source", choices=("fixture", "live"), default="fixture")
    p_eval.add_argument("--seed", type=int, default=20261127)
    p_eval.add_argument("--realized-csv", type=Path, default=None)
    p_eval.add_argument("--expectations-csv", type=Path, default=None)
    p_eval.add_argument("--series-id", type=str, default="CPIAUCSL")
    p_eval.add_argument("--cache-dir", type=Path, default=None)
    p_eval.add_argument("--offline", action="store_true")
    p_eval.add_argument("--transition-window", type=int, default=3)
    p_eval.add_argument("--n-bins", type=int, default=10)
    p_eval.add_argument("--include-oos", action="store_true")
    p_eval.add_argument("--min-history", type=int, default=12)
    p_eval.add_argument("--rolling-window", type=int, default=60)
    p_eval.add_argument("--output", type=Path, default=None)
    p_eval.set_defaults(func=_evaluate_command)

    p_ver = sub.add_parser(
        "verify", help="Verify metric parity across JSON metrics, markdown summary, and LaTeX paper."
    )
    p_ver.add_argument("--metrics", type=Path, required=True)
    p_ver.add_argument("--summary", type=Path, default=None)
    p_ver.add_argument("--paper", type=Path, default=None)
    p_ver.set_defaults(func=_verify_command)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
