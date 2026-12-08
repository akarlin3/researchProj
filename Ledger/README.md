# Project Ledger

Self-contained empirical macro and inflation uncertainty-calibration workspace inside `researchProj/Ledger/`.

Project Ledger evaluates point accuracy, probabilistic threshold calibration, prediction-interval coverage, and regime-conditional uncertainty calibration for market and survey inflation expectations (`1Y`, `3Y`, `5Y`, `10Y`) against realized inflation (`CPIAUCSL`, `PCEPI`) under strict vintage/revision discipline and zero look-ahead leakage.

## Architecture

Project Ledger provides a zero-dependency Python library and standalone CLI (`ledger-eval` / `python3 -m ledger.cli`) for vintage-safe inflation alignment, causal regime/transition tagging, proper scoring, and out-of-sample recalibration, paired with deterministic scripts, SVG plots, serialized metrics, and unit tests.

```text
Ledger/
├── .gitignore                 # Ignores raw downloaded CSVs under data/raw/
├── pyproject.toml             # Standalone package metadata & ledger-eval CLI entrypoint
├── README.md
├── ledger/                    # Reusable library & CLI
│   ├── __init__.py            # Package exports
│   ├── cli.py                 # Standalone CLI (evaluate / verify)
│   ├── data.py                # FRED/ALFRED fetchers, vintage-safe alignment, synthetic fixture
│   ├── regimes.py             # Causal macro regime definitions and stratified / purged split utilities
│   └── scoring.py             # MAE/RMSE, Brier/log loss, coverage/Winkler, ECE, OOS baselines, consistency gate
├── scripts/
│   ├── fetch_inflation_data.py # Fetch/cache public FRED/ALFRED CSVs into data/raw/
│   ├── make_figures.py        # Generate deterministic SVG summary figures from ledger_metrics.json
│   └── run_baseline.py        # Deterministic pipeline (--source fixture|live, seed=20261127)
├── figures/
│   ├── fig1_regime_error_coverage.svg
│   ├── fig2_horizon_threshold_calibration.svg
│   ├── fig3_transition_stress_and_calibration.svg
│   └── fig4_oos_baseline_comparison.svg
├── results/
│   ├── ledger_metrics.json
│   └── ledger_summary.md      # Programmatically rendered empirical summary traced to ledger_metrics.json
└── tests/
    └── test_ledger.py         # Unit & property tests (regimes, alignment, proper scoring, zero look-ahead)
```

## Key Design Guarantees

1. **Vintage & Revision Awareness (`ledger/data.py`)**:
   - Every realized inflation print (`RealizedInflationPoint`) carries a monthly reference `period` (`YYYY-MM`), `release_date`, and `vintage_id` (`initial`, `revised`, `public_fred`, etc.).
   - Explicit causal guard `assert_no_lookahead(forecast_date, vintage_or_realized_date)` enforces `vintage_or_realized_date <= forecast_date`, and conditioning features attached to an `ExpectationPoint` (at `as_of_date`) are strictly filtered by `release_date <= as_of_date`.
   - Multi-horizon targets (`1Y`, `3Y`, `5Y`, `10Y` — covering market breakevens across `1Y`/`5Y`/`10Y` and survey expectations across `1Y`/`3Y`/`5Y`) are deterministically aligned to forward windows `[origin_period + 1m, ..., origin_period + 12*H m]`, rejecting any forecast with `as_of_date >= target_end_release_date`.
   - Supports fetching and caching public FRED/ALFRED CSV endpoints (`CPIAUCSL`, `CPILFESL`, `PCEPI`, `PCEPILFE`, `T5YIE`, `T10YIE`, `T5YIFR`, `MICH`, `EXPINF1YR`, `EXPINF5YR`, `EXPINF10YR`, `FEDFUNDS`) and local NY Fed `SCE3YR` CSVs into git-ignored `Ledger/data/raw/`, with automatic offline fallback to the deterministic synthetic fixture.

2. **Causal Macro Regimes & Purged Splits (`ledger/regimes.py`)**:
   - Explicit `MacroRegime` taxonomy: `anchored_low`, `surge`, `disinflation`, and `policy_pivot`, plus strictly causal `is_regime_transition` tagging.
   - Strictly causal classification at period `t` using only trailing realized inflation and policy-rate history (`<= t`).
   - Provides `stratified_regime_split`, `leave_one_regime_out_splits`, and `rolling_origin_regime_splits(..., purge_horizon=True)` which purges training records whose realized targets were not yet released before the earliest test `as_of_date`.

3. **Proper Scoring, Out-of-Sample Baselines & Consistency Gate (`ledger/scoring.py`)**:
   - Point forecast accuracy: `mae`, `rmse`, `bias`.
   - Binary threshold proper scoring: `brier_score`, `log_loss`, and Murphy `brier_decomposition` (`reliability`, `resolution`, `uncertainty`).
   - Interval calibration: `interval_coverage` (empirical coverage vs. nominal level, coverage gap, mean width, and proper Winkler interval score).
   - Strictly out-of-sample 3-way baseline evaluation (`evaluate_out_of_sample_baselines`) comparing unadjusted expectations, causal regime-aware conformal/logit recalibration, and a causal rolling historical benchmark, gated by `verify_consistency()` (7/7 checks) and `verify_artifact_parity()`.

## Quickstart

Run the verification suite, baseline pipeline, SVG figure generator, and CLI from `Ledger/`:

```bash
PYTHONPATH=. pytest -q
python3 scripts/run_baseline.py                     # deterministic fixture (seed = 20261127) -> metrics + summary
python3 scripts/make_figures.py                     # generate figures/*.svg from ledger_metrics.json
PYTHONPATH=. python3 -m ledger.cli evaluate --source fixture --include-oos
python3 scripts/fetch_inflation_data.py             # optional: cache public FRED CSVs in data/raw/
python3 scripts/run_baseline.py --source live       # live/cached public series with automatic fixture fallback
```

The baseline pipeline defaults to `--source fixture` (`seed = 20261127`) for offline unit tests and supports `--source live` for real historical public FRED, NY Fed SCE, and Philadelphia Fed SPF series (`1978-01` through `2024-09`), logging `data_source = "live"`, running `verify_consistency()` across all partitions and OOS baselines, writing `Ledger/results/ledger_metrics.json`, and rendering `Ledger/results/ledger_summary.md`. All runtime modules use only the Python 3 standard library.

## Live Historical Summary (`data_source = live`, `1978-01` -- `2024-09`)

### Strictly Out-of-Sample 3-Way Baseline Comparison (`N_oos = 3,309`)

| Baseline | Count | MAE | RMSE | Brier | Log Loss | Coverage (80% nom.) | Winkler | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unadjusted Expectations | 3,309 | 0.9618 | 1.3698 | 0.2259 | 0.7054 | 0.7232 | 5.0367 | 0.1964 |
| Causal Regime-Aware Calibrated | 3,309 | 1.0072 | 1.4522 | 0.2286 | 0.7334 | 0.7510 | 5.3869 | 0.1677 |
| Causal Rolling Historical | 3,309 | 1.2705 | 1.8191 | 0.2958 | 1.2270 | 0.2847 | 8.3520 | 0.2832 |

### Full-Sample Regime & Transition Breakdown (`N = 3,590`)

| Slice | Count | MAE | RMSE | Brier | Log Loss | Coverage (80% nom.) | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `steady_regime` | 2,228 | 0.9788 | 1.3651 | 0.2278 | 0.6929 | 0.6921 | 0.2003 |
| `regime_transition` | 1,362 | 1.0531 | 1.4996 | 0.2049 | 0.6742 | 0.6924 | 0.1730 |
| `anchored_low` | 1,931 | 0.9088 | 1.2646 | 0.2273 | 0.6695 | 0.7136 | 0.2235 |
| `disinflation` | 652 | 1.0330 | 1.3811 | 0.1940 | 0.6626 | 0.7009 | 0.1385 |
| `policy_pivot` | 580 | 0.9294 | 1.2906 | 0.2578 | 0.8025 | 0.6879 | 0.2246 |
| `surge` | 427 | 1.5167 | 2.1189 | 0.1679 | 0.6363 | 0.5878 | 0.0975 |

See `Ledger/results/ledger_summary.md` for the full programmatically traced tables across horizons (`1Y`, `3Y`, `5Y`, `10Y`), channels (`market`, `survey`, `threshold`), multi-threshold Murphy decomposition (`>2.0%`, `>3.0%`, `>4.0%`), and historical macroeconomic episodes.


