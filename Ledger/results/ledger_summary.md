# Project Ledger: Empirical Calibration Summary

All values below are generated programmatically from `Ledger/results/ledger_metrics.json`.

## 1. Run Configuration & Consistency Gate

- **Data source mode**: `live` (requested: `live`)
- **Deterministic seed**: `20261127`
- **Aligned evaluation records**: `3590` (strict OOS subset: `3309` with `min_history=12`, `rolling_window=60`)
- **Consistency gate**: `passed=True` (7/7 checks passed)

## 2. Full-Sample Metrics by Expectation Slice, Regime, and Horizon

### Expectation Slices (`market` vs. `survey` vs. Overall)

| Slice | Count | MAE | RMSE | Brier | Log Loss | Coverage (80% nom.) | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `market` | 2451 | 0.9122 | 1.2889 | 0.2222 | 0.7172 | 0.7054 | 0.2133 |
| `survey` | 1139 | 1.2110 | 1.6611 | 0.2125 | 0.6183 | 0.6637 | 0.1396 |
| **Overall** | 3590 | 1.0070 | 1.4176 | 0.2191 | 0.6858 | 0.6922 | 0.1899 |

### Macroeconomic Regimes & Transition Stress

| Slice | Count | MAE | RMSE | Brier | Log Loss | Coverage (80% nom.) | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anchored_low` | 1931 | 0.9088 | 1.2646 | 0.2273 | 0.6998 | 0.7136 | 0.2235 |
| `disinflation` | 652 | 1.0330 | 1.3811 | 0.1940 | 0.6396 | 0.7009 | 0.1385 |
| `policy_pivot` | 580 | 0.9294 | 1.2906 | 0.2578 | 0.7990 | 0.6879 | 0.2246 |
| `surge` | 427 | 1.5167 | 2.1189 | 0.1679 | 0.5394 | 0.5878 | 0.0975 |
| `steady_regime` | 2228 | 0.9788 | 1.3651 | 0.2278 | 0.6895 | 0.6921 | 0.2003 |
| `regime_transition` | 1362 | 1.0531 | 1.4996 | 0.2049 | 0.6798 | 0.6924 | 0.1730 |

### Forecast Horizons (`1Y`, `3Y`, `5Y`, `10Y`)

| Horizon | Count | MAE | RMSE | Brier | Log Loss | Coverage (80% nom.) | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1Y` | 1383 | 1.2366 | 1.7334 | 0.2112 | 0.6345 | 0.6681 | 0.1189 |
| `3Y` | 601 | 1.0644 | 1.4525 | 0.2506 | 0.7700 | 0.7022 | 0.2374 |
| `5Y` | 952 | 0.8913 | 1.2112 | 0.2451 | 0.8116 | 0.6880 | 0.2878 |
| `10Y` | 654 | 0.6372 | 0.7768 | 0.1692 | 0.5338 | 0.7401 | 0.2577 |

## 3. Strictly Out-of-Sample 3-Way Baseline Comparison (`N_oos = 3309`)

| Baseline | Count | MAE | RMSE | Brier | Log Loss | Coverage (80% nom.) | Winkler | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unadjusted Expectations | 3309 | 0.9618 | 1.3698 | 0.2259 | 0.7054 | 0.7232 | 5.0367 | 0.1964 |
| Causal Regime-Aware Calibrated | 3309 | 1.0072 | 1.4522 | 0.2286 | 0.7334 | 0.7510 | 5.3869 | 0.1677 |
| Causal Rolling Historical | 3309 | 1.2705 | 1.8191 | 0.2958 | 1.2270 | 0.2847 | 8.3520 | 0.2832 |

### Out-of-Sample Transition vs. Steady Window Coverage & Brier

| Baseline | Steady Coverage | Transition Coverage | Steady Brier | Transition Brier |
| :--- | ---: | ---: | ---: | ---: |
| Unadjusted Expectations | 0.7206 | 0.7275 | 0.2375 | 0.2065 |
| Causal Regime-Aware Calibrated | 0.7447 | 0.7616 | 0.2417 | 0.2065 |
| Causal Rolling Historical | 0.2750 | 0.3009 | 0.3107 | 0.2706 |

### Horizon-Stratified Out-of-Sample Breakdown (`1Y`, `3Y`, `5Y`, `10Y`)

| Horizon | Baseline | Count | MAE | Coverage | Brier | Winkler |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `1Y` | Unadjusted | 1359 | 1.1841 | 0.6799 | 0.2149 | 6.1631 |
| `1Y` | Causal Regime-Aware | 1359 | 1.2597 | 0.7734 | 0.2191 | 6.1983 |
| `1Y` | Causal Historical | 1359 | 1.7122 | 0.3974 | 0.2637 | 9.7654 |
| `3Y` | Unadjusted | 553 | 0.9825 | 0.7541 | 0.2633 | 5.2358 |
| `3Y` | Causal Regime-Aware | 553 | 1.0611 | 0.7089 | 0.2688 | 5.9908 |
| `3Y` | Causal Historical | 553 | 1.1306 | 0.3363 | 0.3435 | 7.5405 |
| `5Y` | Unadjusted | 880 | 0.8561 | 0.7057 | 0.2641 | 4.7422 |
| `5Y` | Causal Regime-Aware | 880 | 0.8818 | 0.7159 | 0.2717 | 5.3103 |
| `5Y` | Causal Historical | 880 | 1.0174 | 0.2023 | 0.3211 | 8.2808 |
| `10Y` | Unadjusted | 517 | 0.5355 | 0.8337 | 0.1500 | 2.3637 |
| `10Y` | Causal Regime-Aware | 517 | 0.4991 | 0.7969 | 0.1371 | 2.7387 |
| `10Y` | Causal Historical | 517 | 0.6900 | 0.0735 | 0.2859 | 5.6256 |

## 4. Multi-Threshold Calibration & Murphy Decomposition (`>2.0%`, `>3.0%`, `>4.0%`)

| Threshold | Base Rate | Brier | Reliability | Resolution | Uncertainty | BSS | Log Loss | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `>2.0%` | 0.7248 | 0.1948 | 0.0185 | 0.0225 | 0.1995 | +0.0233 | 0.5755 | 0.0960 |
| `>3.0%` | 0.3407 | 0.2191 | 0.0432 | 0.0489 | 0.2246 | +0.0244 | 0.6858 | 0.1899 |
| `>4.0%` | 0.1521 | 0.1499 | 0.0328 | 0.0126 | 0.1290 | -0.1625 | 0.6084 | 0.1073 |

## 5. Historical Macroeconomic Episodes

| Episode | Count | MAE | RMSE | Bias | Coverage | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `volcker_1978_1984` | 242 | 1.8521 | 2.1856 | +0.7530 | 0.3512 | 0.0758 |
| `great_moderation_1985_2007` | 1727 | 0.6975 | 0.8842 | +0.1798 | 0.7933 | 0.2398 |
| `gfc_2008_2010` | 324 | 0.9152 | 1.4543 | +0.2588 | 0.8488 | 0.1047 |
| `low_inflation_2011_2019` | 1011 | 1.0103 | 1.2898 | -0.0033 | 0.6222 | 0.2089 |
| `pandemic_surge_2020_2022` | 216 | 2.7932 | 3.2653 | -2.3850 | 0.2685 | 0.4255 |
| `surge_2021_2022` | 122 | 2.5429 | 3.2043 | -1.8983 | 0.4016 | 0.2544 |
| `disinflation_2023_2024` | 70 | 0.5868 | 0.7428 | +0.2767 | 0.9714 | 0.2461 |

## 6. Generated Figures

- `Ledger/figures/fig1_regime_error_coverage.svg`
- `Ledger/figures/fig2_horizon_threshold_calibration.svg`
- `Ledger/figures/fig3_transition_stress_and_calibration.svg`
- `Ledger/figures/fig4_oos_baseline_comparison.svg`
