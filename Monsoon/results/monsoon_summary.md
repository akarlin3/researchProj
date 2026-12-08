# Project Monsoon — Multi-Basin Hydrological Regime, Tail Calibration & Diagnostics Summary

- **Source**: `fixture` (`basins = 1`, `seed = 20261127`)
- **Aligned Forecast-Realization Pairs**: `816` (`OOS = 745`, horizons `[1, 3, 6, 12]` months)
- **Nominal Prediction Interval**: `80%` | **Extreme-Tail Threshold**: `z >= 1.35` | **Consistency Gate**: `PASSED`
- **Full-Panel Unadjusted Baseline**: `80%` empirical coverage `68.63%`, tail Brier `0.0367`, `n_eff = 1.60/20`

## 1. Cross-Scale Modeling & Subsurface Storage-Memory Decay

| Hydrological Scale / Variable | Lag-1 Autocorr | Lag-3 Autocorr | E-Folding Memory (Months) | Key Coupling / Attenuation Diagnostic |
| --- | ---: | ---: | ---: | --- |
| Fine-Scale Precipitation (`precip_mm`) | 0.4397 | 0.1382 | 1.22 | Mean daily flashiness = `2.40x` (`max = 6.99x`) |
| Subsurface Storage (`soil_storage_mm`) | 0.6777 | 0.1386 | 2.57 | High-freq variance attenuation = `0.5753` (`2.11x` memory gain) |
| Basin Streamflow (`runoff_anomaly_z`) | 0.8193 | 0.2438 | 5.02 | `corr(P, Q) = 0.746`, `corr(S, Q) = 0.829` |
| Basin Drought Index (`climate_index`) | 0.9235 | — | 12.56 | `corr(S, drought_idx) = 0.479` |

## 2. Non-Equilibrium Regimes, 3-Month Transition Windows & Early-Warning Audit

- **3-Month Transition Window Share**: `176/240` basin-months (`73.33%`), max whiplash index `5.155`
- **Self-Healing Transient Excursions vs. True Shifts**: `20/110` weather blips (`18.18%`) self-healed via storage buffering without regime tipping.
- **Early-Warning Discrimination**: pre-transition mean AR(1) = `0.6657` (var `0.6695`) vs. self-healing transient AR(1) = `0.6069` (var `0.7539`); EWS hit rate `22.62%`, false-alarm rate `24.00%`.

| Causal Origin Regime | Months | OOS Pairs | Point RMSE | Unadj. 80% Cov | Tail-Cal 80% Cov | Tail Base Rate | Unadj. Tail Brier -> Tail-Cal Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `drought_dry` | 67 | 195 | 0.6749 | 71.79% | 85.13% | 1.54% | 0.0142 -> 0.0135 |
| `normal_baseline` | 125 | 399 | 0.7235 | 69.42% | 82.71% | 6.02% | 0.0384 -> 0.0417 |
| `wet_surge` | 22 | 76 | 0.8300 | 60.53% | 84.21% | 11.84% | 0.0506 -> 0.0403 |
| `whiplash_transition` | 26 | 75 | 0.8662 | 64.00% | 82.67% | 16.00% | 0.0828 -> 0.0705 |

## 3. Identifiability, Storage-vs.-Recession Aliasing & Boundary-Railing Rates

- **Full-Trajectory Conditioning**: Jacobian condition number `5.044`, effective rank `3.480/4`, Brun collinearity index `2.466` (`well_identified`).
- **Drought-to-Wet Aliasing Amplification**: `1.290x` stronger directional storage-vs.-recession aliasing in `drought_dry` than in `wet_surge`.
- **Rolling Causal Bounded-NLLS Boundary Railing (`18M` windows)**: overall any-parameter railing `0.90%` (`s_max_mm`: `0.90%`, `k_recession`: `0.00%`, `beta_nonlinear`: `0.90%`, `eta_evap`: `0.00%`).

| Slice / Regime | Jacobian Cond. | Effective Rank | Collinearity Index | Storage-Recession Cosine | Aliasing Ratio | Boundary-Railing Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall` | 5.044 | 3.480 | 2.466 | 0.0147 | 1.0148 | 0.90% |
| `drought_dry` | 12.285 | 2.979 | 5.326 | 0.5715 | 1.9152 | 0.00% |
| `normal_baseline` | 4.613 | 3.524 | 2.404 | 0.2113 | 1.2393 | 0.00% |
| `wet_surge` | 11.953 | 3.131 | 6.015 | 0.3758 | 1.4846 | 0.00% |
| `whiplash_transition` | 8.702 | 2.847 | 3.043 | 0.4851 | 1.6984 | 7.14% |

## 4. Epistemic Reliability: Multi-Member & Multi-Source Independence (`n_eff`)

| Slice | Count | Member Err. Corr | Effective Ensemble `n_eff` (`/20`) | Multi-Source Err. Corr | Source `n_eff` (`/3`) | Spread-Skill Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall` | 816 | 0.6035 | 1.60 | 0.8525 | 1.11 | 0.788 |
| `steady_regime` | 228 | 0.5905 | 1.64 | 0.8497 | 1.11 | 0.812 |
| `transition_window` | 588 | 0.6090 | 1.59 | 0.8543 | 1.11 | 0.780 |
| `regime:drought_dry` | 228 | 0.5504 | 1.75 | 0.8365 | 1.12 | 0.875 |
| `regime:normal_baseline` | 424 | 0.5936 | 1.63 | 0.8546 | 1.11 | 0.799 |
| `regime:wet_surge` | 84 | 0.5942 | 1.63 | 0.8551 | 1.11 | 0.702 |
| `regime:whiplash_transition` | 80 | 0.6738 | 1.45 | 0.8940 | 1.08 | 0.679 |

## 5. Interval (`80%`) & Dedicated Extreme-Tail (`z >= 1.35`) Calibration Under Delayed Feedback

### 5A. Out-of-Sample 4-Way Calibration Benchmark (`OOS N = 745`)

| Strategy | MAE | RMSE | 80% Coverage | Interval Width | Winkler Score | Tail Brier | Log Loss | Signed Prob Bias | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unadjusted_ensemble` | 0.5388 | 0.7385 | 68.59% | 1.381 | 2.592 | 0.0378 | 0.1425 | +0.0163 | 0.0234 |
| `causal_pooled_conformal` | 0.5388 | 0.7385 | 81.61% | 1.986 | 2.574 | 0.0397 | 0.1425 | +0.0265 | 0.0311 |
| `causal_regime_aware` | 0.5388 | 0.7385 | 84.56% | 2.150 | 2.668 | 0.0400 | 0.1441 | +0.0267 | 0.0375 |
| `causal_tail_calibrated` | 0.5388 | 0.7385 | 83.49% | 2.055 | 2.619 | 0.0371 | 0.1361 | +0.0071 | 0.0158 |

### 5B. Horizon & Lag-Bucket Breakdown (`unadjusted_ensemble` vs. `causal_tail_calibrated`)

| Horizon / Lag Bucket | MAE | RMSE | Raw -> Tail-Cal 80% Cov | Raw -> Tail-Cal Brier | Raw -> Tail-Cal Log Loss | Raw -> Tail-Cal Signed Bias | Raw -> Tail-Cal ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`short_1m_3m`** | 0.3498 | 0.4432 | 70.71% -> 83.11% | 0.0137 -> 0.0155 | 0.0478 -> 0.0536 | +0.0064 -> -0.0012 | 0.0161 -> 0.0201 |
| **`multi_season_6m_12m`** | 0.7346 | 0.9522 | 66.39% -> 83.88% | 0.0627 -> 0.0594 | 0.2406 -> 0.2214 | +0.0266 -> +0.0158 | 0.0515 -> 0.0246 |
| `1M` | 0.2584 | 0.3281 | 78.42% -> 81.58% | 0.0077 -> 0.0082 | 0.0327 -> 0.0320 | +0.0116 -> +0.0041 | 0.0192 -> 0.0219 |
| `3M` | 0.4416 | 0.5346 | 62.96% -> 84.66% | 0.0197 -> 0.0229 | 0.0631 -> 0.0754 | +0.0012 -> -0.0066 | 0.0230 -> 0.0309 |
| `6M` | 0.6613 | 0.8400 | 61.29% -> 81.72% | 0.0416 -> 0.0486 | 0.1624 -> 0.1708 | -0.0066 -> +0.0053 | 0.0292 -> 0.0185 |
| `12M` | 0.8103 | 1.0556 | 71.67% -> 86.11% | 0.0846 -> 0.0707 | 0.3215 -> 0.2738 | +0.0610 -> +0.0267 | 0.0962 -> 0.0600 |

## 6. Multi-Basin USGS / NOAA Empirical Panel (`live_cache_panel_4basins`)

- **Pooled Empirical Panel**: `4` basins (`960` total basin-months, OOS `N = 2980`)
- **Pooled 80% Coverage & Extreme-Tail (`z >= 1.35`) Calibration**: unadjusted coverage `49.33%` -> `causal_tail_calibrated` `83.52%`; Brier `0.1251 -> 0.1156`, log-loss `0.5630 -> 0.3996`, signed bias `-0.0790 -> +0.0079`, ECE `0.0982 -> 0.0455`.

| Basin ID | Archetype | Months | Storage E-Fold (`M`) | Trans. Share | Max Whiplash | EWS Hit / FA | Jac. Cond | Drought Alias | Bound. Rail | `n_eff` | 80% Cov (Raw -> TailCal) | Tail Brier (Raw -> TailCal) | Tail LogLoss (Raw -> TailCal) | Tail ECE (Raw -> TailCal) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `USGS-03460000` | `humid_appalachian_pluvial` | 240 | 1.17 | 82.1% | 4.84 | 24.9% / 7.8% | 7.74 | 2.515 | 0.0% | 1.28 | 50.6% -> 84.6% | 0.1748 -> 0.1570 | 0.7746 -> 0.4972 | 0.1429 -> 0.0435 |
| `USGS-06191500` | `continental_snowmelt` | 240 | 2.70 | 70.4% | 4.86 | 12.2% / 50.0% | 9.15 | 1.535 | 46.8% | 1.34 | 55.3% -> 84.7% | 0.0906 -> 0.0905 | 0.4079 -> 0.3347 | 0.0778 -> 0.0728 |
| `USGS-09498500` | `arid_monsoon_flashy` | 240 | 2.30 | 87.5% | 4.99 | 27.7% / 9.7% | 9.44 | 1.825 | 61.3% | 1.25 | 45.5% -> 82.6% | 0.0988 -> 0.0892 | 0.4592 -> 0.3320 | 0.0883 -> 0.0425 |
| `USGS-11266500` | `sierra_ar_whiplash` | 240 | 4.01 | 81.7% | 5.68 | 20.4% / 17.0% | 4.00 | 2.074 | 7.2% | 1.23 | 45.9% -> 82.3% | 0.1363 -> 0.1259 | 0.6104 -> 0.4344 | 0.1066 -> 0.0444 |
