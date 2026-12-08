# Project Monsoon — Multi-Basin Hydrological Regime, Tail Calibration & Diagnostics Summary

- **Source**: `live_cache_panel_4basins` (`basins = 4`, `seed = 20261127`)
- **Aligned Forecast-Realization Pairs**: `3264` (`OOS = 2980`, horizons `[1, 3, 6, 12]` months)
- **Nominal Prediction Interval**: `80%` | **Extreme-Tail Threshold**: `z >= 1.35` | **Consistency Gate**: `PASSED`
- **Full-Panel Unadjusted Baseline**: `80%` empirical coverage `49.39%`, tail Brier `0.1231`, `n_eff = 1.22/20`

## 0. Multi-Basin Hydroclimatic Panel Overview (`240` Months / Basin)

| Basin ID | Archetype | Months | Storage E-Fold (`M`) | Trans. Share | Max Whiplash | EWS Hit / FA | Jac. Cond | Drought Alias | Bound. Rail | `n_eff` | 80% Cov (Raw -> TailCal) | Tail Brier (Raw -> TailCal) | Tail LogLoss (Raw -> TailCal) | Tail ECE (Raw -> TailCal) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `USGS-03460000` | `humid_appalachian_pluvial` | 240 | 1.17 | 82.1% | 4.84 | 24.9% / 7.8% | 7.74 | 2.515 | 0.0% | 1.28 | 50.6% -> 84.6% | 0.1748 -> 0.1570 | 0.7746 -> 0.4972 | 0.1429 -> 0.0435 |
| `USGS-06191500` | `continental_snowmelt` | 240 | 2.70 | 70.4% | 4.86 | 12.2% / 50.0% | 9.15 | 1.535 | 46.8% | 1.34 | 55.3% -> 84.7% | 0.0906 -> 0.0905 | 0.4079 -> 0.3347 | 0.0778 -> 0.0728 |
| `USGS-09498500` | `arid_monsoon_flashy` | 240 | 2.30 | 87.5% | 4.99 | 27.7% / 9.7% | 9.44 | 1.825 | 61.3% | 1.25 | 45.5% -> 82.6% | 0.0988 -> 0.0892 | 0.4592 -> 0.3320 | 0.0883 -> 0.0425 |
| `USGS-11266500` | `sierra_ar_whiplash` | 240 | 4.01 | 81.7% | 5.68 | 20.4% / 17.0% | 4.00 | 2.074 | 7.2% | 1.23 | 45.9% -> 82.3% | 0.1363 -> 0.1259 | 0.6104 -> 0.4344 | 0.1066 -> 0.0444 |

## 1. Cross-Scale Modeling & Subsurface Storage-Memory Decay

| Hydrological Scale / Variable | Lag-1 Autocorr | Lag-3 Autocorr | E-Folding Memory (Months) | Key Coupling / Attenuation Diagnostic |
| --- | ---: | ---: | ---: | --- |
| Fine-Scale Precipitation (`precip_mm`) | 0.2901 | -0.0993 | 0.84 | Mean daily flashiness = `2.18x` (`max = 18.24x`) |
| Subsurface Storage (`soil_storage_mm`) | 0.6358 | 0.0515 | 2.55 | High-freq variance attenuation = `0.4998` (`2.97x` memory gain) |
| Basin Streamflow (`runoff_anomaly_z`) | 0.6461 | 0.3249 | 2.57 | `corr(P, Q) = 0.227`, `corr(S, Q) = 0.355` |
| Basin Drought Index (`climate_index`) | 0.9377 | — | 16.30 | `corr(S, drought_idx) = 0.430` |

## 2. Non-Equilibrium Regimes, 3-Month Transition Windows & Early-Warning Audit

- **3-Month Transition Window Share**: `772/960` basin-months (`80.42%`), max whiplash index `5.677`
- **Self-Healing Transient Excursions vs. True Shifts**: `85/568` weather blips (`14.96%`) self-healed via storage buffering without regime tipping.
- **Early-Warning Discrimination**: pre-transition mean AR(1) = `0.4025` (var `1.1605`) vs. self-healing transient AR(1) = `0.4727` (var `1.5006`); EWS hit rate `21.72%`, false-alarm rate `19.00%`.

| Causal Origin Regime | Months | OOS Pairs | Point RMSE | Unadj. 80% Cov | Tail-Cal 80% Cov | Tail Base Rate | Unadj. Tail Brier -> Tail-Cal Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `drought_dry` | 258 | 721 | 1.2126 | 48.96% | 81.55% | 11.93% | 0.1150 -> 0.1092 |
| `normal_baseline` | 465 | 1508 | 1.1170 | 48.54% | 83.62% | 11.80% | 0.1103 -> 0.1027 |
| `wet_surge` | 97 | 319 | 1.2004 | 48.90% | 85.27% | 24.14% | 0.2109 -> 0.1849 |
| `whiplash_transition` | 140 | 432 | 1.1364 | 53.01% | 85.19% | 14.35% | 0.1300 -> 0.1203 |

## 3. Identifiability, Storage-vs.-Recession Aliasing & Boundary-Railing Rates

- **Full-Trajectory Conditioning**: Jacobian condition number `3.018`, effective rank `3.684/4`, Brun collinearity index `1.649` (`well_identified`).
- **Drought-to-Wet Aliasing Amplification**: `1.930x` stronger directional storage-vs.-recession aliasing in `drought_dry` than in `wet_surge`.
- **Rolling Causal Bounded-NLLS Boundary Railing (`18M` windows)**: overall any-parameter railing `28.83%` (`s_max_mm`: `19.59%`, `k_recession`: `0.00%`, `beta_nonlinear`: `16.44%`, `eta_evap`: `0.00%`).

| Slice / Regime | Jacobian Cond. | Effective Rank | Collinearity Index | Storage-Recession Cosine | Aliasing Ratio | Boundary-Railing Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall` | 3.018 | 3.684 | 1.649 | 0.0857 | 1.0897 | 28.83% |
| `drought_dry` | 5.488 | 3.355 | 2.252 | 0.6067 | 2.0211 | 32.28% |
| `normal_baseline` | 4.508 | 3.528 | 2.326 | 0.2146 | 1.2436 | 28.71% |
| `wet_surge` | 5.655 | 3.470 | 3.143 | 0.0463 | 1.0474 | 22.92% |
| `whiplash_transition` | 5.822 | 3.269 | 2.217 | 0.1389 | 1.1500 | 26.67% |

## 4. Epistemic Reliability: Multi-Member & Multi-Source Independence (`n_eff`)

| Slice | Count | Member Err. Corr | Effective Ensemble `n_eff` (`/20`) | Multi-Source Err. Corr | Source `n_eff` (`/3`) | Spread-Skill Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall` | 3264 | 0.8099 | 1.22 | 0.8859 | 1.08 | 0.482 |
| `steady_regime` | 616 | 0.7969 | 1.24 | 0.8958 | 1.07 | 0.498 |
| `transition_window` | 2648 | 0.8123 | 1.22 | 0.8845 | 1.08 | 0.479 |
| `regime:drought_dry` | 848 | 0.8371 | 1.18 | 0.9115 | 1.06 | 0.447 |
| `regime:normal_baseline` | 1612 | 0.8165 | 1.21 | 0.9019 | 1.07 | 0.471 |
| `regime:wet_surge` | 336 | 0.7872 | 1.25 | 0.8809 | 1.09 | 0.536 |
| `regime:whiplash_transition` | 468 | 0.7942 | 1.24 | 0.8786 | 1.09 | 0.556 |

## 5. Interval (`80%`) & Dedicated Extreme-Tail (`z >= 1.35`) Calibration Under Delayed Feedback

### 5A. Out-of-Sample 4-Way Calibration Benchmark (`OOS N = 2980`)

| Strategy | MAE | RMSE | 80% Coverage | Interval Width | Winkler Score | Tail Brier | Log Loss | Signed Prob Bias | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unadjusted_ensemble` | 0.8867 | 1.1526 | 49.33% | 1.472 | 4.993 | 0.1251 | 0.5630 | -0.0790 | 0.0982 |
| `causal_pooled_conformal` | 0.8867 | 1.1526 | 82.01% | 3.334 | 4.403 | 0.1309 | 0.4536 | +0.0444 | 0.0963 |
| `causal_regime_aware` | 0.8867 | 1.1526 | 85.77% | 3.820 | 4.662 | 0.1289 | 0.4446 | +0.0463 | 0.0947 |
| `causal_tail_calibrated` | 0.8867 | 1.1526 | 83.52% | 3.536 | 4.498 | 0.1156 | 0.3996 | +0.0079 | 0.0455 |

### 5B. Horizon & Lag-Bucket Breakdown (`unadjusted_ensemble` vs. `causal_tail_calibrated`)

| Horizon / Lag Bucket | MAE | RMSE | Raw -> Tail-Cal 80% Cov | Raw -> Tail-Cal Brier | Raw -> Tail-Cal Log Loss | Raw -> Tail-Cal Signed Bias | Raw -> Tail-Cal ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`short_1m_3m`** | 0.7836 | 1.0424 | 47.16% -> 84.10% | 0.1211 -> 0.1108 | 0.5455 -> 0.3808 | -0.0954 -> +0.0006 | 0.1004 -> 0.0291 |
| **`multi_season_6m_12m`** | 0.9934 | 1.2566 | 51.57% -> 82.92% | 0.1292 -> 0.1207 | 0.5812 -> 0.4191 | -0.0621 -> +0.0154 | 0.1053 -> 0.0627 |
| `1M` | 0.6949 | 0.9463 | 52.11% -> 84.21% | 0.1172 -> 0.1012 | 0.4963 -> 0.3430 | -0.0892 -> -0.0025 | 0.1021 -> 0.0278 |
| `3M` | 0.8727 | 1.1309 | 42.20% -> 83.99% | 0.1250 -> 0.1204 | 0.5948 -> 0.4187 | -0.1016 -> +0.0038 | 0.1071 -> 0.0485 |
| `6M` | 0.9664 | 1.2221 | 45.30% -> 81.72% | 0.1291 -> 0.1212 | 0.6125 -> 0.4207 | -0.0922 -> +0.0117 | 0.1079 -> 0.0541 |
| `12M` | 1.0213 | 1.2914 | 58.06% -> 84.17% | 0.1293 -> 0.1201 | 0.5488 -> 0.4173 | -0.0310 -> +0.0193 | 0.1066 -> 0.0722 |
