# Vector — Reporting-Lag Conformal Calibration & Surge-Decision Study

Reproducible outbreak simulation code (`PCG64`, `seed=42`), cached CMU Delphi Epidata FluView vintage dataset, serialized JSON results, and automated unit tests.

## Overview
`Vector` evaluates real-time hospital surge-intervention triggers under right-truncated reporting lags and abrupt $R_t$ regime transitions, uniting:
1. **Synthetic Stress Test:** Regularized two-anchor Horvitz–Thompson nowcasting paired with scale-normalized, regime-aware Adaptive Conformal Inference (ACI) and Bayes-optimal asymmetric quantile targeting across a 25-cell reporting-delay × tail-loss sweep (`seed=42`, `PCG64`).
2. **Real-World Vintage Benchmark:** Strictly causal, zero-look-ahead (`assert_no_lookahead`) replay of 10 years (9 scored influenza seasons, 2011/12–2019/20) of CDC ILINet reporting-lag vintages served by the CMU Delphi Epidata FluView archive (`nat`, `hhs2`, `hhs4`, `hhs6`, `hhs9`; lags 0/1/2/4/8 plus final), featuring stratified moving-block bootstrap 95% CIs ($B = 2{,}000$, `PCG64(42)`), paired Diebold–Mariano / Wilcoxon / block-permutation tests, uncertainty-abstention-gated ACI, and season/lag decompositions.

## Repository Layout
- `vector/outbreak_sim.py` — Deterministic (`seed=42`, `PCG64`) overdispersed stochastic SEIR generator with right-truncated Gamma reporting triangles.
- `vector/lag_decision.py` — Conformal prediction bands under reporting lag, asymmetric hospital-surge decision regret, and 5×5 sweep drivers.
- `vector/data_loader.py` — Checksum-verified loader for `data/cache/delphi_fluview_vintages.csv` + `data/cache/manifest.json`.
- `vector/empirical.py` — Causal FluView replay, moving-block bootstrap 95% CIs, DM-HAC / Wilcoxon / block-permutation tests, abstention-gated ACI, season & lag decompositions.
- `scripts/run_vector.py`, `scripts/run_cp2.py`, `scripts/run_empirical.py` — Deterministic SHA-256-locked artifact generators (`results/*.json` + `results/*.json.sha256`).
- `scripts/make_figures.py` — Optional plotting script driven from `results/*.json`.
- `ASSUMPTIONS.md`, `tests/test_vector.py`, `reproduce.sh`.

## One-Command Offline Reproduction
```bash
bash reproduce.sh
```
