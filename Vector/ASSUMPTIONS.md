# ASSUMPTIONS.md — Vector

## 1. Scope
- **Study Subject:** *Decision-Making Under Reporting Lag: Asymmetric Tail Risk and Regime-Aware Conformal Calibration in Outbreak Forecasting*

## 2. Core Research Question Alignment
`Vector` connects asymmetric decision-value (`Ledger`) and sequential conformal adaptation frameworks to infectious-disease outbreak response. Right-truncated surveillance reporting delays bias preliminary real-time counts downward precisely when `R_t` jumps above unity, causing lag-naive forecasts and static pre-surge conformal bands to delay hospital-surge triggers under asymmetric overflow risk.

## 3. Clean-Room & IP Boundary
- **Synthetic Core & Cached Public Benchmark:** Generated deterministically via `numpy.random.default_rng(np.random.PCG64(42))` using discrete-time stochastic SEIR compartments and multinomial Gamma reporting triangles, validated against the cached CMU Delphi Epidata FluView vintage dataset (`data/cache/delphi_fluview_vintages.csv`).
- **Zero External/Private Data:** No line-list clinical surveillance records, patient EHRs, or restricted public-health feeds are accessed.
- **Self-Contained Reproduction:** `bash reproduce.sh` regenerates SHA-256-locked `results/cp1_summary.json`, `results/cp2_sweep.json`, and `results/empirical_summary.json` and executes `pytest -q`.

## 4. Pre-Registered Falsification / Refutation Conditions (R1–R3)
- **R1 (Right-Truncation Surge Collapse):** Preliminary real-time counts during the surge window must capture `< 0.45` of true contemporaneous infections, collapsing lag-naive 90% upper-band surge coverage below `0.25`.
- **R2 (Regime-Aware ACI Coverage Restoration):** Combining Horvitz–Thompson delay nowcasting with regime-aware Adaptive Conformal Inference (ACI) must achieve surge coverage `>= 0.84` and exceed static pre-surge split-conformal coverage by `> 0.08`.
- **R3 (Asymmetric Regret & Delay Reduction):** Under asymmetric hospital overflow vs. false mobilization costs (`8.5 : 1.0`), nowcast + regime-aware ACI must cut expected decision regret by `> 50%` and trigger surge mobilization `> 1.5 days` earlier than lag-naive bands.
