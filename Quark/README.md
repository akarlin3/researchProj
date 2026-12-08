# Project Quark

**Jet Tagging & Calorimetry Conformal Uncertainty Quantification Under Generator Shift**

## Overview

Project Quark benchmarks split-conformal and importance-weighted conformal uncertainty quantification (UQ) for collider jet energy calorimetry and boosted jet tagging under Monte Carlo parton-shower/hadronization generator shift (`Pythia`-like nominal vs. `Herwig`-like shifted regimes), paired with label-free covariate shift monitoring.

## Architecture

- `quark/calibration.py`: Synthetic/public-schema jet & calorimetry generator (`pT`, jet mass `mJ`, `tau21`, EM energy fraction `f_EM`, constituent multiplicity `n_const`), split conformal energy intervals (marginal & `pT`-binned conditional coverage, interval width), weighted conformal recalibration, and conformal jet-tagging prediction sets.
- `quark/shift_monitor.py`: Label-free covariate shift diagnostics (Population Stability Index, two-sample Kolmogorov–Smirnov statistic, 1D Wasserstein distance, and shift-alert gating).
- `scripts/run_quark.py`: Deterministic benchmark runner (`seed = 20261127`) writing `results/quark_metrics.json` and `results/quark_summary.md`.
- `tests/test_quark.py`: Unit and property tests covering finite-sample coverage, shift degradation, weighted recalibration, and label-free monitors.

## Reproducibility (`seed = 20261127`)

```bash
pytest Quark/tests/
python3 Quark/scripts/run_quark.py
```
