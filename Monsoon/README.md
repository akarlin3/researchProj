# Project Monsoon

Self-contained geophysical and hydrological research workspace inside `researchProj/Monsoon/` investigating **multi-basin drought-to-flood regime transitions, subsurface parameter identifiability & boundary railing, multi-source ensemble reliability (`n_eff`), dedicated `z >= 1.35` extreme-tail & 80% interval calibration under delayed feedback, and structured five-theme diagnostic exports**.

## Multi-Basin USGS / NOAA Hydroclimatic Panel (`240` Months / Basin)

`--source live` queries 20 years (`2005-01` through `2024-12`) of USGS Water Data OGC daily streamflow (`00060`) paired with NOAA NCEI Climate-at-a-Glance statewide precipitation (`pcp`) and Palmer Hydrological Drought Index (`phdi`), cached under `Monsoon/data/cache/` with deterministic offline fallback:

| Basin ID | Gauge Name | Hydroclimatic Archetype | Storage E-Fold (`M`) | Bound. Rail | `n_eff` (`/20`) | 80% Cov (Raw -> TailCal) | Tail Brier (Raw -> TailCal) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `USGS-11266500` | Merced River at Happy Isles Bridge, CA | `sierra_ar_whiplash` | 4.01 | 7.2% | 1.23 | 45.9% -> 82.3% | 0.1363 -> 0.1259 |
| `USGS-06191500` | Yellowstone River at Corwin Springs, MT | `continental_snowmelt` | 2.70 | 46.8% | 1.34 | 55.3% -> 84.7% | 0.0906 -> 0.0905 |
| `USGS-09498500` | Salt River near Roosevelt, AZ | `arid_monsoon_flashy` | 2.30 | 61.3% | 1.25 | 45.5% -> 82.6% | 0.0988 -> 0.0892 |
| `USGS-03460000` | Cataloochee Creek near Cataloochee, NC | `humid_appalachian_pluvial` | 1.17 | 0.0% | 1.28 | 50.6% -> 84.6% | 0.1748 -> 0.1570 |

## Five Cross-Cutting Themes (`results/diagnostics_bridge.json`)

1. **Cross-Scale Coarse-Graining & Memory Attenuation (`monsoon/data.py`)**
   - Tracks `precip_mm` -> `soil_storage_mm` -> `runoff_anomaly_z` -> `climate_index` (`PHDI`), demonstrating `2.11x` (fixture) and `2.97x` (4-basin live panel) storage e-folding memory amplification alongside `0.575` / `0.500` high-frequency variance attenuation.
2. **Non-Equilibrium Tipping vs. Self-Healing Transients (`monsoon/regimes.py`, `monsoon/identifiability.py`)**
   - Classifies strictly causal regimes (`drought_dry`, `normal_baseline`, `wet_surge`, `whiplash_transition`) and 3-month transition windows, auditing rolling AR(1) and variance EWS alerts against self-healing weather excursions (`18.18%` fixture; `14.96%` 4-basin panel).
3. **Identifiability, Subsurface Aliasing & Boundary Railing (`monsoon/identifiability.py`)**
   - Quantifies Jacobian conditioning, Brun collinearity, `1.93x` empirical drought-to-wet amplification in storage-vs.-recession aliasing, and bounded Gauss–Newton NLLS boundary-railing rates (`61.3%` in arid/flashy `USGS-09498500` vs. `0.0%` in humid `USGS-03460000`).
4. **Epistemic Reliability & `n_eff` Collapse (`monsoon/scoring.py`)**
   - Evaluates 20-member ensembles across 3 model families (`dynamical_atmos`, `conceptual_bucket`, `statistical_analog`), diagnosing collapse to `n_eff = 1.60/20` (`source_n_eff = 1.11/3`) in fixture and `n_eff = 1.22/20` (`source_n_eff = 1.08/3`) across the 4-basin panel.
5. **Dedicated `z >= 1.35` Extreme-Tail & 80% Interval Calibration Under Delayed Feedback (`monsoon/scoring.py`)**
   - Benchmarks `unadjusted_ensemble`, `causal_pooled_conformal`, `causal_regime_aware`, and `causal_tail_calibrated` (strictly causal online proper-score aggregation over raw Gaussian, bias/scale-corrected Gaussian, and Bayesian-shrunk heteroskedastic EMOS with `realized_release_date <= as_of_date`).
   - Across the 4-basin panel (`OOS N = 2,980`), `causal_tail_calibrated` restores 80% interval coverage (`49.33% -> 83.52%`) while improving `z >= 1.35` tail Brier (`0.1251 -> 0.1156`), log-loss (`0.5630 -> 0.3996`), signed bias (`-0.0790 -> +0.0079`), and ECE (`0.0982 -> 0.0455`) across both `short_1m_3m` and `multi_season_6m_12m` lag buckets.

## Layout

```text
Monsoon/
├── README.md
├── data/cache/                  # Cached 4-basin USGS monthly CSVs & NOAA NCEI state JSONs
├── monsoon/
│   ├── __init__.py
│   ├── data.py                  # Schemas, 4-basin USGS/NOAA loaders, vintage guards, cross-scale metrics
│   ├── regimes.py               # Causal single- & multi-basin regime classifier and 3M transition flagger
│   ├── identifiability.py       # Jacobian conditioning, storage-recession aliasing, boundary railing, EWS audit
│   ├── scoring.py               # 80% interval & z>=1.35 tail calibrator, multi-source n_eff, verify_consistency()
│   └── diagnostics_bridge.py    # Exports Monsoon empirical themes (diagnostics_bridge.json)
├── results/
│   ├── monsoon_metrics.json       # Deterministic synthetic benchmark (seed = 20261127)
│   ├── monsoon_summary.md         # Markdown summary (fixture + 4-basin USGS/NOAA empirical panel)
│   ├── monsoon_live_metrics.json  # Pooled & per-basin 4-gauge USGS/NOAA empirical metrics
│   ├── monsoon_live_summary.md    # Full 4-basin empirical Markdown tables
│   └── diagnostics_bridge.json    # Verified 5-theme diagnostic export artifact
├── scripts/
│   ├── run_monsoon.py             # CLI runner (--source fixture | --source live [--offline])
│   └── make_figures.py            # Optional figure generator
└── tests/
    └── test_monsoon.py            # Unit and zero-look-ahead tests
```

## Reproducible Commands

```bash
PYTHONPATH=. pytest -q
python3 scripts/run_monsoon.py --source fixture
python3 scripts/run_monsoon.py --source live --offline
```

