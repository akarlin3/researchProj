# Parallax — Astrometric & Photometric Identifiability Study

Reproducible synthetic astrometry/photometry code, cached ESA *Gaia* DR3 + Bailer-Jones et al. (2021) public benchmark snapshot, serialized JSON results, and automated unit tests.

## Overview
This study separates random-noise Fisher–Cramér–Rao Lower Bound (CRLB) precision limits from systematic tangent-space parameter aliasing in joint astrometric and 6-band optical-to-near-infrared ($0.44$–$2.15\,\mu\mathrm{m}$) photometric inference when selective dust extinction ($R_V$) and unresolved cool binary companions violate assumed single-star templates. Synthetic phase boundaries are validated against a checksum-verified snapshot of 3,000 real ESA *Gaia* DR3 sources joined to Bailer-Jones et al. (2021) geometric distances using paired/stratified $B = 2{,}000$ bootstrap 95% confidence intervals (`PCG64`, seed 42) and formal nonparametric hypothesis tests.

## Repository Layout
- `parallax/obs_sim.py` — Deterministic (`seed=42`, `PCG64`) astrometric + 6-band SED generator with heteroscedastic measurement noise and forward misspecification.
- `parallax/crlb_aliasing.py` — Fisher–CRLB bounds, tangent-space aliasing projection, bounded WLS fits, and Gaussian coverage evaluation.
- `parallax/data_loader.py` & `scripts/fetch_benchmark.py` — Checksum-verified loader for the cached 3,000-star *Gaia* DR3 + Bailer-Jones et al. (2021) sample across three Galactic fields (NGP, Taurus, Galactic bulge; `data/cache/gaia_dr3_sample.csv` + `data/cache/manifest.json`).
- `parallax/empirical.py` & `scripts/run_empirical.py` — Stratified *Gaia* DR3 error decomposition, CRLB vs. Bailer-Jones posterior width scaling, $B = 2{,}000$ paired/stratified bootstrap 95% CIs, Wilcoxon signed-rank, permutation, Kolmogorov–Smirnov, likelihood-ratio $G$-test, Brown–Forsythe variance-ratio, RUWE multiplicity subgroup, and field-by-stratum analyses (`results/empirical_summary.json` + `.sha256`).
- `scripts/run_parallax.py` & `scripts/run_cp2.py` — Generate SHA-256-locked `results/cp1_summary.json` (4 anchor regimes) and `results/cp2_sweep.json` (30-cell 2D SNR $\times$ misspecification sweep) with external `.sha256` sidecars.
- `scripts/make_figures.py` — Optional plotting script driven from `results/*.json`.
- `ASSUMPTIONS.md`, `tests/test_parallax.py`, `reproduce.sh`.

## One-Command Offline Reproduction
```bash
bash reproduce.sh
```
Regenerates all three SHA-256-locked result files and `.sha256` sidecars, validates cached *Gaia* DR3 empirical outputs, and runs `pytest -q`.
