# Gauge

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20686273.svg)](https://doi.org/10.5281/zenodo.20686273)

**Distribution-free conformal uncertainty calibration for intravoxel-incoherent-motion (IVIM) parameter maps.**

Gauge provides finite-sample, distribution-free **conformal** prediction intervals for bi-exponential IVIM parameter estimation ($D$, $D^*$, $f$), benchmarked against model-based uncertainty quantification across synthetic single-echo and 2D multi-echo $(b, \mathrm{TE})$ cohorts, external digital reference objects (DROs), and qualitative download-on-demand human DWI evaluations.

All quantitative results in [`results/`](results/) regenerate deterministically from primary seed **`20260613`** (and 16-seed replications anchored to seed `20260613`). This public archive contains **code, serialized numeric results, provenance manifests, and tests only** — zero raw patient pixel arrays are redistributed, and no in-vivo coverage claim is made.

---

## Key Findings

- **Model-based UQ is broadly overconfident; conformal restores marginal coverage.** Across probabilistic NN, MDN deep-ensemble, deep-ensemble, and Bayesian MCMC baselines, marginal coverage tracks nominal $1-\alpha$ after conformal calibration (e.g., 24/24 cells within 0.03 in the CP1 foundation check; `conformalized-MDN` achieves the sharpest valid intervals, ~0.65–0.79× pure-CQR width at equal coverage).
- **High-$D^*$ conditional under-coverage is an identifiability limit.** In single-echo acquisitions, Cramér–Rao lower bounds on $D^*$ approach or exceed the high-$D^*$ tercile width ($[70, 100]\times10^{-3}\ \mathrm{mm}^2/\mathrm{s}$). Label-free conditioning proxies cannot isolate this latent regime.
- **Coverage–sharpness tradeoff & NLLS-vs-ML estimator audit (16 seeds).** Reaching nominal 90% high-$D^*$ conditional coverage via calibration-fitted inflation, asymmetric upper-tail scaling, or response-dependent (`Mondrian-in-Y`) inversion is possible only at substantial interval-width cost (or disconnected prediction sets). Two-step segmented NLLS, simultaneous constrained NLLS, GBDT quantile regression, and MDN ensembles all exhibit characteristic bias and high-$D^*$ coverage gaps across 22-$b$ and 11-$b$ protocols.
- **2D multi-echo $(b, \mathrm{TE})$ & compartmental $T_2$ mismatch (16 seeds).** Adding orthogonal $\mathrm{TE}$ contrast contracts $D^*$ intervals and lowers high-$D^*$ CRLB ratios, while a 19-scenario $T_2$-misspecification sweep plus within-cohort recalibration controls separate exchangeability drift from structural model bias.
- **Exchangeability breaks & label-free monitoring.** Covariate shifts (SNR, prior) are recoverable via likelihood-ratio-weighted conformal prediction; forward-model misspecification remains bounded/uneven. A two-family label-free deployment monitor (summary-space Mahalanobis + signal-space residual conformal) fires on observable shifts while remaining blind to latent in-distribution high-$D^*$ gaps.

---

## CP1 Foundation Coverage Table (`n_test = 3000`, seed `20260613`)

`med width`: $D$, $D^*$ in $10^{-3}\ \mathrm{mm}^2/\mathrm{s}$; $f$ is a fraction. Verbatim printout: [`results/coverage_report.txt`](results/coverage_report.txt).

**Split-conformal (base = NLLS)**

| param | α | nominal | realized | \|diff\| | med width | gate |
|------:|:--:|:------:|:--------:|:-------:|:---------:|:----:|
| D  | 0.05 | 0.95 | 0.951 | 0.001 | 1.615   | OK |
| D  | 0.10 | 0.90 | 0.899 | 0.001 | 0.949   | OK |
| D  | 0.20 | 0.80 | 0.804 | 0.004 | 0.514   | OK |
| D  | 0.30 | 0.70 | 0.699 | 0.001 | 0.326   | OK |
| D* | 0.05 | 0.95 | 0.948 | 0.002 | 216.715 | OK |
| D* | 0.10 | 0.90 | 0.897 | 0.003 | 123.668 | OK |
| D* | 0.20 | 0.80 | 0.800 | 0.000 | 70.681  | OK |
| D* | 0.30 | 0.70 | 0.703 | 0.003 | 46.881  | OK |
| f  | 0.05 | 0.95 | 0.954 | 0.004 | 0.444   | OK |
| f  | 0.10 | 0.90 | 0.907 | 0.007 | 0.249   | OK |
| f  | 0.20 | 0.80 | 0.806 | 0.006 | 0.134   | OK |
| f  | 0.30 | 0.70 | 0.695 | 0.005 | 0.084   | OK |

**CQR (base = gradient-boosted quantile regression)**

| param | α | nominal | realized | \|diff\| | med width | gate |
|------:|:--:|:------:|:--------:|:-------:|:---------:|:----:|
| D  | 0.05 | 0.95 | 0.946 | 0.004 | 0.741  | OK |
| D  | 0.10 | 0.90 | 0.901 | 0.001 | 0.534  | OK |
| D  | 0.20 | 0.80 | 0.815 | 0.015 | 0.373  | OK |
| D  | 0.30 | 0.70 | 0.712 | 0.012 | 0.275  | OK |
| D* | 0.05 | 0.95 | 0.950 | 0.000 | 73.737 | OK |
| D* | 0.10 | 0.90 | 0.902 | 0.002 | 63.093 | OK |
| D* | 0.20 | 0.80 | 0.793 | 0.007 | 47.916 | OK |
| D* | 0.30 | 0.70 | 0.689 | 0.011 | 36.554 | OK |
| f  | 0.05 | 0.95 | 0.942 | 0.008 | 0.145  | OK |
| f  | 0.10 | 0.90 | 0.893 | 0.007 | 0.106  | OK |
| f  | 0.20 | 0.80 | 0.797 | 0.003 | 0.072  | OK |
| f  | 0.30 | 0.70 | 0.703 | 0.003 | 0.054  | OK |

![interval width vs SNR](results/sharpness_vs_snr.png)

---

## Repository Layout

```text
gauge/
  __init__.py             package marker
  forward.py              1D bi-exp & 2D multi-echo (b, TE) IVIM forward models + Rician noise + CRLB
  cohort.py               seeded synthetic train/cal/test cohort generator (seed 20260613)
  estimators.py           simultaneous & segmented NLLS (with Wald SEs) + HGB quantile regressors
  conformal.py            split-conformal, CQR, coverage, and interval-width helpers
  ci_wire.py              CI table extraction helpers for serialized multiseed outputs
  baselines.py            model-based UQ baselines (PNN, MDN deep ensemble, deep ensemble, MCMC)
  benchmark.py            head-to-head conformal vs model-based UQ evaluation
  conditional.py          conditional coverage diagnostics and continuous D* bias/miss profile
  conditional_attack.py   label-free conditioning proxies & observable regime-classifier tests
  robustness.py           exchangeability breaks, weighted conformal, 1D/2D acquisition CRLB sweep
  nls_vs_ml.py            16-seed NLLS-vs-ML estimator bias audit & coverage-sharpness tradeoff
  t2_mismatch.py          16-seed 2D multi-echo compartmental T2-misspecification sensitivity sweep
  invivo.py               qualitative in-vivo pipeline (synthetic stand-in, ACRIN-6698, OSIPI multi-b)
  dissociation.py         Bayesian-shrinkage baseline & point-precision vs coverage dissociation test
  altmodel.py             alternative forward-model replication (gamma & log-normal dispersion)
  osipi.py                external OSIPI TF2.4 synthetic DRO replication
  realism.py              realistic correlated joint prior, nuisance envelope, & calibration-size control
  multiseed.py            16-seed replication harness anchored at seed 20260613
  monitor.py              two-family label-free deployment-validity monitor (Mahalanobis + residual)
  plot_style.py           shared Matplotlib styling for print-scale vector PDF export
  r2_figures.py           R2 figure generator (NLLS-vs-ML tradeoff, T2 mismatch, acquisition wall)
  results.md              Gauge 02 benchmark summary notes
  results_gauge03.md      Gauge 03 high-D* conditional coverage summary notes
  results_gauge04.md      Gauge 04 robustness, acquisition, and in-vivo summary notes
scripts/
  sanity_forward.py       forward-model sanity check (clean signal recovery -> truth)
  run_coverage.py         CP1 coverage validation + sharpness vs SNR plot
  make_figures.py         core vector PDF figure generator
  fetch_osipi.py          download-on-demand OSIPI TF2.4 DRO fetcher (Zenodo 10.5281/zenodo.14605039)
  fetch_invivo.py         download-on-demand ACRIN-6698 & OSIPI multi-b human DWI fetcher
results/                  committed deterministic *.txt / *.json outputs & provenance manifests
tests/                    15 unit, determinism, and regression test modules
requirements.txt          pinned core Python dependencies (install nibabel separately for NIfTI I/O)
```

---

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install nibabel   # required for real NIfTI loading and tests/test_invivo_ivim_opt.py
```

---

## Reproduce (Primary Seed `20260613` & 16-Seed R2 Benchmarks)

### Core Synthetic Benchmarks & Diagnostics

```bash
python scripts/sanity_forward.py      # clean-signal recovery check
python scripts/run_coverage.py        # CP1 coverage table + sharpness_vs_snr.png
python -m gauge.baselines             # train/cache model-based UQ baselines
python -m gauge.benchmark             # conformal vs model-based head-to-head
python -m gauge.conditional           # conditional coverage & continuous D* profile
python -m gauge.conditional_attack    # label-free conditioning & regime-classifier audit
python -m gauge.robustness            # shift stress, weighted conformal, & 1D/2D acquisition sweep
python -m gauge.dissociation          # shrinkage baseline & point-vs-coverage dissociation
python -m gauge.altmodel              # non-bi-exponential forward-model replication
python -m gauge.realism               # realistic joint prior & calibration-size control
```

### 16-Seed Replication, NLLS-vs-ML Audit & Multi-Echo $T_2$ Mismatch

```bash
python -m gauge.multiseed             # 16-seed replication anchored at seed 20260613 (supports --n, --aggregate-only)
python -m gauge.nls_vs_ml             # 16-seed segmented/simultaneous NLLS vs ML bias & coverage-sharpness tradeoff
python -m gauge.t2_mismatch           # 16-seed 2D multi-echo compartmental T2 misspecification sweep & recalibration control
python scripts/make_figures.py        # core vector figures -> gauge/figures/
python -m gauge.r2_figures            # R2 vector figures -> gauge/figures/
```

### Download-on-Demand External Data & Qualitative In-Vivo Pipelines

No raw patient pixel arrays are stored in this repository. External public datasets are downloaded on demand into ignored paths and verified against committed provenance manifests in `results/`:

- **OSIPI TF2.4 synthetic DRO & multi-$b$ human DWI** (Zenodo [`10.5281/zenodo.14605039`](https://doi.org/10.5281/zenodo.14605039), CC-BY-4.0; manifests `results/osipi_provenance.json`, `results/invivo_ivim_opt_provenance.json`).
- **ACRIN-6698 / I-SPY2 Breast DWI** (TCIA [`10.7937/tcia.kk02-6d95`](https://doi.org/10.7937/tcia.kk02-6d95), CC-BY-4.0; manifest `results/invivo_real_provenance.json`).

All human DWI evaluations lack voxel-wise ground truth $(D, D^*, f)$ and are strictly qualitative/repeatability checks (**no in-vivo coverage claim**).

```bash
python scripts/fetch_osipi.py              # download OSIPI TF2.4 DRO
python -m gauge.osipi                      # external DRO replication

python scripts/fetch_invivo.py --ivim-opt  # download 12-b abdomen & 15-b brain multi-b human DWI
python -m gauge.invivo --source ivim-opt   # qualitative width maps & monitor check (no coverage claim)

python scripts/fetch_invivo.py             # download ACRIN-6698 4-b breast DWI (or --retest-arm)
python -m gauge.invivo --source real       # qualitative 4-b check (and --source retest for scan-rescan)
python -m gauge.invivo --source synthetic  # offline synthetic stand-in demo
```

---

## Verification & Archive

- **Code & Data Archive:** Zenodo concept DOI [`10.5281/zenodo.20686273`](https://doi.org/10.5281/zenodo.20686273)

```bash
PYTHONPATH=. pytest -q tests/
```
