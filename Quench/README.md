# Quench — Coarse-Graining & Metastable Phase-Transition Survival Study

Reproducible deterministic 2D stochastic Landau–Ginzburg and conserved Cahn–Hilliard code (`PCG64`, `seed=42`), cached NIST PFHub Benchmark 1 data, serialized JSON results, and automated unit tests.

## Overview
`Quench` simulates deterministic (`seed=42`, `PCG64`) two-dimensional stochastic Model-A Landau–Ginzburg thermal quenches across periodic lattice sizes `L in {16, 24, 32, 40}`, Kadanoff block-spin scales `b in {2, 4, 8}`, and six quench-depth / thermal-noise regimes, quantifying metastable multi-droplet aging survival (`Weibull k > 1`) and sub-grid cubic closure errors relative to zero-dimensional continuum ODE reductions. It validates conserved Cahn–Hilliard block-averaging and scaling-exponent diagnostics against the cached NIST PFHub Benchmark 1 (variants 1a/1b) multi-code community dataset with `B = 2,000` (`PCG64`, `seed = 42`) bootstrap 95% confidence intervals and formal Wald / Wilcoxon hypothesis tests.

## Repository Layout
- `quench/quench_sim.py` — Deterministic (`seed=42`, `PCG64`) 2D stochastic Landau–Ginzburg quench and survival simulator.
- `quench/coarse_grain.py` — Kadanoff block-spin coarse-graining, cubic closure defect, continuum ODE comparison, baseline benchmark, and 24-cell phase-diagram sweep.
- `quench/cahn_hilliard.py`, `quench/data_loader.py`, `quench/empirical.py` — Semi-implicit FFT/DCT-II Cahn–Hilliard solver, checksum-verified NIST PFHub Benchmark 1 loader, `B = 2,000` (`PCG64`, `seed = 42`) bootstrap CIs, scaling-exponent tests (vs. Lifshitz–Slyozov–Wagner $t^{1/3}$ and Allen–Cahn $t^{1/2}$), residual-drift tests, and paired Wilcoxon closure tests.
- `data/cache/` — Cached NIST PFHub Benchmark 1 community trajectories (`pfhub_bm1_reference.json`) and SHA-256 `manifest.json`.
- `scripts/run_quench.py`, `scripts/run_cp2.py`, `scripts/run_empirical.py` — Generate SHA-256-locked `results/cp1_summary.json`, `results/cp2_sweep.json`, and `results/empirical_summary.json` together with `.sha256` sidecar digests.
- `scripts/fetch_benchmark.py`, `scripts/make_figures.py` — Optional public benchmark fetcher and plotting script.
- `ASSUMPTIONS.md`, `tests/test_quench.py`, `reproduce.sh`.

## One-Command Offline Reproduction
```bash
bash reproduce.sh
```
