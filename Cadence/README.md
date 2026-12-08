# Cadence — Inverse Timbral & Spectral Identifiability Study

Reproducible synthetic acoustics/psychoacoustics code (`PCG64`, `seed=42`), cached OpenSLR SLR28 real room impulse response (RIR) benchmark data, serialized JSON results, and automated unit tests.

## Overview
`Cadence` separates stochastic Cramér–Rao precision loss under Glasberg–Moore Equivalent Rectangular Bandwidth (ERB) auditory filterbank coarse-graining from SNR-irreducible parameter aliasing under room-impulse-response (`T60`) transfer-function misspecification, and validates smooth `T60`-indexed room compensation against 19 real measured room impulse responses (16 distinct physical room clusters) from OpenSLR SLR28 (AIR, REVERB-2014, and RWCP) using room-clustered nonparametric bootstrap 95% CIs (`B = 2,000`), exact Wilcoxon signed-rank tests, and exact `2^16 = 65,536` sign-flip room-cluster permutation tests.

## Repository Layout
- `cadence/acoustic_sim.py` — Deterministic (`seed=42`, `PCG64`) harmonic-partial formant synthesizer, Schroeder backward-integrated RIR generator, and Glasberg–Moore ERB filterbank operator.
- `cadence/spectral_wall.py` — ERB-projected Fisher–CRLB conditioning, Cholesky-whitened WLS timbral recovery across matched and misspecified room envelopes, and 2D `T60 x SNR` + multi-resolution ERB sweep.
- `cadence/data_loader.py` & `cadence/empirical.py` — Checksum-verified OpenSLR SLR28 loader, noise-compensated Schroeder `T60`, ERB/Mel variance retention, room-clustered bootstrap 95% CIs (`B = 2,000`), exact Wilcoxon signed-rank tests, and exact `2^16` paired room-cluster permutation tests.
- `data/cache/` — Cached OpenSLR SLR28 `RIRS_NOISES` snapshot (`slr28_rirs_snapshot.npz`, Apache License 2.0) and SHA-256 `manifest.json`.
- `scripts/run_cadence.py`, `scripts/run_cp2.py`, `scripts/run_empirical.py` — Generate SHA-256-locked `results/cp1_summary.json`, `results/cp2_sweep.json`, and `results/empirical_summary.json` with `.sha256` sidecars.
- `scripts/fetch_benchmark.py`, `scripts/make_figures.py` — Optional public benchmark fetcher and plotting script.
- `ASSUMPTIONS.md`, `tests/test_cadence.py`, `reproduce.sh`.

## One-Command Offline Reproduction
```bash
bash reproduce.sh
```
