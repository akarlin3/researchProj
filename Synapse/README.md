# Synapse — Spiking-to-EEG/fMRI Identifiability Wall Study

Reproducible coupled spiking/EEG/fMRI forward-inverse code (`PCG64`, `seed=42`), cached PhysioNet EEGMMIDB scalp EEG benchmark snapshot, serialized JSON results, and automated unit tests.

## Overview
`Synapse` quantifies where coupled excitatory–inhibitory Wilson–Cowan / Poisson spiking cortical populations projected through ill-conditioned spatial lead fields (EEG) and canonical double-gamma hemodynamic filters (fMRI BOLD) hit a formal Fisher–CRLB inverse identifiability wall, and validates its spatial conditioning axis against real human 64/32/16-channel scalp EEG recordings with paired bootstrap confidence intervals and exact nonparametric hypothesis tests.

## Repository Layout
- `synapse/neural_sim.py` — Deterministic (`seed=42`, `PCG64`) coupled spiking/Wilson–Cowan and EEG/fMRI forward generator.
- `synapse/inverse_wall.py` — Spectral effective rank, Fisher–CRLB conditioning, Wiener–Tikhonov localization RMSE, resolution-matrix null-space leakage, and 2D phase-diagram / sensor-density sweeps.
- `synapse/data_loader.py` & `synapse/empirical.py` — Checksum-verified loader and nested 64 → 32 → 16-channel 10–10 subsampling validation on PhysioNet EEGMMIDB v1.0.0 (`doi:10.13026/C28G6P`, subject `S001` runs `R01`/`R03`/`R04`) with paired epoch bootstrap 95% CIs (`B = 2,000`, `PCG64(42)`) and exact two-sided Wilcoxon signed-rank & sign-flip permutation tests ($2^6 = 64$).
- `data/cache/` — Cached PhysioNet EEGMMIDB snapshot (`eegbci_snapshot.npz`) and SHA-256 `manifest.json`.
- `scripts/run_synapse.py`, `scripts/run_cp2.py`, `scripts/run_empirical.py` — Generate SHA-256-locked `results/cp1_summary.json`, `results/cp2_sweep.json`, and `results/empirical_summary.json` with `.sha256` sidecars.
- `scripts/fetch_benchmark.py`, `scripts/make_figures.py` — Optional public benchmark fetcher and plotting script.
- `ASSUMPTIONS.md`, `tests/test_synapse.py`, `reproduce.sh`.

## One-Command Offline Reproduction
```bash
bash reproduce.sh
```
