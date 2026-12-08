# Tracer — DCE-MRI AIF Misspecification & Temporal Sampling Lag Study

Reproducible pharmacokinetic forward/inverse modeling code, cached public DCE-MRI benchmark data, serialized numerical outputs, and unit tests for separating structural Arterial Input Function (AIF) aliasing from Fisher–CRLB stochastic noise variance in Standard and Extended Tofts inference.

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `tracer/` | Core Python package (`pk_forward.py`, `aif_aliasing.py`, `cp2_sweep.py`, `data_loader.py`, `empirical_validation.py`) |
| `scripts/run_cp1.py` | Generates deterministic baseline aliasing summary (`results/cp1_summary.json`) |
| `scripts/run_cp2.py` | Generates 2D sampling $\times$ BAT/dispersion sweep, Standard vs. Extended Tofts comparison, and Theorem 1 crossovers (`results/cp2_sweep.json`) |
| `scripts/run_empirical.py` | Runs offline public-benchmark validation on cached TCIA QIN-BREAST and QIBA v10 DRO snapshots (`results/empirical_summary.json`) |
| `scripts/fetch_benchmark.py` | Script for rebuilding the cached public benchmark snapshot (`data/cache/`) |
| `scripts/make_figures.py` | Optional plotting script driven directly from `results/*.json` |
| `data/cache/` | Cached public DCE-MRI benchmark snapshot (`dce_mri_snapshot.npz`) and SHA-256 `manifest.json` |
| `results/` | SHA-256-locked JSON summaries (`cp1_summary.json`, `cp2_sweep.json`, `empirical_summary.json`) |
| `tests/test_tracer.py` | Automated physics, determinism, refutation (R1–R3), and cached-data integrity test suite |

## End-to-End Offline Reproduction

```bash
bash reproduce.sh
```

This single deterministic command (`PCG64`, seed `42`):
1. Regenerates `results/cp1_summary.json` (with embedded `payload_sha256`).
2. Regenerates `results/cp2_sweep.json` (with embedded `payload_sha256`).
3. Runs offline validation against `data/cache/dce_mri_snapshot.npz` to produce `results/empirical_summary.json` (with embedded `payload_sha256`).
4. Executes `pytest -q` across all physics, determinism, and cached-data integrity tests.
