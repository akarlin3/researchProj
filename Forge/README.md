# Project Forge

**End-to-end *in-silico* radiotherapy dose-painting feasibility and uncertainty propagation benchmark on synthetic quantitative IVIM-DWI Digital Reference Objects (DROs).**

> **Scope boundary:** Project Forge is a purely *in-silico* computational physics and robust-optimization benchmark. Zero clinical trial data, patient scans, or scanner image blobs are used, and no clinical efficacy claim is made. Forge runs standalone without waiting on upstream peer reviews while maintaining clean-room forward-signal compatibility with `Lattice/` DRO invariants and drop-in dose-engine compatibility (`ForgeDoseEngine.replan`) with `Matrix/`.

---

## Architecture (`Forge/`)

- `forge/phantom.py` — 2D (`72x72` at `1.0 mm` TPS grid paired with `24x24` at `3.0 mm` EPI-DWI grid) and 3D (`24x48x48` / `8x16x16`) synthetic tumor DRO generator with spatially varying hypoxic/normoxic subvolumes, cellularity-diffusivity coupling, Krogh-Hill oxygenation (`pO2`), Rician multi-`b` IVIM signal forward models (`ivim_biexp`, `ivim_stretched`, `ivim_dispersion_gamma`), vectorized segmented fitting, and distribution-free 90% split-conformal interval calibration (`SplitConformalCalibrator`).
- `forge/dose_engine.py` — 2D/3D analytical Gaussian pencil-beam dose-deposition kernel (with optional `1.5 T` transverse Lorentz electron-return drift), stochastic Monte Carlo particle-history transport kernel (`monte_carlo_dose_kernel`), exact integral tumor dose conservation (`66.0 Gy` in `30` fractions), Alper-Howard-Flanders OER-modified Linear-Quadratic Poisson Tumor Control Probability (`compute_tcp`), Lyman-Kutcher-Burman EQD2 gEUD Organ-at-Risk Normal Tissue Complication Probability (`compute_lkb_ntcp`), ICRU-83 DVH metrics, and `ForgeDoseEngine` (`Matrix` interface adapter).
- `forge/prescriptions.py` — Three iso-integral (`66.0 Gy` mean GTV dose) dose-painting-by-numbers (DPBN) strategies plus post-blur noiseless ceiling:
  1. `naive_point_estimate_dpbn` — Plug-in LQ dose painting from uncalibrated noisy `(\hat{f}, \hat{D})` point estimates.
  2. `robust_minimax_cvar_dpbn` — Propagates calibrated 90% split-conformal intervals into a worst-case `CVaR_0.90` concave LQ objective with blur-aware empirical-Bayes shrinkage and forward LKB `NTCP <= 5%` enforcement.
  3. `uniform_soc_boost` — Uniform Standard-of-Care tumor boost baseline.
  4. `oracle_dpbn` — Post-blur deconvolved noiseless biological ceiling (`NTCP <= 5%`).
- `forge/experiments.py` — Executes Experiments 1, 2, and 3 (`Seed = 20261111`, `N = 1,000` Monte Carlo realizations per grid cell across `SNR in [12, 50]` and `sigma_dose in [1.5, 6.0] mm`) plus Monte Carlo kernel convergence and 3D volumetric verification, writing `results/forge_benchmark.json`.
- `forge/make_figures.py` — Generates vector publication figures in `figures/`:
  - `figures/fig1_dro_dose_maps.pdf`
  - `figures/fig2_dvh_tcp_bands.pdf`
  - `figures/fig3_penumbra_phase_diagram.pdf`
- `paper/` — *Physics in Medicine & Biology* manuscript (`paper/forge.tex` -> `paper/forge.pdf`), programmatic traceability gate (`paper/consistency.py` -> `paper/numbers.tex`), and one-shot build script (`paper/build.sh`).
- Legacy TOPAS / Geant4 condensed-history feasibility studies remain preserved in `forge/geom.py`, `forge/data_schema.py`, `forge/benchmark*.py`, `forge/check_ere.py`, `cases/`, and `RESULTS_mc_floor*.md`.

---

## Headline Results (`Seed = 20261111`, `N = 1,000` MC)

1. **Experiment 1 (DVH & Hot-Spot Instability, `sigma_dose = 1.5 mm`):** Dropping IVIM-DWI `SNR` from `50` to `15` causes Naive DPBN spurious normoxic hot-spots (`V107_norm`) to surge from `3.8%` to `14.8%`, erodes hypoxic-core `D95` by `5.2 Gy` (`70.0 -> 64.8 Gy`), drops expected TCP from `0.676` to `0.478` (expected deficit `0.264` below the post-blur Oracle ceiling `0.742`), and violates the `5.0%` serial OAR NTCP cap in `29.4%` of realizations (`p95 = 16.6%`).
2. **Experiment 2 (Value of Split-Conformal Robust Optimization, `SNR = 15`, `sigma_dose = 1.5 mm`):** Propagating calibrated 90% conformal intervals (empirical coverage `0.902` for `f`, `0.906` for `D`) into `robust_minimax_cvar_dpbn` rescues expected TCP to `0.579` (`+10.1` percentage points over Naive, 95% paired bootstrap CI `[0.098, 0.105]`; `+13.5` percentage points over Uniform SOC `0.444`), restores hypoxic-core `D95` to `66.8 Gy`, suppresses spurious normoxic `V107` to `0.4%`, and bounds worst-case OAR NTCP strictly below `5.0%` across all `1,000` realizations (`max = 4.70%`, `0.0%` breaches).
3. **Experiment 3 (Penumbra vs. Voxel Resolution Phase Diagram):** Sweeping `sigma_dose in [1.5, 6.0] mm` against `dx_img = 3.0 mm` establishes `Pi_blur = sigma_dose / dx_img = 1` as the regime boundary between mandatory explicit UQ propagation (`Pi_blur < 1`) and passive physical dose-blur regularization (`Pi_blur >= 1`, where `sigma_dose = 6.0 mm` damps Naive spurious `V107_norm` to `0.0%` and narrows `Robust - Naive` TCP to `-0.7` percentage points, at the cost of lowering achievable Oracle TCP from `0.742` to `0.710`).

---

## Reproduction

```bash
# 1. Run full N = 1,000 Monte Carlo benchmark (~2.5 min on 8 cores)
PYTHONPATH=Forge python -m forge.experiments

# 2. Run unit & traceability test suite
PYTHONPATH=Forge pytest Forge/tests -v

# 3. Verify 149-macro consistency gate, regenerate vector figures, and compile paper/forge.pdf
bash Forge/paper/build.sh
```
