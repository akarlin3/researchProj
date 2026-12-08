# ASSUMPTIONS.md — Synapse

## 1. Scope
- **Study Subject:** *Coarse-Graining Spiking Networks to Macroscopic EEG/fMRI: Identifiability Walls in Inverse Source Localization*

## 2. Core Research Question Alignment
`Synapse` extends the inverse-identifiability spine (established in `Gauge`, `Levy`, and `Procrustes`) to multiscale neural forward models. It characterizes where microscopic coupled excitatory–inhibitory Wilson–Cowan / Poisson spiking dynamics projected through ill-conditioned spatial lead fields (EEG) and low-pass hemodynamic kernels (fMRI BOLD) hit a formal Fisher–Cramér–Rao Lower Bound (CRLB) identifiability wall.

All results are scoped strictly as **regime-specific information/conditioning bounds**, never global impossibility claims: high-rank, high-SNR regimes recover cortical patch trajectories, whereas steep singular-value decay and hemodynamic filtering induce quantifiable null-space leakage.

## 3. Clean-Room & IP Boundary
- **Synthetic Core & Cached Public Benchmark:** Generated via `numpy.random.default_rng(np.random.PCG64(42))` and validated against the cached open PhysioNet EEGMMIDB snapshot (`data/cache/eegbci_snapshot.npz`).
- **Zero External/Private Data:** No restricted clinical datasets are accessed, downloaded, or referenced.
- **Self-Contained Reproduction:** Running `bash reproduce.sh` regenerates SHA-256-locked `results/cp1_summary.json`, `results/cp2_sweep.json`, and `results/empirical_summary.json` and executes `pytest -q`.

## 4. Pre-Registered Falsification / Refutation Conditions (R1–R3)
The primary hypothesis is **refuted** if any of the following pre-registered conditions fail on the locked `seed=42` (`PCG64`) sweep:
- **R1 (CRLB Conditioning Collapse):** Degrading lead-field singular decay from `0.08` (`SNR = 35 dB`) to `0.72` (`SNR = 8 dB`) must inflate per-source relative CRLB by `> 10x` and cross the `rCRLB > 0.50` identifiability wall.
- **R2 (Minimum-Norm Null-Space Aliasing):** In the collapsed wall cell, Wiener/Tikhonov resolution-matrix off-diagonal and null-space leakage `||I - R||_F^2 / P` must exceed `0.50`, while remaining `< 0.05` in the well-conditioned anchor cell.
- **R3 (Hemodynamic Temporal Coarse-Graining):** Double-gamma BOLD convolution must attenuate fast (`1.5 Hz`) neural rate fluctuations by `> 20 dB` relative to slow baseline drift, confirming temporal non-identifiability independent of spatial rank.
