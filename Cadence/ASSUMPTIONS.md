# ASSUMPTIONS.md — Cadence

## 1. Scope
- **Study Subject:** *Inverse Timbral and Spectral Identifiability Under Room-Acoustic Misspecification and Psychoacoustic Coarse-Graining*

## 2. Core Research Alignment
`Cadence` quantifies inverse formant (`F1`, `F2`) and spectral-tilt identifiability walls in room acoustics and auditory timbre perception. It separates stochastic Cramér–Rao variance inflation caused by Glasberg–Moore Equivalent Rectangular Bandwidth (ERB) auditory filterbank coarse-graining from SNR-irreducible parameter aliasing when early wall reflections and high-frequency reverberant absorption (`T60 = 0.95 s`) are omitted in an anechoic inverse source model, and tests smooth `T60`-indexed coloration against measured diffuse-field modal fluctuations in real rooms from OpenSLR SLR28.

## 3. Clean-Room & Data Provenance Boundary
- **Deterministic Synthetic Core (CP1–CP2):** Generated deterministically via `numpy.random.default_rng(np.random.PCG64(42))` using synthetic harmonic-partial formant envelopes, Schroeder decay RIRs, and ERB filterbanks.
- **Open-Access Real-RIR Empirical Validation (CP2b):** Replays the SHA-256-locked offline cache `data/cache/slr28_rirs_snapshot.npz` + `manifest.json` (19 measured `16 kHz` RIRs across 16 physical room clusters from OpenSLR SLR28, Apache License 2.0), audited with room-clustered nonparametric bootstrap 95% CIs (`B = 2,000`, `PCG64(42)`), exact Wilcoxon signed-rank tests, and exact `2^16` paired room-cluster sign-flip permutation tests.
- **Self-Contained Reproduction:** `bash reproduce.sh` regenerates `results/cp1_summary.json`, `results/cp2_sweep.json`, and `results/empirical_summary.json` (with embedded `payload_sha256` and external `.sha256` sidecars) and executes `pytest -q`.

## 4. Pre-Registered Falsification / Refutation Conditions (R1–R3)
- **R1 (Psychoacoustic ERB Coarse-Graining Wall):** Under a matched room transfer function, coarsening auditory resolution from `32` to `6` ERB bands must inflate upper-formant `CRLB(F2)` by `> 2x` and worsen empirical WLS `F2` RMSE.
- **R2 (Room-Acoustic Spectral-Tilt Aliasing):** Fitting an anechoic (`T60 = 0.0 s`) source template to reverberant (`T60 = 0.95 s`) tones at `32` ERB bands must inflate spectral-tilt RMSE by `> 4x` and collapse 90% Gaussian CRLB coverage on spectral tilt below `0.25`.
- **R3 (Compounded Reverberant + Perceptual Degradation):** Combined room-transfer misspecification and `6`-band ERB coarse-graining must degrade empirical `F2` recovery RMSE by `> 2.5x` relative to the matched `32`-band baseline.
