# ASSUMPTIONS.md — Parallax

## 1. Scope
- **Study Subject:** *Fisher–CRLB Identifiability Boundaries and Model-Misspecification Aliasing in Noisy Inverse Astrophysical Inference*

## 2. Core Research Question Alignment
`Parallax` extends the nonlinear inverse-aliasing framework (`Procrustes`, `Gauge`) to joint astrometric and multi-band spectral energy distribution (SED) inference. It separates random-noise Fisher–CRLB precision limits (such as the temperature–extinction degeneracy) from systematic parameter aliasing induced when an assumed `R_V = 3.1` single-star template is fit to targets harboring non-standard selective dust laws and unresolved cool companions.

## 3. Clean-Room & IP Boundary
- **Synthetic Core & Cached Public Benchmark:** Generated deterministically via `numpy.random.default_rng(np.random.PCG64(42))`, validated against the cached ESA *Gaia* DR3 + Bailer-Jones et al. (2021) sample (`data/cache/gaia_dr3_sample.csv`).
- **Zero External/Private Data:** No proprietary telescope catalogs, restricted survey pipelines, or private data blobs are used.
- **Self-Contained Reproduction:** `bash reproduce.sh` regenerates SHA-256-locked `results/cp1_summary.json`, `results/cp2_sweep.json`, and `results/empirical_summary.json` and executes `pytest -q`.

## 4. Pre-Registered Falsification / Refutation Conditions (R1–R3)
- **R1 (Well-Specified CRLB Calibration & Scaling):** Under zero misspecification (`eps = 0`), quadrupling `snr_scale` (`0.6 -> 2.4`) must shrink `CRLB(A_V)` by `4.0x` (`+/- 0.25`) while achieving empirical 90% Gaussian CRLB coverage within `[0.84, 0.96]`.
- **R2 (Tangent-Space Projection Aliasing):** Under dust-law + companion misspecification (`eps = 0.28`), empirical WLS bias on `A_V` must exceed `0.08 mag` in magnitude and agree with first-order Fisher tangent-space projection within `0.06 mag`.
- **R3 (High-SNR Coverage Collapse Paradox):** Increasing photometric/astrometric SNR under forward-model misspecification (`eps = 0.28`) must *worsen* 90% CRLB interval coverage on `A_V` by at least `0.15` (dropping below `0.35` at high SNR) because CRLB intervals narrow around a fixed aliased pseudo-truth.
