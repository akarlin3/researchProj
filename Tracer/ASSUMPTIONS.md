# Tracer: Physical Assumptions, Clean IP Boundary & Falsification Conditions

## 1. Scope & Physical Forward Model
- **Objective:** Separate stochastic noise variance (bounded by the Fisher–Cramér–Rao Lower Bound) from structural bias aliasing into Extended-Tofts parameters `(Ktrans, ve, vp)` under Arterial Input Function (AIF) shape mismatch, bolus-arrival-time (BAT) jitter, and coarse temporal sampling (`Delta t` from 1 s to 15 s).
- **Pharmacokinetic Physics:** Exact piecewise-linear recursive integration of the Extended-Tofts model (`Ct(t) = vp * Cp(t) + Ktrans * integral_0^t Cp(tau) exp(-(Ktrans/ve)*(t - tau)) dtau`) evaluated on a high-resolution 0.25 s continuous physical grid before temporal sampling at `Delta t`. Population AIF follows the Parker et al. (2006) dual-Gaussian plus modulated-exponential parameterization (hematocrit `0.42`). Patient-specific mismatch is modeled by causal exponential vascular dispersion (`tau_d`) and BAT delay.
- **Noise & Inference:** Deterministic synthetic concentration noise (`numpy.random.default_rng(np.random.PCG64(42))`, `noise_sd = 0.015` mM) with bounded trust-region nonlinear least-squares inversion using the population Parker AIF on the sampled time grid.

## 2. Clean IP & Data Boundary
- 100% synthetic pharmacokinetic forward simulations; zero clinical patient DCE-MRI scans, DICOM headers, or proprietary perfusion workstation code.
- Independent self-contained primary study with reproducible synthetic and cached public DCE-MRI benchmarks.

## 3. Pre-Registered Falsification / Refutation Conditions (R1–R3)
- **R1 (Exact Matched-AIF Recovery):** If noiseless recovery under a matched Parker AIF at `Delta t = 1` s fails to recover `(Ktrans, ve, vp)` within `1e-3` absolute error, the forward/inverse implementation is invalidated.
- **R2 (Structural Bias Growth Under BAT/AIF Misspecification):** If a +5 s BAT delay or dispersed patient-specific AIF fails to produce a substantially larger `|Ktrans|` bias percentage than the matched `Delta t = 1` s baseline, the AIF-aliasing hypothesis is refuted.
- **R3 (Structural Dominance Over CRLB Noise Floor):** If structural squared bias accounts for less than 50% of total `Ktrans` MSE under dispersed AIF or BAT mismatch, the claim that structural aliasing dominates stochastic noise variance is refuted.
