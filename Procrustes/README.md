# Project Procrustes

**Procrustes Aliasing in Ill-Conditioned Nonlinear Inverse Problems: How Forward-Model Misspecification Corrupts Parametric and Conformal Uncertainty Quantification**

*Target venue:* *SIAM/ASA Journal on Uncertainty Quantification* / *Inverse Problems*

## Overview

In multi-compartment relaxometry, chemical reaction kinetics, and Laplace-type decay spectroscopy, analysts routinely invert noisy decay curves under a finite-dimensional exponential forward model and report uncertainty via Fisher-information / Laplace bounds, amortized neural posteriors, or distribution-free split conformal prediction. **Procrustes** investigates how structural forward-model and sensor-noise misspecification aliases into calibrated uncertainty intervals when the sensitivity Jacobian $J_0(\theta_0)$ is severely ill-conditioned:

1. **Tangent-Space Stealth Projection (`procrustes/theory.py`):** Between **81.2%** (anomalous power-law tail) and **92.4%** (three-compartment / continuous Gamma spectrum) of the signal discrepancy energy $\lVert \Delta\mu \rVert_2^2$ projects onto the local Jacobian tangent space $\operatorname{col}(J_0)$ rather than the observable orthogonal residual space $\operatorname{col}(J_0)^\perp$, driving the Procrustes Aliasing Ratio ($\mathrm{PAR}$) on the primary slow rate $r_1$ above **2,516** at $\varepsilon = 0.30$.
2. **Experiment 1 — Synthetic-to-Real Calibration Collapse (`procrustes/experiments.py`):** Calibrating on well-specified synthetic libraries ($\varepsilon_{\mathrm{cal}} = 0$) and deploying on misspecified systems ($\varepsilon \in [0, 0.30]$) collapses nominal 90% coverage (`0.888–0.923` at $\varepsilon = 0$) down to `0.165–0.170` for constant-width Split Conformal, and even lower for sharper heteroscedastic CQR (`0.153`) and amortized Mixture Density Networks (`0.138–0.153`), matching our closed-form folded-normal law.
3. **Experiment 2 — Bias-into-Width Aliasing under Pooled Oracle Calibration (`procrustes/experiments.py`):** Calibrating pooled Split Conformal on held-out observations from the true generating process via broadband high-SNR oracle projection restores marginal 90% coverage (`0.868–0.921`) **only** by inflating median interval widths globally up to **58.7×** (3-compartment spectrum), **21.4×** (power-law tail), and **2.8×** (correlated noise), over-covering clean strata (`1.000`) while high-heterogeneity conditional coverage collapses (`0.656–0.802`).
4. **Experiment 3 — Residual-Space Orthogonality Gate (`procrustes/diagnostics.py`):** Studentizing NLLS residuals by a model-free Rice second-difference noise estimator separates elevated white sensor noise (0%–8% false-alarm rate under 2×–3× white noise vs. **100.0%** false alarms for naive residual RMSE) from structural misfit (**96%–100%** cohort kernel MMD power for all $\varepsilon \ge 0.05$ at $n_{\mathrm{batch}} = 120$).
5. **Experiment 4 — Residual-Stratified (Mondrian) Oracle Calibration (`procrustes/methods.py`):** Conditioning oracle conformal quantiles on $K = 3$ terciles of single-specimen studentized Ljung–Box autocorrelation $Q_{\mathrm{LB}}(\tilde{r}_i)$ (`MondrianOracleConformal`) preserves marginal coverage (`0.880–0.925`) while slashing clean-stratum ($T_1$, low-$Z$) width inflation **10.6×–18.6×** on 3-compartment spectra (`29.07× → 2.74×` at $\varepsilon = 0.20$; `58.72× → 3.16×` at $\varepsilon = 0.30$) and narrowing $|\Delta_{\mathrm{cond}}|$ across all families (`0.323 → 0.123` and `0.260 → 0.087`).
6. **Section 5.5 — Experimental Physical $^1\mathrm{H}$ NMR CPMG $T_2$ Benchmark (`procrustes/physical.py`):** Across **33** laboratory Berea/Cottaer sandstone and core/surface-scanner CPMG spin-echo trains (**261** 64-echo windows, **174** simultaneous hardware quadrature-coil thermal noise traces), $\hat{\sigma}_{\mathrm{Rice}}$ is invariant to model order (`0.0350` vs. `0.0350`) and tracks physical receiver-coil noise (`0.0299` vs. `0.0322`), 2-compartment expansion slashes cohort $\mathrm{MMD}_u^2$ by **21.1×** (`0.0767 → 0.0036`), and $Q_{\mathrm{LB}}$-Mondrian calibration cuts clean-stratum 1-compartment width inflation **5.1×** (`39.25× → 7.67×`) on disjoint test specimens.

## Architecture

```text
Procrustes/
├── procrustes/
│   ├── data/
│   │   ├── nmr_cpmg_benchmark.npz  # Bundled 33-specimen laboratory 1H NMR CPMG T2 archive
│   │   └── README.md               # Provenance, licenses (CC-BY-4.0 / MIT), and units
│   ├── dgp.py          # 3 controlled misspecification families + broadband high-SNR oracle projection
│   ├── theory.py       # Tangent-residual split, Huber-White sandwich MSE + PAR + folded-normal laws
│   ├── methods.py      # (1) Laplace/CRLB, (2) Amortized MDN, (3) Syn. CP/CQR, (4) Oracle CP/CQR, (5) Mondrian Q_LB CP
│   ├── diagnostics.py  # Rice second-difference studentization, Ljung-Box Q_LB, and RBF-Kernel MMD gate
│   ├── physical.py     # Laboratory 1H NMR CPMG T2 1-comp vs. 2-comp audit + hardware quadrature null
│   └── experiments.py  # Deterministic runner for Experiments 1-5 (seed = 20261111)
├── scripts/
│   ├── run_all.py      # Generates results/procrustes_results.json
│   └── make_figures.py # Renders fig1-fig4 vector PDFs in figures/ and paper/figures/
├── results/
│   └── procrustes_results.json
├── figures/
│   ├── fig1_aliasing_mechanism.pdf
│   ├── fig2_coverage_vs_epsilon.pdf
│   ├── fig3_residual_diagnostic.pdf
│   └── fig4_physical_benchmark.pdf
├── paper/
│   ├── procrustes.tex      # Manuscript source (all metrics bound via numbers.tex)
│   ├── consistency.py      # 100% JSON <-> numbers.tex <-> procrustes.tex parity & 20-invariant gate
│   ├── verify_citations.py # Citation & DOI verification
│   ├── refs.bib            # Verified bibliography (25 entries)
│   ├── build.sh            # Builds procrustes.pdf after passing consistency + citation gates
│   └── procrustes.pdf      # Compiled manuscript
├── tests/                  # Pytest unit, mathematical, physical, and consistency-gate test suite
└── reproduce.sh            # End-to-end deterministic reproduction
```

## Quick Reproduction

```bash
# Run unit, mathematical, and manuscript parity tests
pytest

# Regenerate figures + rebuild manuscript PDF (runs consistency.py + verify_citations.py + pdflatex/bibtex)
python scripts/make_figures.py
bash paper/build.sh

# Full end-to-end deterministic rebuild including Monte Carlo experiments (seed = 20261111)
bash reproduce.sh
```
