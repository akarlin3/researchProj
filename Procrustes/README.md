# Project Procrustes

**Procrustes Aliasing in Ill-Conditioned Nonlinear Inverse Problems: How Forward-Model Misspecification Corrupts Parametric and Conformal Uncertainty Quantification**

*Target venue:* *SIAM/ASA Journal on Uncertainty Quantification* / *Inverse Problems*

## Overview

In multi-compartment relaxometry, chemical reaction kinetics, and Laplace-type decay spectroscopy, analysts routinely invert noisy decay curves under a finite-dimensional exponential forward model and report uncertainty via Fisher-information / Laplace bounds, amortized neural posteriors, or distribution-free split conformal prediction. **Procrustes** investigates how structural forward-model and sensor-noise misspecification aliases into calibrated uncertainty intervals when the sensitivity Jacobian $J_0(\theta_0)$ is severely ill-conditioned:

1. **Tangent-Space Stealth Projection (`procrustes/theory.py`):** Between **81.2%** (anomalous power-law tail) and **92.4%** (three-compartment / continuous Gamma spectrum) of the signal discrepancy energy $\lVert \Delta\mu \rVert_2^2$ projects onto the local Jacobian tangent space $\operatorname{col}(J_0)$ rather than the observable orthogonal residual space $\operatorname{col}(J_0)^\perp$, driving the Procrustes Aliasing Ratio ($\mathrm{PAR}$) on the primary slow rate $r_1$ above **2,516** at $\varepsilon = 0.30$.
2. **Experiment 1 — Synthetic-to-Real Calibration Collapse (`procrustes/experiments.py`):** Calibrating on well-specified synthetic libraries ($\varepsilon_{\mathrm{cal}} = 0$) and deploying on misspecified systems ($\varepsilon \in [0, 0.30]$) collapses nominal 90% coverage (`0.888–0.923` at $\varepsilon = 0$) down to `0.165–0.170` for constant-width Split Conformal, and even lower for sharper heteroscedastic CQR (`0.153`) and amortized Mixture Density Networks (`0.138–0.153`), matching our closed-form folded-normal law.
3. **Experiment 2 — Bias-into-Width Aliasing under Oracle Calibration (`procrustes/experiments.py`):** Calibrating Split Conformal on held-out observations from the true generating process via broadband high-SNR oracle projection restores marginal 90% coverage (`0.868–0.921`) **only** by inflating median interval widths globally up to **58.7×** (3-compartment spectrum), **21.4×** (power-law tail), and **2.8×** (correlated noise), over-covering clean strata (`1.000`) while high-heterogeneity conditional coverage collapses (`0.656–0.802`).
4. **Experiment 3 — Residual-Space Orthogonality Gate (`procrustes/diagnostics.py`):** Studentizing NLLS residuals by a model-free Rice second-difference noise estimator separates elevated white sensor noise (0%–8% false-alarm rate under 2×–3× white noise vs. **100.0%** false alarms for naive residual RMSE) from structural misfit (**96%–100%** cohort kernel MMD power for all $\varepsilon \ge 0.05$ at $n_{\mathrm{batch}} = 120$).

## Architecture

```text
Procrustes/
├── procrustes/
│   ├── dgp.py          # 3 controlled misspecification families + broadband high-SNR oracle projection
│   ├── theory.py       # Tangent-residual split, Huber-White sandwich MSE + PAR + folded-normal laws
│   ├── methods.py      # (1) Laplace/CRLB, (2) Amortized MDN, (3) Synthetic Split CP & CQR, (4) Oracle CP & CQR
│   ├── diagnostics.py  # Rice second-difference studentization, Ljung-Box Q_LB, and RBF-Kernel MMD gate
│   └── experiments.py  # Deterministic runner for Experiments 1-3 (seed = 20261111)
├── scripts/
│   ├── run_all.py      # Generates results/procrustes_results.json
│   └── make_figures.py # Renders fig1_aliasing_mechanism.pdf, fig2_coverage_vs_epsilon.pdf, fig3_residual_diagnostic.pdf
├── results/
│   └── procrustes_results.json
├── figures/
│   ├── fig1_aliasing_mechanism.pdf
│   ├── fig2_coverage_vs_epsilon.pdf
│   └── fig3_residual_diagnostic.pdf
├── paper/
│   ├── procrustes.tex      # Manuscript source (all metrics bound via numbers.tex)
│   ├── consistency.py      # 100% JSON <-> numbers.tex <-> procrustes.tex parity & invariant gate
│   ├── verify_citations.py # Citation & DOI verification
│   ├── refs.bib            # Verified bibliography
│   ├── build.sh            # Builds procrustes.pdf after passing consistency + citation gates
│   └── procrustes.pdf      # Compiled manuscript
├── tests/                  # Pytest unit, mathematical, and consistency-gate test suite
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
