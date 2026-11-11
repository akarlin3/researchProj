# Project Levy — Identifiability of Fractional Diffusion Orders in Anomalous Diffusion MRI

Self-contained theoretical and numerical study on parameter identifiability, Rician Fisher Information geometry, boundary railing, and conformal uncertainty calibration in anomalous diffusion MRI:

1. **Stretched-Exponential (Kohlrausch–Williams–Watts, KWW):**
   $$S(b)/S_0 = \exp\bigl(-(b \cdot D_{\mathrm{app}})^\alpha\bigr), \qquad \alpha \in (0, 1].$$
2. **Fractional Time-Space Continuous-Time Random Walk (CTRW / Mittag-Leffler):**
   $$S(b)/S_0 = E_\alpha\bigl(-(b \cdot D_\alpha)^\beta\bigr), \qquad \alpha \in (0, 1], \; \beta \in (0, 1].$$

Project Levy is strictly self-contained inside `researchProj/Levy/` with zero dependencies on bi-exponential IVIM packages.

## Directory Structure

```text
Levy/
  levy/
    __init__.py        Package exports
    forward.py         KWW & CTRW Mittag-Leffler (exact spectral, Maclaurin series, [1/2] Padé) + Rician noise
    fim.py             Analytical & DualNumber autodiff Jacobians, Rician/Gaussian FIM, CRLB, kappa(I), Taylor collinearity
    estimators.py      Bounded TRF NLLS, rational Padé, log-linear estimators, railing detector, Split-Conformal & CQR
    experiments.py     Deterministic Monte Carlo driver (seed=20261111, N=5,000) & vector PDF figure generator
  tests/               Unit, reproducibility, and clean-room independence test suite
  figures/
    fig1_fim_collinearity.pdf
    fig2_alpha_railing.pdf
    fig3_conformal_recovery.pdf
  results/
    levy_metrics.json  Canonical deterministic Monte Carlo & analytical metrics
  paper/
    levy.tex           LaTeX manuscript (100% macro-traced to results/levy_metrics.json)
    numbers.tex        Auto-generated LaTeX macros from consistency.py
    consistency.py     Automated manuscript/JSON consistency & invariant gate
    levy.pdf           Compiled manuscript PDF
```

## Reproduce

```bash
python -m levy.experiments          # Run full N=5,000 Monte Carlo study & render PDF figures
pytest Levy/tests/                  # Execute unit & independence test suite
python Levy/paper/consistency.py    # Verify manuscript macros & scientific invariants against levy_metrics.json
bash Levy/paper/build.sh            # Compile Levy/paper/levy.pdf
```
