# Project Levy — Identifiability of Fractional Diffusion Orders in Anomalous Diffusion MRI

Self-contained theoretical, numerical, and human in-vivo study on parameter identifiability, Rician Fisher Information geometry, boundary railing, and conformal uncertainty calibration in anomalous diffusion MRI:

1. **Stretched-Exponential (Kohlrausch–Williams–Watts, KWW):**
   $$S(b)/S_0 = \exp\bigl(-(b \cdot D_{\mathrm{app}})^\alpha\bigr), \qquad \alpha \in (0, 1].$$
2. **Fractional Time-Space Continuous-Time Random Walk (CTRW / Mittag-Leffler):**
   $$S(b)/S_0 = E_\alpha\bigl(-(b \cdot D_\alpha)^\beta\bigr), \qquad \alpha \in (0, 1], \; \beta \in (0, 1].$$

Project Levy is strictly self-contained inside `researchProj/Levy/` with zero dependencies on sibling bi-exponential packages.

## Directory Structure

```text
Levy/
  levy/
    __init__.py          Package exports
    forward.py           KWW & CTRW Mittag-Leffler (exact spectral, Maclaurin series, [1/2] Padé) + Rician noise
    fim.py               Analytical & DualNumber autodiff Jacobians, Rician/Gaussian FIM, CRLB, kappa(I), Taylor collinearity
    estimators.py        Bounded TRF NLLS, rational Padé, log-linear estimators, railing detector, Split-Conformal & CQR
    invivo.py            In-vivo human brain multi-shell DWI subsampling audit (CFIN b <= 3000 vs clinical b <= 1000)
    experiments.py       Deterministic Monte Carlo + in-vivo driver (seed=20261111, N=5,000)
  levy-core/             Standalone core library and test suite
  tests/                 Unit, reproducibility, in-vivo, and clean-room independence test suite
  results/
    levy_metrics.json    Canonical deterministic Monte Carlo, analytical, and in-vivo subsampling metrics
    cfin_slice_z9.npz    Cached preprocessed mid-axial human brain multi-shell DWI slice
```

## Reproduce

```bash
bash reproduce.sh                     # Run pytest suites (tests/ + levy-core/tests/)
REGENERATE=1 bash reproduce.sh        # Also re-run full N=5,000 Monte Carlo + in-vivo study (seed=20261111)
```
