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
    experiments.py       Deterministic Monte Carlo + in-vivo driver (seed=20261111, N=5,000) & 4-figure PDF generator
  tests/                 Unit, reproducibility, in-vivo, citation, and clean-room independence test suite
  figures/
    fig1_fim_collinearity.pdf
    fig2_alpha_railing.pdf
    fig3_conformal_recovery.pdf
    fig4_invivo_highb_transition.pdf
  results/
    levy_metrics.json    Canonical deterministic Monte Carlo, analytical, and in-vivo subsampling metrics
    cfin_slice_z9.npz    Cached preprocessed mid-axial human brain multi-shell DWI slice
  paper/
    levy.tex             LaTeX manuscript (100% macro-traced to results/levy_metrics.json)
    refs.bib             Verified BibTeX bibliography (29 references with DOIs)
    numbers.tex          Auto-generated LaTeX macros from consistency.py
    consistency.py       Automated manuscript/JSON consistency & scientific invariant gate
    verify_citations.py  Automated BibTeX citation, DOI, and clean-room gate
    build.sh             Consistency + citation gates + pdflatex/bibtex compiler
    levy.pdf             Compiled submission-grade manuscript PDF
```

## Reproduce

```bash
python -m levy.experiments            # Run full N=5,000 Monte Carlo + in-vivo study & render all 4 PDF figures
python -m levy.experiments --update-exp4  # Re-run Experiment 4 & regenerate all 4 figures using cached Exp 1-3
pytest Levy/tests/                    # Execute unit, in-vivo, consistency, citation & independence test suite
python Levy/paper/consistency.py      # Verify manuscript macros & scientific invariants against levy_metrics.json
python Levy/paper/verify_citations.py # Verify refs.bib citations, DOIs, and clean-room independence
bash Levy/paper/build.sh              # Compile Levy/paper/levy.pdf
```
