# Limbo — Uncertainty Quantification Taxonomy & Evidence-Gap Analysis for Quantitative Body MRI in Adaptive Radiotherapy

Reproducible code, evidence-gap statistics, synthetic UQ demonstrations, and automated tests for quantitative body MRI uncertainty quantification (UQ) in MR-guided adaptive radiotherapy (MRgART).

## Scope

- **Quantitative body MRI UQ paradigms:** Classical Frequentist / Fisher–CRLB / bootstrap, Bayesian MCMC / hierarchical / variational inference, amortized deep learning / simulation-based inference (SBI), and distribution-free conformal prediction + signal-space OOD abstention gates.
- **PRISMA screening & 3D evidence-gap matrix:** Reproducible classification and statistical analysis (`scripts/build_evidence_matrix.py`) over 113 primary literature records across three orthogonal axes (UQ Paradigm $\times$ Clinical Domain $\times$ Validation Type), including PCG64(42) deterministic bootstrap 95% CIs ($B = 2{,}000$), exact fixed-marginal permutation tests ($M = 10{,}000$), and Fisher's exact tests.
- **Synthetic pedagogical demonstrations:** Analytical and Monte Carlo UQ paradigm comparisons and RT propagation scripts (`scripts/make_review_figures.py`, `scripts/make_evidence_gap_figure.py`) using purely synthetic models with zero patient or clinical data.

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `scripts/build_evidence_matrix.py` | Deterministic PRISMA screening flow and 3D evidence-gap statistical pipeline (`PCG64`, seed `42`) |
| `scripts/make_review_figures.py` | Synthetic pedagogical UQ paradigm comparison and RT propagation figure generator |
| `scripts/make_evidence_gap_figure.py` | Evidence-gap matrix visualization script driven from `results/prisma_evidence_gap.json` |
| `results/prisma_evidence_gap.json` | Serialized PRISMA flow, contingency matrices, Fisher tests, bootstrap CIs, and `core_sha256` |
| `results/prisma_evidence_gap.sha256` | SHA-256 checksum for `results/prisma_evidence_gap.json` |
| `TAXONOMY.md`, `SURVEY.md`, `ASSUMPTIONS.md` | Taxonomy structure, synthesis notes, reporting checklist (C1–C8), and scope boundaries |
| `reproduce.sh`, `tests/` | One-command offline reproduction script and automated `pytest` verification suite |

## Offline Reproduction

```bash
bash reproduce.sh
```

This runs:
1. `python3 scripts/build_evidence_matrix.py` — regenerates and verifies `results/prisma_evidence_gap.json` and `results/prisma_evidence_gap.sha256` deterministically (`PCG64`, seed `42`).
2. `pytest -q` — executes the unit test suite verifying PRISMA conservation, matrix marginal invariants, bootstrap CI monotonicity, and SHA-256 determinism.
