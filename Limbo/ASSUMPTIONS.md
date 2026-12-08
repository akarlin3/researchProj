# ASSUMPTIONS.md — Limbo scope, distinctness, and design pins

**Limbo is a broad _field survey and evidence-gap benchmark_** of trustworthy uncertainty quantification (UQ) for
quantitative/diffusion body MRI and its decision-use in MR-guided adaptive radiotherapy. Its
contribution is **synthesis, taxonomy, and quantitative gap-identification** — not new clinical measurements.

## Scope & Data Hygiene

| item | value |
|---|---|
| Scope | Quantitative body MRI UQ taxonomy, PRISMA screening flow, 3D evidence-gap matrix (`results/prisma_evidence_gap.json`), and synthetic analytical/Monte Carlo UQ demonstrations. |
| Standalone value | **Trigger-independent.** Self-contained taxonomy and reproducible evidence-gap analysis. |
| Clean IP | Published literature metadata and purely synthetic analytical/Monte Carlo models only. Zero patient, clinical, or proprietary data in tree or history. |

## Scope boundary (CP0)

**IN.** (a) Trustworthiness/calibration of *uncertainty estimates* for quantitative & diffusion
body MRI — IVIM/DWI/DKI, DCE/DSC perfusion, relaxometry: CRLB/Fisher, Bayesian posteriors,
bootstrap, conformal prediction, deep-learning UQ (ensembles, MC-dropout, evidential), test–retest
repeatability (QIBA), coverage/calibration metrics. (b) The decision-use of those quantitative
biomarkers + their uncertainty in MR-guided adaptive radiotherapy (MR-Linac / MRgART): response-
adaptive dose, dose painting, gating/triggering, robust re-optimisation under biomarker uncertainty.

**OUT.** Non-quantitative/qualitative MRI; brain-only neuro work; generic computer-vision UQ with no
quantitative-MRI tie; reconstruction UQ that never reaches a parameter map; radiotherapy that is not
MR-guided; and unpublished results as primary content.

## Distinctness from Augur (CP0 gate — verdict: SEPARABLE)

Limbo and Augur deliberately share the **trust → value-of-information → action** spine while remaining distinct:
Limbo organizes the **external literature** along a neutral classification axis and quantitative 3D evidence-gap matrix,
rather than summarizing a single research group's internal program.

## Corpus & Determinism Discipline

- Every record in the 113-study classification corpus carries a verified primary source identifier and publication year.
- All resampling (B = 2,000 bootstrap 95% CIs) and exact fixed-marginal contingency permutation tests (M = 10,000) use
  `numpy.random.Generator(numpy.random.PCG64(42))` and are locked by `results/prisma_evidence_gap.sha256`.
