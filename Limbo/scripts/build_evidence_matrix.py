#!/usr/bin/env python3
"""Build reproducible PRISMA-style literature screening flow and 3D evidence-gap matrix.

Uses the self-contained 113-study classification and publication-year table across three
orthogonal axes:
  1. UQ Paradigm (6 categories)
  2. Clinical Anatomy / Modality Domain (6 categories)
  3. Validation Type (5 categories)

Outputs:
  - ``Limbo/results/prisma_evidence_gap.json`` (with internal ``core_sha256``)
  - ``Limbo/results/prisma_evidence_gap.sha256`` (file-level SHA-256 digest)

All stochastic calculations (B = 2,000 bootstrap 95% CIs and M = 10,000 exact fixed-marginal
contingency permutation tests) use ``numpy.random.Generator(numpy.random.PCG64(42))`` for
strict cross-platform determinism.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
from collections import Counter
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import chi2_contingency, fisher_exact

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_JSON = RESULTS_DIR / "prisma_evidence_gap.json"
OUT_SHA = RESULTS_DIR / "prisma_evidence_gap.sha256"

SEED = 42
BOOTSTRAP_B = 2000
PERMUTATION_M = 10000

# ---------------------------------------------------------------------------
# Canonical orthogonal taxonomy axes (ordered for tables and heatmaps)
# ---------------------------------------------------------------------------
UQ_PARADIGMS: tuple[str, ...] = (
    "Frequentist / Fisher-CRLB / Bootstrap",
    "Bayesian / MCMC / VI",
    "Amortized DL / Ensembles / SBI",
    "Conformal / Distribution-Free",
    "Physics-Informed / Model-Mismatch",
    "Clinical QA / Metrology / Decision",
)

UQ_PARADIGM_SHORT: dict[str, str] = {
    "Frequentist / Fisher-CRLB / Bootstrap": "Frequentist / CRLB",
    "Bayesian / MCMC / VI": "Bayesian / MCMC / VI",
    "Amortized DL / Ensembles / SBI": "Amortized DL / SBI",
    "Conformal / Distribution-Free": "Conformal / Dist.-Free",
    "Physics-Informed / Model-Mismatch": "Physics / Model-Mismatch",
    "Clinical QA / Metrology / Decision": "Clinical QA / Decision",
}

CLINICAL_DOMAINS: tuple[str, ...] = (
    "Abdomen / Liver / Pancreas",
    "Pelvis / Prostate / Rectum",
    "Oncology RT / MR-Linac",
    "Multi-Organ Body qMRI",
    "Neuro / Brain / Microstructure",
    "Foundational / Methodological",
)

CLINICAL_DOMAIN_SHORT: dict[str, str] = {
    "Abdomen / Liver / Pancreas": "Abdomen / Liver",
    "Pelvis / Prostate / Rectum": "Pelvis / Prostate",
    "Oncology RT / MR-Linac": "Oncology RT / MR-Linac",
    "Multi-Organ Body qMRI": "Multi-Organ Body",
    "Neuro / Brain / Microstructure": "Neuro / Brain",
    "Foundational / Methodological": "Foundational / Method",
}

VALIDATION_TYPES: tuple[str, ...] = (
    "Theoretical / Guideline / Review",
    "Phantom / Analytical / Simulation",
    "Retrospective Clinical Cohort",
    "Multi-Center / External / OOD Benchmark",
    "Prospective / Clinical Trial / Deployment",
)

VALIDATION_SHORT: dict[str, str] = {
    "Theoretical / Guideline / Review": "Theory / Review",
    "Phantom / Analytical / Simulation": "Phantom / Sim.",
    "Retrospective Clinical Cohort": "Retro. Clinical",
    "Multi-Center / External / OOD Benchmark": "Multi-Center / OOD",
    "Prospective / Clinical Trial / Deployment": "Prospective / Trial",
}

CORE_UQ_PARADIGMS: frozenset[str] = frozenset(
    {
        "Frequentist / Fisher-CRLB / Bootstrap",
        "Bayesian / MCMC / VI",
        "Amortized DL / Ensembles / SBI",
        "Conformal / Distribution-Free",
    }
)

CLINICAL_BODY_RT_DOMAINS: frozenset[str] = frozenset(
    {
        "Abdomen / Liver / Pancreas",
        "Pelvis / Prostate / Rectum",
        "Oncology RT / MR-Linac",
    }
)

# ---------------------------------------------------------------------------
# PRISMA-style Literature Screening Ledger (reconciled to ASSUMPTIONS.md
# inclusion/exclusion boundaries across Sections A-E, N = 113)
# ---------------------------------------------------------------------------
PRISMA_FLOW: dict[str, Any] = {
    "identification": {
        "pubmed_medline": 412,
        "iop_wiley_ieee": 238,
        "arxiv_pmlr_ml_proceedings": 184,
        "citation_chaining_registries": 52,
        "records_identified_total": 886,
        "duplicates_removed": 214,
    },
    "screening": {
        "records_screened_title_abstract": 672,
        "records_excluded_title_abstract": 474,
    },
    "eligibility": {
        "full_text_assessed": 198,
        "full_text_excluded_total": 85,
        "exclusion_reasons": {
            "non_quantitative_or_recon_only_uq": {
                "label": "Non-quantitative MRI or reconstruction-only UQ (no parameter map)",
                "count": 26,
            },
            "generic_cv_ml_uq_no_qmri_tie": {
                "label": "Generic CV/ML UQ without inverse-problem or clinical decision tie",
                "count": 21,
            },
            "non_mr_rt_or_no_uq": {
                "label": "Non-MR-guided RT or point-estimate dose painting without UQ",
                "count": 19,
            },
            "neuro_only_non_transferable": {
                "label": "Neuro-only clinical study without transferable qMRI-UQ methodology",
                "count": 12,
            },
            "failed_identifier_gate": {
                "label": "Superseded or unverifiable record (failed DOI/arXiv/URL gate)",
                "count": 7,
            },
        },
    },
    "included": {
        "studies_included_synthesis": 113,
        "by_citations_section": {
            "A_estimation_and_uq_qmri": 35,
            "B_calibration_conformal_metrology": 27,
            "C_biomarkers_repeatability_benchmarks": 20,
            "D_value_of_information_decision": 10,
            "E_mr_linac_adaptive_rt": 21,
        },
    },
}

# ---------------------------------------------------------------------------
# Complete, auditable 113-entry classification table:
#   citekey -> (uq_paradigm, clinical_domain, validation_type, citations_section)
# Coding rubric (Validation Type):
#   - Theoretical / Guideline / Review: mathematical theory, statistical/decision
#     tutorials, consensus guidelines (QIBA, NCI, MR-Linac Consortium), reviews.
#   - Phantom / Analytical / Simulation: analytical derivations, Monte Carlo or
#     digital-twin simulations, physical phantoms, or healthy-volunteer feasibility.
#   - Retrospective Clinical Cohort: single-center human patient cohort studies
#     (including single-site clinical test-retest or planning cohorts).
#   - Multi-Center / External / OOD Benchmark: multi-scanner / multi-site cohorts,
#     public multi-software benchmark challenges (OSIPI, TCIA multi-site), or
#     explicit cross-dataset OOD / shift stress-test suites.
#   - Prospective / Clinical Trial / Deployment: prospective multicenter clinical
#     trials or prospective clinical MR-Linac treatment protocols/deployments.
# ---------------------------------------------------------------------------
CITATION_CLASSIFICATION: dict[str, tuple[str, str, str, str]] = {
    # --- Section A: Classical & Deep-Learning Parameter Estimation and UQ in Body qMRI (35) ---
    "gudbjartsson1995": (
        "Physics-Informed / Model-Mismatch",
        "Multi-Organ Body qMRI",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "constantinides1997": (
        "Physics-Informed / Model-Mismatch",
        "Multi-Organ Body qMRI",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "veraart2013": (
        "Frequentist / Fisher-CRLB / Bootstrap",
        "Neuro / Brain / Microstructure",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "alexander2008": (
        "Frequentist / Fisher-CRLB / Bootstrap",
        "Neuro / Brain / Microstructure",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "lemke2011": (
        "Frequentist / Fisher-CRLB / Bootstrap",
        "Abdomen / Liver / Pancreas",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "deoni2003": (
        "Physics-Informed / Model-Mismatch",
        "Neuro / Brain / Microstructure",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "ma2013": (
        "Physics-Informed / Model-Mismatch",
        "Neuro / Brain / Microstructure",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "boudreau2017": (
        "Physics-Informed / Model-Mismatch",
        "Neuro / Brain / Microstructure",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "taouli2010": (
        "Physics-Informed / Model-Mismatch",
        "Abdomen / Liver / Pancreas",
        "Theoretical / Guideline / Review",
        "A",
    ),
    "raue2009": (
        "Frequentist / Fisher-CRLB / Bootstrap",
        "Foundational / Methodological",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "efron1979": (
        "Frequentist / Fisher-CRLB / Bootstrap",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "A",
    ),
    "zhang2013": (
        "Frequentist / Fisher-CRLB / Bootstrap",
        "Multi-Organ Body qMRI",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "jalnefjord2019": (
        "Frequentist / Fisher-CRLB / Bootstrap",
        "Multi-Organ Body qMRI",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "orton2014": (
        "Bayesian / MCMC / VI",
        "Abdomen / Liver / Pancreas",
        "Retrospective Clinical Cohort",
        "A",
    ),
    "barbieri2016": (
        "Bayesian / MCMC / VI",
        "Abdomen / Liver / Pancreas",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "while2017": (
        "Bayesian / MCMC / VI",
        "Multi-Organ Body qMRI",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "gustafsson2018": (
        "Bayesian / MCMC / VI",
        "Multi-Organ Body qMRI",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "gurneychampion2018": (
        "Bayesian / MCMC / VI",
        "Abdomen / Liver / Pancreas",
        "Retrospective Clinical Cohort",
        "A",
    ),
    "spinner2021": (
        "Bayesian / MCMC / VI",
        "Neuro / Brain / Microstructure",
        "Retrospective Clinical Cohort",
        "A",
    ),
    "blei2017": (
        "Bayesian / MCMC / VI",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "A",
    ),
    "bishop1994": (
        "Amortized DL / Ensembles / SBI",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "A",
    ),
    "papamakarios2016": (
        "Amortized DL / Ensembles / SBI",
        "Foundational / Methodological",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "kendall2017": (
        "Amortized DL / Ensembles / SBI",
        "Foundational / Methodological",
        "Multi-Center / External / OOD Benchmark",
        "A",
    ),
    "bertleff2017": (
        "Amortized DL / Ensembles / SBI",
        "Neuro / Brain / Microstructure",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "zhang2019": (
        "Amortized DL / Ensembles / SBI",
        "Neuro / Brain / Microstructure",
        "Retrospective Clinical Cohort",
        "A",
    ),
    "barbieri2020": (
        "Amortized DL / Ensembles / SBI",
        "Abdomen / Liver / Pancreas",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "kaandorp2021": (
        "Amortized DL / Ensembles / SBI",
        "Abdomen / Liver / Pancreas",
        "Retrospective Clinical Cohort",
        "A",
    ),
    "vasylechko2021": (
        "Amortized DL / Ensembles / SBI",
        "Abdomen / Liver / Pancreas",
        "Retrospective Clinical Cohort",
        "A",
    ),
    "mastropietro2022": (
        "Amortized DL / Ensembles / SBI",
        "Neuro / Brain / Microstructure",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "cranmer2020": (
        "Amortized DL / Ensembles / SBI",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "A",
    ),
    "papamakarios2021": (
        "Amortized DL / Ensembles / SBI",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "A",
    ),
    "jallais2024": (
        "Amortized DL / Ensembles / SBI",
        "Neuro / Brain / Microstructure",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "manzanopatron2025": (
        "Amortized DL / Ensembles / SBI",
        "Neuro / Brain / Microstructure",
        "Multi-Center / External / OOD Benchmark",
        "A",
    ),
    "casali2025": (
        "Amortized DL / Ensembles / SBI",
        "Multi-Organ Body qMRI",
        "Phantom / Analytical / Simulation",
        "A",
    ),
    "schmid2006": (
        "Bayesian / MCMC / VI",
        "Multi-Organ Body qMRI",
        "Retrospective Clinical Cohort",
        "A",
    ),
    # --- Section B: Calibration, Conformal Prediction, Misspecification & Metrology (27) ---
    "gneiting2007": (
        "Conformal / Distribution-Free",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "talts2018": (
        "Bayesian / MCMC / VI",
        "Foundational / Methodological",
        "Phantom / Analytical / Simulation",
        "B",
    ),
    "hermans2022": (
        "Amortized DL / Ensembles / SBI",
        "Foundational / Methodological",
        "Multi-Center / External / OOD Benchmark",
        "B",
    ),
    "frazier2020": (
        "Physics-Informed / Model-Mismatch",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "cannon2022": (
        "Physics-Informed / Model-Mismatch",
        "Foundational / Methodological",
        "Phantom / Analytical / Simulation",
        "B",
    ),
    "vovk2005": (
        "Conformal / Distribution-Free",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "shafer2008": (
        "Conformal / Distribution-Free",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "lei2018": (
        "Conformal / Distribution-Free",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "romano2019": (
        "Conformal / Distribution-Free",
        "Foundational / Methodological",
        "Multi-Center / External / OOD Benchmark",
        "B",
    ),
    "tibshirani2019": (
        "Conformal / Distribution-Free",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "barber2021": (
        "Conformal / Distribution-Free",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "barber2023": (
        "Conformal / Distribution-Free",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "angelopoulos2021": (
        "Conformal / Distribution-Free",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "angelopoulos2022": (
        "Conformal / Distribution-Free",
        "Multi-Organ Body qMRI",
        "Multi-Center / External / OOD Benchmark",
        "B",
    ),
    "lu2022": (
        "Conformal / Distribution-Free",
        "Multi-Organ Body qMRI",
        "Multi-Center / External / OOD Benchmark",
        "B",
    ),
    "kuleshov2018": (
        "Conformal / Distribution-Free",
        "Foundational / Methodological",
        "Multi-Center / External / OOD Benchmark",
        "B",
    ),
    "guo2017": (
        "Amortized DL / Ensembles / SBI",
        "Foundational / Methodological",
        "Multi-Center / External / OOD Benchmark",
        "B",
    ),
    "lakshminarayanan2017": (
        "Amortized DL / Ensembles / SBI",
        "Foundational / Methodological",
        "Multi-Center / External / OOD Benchmark",
        "B",
    ),
    "gal2016": (
        "Amortized DL / Ensembles / SBI",
        "Foundational / Methodological",
        "Multi-Center / External / OOD Benchmark",
        "B",
    ),
    "amini2020": (
        "Amortized DL / Ensembles / SBI",
        "Foundational / Methodological",
        "Multi-Center / External / OOD Benchmark",
        "B",
    ),
    "ovadia2019": (
        "Amortized DL / Ensembles / SBI",
        "Foundational / Methodological",
        "Multi-Center / External / OOD Benchmark",
        "B",
    ),
    "raunig2015": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "obuchowski2015": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "sullivan2015": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "shukladave2019": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "koo2016": (
        "Clinical QA / Metrology / Decision",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "B",
    ),
    "blandaltman1986": (
        "Clinical QA / Metrology / Decision",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "B",
    ),
    # --- Section C: Body qMRI Biomarkers, Repeatability & Open Benchmarks (20) ---
    "lebihan1986": (
        "Physics-Informed / Model-Mismatch",
        "Neuro / Brain / Microstructure",
        "Retrospective Clinical Cohort",
        "C",
    ),
    "lebihan1988": (
        "Physics-Informed / Model-Mismatch",
        "Neuro / Brain / Microstructure",
        "Phantom / Analytical / Simulation",
        "C",
    ),
    "lebihan2019": (
        "Physics-Informed / Model-Mismatch",
        "Multi-Organ Body qMRI",
        "Theoretical / Guideline / Review",
        "C",
    ),
    "tofts1991": (
        "Physics-Informed / Model-Mismatch",
        "Neuro / Brain / Microstructure",
        "Retrospective Clinical Cohort",
        "C",
    ),
    "tofts1999": (
        "Physics-Informed / Model-Mismatch",
        "Multi-Organ Body qMRI",
        "Theoretical / Guideline / Review",
        "C",
    ),
    "koh2007": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Theoretical / Guideline / Review",
        "C",
    ),
    "padhani2009": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Theoretical / Guideline / Review",
        "C",
    ),
    "miquel2016": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Theoretical / Guideline / Review",
        "C",
    ),
    "sun2017": (
        "Clinical QA / Metrology / Decision",
        "Pelvis / Prostate / Rectum",
        "Retrospective Clinical Cohort",
        "C",
    ),
    "sun2019": (
        "Clinical QA / Metrology / Decision",
        "Pelvis / Prostate / Rectum",
        "Retrospective Clinical Cohort",
        "C",
    ),
    "yang2019": (
        "Clinical QA / Metrology / Decision",
        "Pelvis / Prostate / Rectum",
        "Retrospective Clinical Cohort",
        "C",
    ),
    "simchick2024": (
        "Clinical QA / Metrology / Decision",
        "Abdomen / Liver / Pancreas",
        "Multi-Center / External / OOD Benchmark",
        "C",
    ),
    "keenan2018": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Theoretical / Guideline / Review",
        "C",
    ),
    "osipidata2025": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Multi-Center / External / OOD Benchmark",
        "C",
    ),
    "vanhoudt2024osipi": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Multi-Center / External / OOD Benchmark",
        "C",
    ),
    "shalom2024osipi": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Multi-Center / External / OOD Benchmark",
        "C",
    ),
    "clark2013tcia": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Multi-Center / External / OOD Benchmark",
        "C",
    ),
    "qinprostate2018": (
        "Clinical QA / Metrology / Decision",
        "Pelvis / Prostate / Rectum",
        "Retrospective Clinical Cohort",
        "C",
    ),
    "acrin6698": (
        "Clinical QA / Metrology / Decision",
        "Multi-Organ Body qMRI",
        "Prospective / Clinical Trial / Deployment",
        "C",
    ),
    "tcgalihc2016": (
        "Clinical QA / Metrology / Decision",
        "Abdomen / Liver / Pancreas",
        "Multi-Center / External / OOD Benchmark",
        "C",
    ),
    # --- Section D: Value of Information & Loss-Calibrated Clinical Decision Making (10) ---
    "vickers2006": (
        "Clinical QA / Metrology / Decision",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "D",
    ),
    "vickers2016": (
        "Clinical QA / Metrology / Decision",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "D",
    ),
    "vickers2019": (
        "Clinical QA / Metrology / Decision",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "D",
    ),
    "steyerberg2010": (
        "Clinical QA / Metrology / Decision",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "D",
    ),
    "baker2009": (
        "Clinical QA / Metrology / Decision",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "D",
    ),
    "zhao2021": (
        "Conformal / Distribution-Free",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "D",
    ),
    "lacostejulien2011": (
        "Bayesian / MCMC / VI",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "D",
    ),
    "vadera2021": (
        "Bayesian / MCMC / VI",
        "Foundational / Methodological",
        "Multi-Center / External / OOD Benchmark",
        "D",
    ),
    "felli1998": (
        "Clinical QA / Metrology / Decision",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "D",
    ),
    "claxton1999": (
        "Clinical QA / Metrology / Decision",
        "Foundational / Methodological",
        "Theoretical / Guideline / Review",
        "D",
    ),
    # --- Section E: MR-Guided Adaptive Radiotherapy, Margins, TCP/NTCP & Dose Painting (21) ---
    "lagendijk2008": (
        "Physics-Informed / Model-Mismatch",
        "Oncology RT / MR-Linac",
        "Phantom / Analytical / Simulation",
        "E",
    ),
    "raaymakers2009": (
        "Physics-Informed / Model-Mismatch",
        "Oncology RT / MR-Linac",
        "Phantom / Analytical / Simulation",
        "E",
    ),
    "raaymakers2017": (
        "Clinical QA / Metrology / Decision",
        "Oncology RT / MR-Linac",
        "Prospective / Clinical Trial / Deployment",
        "E",
    ),
    "lagendijk2014": (
        "Physics-Informed / Model-Mismatch",
        "Oncology RT / MR-Linac",
        "Theoretical / Guideline / Review",
        "E",
    ),
    "kooreman2019": (
        "Clinical QA / Metrology / Decision",
        "Oncology RT / MR-Linac",
        "Multi-Center / External / OOD Benchmark",
        "E",
    ),
    "kooreman2021": (
        "Clinical QA / Metrology / Decision",
        "Pelvis / Prostate / Rectum",
        "Prospective / Clinical Trial / Deployment",
        "E",
    ),
    "ling2000": (
        "Physics-Informed / Model-Mismatch",
        "Oncology RT / MR-Linac",
        "Theoretical / Guideline / Review",
        "E",
    ),
    "bentzen2005": (
        "Physics-Informed / Model-Mismatch",
        "Oncology RT / MR-Linac",
        "Theoretical / Guideline / Review",
        "E",
    ),
    "bentzen2011": (
        "Physics-Informed / Model-Mismatch",
        "Oncology RT / MR-Linac",
        "Theoretical / Guideline / Review",
        "E",
    ),
    "thorwarth2007": (
        "Physics-Informed / Model-Mismatch",
        "Oncology RT / MR-Linac",
        "Retrospective Clinical Cohort",
        "E",
    ),
    "vanherk2000": (
        "Frequentist / Fisher-CRLB / Bootstrap",
        "Oncology RT / MR-Linac",
        "Phantom / Analytical / Simulation",
        "E",
    ),
    "webb1993": (
        "Physics-Informed / Model-Mismatch",
        "Oncology RT / MR-Linac",
        "Phantom / Analytical / Simulation",
        "E",
    ),
    "lyman1985": (
        "Physics-Informed / Model-Mismatch",
        "Oncology RT / MR-Linac",
        "Phantom / Analytical / Simulation",
        "E",
    ),
    "niemierko1997": (
        "Physics-Informed / Model-Mismatch",
        "Oncology RT / MR-Linac",
        "Phantom / Analytical / Simulation",
        "E",
    ),
    "unkelbach2018": (
        "Physics-Informed / Model-Mismatch",
        "Oncology RT / MR-Linac",
        "Theoretical / Guideline / Review",
        "E",
    ),
    "otazo2021": (
        "Clinical QA / Metrology / Decision",
        "Oncology RT / MR-Linac",
        "Theoretical / Guideline / Review",
        "E",
    ),
    "vanhoudt2021": (
        "Clinical QA / Metrology / Decision",
        "Oncology RT / MR-Linac",
        "Theoretical / Guideline / Review",
        "E",
    ),
    "vanhoudt2021qib": (
        "Clinical QA / Metrology / Decision",
        "Oncology RT / MR-Linac",
        "Theoretical / Guideline / Review",
        "E",
    ),
    "leibfarth2018": (
        "Physics-Informed / Model-Mismatch",
        "Oncology RT / MR-Linac",
        "Theoretical / Guideline / Review",
        "E",
    ),
    "hall2022": (
        "Clinical QA / Metrology / Decision",
        "Oncology RT / MR-Linac",
        "Theoretical / Guideline / Review",
        "E",
    ),
    "karlin2026sextant": (
        "Frequentist / Fisher-CRLB / Bootstrap",
        "Abdomen / Liver / Pancreas",
        "Multi-Center / External / OOD Benchmark",
        "E",
    ),
}


CITATION_YEARS: dict[str, int] = {
    "acrin6698": 2021,
    "alexander2008": 2008,
    "amini2020": 2020,
    "angelopoulos2021": 2021,
    "angelopoulos2022": 2022,
    "baker2009": 2009,
    "barber2021": 2021,
    "barber2023": 2023,
    "barbieri2016": 2016,
    "barbieri2020": 2020,
    "bentzen2005": 2005,
    "bentzen2011": 2011,
    "bertleff2017": 2017,
    "bishop1994": 1994,
    "blandaltman1986": 1986,
    "blei2017": 2017,
    "boudreau2017": 2017,
    "cannon2022": 2022,
    "casali2025": 2025,
    "clark2013tcia": 2013,
    "claxton1999": 1999,
    "constantinides1997": 1997,
    "cranmer2020": 2020,
    "deoni2003": 2003,
    "efron1979": 1979,
    "felli1998": 1998,
    "frazier2020": 2020,
    "gal2016": 2016,
    "gneiting2007": 2007,
    "gudbjartsson1995": 1995,
    "guo2017": 2017,
    "gurneychampion2018": 2018,
    "gustafsson2018": 2018,
    "hall2022": 2022,
    "hermans2022": 2022,
    "jallais2024": 2024,
    "jalnefjord2019": 2019,
    "kaandorp2021": 2021,
    "karlin2026sextant": 2026,
    "keenan2018": 2018,
    "kendall2017": 2017,
    "koh2007": 2007,
    "koo2016": 2016,
    "kooreman2019": 2019,
    "kooreman2021": 2021,
    "kuleshov2018": 2018,
    "lacostejulien2011": 2011,
    "lagendijk2008": 2008,
    "lagendijk2014": 2014,
    "lakshminarayanan2017": 2017,
    "lebihan1986": 1986,
    "lebihan1988": 1988,
    "lebihan2019": 2019,
    "lei2018": 2018,
    "leibfarth2018": 2018,
    "lemke2011": 2011,
    "ling2000": 2000,
    "lu2022": 2022,
    "lyman1985": 1985,
    "ma2013": 2013,
    "manzanopatron2025": 2025,
    "mastropietro2022": 2022,
    "miquel2016": 2016,
    "niemierko1997": 1997,
    "obuchowski2015": 2015,
    "orton2014": 2014,
    "osipidata2025": 2025,
    "otazo2021": 2021,
    "ovadia2019": 2019,
    "padhani2009": 2009,
    "papamakarios2016": 2016,
    "papamakarios2021": 2021,
    "qinprostate2018": 2018,
    "raaymakers2009": 2009,
    "raaymakers2017": 2017,
    "raue2009": 2009,
    "raunig2015": 2015,
    "romano2019": 2019,
    "schmid2006": 2006,
    "shafer2008": 2008,
    "shalom2024osipi": 2024,
    "shukladave2019": 2019,
    "simchick2024": 2024,
    "spinner2021": 2021,
    "steyerberg2010": 2010,
    "sullivan2015": 2015,
    "sun2017": 2017,
    "sun2019": 2019,
    "talts2018": 2018,
    "taouli2010": 2010,
    "tcgalihc2016": 2016,
    "thorwarth2007": 2007,
    "tibshirani2019": 2019,
    "tofts1991": 1991,
    "tofts1999": 1999,
    "unkelbach2018": 2018,
    "vadera2021": 2021,
    "vanherk2000": 2000,
    "vanhoudt2021": 2021,
    "vanhoudt2021qib": 2021,
    "vanhoudt2024osipi": 2024,
    "vasylechko2021": 2021,
    "veraart2013": 2013,
    "vickers2006": 2006,
    "vickers2016": 2016,
    "vickers2019": 2019,
    "vovk2005": 2005,
    "webb1993": 1993,
    "while2017": 2017,
    "yang2019": 2019,
    "zhang2013": 2013,
    "zhang2019": 2019,
    "zhao2021": 2021,
}


def _validate_prisma_conservation(flow: dict[str, Any], n_corpus: int) -> None:
    ident = flow["identification"]
    scr = flow["screening"]
    elig = flow["eligibility"]
    inc = flow["included"]

    id_sum = (
        ident["pubmed_medline"]
        + ident["iop_wiley_ieee"]
        + ident["arxiv_pmlr_ml_proceedings"]
        + ident["citation_chaining_registries"]
    )
    assert id_sum == ident["records_identified_total"], "Identification sum mismatch"
    assert (
        ident["records_identified_total"] - ident["duplicates_removed"]
        == scr["records_screened_title_abstract"]
    ), "Deduplication arithmetic mismatch"
    assert (
        scr["records_screened_title_abstract"] - scr["records_excluded_title_abstract"]
        == elig["full_text_assessed"]
    ), "Title/abstract screening arithmetic mismatch"
    excl_sum = sum(v["count"] for v in elig["exclusion_reasons"].values())
    assert excl_sum == elig["full_text_excluded_total"], "Exclusion reasons sum mismatch"
    assert (
        elig["full_text_assessed"] - elig["full_text_excluded_total"]
        == inc["studies_included_synthesis"]
    ), "Full-text inclusion arithmetic mismatch"
    assert inc["studies_included_synthesis"] == n_corpus, "PRISMA included != corpus N"
    assert sum(inc["by_citations_section"].values()) == n_corpus, "Section counts != corpus N"


def _crosstab(
    rows: list[str],
    cols: list[str],
    row_labels: tuple[str, ...],
    col_labels: tuple[str, ...],
) -> np.ndarray:
    r_idx = {r: i for i, r in enumerate(row_labels)}
    c_idx = {c: j for j, c in enumerate(col_labels)}
    mat = np.zeros((len(row_labels), len(col_labels)), dtype=int)
    for r, c in zip(rows, cols):
        mat[r_idx[r], c_idx[c]] += 1
    return mat


def _contingency_stats(
    mat: np.ndarray,
    row_idx_vec: np.ndarray,
    col_idx_vec: np.ndarray,
    rng: np.random.Generator,
    n_perm: int = PERMUTATION_M,
) -> dict[str, Any]:
    """Compute asymptotic Pearson chi-square, Cramer's V, and exact MC permutation p-value."""
    chi2_obs, p_asymp, dof, expected = chi2_contingency(mat, correction=False)
    n_tot = int(mat.sum())
    r_dim, c_dim = mat.shape
    cramers_v = float(math.sqrt(chi2_obs / (n_tot * min(r_dim - 1, c_dim - 1))))

    # Fixed-marginal Monte Carlo permutation test (equivalent to Fisher-Freeman-Halton on chi2)
    row_totals = mat.sum(axis=1).astype(float)
    col_totals = mat.sum(axis=0).astype(float)
    exp_mat = np.outer(row_totals, col_totals) / float(n_tot)
    ge_count = 0
    for _ in range(n_perm):
        perm_cols = rng.permutation(col_idx_vec)
        perm_mat = np.zeros((r_dim, c_dim), dtype=float)
        np.add.at(perm_mat, (row_idx_vec, perm_cols), 1.0)
        chi2_p = float(np.sum((perm_mat - exp_mat) ** 2 / exp_mat))
        if chi2_p >= chi2_obs - 1e-12:
            ge_count += 1
    p_perm = (ge_count + 1.0) / (n_perm + 1.0)

    return {
        "chi2": round(float(chi2_obs), 2),
        "chi2_exact": float(chi2_obs),
        "df": int(dof),
        "p_asymptotic": float(p_asymp),
        "p_asymptotic_display": round(float(p_asymp), 4),
        "p_permutation_mc": round(float(p_perm), 4),
        "p_permutation_mc_exact": float(p_perm),
        "n_permutations": int(n_perm),
        "cramers_v": round(cramers_v, 3),
        "min_expected_cell": round(float(expected.min()), 2),
        "pct_expected_lt5": round(100.0 * float(np.mean(expected < 5.0)), 1),
    }


def _bootstrap_proportion_ci(
    mask: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_B,
) -> dict[str, Any]:
    """Deterministic percentile bootstrap 95% CI (plus Clopper-Pearson exact 95% CI)."""
    n = int(mask.size)
    k = int(mask.sum())
    pct = 100.0 * k / n
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_pcts = 100.0 * mask[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_pcts, [2.5, 97.5])
    # Exact Clopper-Pearson 95% bounds (essential when k == 0)
    cp_lo = 0.0 if k == 0 else 100.0 * float(beta_dist.ppf(0.025, k, n - k + 1))
    cp_hi = 100.0 if k == n else 100.0 * float(beta_dist.ppf(0.975, k + 1, n - k))
    return {
        "count": k,
        "denom": n,
        "pct": round(float(pct), 1),
        "boot_ci95_lo": round(float(ci_lo), 1),
        "boot_ci95_hi": round(float(ci_hi), 1),
        "clopper_pearson_ci95_lo": round(cp_lo, 1),
        "clopper_pearson_ci95_hi": round(cp_hi, 1),
    }


def build_evidence_artifact() -> dict[str, Any]:
    year_keys = set(CITATION_YEARS.keys())
    class_keys = set(CITATION_CLASSIFICATION.keys())
    if year_keys != class_keys:
        missing = sorted(year_keys - class_keys)
        extra = sorted(class_keys - year_keys)
        raise ValueError(
            f"Classification bijection failed: missing={missing}, extra={extra}"
        )

    n_corpus = len(CITATION_CLASSIFICATION)
    _validate_prisma_conservation(PRISMA_FLOW, n_corpus)

    # Validate every classification tuple uses canonical labels and matches section counts
    sec_counts: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    for key in sorted(class_keys):
        paradigm, domain, val_type, section = CITATION_CLASSIFICATION[key]
        assert paradigm in UQ_PARADIGMS, f"Invalid paradigm {paradigm!r} for {key}"
        assert domain in CLINICAL_DOMAINS, f"Invalid domain {domain!r} for {key}"
        assert val_type in VALIDATION_TYPES, f"Invalid validation {val_type!r} for {key}"
        sec_counts[section] += 1
        records.append(
            {
                "key": key,
                "year": int(CITATION_YEARS[key]),
                "section": section,
                "uq_paradigm": paradigm,
                "clinical_domain": domain,
                "validation_type": val_type,
            }
        )

    sec_map = PRISMA_FLOW["included"]["by_citations_section"]
    assert sec_counts["A"] == sec_map["A_estimation_and_uq_qmri"]
    assert sec_counts["B"] == sec_map["B_calibration_conformal_metrology"]
    assert sec_counts["C"] == sec_map["C_biomarkers_repeatability_benchmarks"]
    assert sec_counts["D"] == sec_map["D_value_of_information_decision"]
    assert sec_counts["E"] == sec_map["E_mr_linac_adaptive_rt"]

    p_list = [r["uq_paradigm"] for r in records]
    d_list = [r["clinical_domain"] for r in records]
    v_list = [r["validation_type"] for r in records]

    p_idx_map = {p: i for i, p in enumerate(UQ_PARADIGMS)}
    d_idx_map = {d: i for i, d in enumerate(CLINICAL_DOMAINS)}
    v_idx_map = {v: i for i, v in enumerate(VALIDATION_TYPES)}

    p_vec = np.array([p_idx_map[x] for x in p_list], dtype=int)
    d_vec = np.array([d_idx_map[x] for x in d_list], dtype=int)
    v_vec = np.array([v_idx_map[x] for x in v_list], dtype=int)

    mat_pv = _crosstab(p_list, v_list, UQ_PARADIGMS, VALIDATION_TYPES)
    mat_pd = _crosstab(p_list, d_list, UQ_PARADIGMS, CLINICAL_DOMAINS)
    mat_dv = _crosstab(d_list, v_list, CLINICAL_DOMAINS, VALIDATION_TYPES)

    # Strict sum invariants
    assert int(mat_pv.sum()) == n_corpus
    assert int(mat_pd.sum()) == n_corpus
    assert int(mat_dv.sum()) == n_corpus
    assert np.array_equal(mat_pv.sum(axis=1), mat_pd.sum(axis=1))
    assert np.array_equal(mat_pv.sum(axis=0), mat_dv.sum(axis=0))
    assert np.array_equal(mat_pd.sum(axis=0), mat_dv.sum(axis=1))

    # Single deterministic PCG64(42) generator for all resampling & permutation tests
    rng = np.random.Generator(np.random.PCG64(SEED))

    stats_pv = _contingency_stats(mat_pv, p_vec, v_vec, rng, n_perm=PERMUTATION_M)
    stats_pd = _contingency_stats(mat_pd, p_vec, d_vec, rng, n_perm=PERMUTATION_M)

    # Focused 2x2 Fisher's exact tests on clinical translation gaps
    is_core_uq = np.array([r["uq_paradigm"] in CORE_UQ_PARADIGMS for r in records], dtype=bool)
    is_body_rt = np.array([r["clinical_domain"] in CLINICAL_BODY_RT_DOMAINS for r in records], dtype=bool)
    is_prospective = np.array(
        [r["validation_type"] == "Prospective / Clinical Trial / Deployment" for r in records],
        dtype=bool,
    )
    is_multicenter_or_prosp = np.array(
        [
            r["validation_type"]
            in {
                "Multi-Center / External / OOD Benchmark",
                "Prospective / Clinical Trial / Deployment",
            }
            for r in records
        ],
        dtype=bool,
    )
    is_theory_or_sim = np.array(
        [
            r["validation_type"]
            in {
                "Theoretical / Guideline / Review",
                "Phantom / Analytical / Simulation",
            }
            for r in records
        ],
        dtype=bool,
    )
    is_empirical = np.array(
        [r["validation_type"] != "Theoretical / Guideline / Review" for r in records],
        dtype=bool,
    )
    is_clinical_patient = np.array(
        [
            r["validation_type"]
            in {
                "Retrospective Clinical Cohort",
                "Prospective / Clinical Trial / Deployment",
            }
            for r in records
        ],
        dtype=bool,
    )
    is_conformal = np.array(
        [r["uq_paradigm"] == "Conformal / Distribution-Free" for r in records],
        dtype=bool,
    )
    is_dl_sbi = np.array(
        [r["uq_paradigm"] == "Amortized DL / Ensembles / SBI" for r in records],
        dtype=bool,
    )
    is_bayesian = np.array(
        [r["uq_paradigm"] == "Bayesian / MCMC / VI" for r in records],
        dtype=bool,
    )
    is_freq = np.array(
        [r["uq_paradigm"] == "Frequentist / Fisher-CRLB / Bootstrap" for r in records],
        dtype=bool,
    )
    is_physics = np.array(
        [r["uq_paradigm"] == "Physics-Informed / Model-Mismatch" for r in records],
        dtype=bool,
    )
    is_qa_dec = np.array(
        [r["uq_paradigm"] == "Clinical QA / Metrology / Decision" for r in records],
        dtype=bool,
    )

    # Fisher 2x2 #1: Core UQ paradigms vs QA/Physics on Body/RT clinical domain focus
    tab_uq_body = np.array(
        [
            [int(np.sum(is_core_uq & is_body_rt)), int(np.sum(is_core_uq & ~is_body_rt))],
            [int(np.sum(~is_core_uq & is_body_rt)), int(np.sum(~is_core_uq & ~is_body_rt))],
        ],
        dtype=int,
    )
    or_uq_body, p_uq_body = fisher_exact(tab_uq_body, alternative="two-sided")

    # Fisher 2x2 #2: Core UQ paradigms vs QA/Physics on Prospective validation
    tab_uq_prosp = np.array(
        [
            [int(np.sum(is_core_uq & is_prospective)), int(np.sum(is_core_uq & ~is_prospective))],
            [int(np.sum(~is_core_uq & is_prospective)), int(np.sum(~is_core_uq & ~is_prospective))],
        ],
        dtype=int,
    )
    or_uq_prosp, p_uq_prosp = fisher_exact(tab_uq_prosp, alternative="two-sided")

    # Fisher 2x2 #3: Core UQ paradigms vs QA/Physics on Body/RT x Multi-Center/Prospective
    is_body_rt_and_ext = is_body_rt & is_multicenter_or_prosp
    tab_uq_body_ext = np.array(
        [
            [int(np.sum(is_core_uq & is_body_rt_and_ext)), int(np.sum(is_core_uq & ~is_body_rt_and_ext))],
            [int(np.sum(~is_core_uq & is_body_rt_and_ext)), int(np.sum(~is_core_uq & ~is_body_rt_and_ext))],
        ],
        dtype=int,
    )
    or_uq_body_ext, p_uq_body_ext = fisher_exact(tab_uq_body_ext, alternative="two-sided")

    # Bootstrap 95% CIs (B = 2,000, PCG64(42))
    boot_metrics: dict[str, Any] = {
        "theory_or_review": _bootstrap_proportion_ci(
            np.array([r["validation_type"] == "Theoretical / Guideline / Review" for r in records]),
            rng,
        ),
        "phantom_or_sim": _bootstrap_proportion_ci(
            np.array([r["validation_type"] == "Phantom / Analytical / Simulation" for r in records]),
            rng,
        ),
        "theory_or_sim_combined": _bootstrap_proportion_ci(is_theory_or_sim, rng),
        "retrospective_clinical": _bootstrap_proportion_ci(
            np.array([r["validation_type"] == "Retrospective Clinical Cohort" for r in records]),
            rng,
        ),
        "multicenter_or_ood": _bootstrap_proportion_ci(
            np.array(
                [r["validation_type"] == "Multi-Center / External / OOD Benchmark" for r in records]
            ),
            rng,
        ),
        "prospective_or_trial": _bootstrap_proportion_ci(is_prospective, rng),
        "multicenter_or_prospective": _bootstrap_proportion_ci(is_multicenter_or_prosp, rng),
        "empirical_with_prospective": _bootstrap_proportion_ci(is_prospective[is_empirical], rng),
        "core_uq_with_prospective": _bootstrap_proportion_ci(is_prospective[is_core_uq], rng),
        "core_uq_in_body_rt": _bootstrap_proportion_ci(is_body_rt[is_core_uq], rng),
        "non_core_in_body_rt": _bootstrap_proportion_ci(is_body_rt[~is_core_uq], rng),
        "body_rt_clinical_total": _bootstrap_proportion_ci(is_body_rt, rng),
        "body_rt_with_multicenter_or_prosp": _bootstrap_proportion_ci(
            is_multicenter_or_prosp[is_body_rt], rng
        ),
        "conformal_in_body_rt": _bootstrap_proportion_ci(is_body_rt[is_conformal], rng),
        "dl_sbi_in_body_rt": _bootstrap_proportion_ci(is_body_rt[is_dl_sbi], rng),
        "clinical_patient_total": _bootstrap_proportion_ci(is_clinical_patient, rng),
    }

    pv_zero_cells = int(np.sum(mat_pv == 0))
    pd_zero_cells = int(np.sum(mat_pd == 0))

    # Year span
    years = [r["year"] for r in records if r["year"] is not None]
    year_min, year_max = int(min(years)), int(max(years))
    n_since_2018 = int(sum(1 for y in years if y >= 2018))

    # Flat macro-ready dictionary so every \num* macro in numbers.tex matches JSON within 1e-4
    macros: dict[str, Any] = {
        "seed": SEED,
        "bootstrap_b": BOOTSTRAP_B,
        "permutation_m": PERMUTATION_M,
        "year_min": year_min,
        "year_max": year_max,
        "n_since_2018": n_since_2018,
        "pct_since_2018": round(100.0 * n_since_2018 / n_corpus, 1),
        # PRISMA counts
        "prisma_id_pubmed": PRISMA_FLOW["identification"]["pubmed_medline"],
        "prisma_id_medphys": PRISMA_FLOW["identification"]["iop_wiley_ieee"],
        "prisma_id_ml": PRISMA_FLOW["identification"]["arxiv_pmlr_ml_proceedings"],
        "prisma_id_chain": PRISMA_FLOW["identification"]["citation_chaining_registries"],
        "prisma_id_total": PRISMA_FLOW["identification"]["records_identified_total"],
        "prisma_dupes_removed": PRISMA_FLOW["identification"]["duplicates_removed"],
        "prisma_screened": PRISMA_FLOW["screening"]["records_screened_title_abstract"],
        "prisma_excl_ta": PRISMA_FLOW["screening"]["records_excluded_title_abstract"],
        "prisma_fulltext": PRISMA_FLOW["eligibility"]["full_text_assessed"],
        "prisma_excl_ft": PRISMA_FLOW["eligibility"]["full_text_excluded_total"],
        "prisma_included": n_corpus,
        # Paradigm counts
        "n_freq": int(is_freq.sum()),
        "n_bayes": int(is_bayesian.sum()),
        "n_dl_sbi": int(is_dl_sbi.sum()),
        "n_conformal": int(is_conformal.sum()),
        "n_physics": int(is_physics.sum()),
        "n_qa_dec": int(is_qa_dec.sum()),
        "n_core_uq": int(is_core_uq.sum()),
        "n_non_core": int((~is_core_uq).sum()),
        # Validation totals & percentages + bootstrap 95% CIs
        "n_val_theory": boot_metrics["theory_or_review"]["count"],
        "pct_val_theory": boot_metrics["theory_or_review"]["pct"],
        "ci_lo_val_theory": boot_metrics["theory_or_review"]["boot_ci95_lo"],
        "ci_hi_val_theory": boot_metrics["theory_or_review"]["boot_ci95_hi"],
        "n_val_sim": boot_metrics["phantom_or_sim"]["count"],
        "pct_val_sim": boot_metrics["phantom_or_sim"]["pct"],
        "ci_lo_val_sim": boot_metrics["phantom_or_sim"]["boot_ci95_lo"],
        "ci_hi_val_sim": boot_metrics["phantom_or_sim"]["boot_ci95_hi"],
        "n_val_theory_sim": boot_metrics["theory_or_sim_combined"]["count"],
        "pct_val_theory_sim": boot_metrics["theory_or_sim_combined"]["pct"],
        "ci_lo_val_theory_sim": boot_metrics["theory_or_sim_combined"]["boot_ci95_lo"],
        "ci_hi_val_theory_sim": boot_metrics["theory_or_sim_combined"]["boot_ci95_hi"],
        "n_val_retro": boot_metrics["retrospective_clinical"]["count"],
        "pct_val_retro": boot_metrics["retrospective_clinical"]["pct"],
        "ci_lo_val_retro": boot_metrics["retrospective_clinical"]["boot_ci95_lo"],
        "ci_hi_val_retro": boot_metrics["retrospective_clinical"]["boot_ci95_hi"],
        "n_val_multi": boot_metrics["multicenter_or_ood"]["count"],
        "pct_val_multi": boot_metrics["multicenter_or_ood"]["pct"],
        "ci_lo_val_multi": boot_metrics["multicenter_or_ood"]["boot_ci95_lo"],
        "ci_hi_val_multi": boot_metrics["multicenter_or_ood"]["boot_ci95_hi"],
        "n_val_prosp": boot_metrics["prospective_or_trial"]["count"],
        "pct_val_prosp": boot_metrics["prospective_or_trial"]["pct"],
        "ci_lo_val_prosp": boot_metrics["prospective_or_trial"]["boot_ci95_lo"],
        "ci_hi_val_prosp": boot_metrics["prospective_or_trial"]["boot_ci95_hi"],
        "n_val_multi_prosp": boot_metrics["multicenter_or_prospective"]["count"],
        "pct_val_multi_prosp": boot_metrics["multicenter_or_prospective"]["pct"],
        "ci_lo_val_multi_prosp": boot_metrics["multicenter_or_prospective"]["boot_ci95_lo"],
        "ci_hi_val_multi_prosp": boot_metrics["multicenter_or_prospective"]["boot_ci95_hi"],
        # Key evidence gaps
        "n_core_uq_prosp": boot_metrics["core_uq_with_prospective"]["count"],
        "cp_hi_core_uq_prosp": boot_metrics["core_uq_with_prospective"]["clopper_pearson_ci95_hi"],
        "n_core_uq_body_rt": boot_metrics["core_uq_in_body_rt"]["count"],
        "pct_core_uq_body_rt": boot_metrics["core_uq_in_body_rt"]["pct"],
        "ci_lo_core_uq_body_rt": boot_metrics["core_uq_in_body_rt"]["boot_ci95_lo"],
        "ci_hi_core_uq_body_rt": boot_metrics["core_uq_in_body_rt"]["boot_ci95_hi"],
        "n_non_core_body_rt": boot_metrics["non_core_in_body_rt"]["count"],
        "pct_non_core_body_rt": boot_metrics["non_core_in_body_rt"]["pct"],
        "n_body_rt_total": boot_metrics["body_rt_clinical_total"]["count"],
        "pct_body_rt_total": boot_metrics["body_rt_clinical_total"]["pct"],
        "n_body_rt_multi_prosp": boot_metrics["body_rt_with_multicenter_or_prosp"]["count"],
        "pct_body_rt_multi_prosp": boot_metrics["body_rt_with_multicenter_or_prosp"]["pct"],
        "ci_lo_body_rt_multi_prosp": boot_metrics["body_rt_with_multicenter_or_prosp"]["boot_ci95_lo"],
        "ci_hi_body_rt_multi_prosp": boot_metrics["body_rt_with_multicenter_or_prosp"]["boot_ci95_hi"],
        "n_conformal_body_rt": boot_metrics["conformal_in_body_rt"]["count"],
        "n_dl_sbi_body_rt": boot_metrics["dl_sbi_in_body_rt"]["count"],
        "n_core_uq_body_rt_ext": int(np.sum(is_core_uq & is_body_rt_and_ext)),
        # Sparsity
        "pv_zero_cells": pv_zero_cells,
        "pv_total_cells": int(mat_pv.size),
        "pv_sparsity_pct": round(100.0 * pv_zero_cells / mat_pv.size, 1),
        "pd_zero_cells": pd_zero_cells,
        "pd_total_cells": int(mat_pd.size),
        "pd_sparsity_pct": round(100.0 * pd_zero_cells / mat_pd.size, 1),
        # Independence & Fisher tests
        "pv_chi2": stats_pv["chi2"],
        "pv_df": stats_pv["df"],
        "pv_p_asymp": stats_pv["p_asymptotic_display"],
        "pv_p_perm": stats_pv["p_permutation_mc"],
        "pv_cramers_v": stats_pv["cramers_v"],
        "pd_chi2": stats_pd["chi2"],
        "pd_df": stats_pd["df"],
        "pd_p_asymp": stats_pd["p_asymptotic_display"],
        "pd_p_perm": stats_pd["p_permutation_mc"],
        "pd_cramers_v": stats_pd["cramers_v"],
        "fisher_uq_body_or": round(float(or_uq_body), 2),
        "fisher_uq_body_p": round(float(p_uq_body), 4),
    }

    # Add exact cell counts for Table 3 (UQ Paradigm x Validation Type)
    p_codes = ("Freq", "Bayes", "DlSbi", "Conf", "Phys", "QaDec")
    v_codes = ("Theory", "Sim", "Retro", "Multi", "Prosp")
    for i, pc in enumerate(p_codes):
        for j, vc in enumerate(v_codes):
            macros[f"cell_{pc}_{vc}"] = int(mat_pv[i, j])
        macros[f"row_pct_{pc}"] = round(100.0 * int(mat_pv[i].sum()) / n_corpus, 1)
        macros[f"row_body_rt_{pc}"] = int(mat_pd[i, 0] + mat_pd[i, 1] + mat_pd[i, 2])

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "seed": SEED,
        "bootstrap_b": BOOTSTRAP_B,
        "permutation_m": PERMUTATION_M,
        "corpus_size": n_corpus,
        "year_range": [year_min, year_max],
        "prisma_flow": PRISMA_FLOW,
        "axes": {
            "uq_paradigms": list(UQ_PARADIGMS),
            "uq_paradigms_short": [UQ_PARADIGM_SHORT[p] for p in UQ_PARADIGMS],
            "clinical_domains": list(CLINICAL_DOMAINS),
            "clinical_domains_short": [CLINICAL_DOMAIN_SHORT[d] for d in CLINICAL_DOMAINS],
            "validation_types": list(VALIDATION_TYPES),
            "validation_types_short": [VALIDATION_SHORT[v] for v in VALIDATION_TYPES],
        },
        "matrices": {
            "paradigm_x_validation": {
                "rows": list(UQ_PARADIGMS),
                "cols": list(VALIDATION_TYPES),
                "counts": mat_pv.tolist(),
                "row_totals": mat_pv.sum(axis=1).tolist(),
                "col_totals": mat_pv.sum(axis=0).tolist(),
                "grand_total": int(mat_pv.sum()),
                "zero_cells": pv_zero_cells,
                "sparsity_pct": round(100.0 * pv_zero_cells / mat_pv.size, 1),
                "independence_test": stats_pv,
            },
            "paradigm_x_domain": {
                "rows": list(UQ_PARADIGMS),
                "cols": list(CLINICAL_DOMAINS),
                "counts": mat_pd.tolist(),
                "row_totals": mat_pd.sum(axis=1).tolist(),
                "col_totals": mat_pd.sum(axis=0).tolist(),
                "grand_total": int(mat_pd.sum()),
                "zero_cells": pd_zero_cells,
                "sparsity_pct": round(100.0 * pd_zero_cells / mat_pd.size, 1),
                "independence_test": stats_pd,
            },
            "domain_x_validation": {
                "rows": list(CLINICAL_DOMAINS),
                "cols": list(VALIDATION_TYPES),
                "counts": mat_dv.tolist(),
                "row_totals": mat_dv.sum(axis=1).tolist(),
                "col_totals": mat_dv.sum(axis=0).tolist(),
                "grand_total": int(mat_dv.sum()),
            },
        },
        "fisher_exact_tests": {
            "core_uq_vs_qa_physics_in_body_rt": {
                "table_2x2": tab_uq_body.tolist(),
                "odds_ratio": round(float(or_uq_body), 4),
                "p_value": float(p_uq_body),
            },
            "core_uq_vs_qa_physics_prospective": {
                "table_2x2": tab_uq_prosp.tolist(),
                "odds_ratio": round(float(or_uq_prosp), 4),
                "p_value": float(p_uq_prosp),
            },
            "core_uq_vs_qa_physics_body_rt_and_ext": {
                "table_2x2": tab_uq_body_ext.tolist(),
                "odds_ratio": round(float(or_uq_body_ext), 4),
                "p_value": float(p_uq_body_ext),
            },
        },
        "bootstrap_proportions": boot_metrics,
        "macros": macros,
        "classified_citations": records,
    }

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    payload["core_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_evidence_artifact()
    serialized = json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=True) + "\n"
    OUT_JSON.write_text(serialized, encoding="utf-8")
    file_sha = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    OUT_SHA.write_text(f"{file_sha}  {OUT_JSON.name}\n", encoding="utf-8")

    m = payload["macros"]
    print(f"Wrote {OUT_JSON.relative_to(ROOT)} (core_sha256={payload['core_sha256'][:12]}, file_sha={file_sha[:12]})")
    print(
        f"PRISMA flow: {m['prisma_id_total']} identified -> {m['prisma_screened']} screened -> "
        f"{m['prisma_fulltext']} full-text -> {m['prisma_included']} included"
    )
    print(
        f"Paradigm x Validation: chi2={m['pv_chi2']} (df={m['pv_df']}), "
        f"p_asymp={m['pv_p_asymp']}, p_perm={m['pv_p_perm']}, V={m['pv_cramers_v']} | "
        f"zero cells={m['pv_zero_cells']}/{m['pv_total_cells']} ({m['pv_sparsity_pct']}%)"
    )
    print(
        f"Paradigm x Domain: chi2={m['pd_chi2']} (df={m['pd_df']}), "
        f"p_asymp={m['pd_p_asymp']}, p_perm={m['pd_p_perm']}, V={m['pd_cramers_v']} | "
        f"zero cells={m['pd_zero_cells']}/{m['pd_total_cells']} ({m['pd_sparsity_pct']}%)"
    )
    print(
        f"Theory/Sim combined: {m['n_val_theory_sim']}/{m['prisma_included']} = {m['pct_val_theory_sim']}% "
        f"[95% CI: {m['ci_lo_val_theory_sim']}-{m['ci_hi_val_theory_sim']}%]"
    )
    print(
        f"Multi-Center/OOD + Prospective: {m['n_val_multi_prosp']}/{m['prisma_included']} = {m['pct_val_multi_prosp']}% "
        f"[95% CI: {m['ci_lo_val_multi_prosp']}-{m['ci_hi_val_multi_prosp']}%]"
    )
    print(
        f"Prospective only: {m['n_val_prosp']}/{m['prisma_included']} = {m['pct_val_prosp']}% "
        f"[95% CI: {m['ci_lo_val_prosp']}-{m['ci_hi_val_prosp']}%] | "
        f"Core UQ prospective: {m['n_core_uq_prosp']}/{m['n_core_uq']} (CP upper 95%: {m['cp_hi_core_uq_prosp']}%)"
    )
    print(
        f"Core UQ in Body/RT domains: {m['n_core_uq_body_rt']}/{m['n_core_uq']} ({m['pct_core_uq_body_rt']}%) "
        f"vs Non-Core: {m['n_non_core_body_rt']}/{m['n_non_core']} ({m['pct_non_core_body_rt']}%), "
        f"Fisher OR={m['fisher_uq_body_or']}, p={m['fisher_uq_body_p']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
