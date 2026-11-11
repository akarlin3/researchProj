# Limbo — Trustworthy Uncertainty Quantification for Quantitative Body MRI in Biologically Adaptive Radiotherapy

**Status: Submission-ready authoritative Topical Review manuscript (`paper/limbo.tex` → `paper/limbo.pdf`) · not publish-gated.**

**Title:** *Trustworthy Uncertainty Quantification for Quantitative Body MRI in Biologically Adaptive Radiotherapy: From Inverse-Problem Identifiability to Clinical Decision Gates*  
**Target venue:** *Physics in Medicine & Biology* or *Medical Physics* (Topical Review, IOP `iopjournal` class).

The manuscript [`paper/limbo.tex`](paper/limbo.tex) → [`paper/limbo.pdf`](paper/limbo.pdf) is structured across six comprehensive sections with 35 numbered analytical equations, three self-contained vector concept figures ([`scripts/make_review_figures.py`](scripts/make_review_figures.py) → [`figures/`](figures/)), two `booktabs` synthesis matrices, a consensus 8-point reporting checklist (C1–C8), and a **112-entry verified bibliography** ([`paper/refs.bib`](paper/refs.bib) + [`CITATIONS.md`](CITATIONS.md)) gated mechanically by [`verify_citations.py`](verify_citations.py).

## Six-Section Architecture

1. **Clinical Motivation (`\ref{sec:motivation}`):** Why online MR-Linac workflows, sub-GTV Biological Target Volumes (BTV), Dose Painting by Numbers (DPBN), and mid-treatment adaptation fail under point estimates alone (tumor–OAR interface toxicity, Jensen's inequality TCP optimism bias, and false-positive longitudinal adaptation).
2. **Mathematical Sources of Ill-Posedness in Body qMRI (`\ref{sec:illposed}`):** Analytical Fisher-information taxonomy across multi-exponential diffusion/kurtosis (DWI, IVIM, DKI), relaxometry ($T_1/T_2$ VFA, MOLLI, MRF), and Extended Tofts DCE-MRI, compounded by Rician/non-central $\chi_{2L}$ magnitude noise floors, respiratory/cardiac/peristaltic motion, $B_1^+$ transmit shading, and $\Delta B_0$ SS-EPI geometric distortion.
3. **Comparative Taxonomy of UQ Paradigms (`\ref{sec:taxonomy}`):** Head-to-head mathematical and operational comparison (Figure 2 & Table 1) of:
   - **(a) Classical Frequentist & Fisher Information:** NLLS + CRLB, biased CRLB, profile likelihood, bootstrap, and active box-constraint boundary-railing collapse;
   - **(b) Bayesian Inference:** MCMC, hierarchical empirical Bayes, spatial GMRF priors, variational inference (ELBO reverse-KL under-dispersion), and focal subvolume shrinkage bias;
   - **(c) Amortized Deep Learning & SBI:** Heteroscedastic MLPs, Mixture Density Networks, Evidential regression, MC Dropout, Deep Ensembles, and Normalizing Flows / Neural Posterior Estimation;
   - **(d) Distribution-Free Conformal Prediction & OOD Deployment Monitors:** Split conformal, Conformalized Quantile Regression (CQR), Mondrian group-conditional strata, covariate-shift importance weighting, and label-free physics-residual + QIBA-precision abstention gates.
4. **The Simulation-to-*In-Vivo* Transfer Gap (`\ref{sec:transfer}`):** Kullback–Leibler pseudo-true concentration under forward-model misspecification ($T_2$-compartment mismatch, water exchange, kurtosis), MR-Linac split-gradient & SENSE/GRAPPA $g$-factor shift, and a 3-tier label-free calibration hierarchy (NIST/QIBA phantoms, coffee-break test–retest $\mathrm{RC}=2.77\,s_w$ variance floors, and shift-weighted conformal + physics residual gates).
5. **Propagating Imaging Uncertainty into Radiotherapy Treatment Planning (`\ref{sec:rt_prop}`):** Mathematical bridge from $P(\boldsymbol{\Theta}\mid\mathbf{Y})$ to probabilistic BTV excursion sets, second-order cumulant & spatial-covariance propagation in Webb–Nahum Poisson LQ TCP, probabilistic DVHs (pDVHs) & LKB/gEUD OAR chance constraints, stochastic/$\mathrm{CVaR}_\beta$ fluence optimization, and Expected Value of Perfect Information ($\mathrm{EVPI}$) / Decision Curve Net Benefit replanning triggers (Figure 3).
6. **Open Benchmarks, Reporting Checklist & Consensus Recommendations (`\ref{sec:benchmarks}`):** Synthesis of open physical phantoms, OSIPI code/challenge repositories, and public TCIA cohorts (Table 2), four open research seams, and the **8-Point Consensus Reporting Checklist (C1–C8)** for qMRI-UQ studies in radiation oncology.

## Distinct from Augur (CP0 verdict: separable)

[`Augur/`](../Augur) is a perspective on the author's own arc (Fashion / Minos / Lethe / Gauge), hard-blocked from submission until those papers publish. **Limbo is an authoritative field review of the external literature**, not publish-gated, organized along the **trust → value-of-information → action** spine as a neutral taxonomy. All pedagogical demonstrations in `figures/` are purely synthetic analytical/Monte Carlo models with zero patient or clinical data. Full guardrails in [`ASSUMPTIONS.md`](ASSUMPTIONS.md).

## Hard Quality Gates & One-Command Reproduction

- [`paper/refs.bib`](paper/refs.bib) — **112 verified entries**, each carrying a resolvable **DOI / arXiv / stable proceedings URL**.
- [`CITATIONS.md`](CITATIONS.md) — 1-to-1 per-citekey verified claims traceable to primary sources (including verbatim re-pulls).
- [`verify_citations.py`](verify_citations.py) — fails the build on any entry without a resolvable identifier, any bib↔ledger orphan, or any phantom `\cite{}` in `paper/limbo.tex` or `SURVEY.md`.
- [`build.sh`](build.sh) — runs `verify_citations.py`, executes 4-pass `pdflatex -> bibtex -> pdflatex -> pdflatex`, and enforces zero undefined citations/references and zero `Overfull \hbox`/`\vbox` in `paper/limbo.log`.

```bash
python3 verify_citations.py                  # offline gate: 112 entries, zero unverifiable -> exit 0
python3 scripts/make_review_figures.py       # regenerate figures/fig{1,2,3}_*.pdf
./build.sh                                   # gate + 4-pass pdflatex/bibtex + zero-overfull audit
./reproduce.sh                               # full pipeline: gate + figures + pytest + clean PDF build
```

## Layout

| path | purpose |
|---|---|
| `paper/limbo.tex` / `paper/limbo.pdf` | authoritative 6-section IOP Topical Review manuscript & compiled 25-page PDF |
| `paper/refs.bib` | verified 112-entry BibTeX bibliography |
| `paper/iopjournal.cls`, `paper/orcid.pdf` | vendored IOP Publishing 2025 class + ORCID asset (LPPL 1.3c; see `IOP_CLASS_PROVENANCE.md`) |
| `scripts/make_review_figures.py` | reproducible Python synthesis script generating Figures 1–3 |
| `figures/fig1_uq_taxonomy_pipeline.pdf` | end-to-end schematic: qMRI acquisition → UQ wrapper → OOD/QIBA gate → robust adaptive RT |
| `figures/fig2_paradigm_comparison.pdf` | 4-panel quantitative comparison of CRLB, Bayesian shrinkage, MDN, and Conformal + OOD gate |
| `figures/fig3_rt_propagation.pdf` | tumor–OAR DPBN propagation, Jensen TCP optimism bias, and OAR pDVH / NTCP safety |
| `CITATIONS.md` | 112 verified 1-line claims + resolvable IDs + verbatim re-pulls |
| `verify_citations.py` | mechanical citation & prose-citation gate |
| `TAXONOMY.md`, `SURVEY.md` | foundational taxonomy notes & CP2 working survey draft |
| `ASSUMPTIONS.md` | scope boundary, distinctness-from-Augur, synthetic-only clean-IP pins |
| `build.sh`, `reproduce.sh`, `tests/` | automated build, end-to-end reproduction pipeline, and 13-test verification suite |
