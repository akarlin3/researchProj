# TAXONOMY.md — the survey axis for Limbo

Limbo organises the field with the same spine the rest of this portfolio uses to *do* the
work — **trust → value of information → action** — but here the spine is a **classification
axis for other groups' literature**, not a narrative of the author's own results. Every
surveyed paper is placed by the question it answers about *somebody's* uncertainty estimate:

> *Is the error bar honest? → Does a trusted bar change the decision? → What happens when it
> is deployed to drive dose?*

A cross-cutting **gap map** and **8-point consensus reporting checklist (C1–C8)** sit over all three
axes. The sections below organize the 113-study quantitative corpus encoded in
`scripts/build_evidence_matrix.py` and serialized in `results/prisma_evidence_gap.json`.

---

## Axis 0 — Foundations & Mathematical Ill-Posedness (Sections 1–2)

*Before trust can be asked, fix the estimand, forward operator, and estimator.* Quantitative/diffusion
body-MRI parameters (IVIM $D/f/D^*$, ADC, DKI, VFA/MRF $T_1/T_2$, DCE $K^{\mathrm{trans}}/v_e/v_p$)
and the machinery that produces a parameter **and an uncertainty**: NLLS + Cramér–Rao/Fisher bounds
and profile likelihood, segmented and Bayesian fits, bootstrap, and deep-learning / simulation-based
inference (supervised, unsupervised/self-supervised physics-informed, normalizing flows) including
explicit aleatoric/epistemic decomposition, under Rician/non-central $\chi_{2L}$ noise, organ motion,
$B_1^+$ shading, and $\Delta B_0$ EPI geometric distortion.

Representative keys: `gudbjartsson1995` · `constantinides1997` · `alexander2008` · `raue2009` ·
`zhang2013` · `jalnefjord2019` · `barbieri2016` · `while2017` · `gustafsson2018` ·
`gurneychampion2018` · `bertleff2017` · `barbieri2020` · `kaandorp2021` · `vasylechko2021` ·
`jallais2024` · `manzanopatron2025` · `casali2025` · `schmid2006`

## Axis 1 — TRUST: Is the Error Bar Honest? (Sections 3–4, Table 1)

*Calibration, conditional coverage, and simulation-to-in-vivo transfer.* Four UQ paradigms compared
head-to-head — (a) Frequentist/Fisher/profile-likelihood/bootstrap, (b) Bayesian MCMC/hierarchical/
spatial GMRF/VI, (c) Amortized deep UQ/SBI (MDN, MC-dropout, ensembles, evidential, flows), and
(d) Distribution-free conformal prediction (Split CP, CQR, Mondrian, covariate-shift reweighting)
paired with signal-space OOD physics-residual abstention gates — anchored to QIBA metrology
(linearity/bias, repeatability, reproducibility), ICC reporting, and Bland–Altman agreement.

Representative keys: `gneiting2007` · `vovk2005` · `shafer2008` · `lei2018` · `romano2019` ·
`tibshirani2019` · `barber2021` · `barber2023` · `angelopoulos2021` · `lu2022` · `kuleshov2018` ·
`guo2017` · `lakshminarayanan2017` · `gal2016` · `amini2020` · `ovadia2019` · `hermans2022` ·
`frazier2020` · `cannon2022` · `raunig2015` · `obuchowski2015` · `sullivan2015` · `shukladave2019` ·
`koo2016` · `blandaltman1986`

**Where trust is empirically tested in body MRI** (and open benchmark cohorts, Table 2): IVIM/DCE
foundations, test–retest repeatability evidence, physical phantoms, and public OSIPI/TCIA archives.

Representative keys: `lebihan1986` · `lebihan1988` · `lebihan2019` · `tofts1991` · `tofts1999` ·
`koh2007` · `padhani2009` · `miquel2016` · `sun2017` · `sun2019` · `yang2019` · `simchick2024` ·
`keenan2018` · `osipidata2025` · `vanhoudt2024osipi` · `shalom2024osipi` · `clark2013tcia` ·
`qinprostate2018` · `acrin6698` · `tcgalihc2016`

## Axis 2 — VALUE OF INFORMATION: Does a Trusted Bar Change the Decision? (Section 5)

*A calibrated interval is only worth its cost if it moves an action.* Decision curve analysis /
net benefit, relative utility curves, decision calibration, loss-calibrated (decision-focused)
Bayesian inference, and Expected Value of Perfect Information (EVPI) longitudinal replanning gates.

Representative keys: `vickers2006` · `vickers2016` · `vickers2019` · `steyerberg2010` · `baker2009` ·
`zhao2021` · `lacostejulien2011` · `vadera2021` · `felli1998` · `claxton1999`

## Axis 3 — ACTION: Deployment in MR-Guided Adaptive Radiotherapy (Sections 5–6)

*Where a quantitative-MRI biomarker and its uncertainty actually drive dose.* Hybrid $1.5\,\mathrm{T}$
MR-Linac systems and online adaptive RT, Biological Target Volumes and dose painting by numbers,
probabilistic margins, Webb–Nahum Poisson LQ TCP, Lyman–Kutcher–Burman/gEUD OAR chance constraints,
stochastic/$\mathrm{CVaR}_\beta$ optimization, and MR-Linac technical-validation prerequisites.

Representative keys: `lagendijk2008` · `raaymakers2009` · `raaymakers2017` · `lagendijk2014` ·
`kooreman2019` · `kooreman2021` · `ling2000` · `bentzen2005` · `bentzen2011` · `thorwarth2007` ·
`vanherk2000` · `webb1993` · `lyman1985` · `niemierko1997` · `unkelbach2018` · `otazo2021` ·
`vanhoudt2021` · `vanhoudt2021qib` · `leibfarth2018` · `hall2022` · `karlin2026sextant`

---

## Open Research Seams (Section 6.2)

1. **Conditional voxel-level calibration without *in vivo* ground truth** (`barber2021`, `lu2022`, `casali2025`): moving beyond organ-level marginal coverage to stratify calibration across SNR, motion, and low-$f$ identifiability walls via hybrid phantom + test–retest anchors.
2. **Decision- and loss-calibrated qMRI inference** (`lacostejulien2011`, `vadera2021`, `zhao2021`): calibrating inverse solvers directly under asymmetric TCP under-dosing vs. serial OAR NTCP overdose losses rather than symmetric parameter MSE.
3. **Joint spatial-covariance and geometric-distortion propagation** (`leibfarth2018`, `unkelbach2018`): passing low-rank spatial posterior covariance factors ($B_1^+$ ramps, correlated motion slabs) jointly with $\Delta B_0$ EPI deformation posteriors into online $<2\,\mathrm{min}$ MR-Linac optimizers.
4. **Public end-to-end MR-Linac digital-twin and longitudinal *in vivo* benchmarks** (Table 2): pairing raw multi-fraction MR-Linac qMRI with 3D delivered dose matrices, OAR deformation tracks, and clinical toxicity/control outcomes.

## Consensus 8-Point Reporting Checklist for qMRI-UQ in Radiation Oncology

Core reporting requirements (C1–C8):

- **C1. Complete Forward Signal, Noise, and Nuisance Specification** (`gudbjartsson1995`, `constantinides1997`, `boudreau2017`, `leibfarth2018`).
- **C2. Local Identifiability Audit and Boundary-Railing Fraction** (`alexander2008`, `raue2009`, `karlin2026sextant`).
- **C3. Stratified Conditional Calibration Alongside Sharpness** (`gneiting2007`, `barber2021`, `lu2022`).
- **C4. Prior Sensitivity and Shrinkage-Bias Disclosure** (`gustafsson2018`, `hermans2022`).
- **C5. *In-Vivo* Test–Retest Repeatability Alignment** (`blandaltman1986`, `raunig2015`, `koo2016`, `shukladave2019`).
- **C6. Out-of-Distribution (OOD) Stress Testing and Abstention Gate Behavior** (`ovadia2019`, `cannon2022`).
- **C7. End-to-End Dosimetric and Radiobiological Uncertainty Propagation** (`webb1993`, `unkelbach2018`).
- **C8. Decision-Theoretic Net Benefit, Online Latency, and Open Reproducibility** (`felli1998`, `vickers2006`, `vanhoudt2021qib`, `vanhoudt2024osipi`, `osipidata2025`, `qinprostate2018`).

