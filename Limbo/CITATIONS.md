# CITATIONS.md — Limbo's verified-claim ledger

> **No phantom citations, no drift (the Ouroboros / Augur lesson).** Every entry in
> `paper/refs.bib` appears below with (a) a resolvable identifier — DOI, arXiv eprint, or stable
> proceedings/report URL for venues that mint no DOI — and (b) a one-line *verified claim* that the
> review cites, traceable to its primary source. Each identifier was resolved against PubMed,
> Crossref, arXiv, or the publisher record: title + authors + year matched the resolved record.
> `verify_citations.py` enforces the 1-to-1 `paper/refs.bib` ↔ `CITATIONS.md` correspondence and
> fails the build on any orphan on either side or any phantom `\cite{}` in `paper/limbo.tex`.
>
> **Quote status.** Four foundational rows are marked **[thesis-level]** (`koo2016`,
> `blandaltman1986`, `ling2000`, `vanhoudt2021qib`) and carry verbatim abstract sentences in the
> *Verbatim re-pulls* section below.

## A — Classical & Deep-Learning Parameter Estimation and UQ in Body qMRI

| key | identifier | verified claim |
|---|---|---|
| `gudbjartsson1995` | doi:10.1002/mrm.1910340618 | Magnitude MRI data follow a Rician noise distribution whose non-zero noise floor positively biases low-SNR signal intensities and attenuates apparent decay rates. |
| `constantinides1997` | doi:10.1002/mrm.1910380524 | Root-sum-of-squares reconstruction across multi-coil phased arrays yields non-central chi magnitude noise whose low-SNR floor grows with the effective coil count. |
| `veraart2013` | doi:10.1016/j.neuroimage.2013.05.028 | Log-linear and unweighted least-squares estimators introduce systematic bias and heteroscedastic variance distortion in diffusion MRI parameter fitting. |
| `alexander2008` | doi:10.1002/mrm.21646 | Fisher-information / Cramér–Rao lower bound optimization provides a general experimental-design framework for maximizing microstructural parameter precision in diffusion MRI. |
| `lemke2011` | doi:10.1016/j.mri.2011.03.004 | Optimizing b-value placements reduces estimation error on IVIM parameters D, f, and D* under clinical scan-time budgets. |
| `deoni2003` | doi:10.1002/mrm.10407 | Variable-flip-angle spoiled and balanced steady-state sequences (DESPOT1/DESPOT2) enable rapid 3D T1 and T2 relaxometry from steady-state signal equations. |
| `ma2013` | doi:10.1038/nature11971 | Magnetic Resonance Fingerprinting simultaneously estimates T1, T2, proton density, and off-resonance via pseudorandom excitation schedules and Bloch dictionary matching. |
| `boudreau2017` | doi:10.1002/jmri.25692 | Transmit radiofrequency B1+ inhomogeneity induces substantial flip-angle-dependent bias in variable-flip-angle T1 mapping unless corrected with an explicit B1+ map. |
| `taouli2010` | doi:10.1148/radiol.09090021 | Abdominal/liver DWI faces severe signal dropouts, motion-induced phase dispersion, and susceptibility distortion from respiratory, cardiac, and peristaltic motion. |
| `raue2009` | doi:10.1093/bioinformatics/btp358 | Profile likelihood reveals structural and practical non-identifiability via flat or one-sided likelihood ridges where local Hessian/Fisher bounds fail. |
| `efron1979` | doi:10.1214/aos/1176344552 | Bootstrap resampling estimates frequentist sampling distributions and confidence intervals without closed-form asymptotic Fisher approximations. |
| `zhang2013` | doi:10.1109/EMBC.2013.6609549 | Cramér–Rao lower bounds quantify the SNR-dependent estimation uncertainty of the IVIM diffusion coefficient and perfusion fraction (e.g. ~3.9% on D and ~11.7% on f at SNR 40). |
| `jalnefjord2019` | doi:10.1002/mrm.27826 | Analytical CRLBs for D and f from segmented IVIM fitting can be minimised to derive SNR-efficient b-value sampling schemes. |
| `orton2014` | doi:10.1002/mrm.24649 | Data-driven hierarchical Bayesian shrinkage substantially reduces voxel-wise estimation scatter and outliers in IVIM parameter maps compared with least-squares fitting. |
| `barbieri2016` | doi:10.1002/mrm.25765 | IVIM parameter estimates differ significantly across fitting algorithms in upper-abdominal organs; a Bayesian fit gives the lowest inter-reader and inter-subject variability. |
| `while2017` | doi:10.1002/mrm.26598 | In simulation, Bayesian IVIM fitting consistently outperforms least-squares with lower relative error and deviation and cleaner parameter maps. |
| `gustafsson2018` | doi:10.1002/mrm.26783 | Bayesian IVIM parameter estimates and posterior spread depend strongly on prior specification and posterior central-tendency summary in low-SNR regimes. |
| `gurneychampion2018` | doi:10.1371/journal.pone.0194590 | Among six IVIM fit algorithms applied to pancreatic-cancer DWI, a Bayesian fit gives the best trade-off between tumour contrast and precision for D and f. |
| `spinner2021` | doi:10.1016/j.media.2021.102144 | Hierarchical and spatial Markov random field priors improve IVIM posterior precision and spatial coherence in clinical pathology. |
| `blei2017` | doi:10.1080/01621459.2017.1285773 | Variational inference approximates posteriors via ELBO optimization for scalable computation, though mean-field factorizations systematically underestimate posterior variance. |
| `bishop1994` | url:https://publications.aston.ac.uk/id/eprint/373/ | Mixture Density Networks parameterize conditional Gaussian mixtures to capture multimodal and heteroscedastic inverse-problem posteriors rather than conditional means alone. |
| `papamakarios2016` | arXiv:1605.06376 | Amortized Bayesian conditional density estimation trains neural mixture density networks on forward simulations for rapid likelihood-free posterior inference. |
| `kendall2017` | arXiv:1703.04977 | Predictive uncertainty in Bayesian deep learning decomposes into heteroscedastic aleatoric observation noise and model epistemic uncertainty. |
| `bertleff2017` | doi:10.1002/nbm.3833 | A neural network estimating a combined IVIM-kurtosis model yields parameter estimates in better agreement with the literature than least-squares, which biases f, D* and K. |
| `zhang2019` | doi:10.1109/ISBI.2019.8759391 | Implicit neural modeling with predictive uncertainty estimation improves IVIM parameter mapping while flagging uncertain regions. |
| `barbieri2020` | doi:10.1002/mrm.27910 | A deep network (including an unsupervised physics-informed IVIM-NET) fits the IVIM model with lower error than least-squares and Bayesian approaches. |
| `kaandorp2021` | doi:10.1002/mrm.28852 | An improved unsupervised physics-informed network gives substantially better test–retest repeatability for D and f than state-of-the-art IVIM fitting methods. |
| `vasylechko2021` | doi:10.1002/mrm.28989 | A self-supervised, physics-based forward-model network estimates IVIM parameters with substantially improved robustness to noise relative to conventional fitting. |
| `mastropietro2022` | doi:10.1002/nbm.4774 | Supervised multi-SNR neural networks trained on synthetic IVIM signals achieve low parameter estimation error when test noise matches the synthetic training distribution. |
| `cranmer2020` | doi:10.1073/pnas.1912789117 | Simulation-based inference (SBI) pairs forward mechanistic simulators with neural density/ratio estimators to perform amortized Bayesian inference without tractable likelihoods. |
| `papamakarios2021` | url:https://jmlr.org/papers/v22/19-1028.html | Normalizing flows construct expressive, exact-likelihood conditional probability densities via invertible diffeomorphisms for amortized posterior estimation. |
| `jallais2024` | doi:10.7554/eLife.101069 | The μGUIDE simulation-based inference framework estimates full amortized parameter posteriors and flags degenerate/multimodal inverse solutions in quantitative MRI. |
| `manzanopatron2025` | doi:10.1016/j.media.2025.103580 | Amortized simulation-based inference achieves multi-order-of-magnitude speedups over MCMC for diffusion MRI uncertainty mapping while capturing parameter degeneracies. |
| `casali2025` | arXiv:2508.04588 | A probabilistic deep-learning framework for IVIM MRI estimates total predictive uncertainty and decomposes it into aleatoric and epistemic components. |
| `schmid2006` | doi:10.1109/TMI.2006.884210 | A Bayesian spatial (GMRF) approach to DCE-MRI tracer-kinetic estimation reduces parameter variability in tumour regions while preserving tissue boundaries. |

## B — Calibration, Conformal Prediction, Misspecification & Metrology

| key | identifier | verified claim |
|---|---|---|
| `gneiting2007` | doi:10.1198/016214506000001437 | Probabilistic forecasts should maximize sharpness subject to calibration and be evaluated with strictly proper scoring rules such as log-score or CRPS. |
| `talts2018` | arXiv:1804.06788 | Simulation-based calibration (SBC) diagnoses biased or miscalibrated Bayesian posterior approximations via rank-statistic uniformity over prior-predictive draws. |
| `hermans2022` | arXiv:2110.06581 | Amortized neural posterior approximations in simulation-based inference routinely produce overconfident credible regions that fail coverage diagnostics. |
| `frazier2020` | doi:10.1111/rssb.12356 | Under forward-model misspecification, likelihood-free and Bayesian posteriors concentrate on pseudo-true parameters and lose frequentist credible-set coverage. |
| `cannon2022` | arXiv:2209.01845 | Neural simulation-based inference degrades severely when observed data violate the synthetic simulator's forward model (the simulation-to-reality gap). |
| `vovk2005` | doi:10.1007/b106715 | Conformal prediction constructs finite-sample valid prediction sets for arbitrary point or probabilistic predictors under data exchangeability alone. |
| `shafer2008` | url:https://www.jmlr.org/papers/v9/shafer08a.html | Conformal prediction outputs, at a user-chosen error rate ε, a label set that contains the true label with probability 1−ε. |
| `lei2018` | doi:10.1080/01621459.2017.1307116 | Split conformal and locally weighted residual scoring deliver finite-sample distribution-free prediction intervals for nonparametric regression. |
| `romano2019` | arXiv:1905.03222 | Conformalized Quantile Regression (CQR) combines conditional quantile regressors with split-conformal calibration to yield heteroscedastic, finite-sample valid intervals. |
| `tibshirani2019` | arXiv:1904.06019 | Likelihood-ratio weighted conformal prediction restores finite-sample coverage guarantees under covariate shift between calibration and deployment distributions. |
| `barber2021` | doi:10.1093/imaiai/iaaa017 | Exact distribution-free conditional coverage P(Y ∈ C(X) \| X = x) ≥ 1−α is impossible with nontrivial finite-length intervals for continuous covariates without structural assumptions. |
| `barber2023` | doi:10.1214/23-AOS2276 | Non-exchangeable conformal prediction bounds the coverage gap explicitly via total-variation distance when calibration and test distributions drift. |
| `angelopoulos2021` | arXiv:2107.07511 | Conformal prediction is a model-agnostic paradigm that produces statistically rigorous, distribution-free uncertainty sets/intervals for any black-box predictor. |
| `angelopoulos2022` | url:https://proceedings.mlr.press/v162/angelopoulos22a.html | Conformal risk control / pixel-wise quantile calibration wraps black-box image-to-image regressors with distribution-free spatial uncertainty intervals. |
| `lu2022` | doi:10.1609/aaai.v36i11.21459 | Group-conditional (Mondrian) conformal prediction equalizes coverage across clinically relevant subgroups in medical imaging where marginal conformal prediction under-covers minorities. |
| `kuleshov2018` | url:https://proceedings.mlr.press/v80/kuleshov18a.html | A simple post-hoc isotonic recalibration procedure can make regression algorithms produce marginally calibrated uncertainty estimates given calibration data. |
| `guo2017` | url:https://proceedings.mlr.press/v70/guo17a.html | Modern deep neural networks are poorly calibrated, and temperature scaling is a simple, effective post-hoc remedy. |
| `lakshminarayanan2017` | arXiv:1612.01474 | Deep ensembles are a simple, scalable, non-Bayesian method that yields high-quality predictive uncertainty estimates. |
| `gal2016` | arXiv:1506.02142 | Dropout training can be cast as approximate Bayesian inference, enabling model-uncertainty estimates from standard dropout networks. |
| `amini2020` | arXiv:1910.02600 | Deep evidential regression learns aleatoric and epistemic uncertainty in a single forward pass without sampling or out-of-distribution training data. |
| `ovadia2019` | arXiv:1906.02530 | Predictive uncertainty quality degrades under dataset shift, so trustworthy uncertainty must be evaluated against distribution shift, not just in-distribution. |
| `raunig2015` | doi:10.1177/0962280214537344 | QIBA technical-performance assessment of imaging biomarkers rests on three metrology areas: linearity/bias, repeatability, and reproducibility. |
| `obuchowski2015` | doi:10.1177/0962280214537392 | Bias, precision, and agreement are the appropriate statistical targets for assessing and comparing quantitative imaging biomarker algorithms. |
| `sullivan2015` | doi:10.1148/radiol.2015142202 | Consistent metrology terminology and standards are needed to define and assess the technical performance of quantitative imaging biomarkers. |
| `shukladave2019` | doi:10.1002/jmri.26518 | QIBA recommendations establish test–retest within-subject coefficient of variation and repeatability coefficient (RC) protocols for multicenter oncology DWI and DCE-MRI trials. |
| `koo2016` | doi:10.1016/j.jcm.2016.02.012 | **[thesis-level]** Provides the standard guideline for selecting, reporting, and interpreting intraclass correlation coefficients (ICCs) in reliability research. |
| `blandaltman1986` | doi:10.1016/S0140-6736(86)90837-8 | **[thesis-level]** The limits-of-agreement method, not correlation, is the appropriate way to assess agreement between two clinical measurement methods. |

## C — Body qMRI Biomarkers, Repeatability & Open Benchmarks

| key | identifier | verified claim |
|---|---|---|
| `lebihan1986` | doi:10.1148/radiology.161.2.3763909 | The original IVIM paper introduced imaging of intravoxel incoherent motion to separate diffusion and perfusion effects. |
| `lebihan1988` | doi:10.1148/radiology.168.2.3393671 | IVIM was developed to separately measure molecular diffusion and capillary-network microcirculation within a voxel, rather than only the combined ADC. |
| `lebihan2019` | doi:10.1016/j.neuroimage.2017.12.062 | The IVIM concept estimates tissue perfusion by treating randomly oriented capillary blood flow as a pseudo-diffusion process. |
| `tofts1991` | doi:10.1002/mrm.1910170208 | Established the foundational compartmental model for measuring the DCE transfer constant (permeability–surface-area product per unit tissue volume) from dynamic MR imaging. |
| `tofts1999` | doi:10.1002/(SICI)1522-2586(199909)10:3<223::AID-JMRI2>3.0.CO;2-S | The consensus paper standardising DCE-MRI quantities, defining Ktrans, ve and kep with kep = Ktrans/ve. |
| `koh2007` | doi:10.2214/AJR.06.1403 | Body DWI provides qualitative and quantitative (ADC) information reflecting cellular-level change for tumour evaluation, but clinical implementation faces technical obstacles. |
| `padhani2009` | doi:10.1593/neo.81328 | The NCI consensus on DW-MRI as a cancer biomarker recommends that patient-level reproducibility studies be built into study designs, acknowledging measurement variability. |
| `miquel2016` | doi:10.4329/wjr.v8.i1.21 | Across the body-DWI literature, in-vivo ADC reproducibility is substantially worse than phantom reproducibility, with wide cross-study variation. |
| `sun2017` | doi:10.1097/MD.0000000000006866 | In rectal cancer at 3T, IVIM perfusion parameters f and D* have very poor short-term test–retest repeatability (repeatability coefficients ~126% and ~197%) versus far better ADC and D. |
| `sun2019` | doi:10.1016/j.acra.2018.08.012 | In rectal cancer, IVIM pseudo-diffusion D* correlates only weakly with DCE Ktrans (r=0.389), while the f·D* product correlates moderately (r=0.533). |
| `yang2019` | doi:10.1177/0284185118791201 | In rectal cancer, IVIM D* shows only moderate reproducibility (ICC=0.55, CV≈20%) and no significant correlation with DCE Ktrans. |
| `simchick2024` | doi:10.1002/mrm.30237 | Multi-scanner liver IVIM reproducibility varies markedly by parameter, with within-subject CVs from ~5% (D) to ~14% (perfusion-fraction components). |
| `keenan2018` | doi:10.1002/mrm.26982 | Calibrated physical qMRI system phantoms (NIST/ISMRM T1/T2 and ice-water/PVP diffusion phantoms) standardize cross-vendor bias and linearity QA but lack physiological motion and perfusion. |
| `osipidata2025` | doi:10.5281/zenodo.14605039 | The ISMRM OSIPI TF2.4 IVIM code collection and dataset provide open reference implementations, numerical phantoms, and in vivo test cases for reproducible IVIM benchmarking. |
| `vanhoudt2024osipi` | doi:10.1002/mrm.29826 | The ISMRM OSIPI perfusion code repository provides an open-source library and automated unit-testing framework for DCE/DSC tracer-kinetic parameter estimation. |
| `shalom2024osipi` | doi:10.1002/mrm.29909 | The OSIPI DCE-MRI challenge benchmarks Ktrans accuracy, repeatability, and inter-software reproducibility on synthetic and clinical tumor datasets. |
| `clark2013tcia` | doi:10.1007/s10278-013-9622-7 | The Cancer Imaging Archive (TCIA) curates open-access, de-identified oncology imaging cohorts supporting reproducible quantitative biomarker research. |
| `qinprostate2018` | doi:10.7937/K9/TCIA.2018.MR1CKGND | The TCIA QIN-PROSTATE-Repeatability collection provides paired test–retest multiparametric prostate MRI (T2w, DWI/ADC, DCE) with segmentations for in vivo repeatability validation. |
| `acrin6698` | doi:10.7937/TCIA.KK02-6D95 | The TCIA ACRIN 6698 / I-SPY2 collection provides longitudinal multicenter multi-b DWI breast cancer scans with QIBA phantom QA and pathological response outcomes. |
| `tcgalihc2016` | doi:10.7937/K9/TCIA.2016.IMMQW8UQ | The TCIA TCGA-LIHC collection provides open abdominal liver hepatocellular carcinoma MRI/CT imaging linked to clinical and genomic metadata. |

## D — Value of Information & Loss-Calibrated Clinical Decision Making

| key | identifier | verified claim |
|---|---|---|
| `vickers2006` | doi:10.1177/0272989X06295361 | Decision curve analysis evaluates prediction models by plotting clinical net benefit against the decision threshold probability. |
| `vickers2016` | doi:10.1136/bmj.i6 | Net benefit places harms and benefits on a common scale via an exchange rate to judge whether a model, marker, or test does more good than harm. |
| `vickers2019` | doi:10.1186/s41512-019-0064-7 | In decision curve analysis the chosen threshold probability encodes the clinician's relative weighting of a missed disease against an unnecessary intervention. |
| `steyerberg2010` | doi:10.1097/EDE.0b013e3181c30fb2 | Decision-analytic measures such as net benefit should be reported when a prediction model is intended to support clinical decisions, beyond discrimination and calibration. |
| `baker2009` | doi:10.1111/j.1467-985X.2009.00592.x | Relative utility curves quantify how much of the achievable clinical utility a risk-prediction model captures relative to perfect prediction. |
| `zhao2021` | arXiv:2107.05719 | Decision calibration requires a model's predicted distribution to be indistinguishable from the true distribution to a set of downstream decision-makers. |
| `lacostejulien2011` | url:https://proceedings.mlr.press/v15/lacoste_julien11a.html | Standard approximate inference ignores the decision task and its losses, motivating loss-calibrated approximations tailored to the decision at hand. |
| `vadera2021` | arXiv:2106.06997 | Post-hoc loss-calibration learns posterior approximations that favour high-utility decisions under the relevant loss. |
| `felli1998` | doi:10.1177/0272989X9801800117 | Expected value of perfect information is a superior sensitivity measure because it combines the probability a decision changes with the marginal benefit of that change. |
| `claxton1999` | doi:10.1016/S0167-6296(98)00039-3 | Clinical/economic decisions should be made on expected (mean) net benefit; conventional rules of statistical inference are irrelevant to the choice. |

## E — MR-Guided Adaptive Radiotherapy, Margins, TCP/NTCP & Dose Painting

| key | identifier | verified claim |
|---|---|---|
| `lagendijk2008` | doi:10.1016/j.radonc.2007.10.034 | Integrating MRI with a radiotherapy accelerator makes MRI's soft-tissue and functional imaging available for high-precision, real-time image-guided radiotherapy. |
| `raaymakers2009` | doi:10.1088/0031-9155/54/12/N01 | A prototype integrating a 1.5 T MRI scanner with a 6 MV accelerator demonstrated simultaneous, unhampered MR imaging during irradiation. |
| `raaymakers2017` | doi:10.1088/1361-6560/aa9517 | First-patient treatments on a 1.5 T MRI-Linac established that high-precision, high-field MRI-guided radiotherapy is clinically feasible. |
| `lagendijk2014` | doi:10.1016/j.semradonc.2014.02.009 | The MRI-linac integrates a fully functional 1.5 T diagnostic-quality MRI with a 6 MV linear accelerator in one system. |
| `kooreman2019` | doi:10.1016/j.radonc.2019.01.011 | Multicenter phantom and in vivo validation on 1.5 T MR-Linac systems demonstrates feasible T1, T2, ADC, and DCE quantification, while highlighting split-gradient hardware constraints at low b-values. |
| `kooreman2021` | doi:10.3389/fonc.2021.705964 | Multicenter daily IVIM acquisition on a 1.5 T MR-Linac during prostate radiotherapy tracks longitudinal D and f changes, while requiring repeatability thresholds to separate treatment response from noise. |
| `ling2000` | doi:10.1016/S0360-3016(00)00467-3 | **[thesis-level]** Multidimensional radiotherapy proposes deriving a biological target volume from functional/biological images to enable dose painting and biological conformality. |
| `bentzen2005` | doi:10.1016/S1470-2045(05)01737-7 | Theragnostic imaging uses molecular/functional imaging to prescribe radiation dose in four dimensions — the basis of dose-painting by numbers. |
| `bentzen2011` | doi:10.1016/j.semradonc.2010.10.001 | Dose painting prescribes a non-uniform dose to the target based on functional or molecular images indicating local risk of relapse. |
| `thorwarth2007` | doi:10.1016/j.ijrobp.2006.11.061 | Biophysical hypoxia dose-painting-by-numbers optimization substantially increases modeled tumor control probability at iso-integral dose compared with uniform boost plans. |
| `vanherk2000` | doi:10.1016/S0360-3016(00)00518-6 | Dose-population histograms separate systematic preparation error (Σ) from random execution blurring (σ) to derive the canonical probabilistic CTV-to-PTV margin recipe (2.5Σ + 0.7σ). |
| `webb1993` | doi:10.1088/0031-9155/38/6/001 | The Webb–Nahum Poisson linear–quadratic model calculates tumor control probability across spatially heterogeneous dose and clonogenic cell density distributions, including inter-patient radiosensitivity spread. |
| `lyman1985` | doi:10.2307/3583506 | The Lyman normal-tissue complication probability (NTCP) formalism maps heterogeneous organ-at-risk dose–volume histograms to complication risk via power-law volume reduction and probit modeling. |
| `niemierko1997` | doi:10.1118/1.598063 | Generalized equivalent uniform dose (gEUD) summarizes inhomogeneous target and normal-tissue dose distributions through a tissue-specific power-law parameter. |
| `unkelbach2018` | doi:10.1088/1361-6560/aae659 | Robust and probabilistic optimisation methods directly incorporate motion and uncertainty into RT plan optimisation, rather than relying on PTV margins. |
| `otazo2021` | doi:10.1148/radiol.2020202747 | Several quantitative MRI-derived biomarkers reflect radiotherapy response earlier than anatomic imaging, supporting MRI-guided adaptive radiation oncology. |
| `vanhoudt2021` | doi:10.3389/fonc.2020.615643 | Frequent quantitative MRI monitoring of volume, shape, and biological characteristics lets the treatment plan be updated to accommodate observed tumour response. |
| `vanhoudt2021qib` | doi:10.1016/j.ejca.2021.04.041 | **[thesis-level]** Quantitative imaging biomarkers on MR-linacs require technical validation (repeatability/reproducibility) before they can drive clinical decisions, because the integrated scanner differs from conventional diagnostic MRI. |
| `leibfarth2018` | doi:10.1016/j.ctro.2018.09.002 | Diffusion-weighted MRI shows promise as a radiotherapy biomarker for outcome prediction, response assessment, and tumour delineation, but faces geometric-accuracy and quantification challenges. |
| `hall2022` | doi:10.3322/caac.21707 | MR guidance presents a strong opportunity to bring adaptive radiation therapy into routine radiation-oncology clinical practice. |

## Verbatim re-pulls of the four thesis-level entries (CP3, 2026-06-22)

Each sentence below is reproduced **verbatim** from the published abstract of the named source
(retrieved via NCBI PubMed / Europe PMC), with its locator. The survey paraphrases each at thesis
level and uses no load-bearing number from any of them; the paraphrase was checked against the
verbatim text and found faithful.

- **`koo2016`** — Koo TK, Li MY. *J Chiropr Med.* 2016 Jun;15(2):155–163. Abstract (Conclusion);
  PMID 27330520. Verbatim: "This article provides a practical guideline for clinical researchers
  to choose the correct form of ICC and suggests the best practice of reporting ICC parameters in
  scientific publications."

- **`blandaltman1986`** — Bland JM, Altman DG. *Lancet.* 1986 Feb 8;1(8476):307–310. Abstract;
  PMID 2868172. Verbatim: "Such investigations are often analysed inappropriately, notably by
  using correlation coefficients. The use of correlation is misleading. An alternative approach,
  based on graphical techniques and simple calculations, is described, together with the relation
  between this analysis and the assessment of repeatability."

- **`ling2000`** — Ling CC, Humm J, Larson S, et al. *Int J Radiat Oncol Biol Phys.* 2000 Jun
  1;47(3):551–560. Abstract (Results); PMID 10837935. Verbatim: "Incremental to the concept of
  gross, clinical, and planning target volumes (GTV, CTV, and PTV), we propose the concept of
  'biological target volume' (BTV) and hypothesize that BTV can be derived from biological images
  and that their use may incrementally improve target delineation and dose delivery."

- **`vanhoudt2021qib`** — van Houdt PJ, Saeed H, Thorwarth D, et al. *Eur J Cancer.* 2021
  Aug;153:64–71. Abstract; PMID 34144436 (open access PMC8340311). Verbatim: "As the integrated
  MRI scanner differs from traditional MRI scanners, technical validation is an important aspect
  of this roadmap. We propose to integrate technical validation with clinical trials by the
  addition of a quality assurance procedure at the start of a trial, the acquisition of in vivo
  test–retest data to assess the repeatability, as well as a comparison between QIBs from MRIgRT
  systems and diagnostic MRI systems to assess the reproducibility."

## In-portfolio cross-references (NOT external citations; not part of the survey body)

These are the author's own program, cited — if at all — only as a *minority* of survey entries on
equal footing with external work, never as the organising centre (the distinctness-from-Augur rule;
see `ASSUMPTIONS.md`). They are tracked here for provenance, not asserted as published literature.

| anchor | status | location |
|---|---|---|
| Fashion | PROVISIONAL (in review, NMR in Biomedicine) | `Fashion/paper_retool/` |
| Minos / Plumbline | PROVISIONAL | `Minos/theory/plumbline.md` |
| Gauge | PROVISIONAL | `Gauge/` |
| Lethe | PROVISIONAL | `Lethe/` |
