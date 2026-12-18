# ResearchProj — Public Code, Data & Reproducibility Archive

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20758581.svg)](https://doi.org/10.5281/zenodo.20758581)

Public code, cached/processed datasets, serialized numerical outputs, and automated verification suites by **Avery Karlin** (ORCID [`0000-0003-3848-6782`](https://orcid.org/0000-0003-3848-6782)).

This repository contains strictly reproducible computational code, scripts, cached public datasets, serialized numeric results, and unit tests.

---

## Public Projects Index

| Project | Domain | Study Subject | Zenodo DOI | One-Command Reproduction |
| :--- | :--- | :--- | :--- | :--- |
| [`Sextant/`](Sextant/) | Medical Imaging (IVIM MRI) | Boundary-railing of conventional NLLS fits as an assumption-free pseudo-diffusion identifiability diagnostic in IVIM MRI | [`10.5281/zenodo.20649669`](https://doi.org/10.5281/zenodo.20649669) | `cd Sextant && bash reproduce.sh` |
| [`Gauge/`](Gauge/) | Medical Imaging (IVIM MRI) | Distribution-free conformal uncertainty calibration for IVIM parameter maps, high-$D^*$ conditional coverage limits, NLLS-vs-ML bias, and multi-echo $T_2$-mismatch sensitivity | [`10.5281/zenodo.20686273`](https://doi.org/10.5281/zenodo.20686273) | `cd Gauge && PYTHONPATH=. pytest -q` |
| [`Levy/`](Levy/) | Medical Imaging (Anomalous dMRI) | Identifiability phase transitions, boundary railing, and conformal calibration of fractional diffusion orders | — | `cd Levy && bash reproduce.sh` |
| [`Limbo/`](Limbo/) | Medical Imaging / Adaptive RT | PRISMA evidence-gap matrix, UQ taxonomy benchmarks, and synthetic quantitative body MRI demonstrations for MRgART | — | `cd Limbo && bash reproduce.sh` |
| [`Tracer/`](Tracer/) | Medical Imaging (DCE-MRI) | Arterial Input Function misspecification and temporal sampling lag aliasing vs. Fisher–CRLB noise variance in Tofts inference | — | `cd Tracer && bash reproduce.sh` |
| [`Compass/`](Compass/) | Medical Imaging (IVIM MRI) | Rician-aware adaptive Fisher–conformal optimal experimental design for quantitative IVIM diffusion MRI (`avery-compass` v1.0.0) | — | `cd Compass && bash reproduce.sh` |
| [`Ouroboros/`](Ouroboros/) | Data-Driven Dynamics | Identifiability, operator noise amplification, and weak-form recovery in fractional sparse regression for reaction–diffusion PDEs | [`10.5281/zenodo.20636872`](https://doi.org/10.5281/zenodo.20636872) | `cd Ouroboros && python3 ouroboros_chaos.py` |
| [`Anneal/`](Anneal/) | Nonlinear Dynamics | Chimera collapse aging and topology-dependent finite-size scaling in mean-field and ring oscillator systems | [`10.5281/zenodo.20564867`](https://doi.org/10.5281/zenodo.20564867) | `cd Anneal && PYTHONPATH=anneal-hazard:. pytest -q tools/reduced-ode/test_core.py` |
| [`Procrustes/`](Procrustes/) | Statistical UQ & Inverse Modeling | Procrustes aliasing in ill-conditioned nonlinear inverse modeling under forward-model misspecification | — | `cd Procrustes && bash reproduce.sh` |
| [`Proteus/`](Proteus/) | Computational Biology / Bioinformatics | Structure-first mining of the metagenomic dark proteome for serine and PET hydrolases | [`10.5281/zenodo.20758580`](https://doi.org/10.5281/zenodo.20758580) | `cd Proteus && PYTHONPATH=src pytest -q` |
| [`Quark/`](Quark/) | High-Energy Physics | Conformal uncertainty quantification and label-free generator-shift monitoring for collider jet tagging and calorimetry | — | `cd Quark && PYTHONPATH=. pytest -q && python3 scripts/run_quark.py` |
| [`Monsoon/`](Monsoon/) | Hydrology & Climate Dynamics | Causal interval and extreme-tail calibration across hydroclimatic regime transitions under subsurface collinearity and delayed verification | — | `cd Monsoon && PYTHONPATH=. pytest -q && python3 scripts/run_monsoon.py` |
| [`Ledger/`](Ledger/) | Empirical Macroeconomics & Forecasting | Vintage-safe regime-transition stress testing and uncertainty calibration for multi-horizon inflation expectations | — | `cd Ledger && PYTHONPATH=. pytest -q` |
| [`Synapse/`](Synapse/) | Computational Neuroscience | Coarse-graining spiking networks to macroscopic EEG/fMRI and inverse source-localization identifiability walls | — | `cd Synapse && bash reproduce.sh` |
| [`Parallax/`](Parallax/) | Astrophysics | Fisher–CRLB identifiability boundaries and model-misspecification aliasing in noisy inverse astrophysical inference | — | `cd Parallax && bash reproduce.sh` |
| [`Quench/`](Quench/) | Condensed Matter Physics | Atomistic-to-continuum coarse-graining and metastable phase-transition survival near non-equilibrium quenches | — | `cd Quench && bash reproduce.sh` |
| [`Cadence/`](Cadence/) | Acoustics & Psychoacoustics | Inverse timbral and spectral identifiability under room-acoustic misspecification and psychoacoustic coarse-graining | — | `cd Cadence && bash reproduce.sh` |
| [`Vector/`](Vector/) | Epidemiology & Biostatistics | Decision-making under reporting lag, asymmetric tail risk, and regime-aware conformal calibration in outbreak forecasting | — | `cd Vector && bash reproduce.sh` |

---

## Quick Verification

Each project directory is self-contained and verifies its data pipelines, numerical results, and analysis unit tests independently. A Python 3.10+ environment with `numpy`, `scipy`, `matplotlib`, `scikit-learn`, `pandas`, `pyyaml`, and `pytest` runs the offline test suites:

```bash
cd <ProjectDir>
PYTHONPATH=. pytest -q
```

See each subdirectory's `README.md` for dataset provenance, analysis entry points, and reproduction commands.

---

## License

Unless otherwise specified inside an individual project subdirectory (e.g., MIT or GPL-3.0-or-later in project-local `LICENSE` files), repository materials are licensed under the terms of the root [`LICENSE`](LICENSE) file.
