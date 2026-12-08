# Compass (`avery-compass` v1.0.0)

*Rician-Aware Adaptive Fisher–Conformal Optimal Experimental Design for Quantitative IVIM Diffusion-MRI Acquisition Steering*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

**Compass** (`avery-compass` v1.0.0) is an open-source, MIT-licensed Python package and scanner-ready CLI (`compass-design`) for sequential, Rician-aware Bayesian $D_s$-optimal experimental design (OED) in quantitative intravoxel incoherent motion (IVIM) diffusion MRI. After a compact multi-scale pilot scan, Compass maintains an exact discrete Bayesian posterior over $(f, D^*)$ conditioned on Rician-debiased profile estimates of $(S_0, D)$, selects each subsequent $b$-value in $<1\;\mathrm{ms}$ via vectorized rank-1 Sherman–Morrison Fisher updates weighted by Rician Fisher efficiency $\alpha(\eta) = \eta^2 / (\eta^2 + 1.75)$, and applies a smooth boundary-railing barrier that suppresses $D^*$ optimization railing on low-$f$, slow-$D^*$ lesions.

## What's New in v1.0.0

- **MIT License & Citation Metadata:** Relicense to MIT (`LICENSE`, `pyproject.toml`), with full scholarly metadata in `CITATION.cff`.
- **Hardened Step-by-Step Scanner CLI (`compass-design --next-b`):** Accepts sequential measurement histories via `--history-csv` or `--history-json` (`b,y`), custom candidate grids (`--candidates` or `--candidates-json`), custom `(f, D, D*)` prior bounds (`--prior-bounds-json`), `--barrier-weight`, and `--rician-aware` / `--gaussian-only` ablation flags, emitting JSON or CSV (`--format`, `--out`) containing `next_b`, posterior mean/std of `(S0, f, D, D*)`, and expected $D^*$ relative CRLB.
- **Full Rician Noise-Floor Ablation (`compass/benchmark.py`, `scripts/run_benchmark.py`):** Compares `compass_rician` (`rician_aware=True`) vs. `compass_gaussian_naive` (`rician_aware=False`) alongside `uniform_grid`, `clinical_osipi`, and `static_crlb_optimal` across all 4 OSIPI-grounded tissues (`liver`, `pancreas`, `kidney`, `tumor`), $\mathrm{SNR} \in \{15, 25, 40, 80\}$, and $K \in \{4, 6, 8, 12, 16\}$ (`PCG64`, `seed = 20261205`, paired bootstrap `B = 1000`, two-sided Wilcoxon tests), with optional figure rendering via `scripts/make_figures.py`.
- **Deterministic Consistency Gate (`compass/benchmark.py`, `tests/test_compass.py`):** Verifies cache SHA-256 integrity, zero NaN/Inf outputs, submodularity curvature bounds, and exact JSON-to-Markdown numerical parity.

## Benchmark Headline (`PCG64`, `seed = 20261205`, `B = 1000`)

Pooled across $\mathrm{SNR} \in \{15, 25, 40, 80\}$ (`48` voxels/cell across liver, pancreas, kidney, and tumor; cached OSIPI TF2.4 protocols, `data_source = "public_cached"`):

| Budget $K$ | Method | $D^*$ RMSE ($\mathrm{mm}^2/\mathrm{s}$) | Boundary Railing (%) | Floor Waste $<2\sigma$ (%) |
|---:|---|---:|---:|---:|
| 8 | Uniform Grid | 0.032995 | 44.27% | 0.20% |
| 8 | Static CRLB-Optimal | 0.023219 | 22.40% | 0.00% |
| 8 | Clinical OSIPI (8-$b$) | 0.019324 | 16.15% | 0.00% |
| **8** | **Compass Rician (v1.0)** | **0.016907** (**-12.51%** vs. clinical) | **12.50%** (**-22.58%** vs. clinical) | 0.13% |
| 12 | Clinical OSIPI (12-$b$) | 0.017000 | 15.10% | 0.13% |
| **12** | **Compass Rician (v1.0)** | **0.015224** | **7.81%** | **0.00%** |
| 16 | Clinical OSIPI (16-$b$) | 0.019501 | 10.42% | 0.10% |
| **16** | **Compass Rician (v1.0)** | **0.014294** | **6.25%** | **0.00%** |

- **Tissue-Adaptive Steering ($\mathrm{SNR}=40, K=8$):** Compass shifts median Stage-2 $b$-values across a $21.3\times$ range: **15.0** (liver), **110.0** (pancreas), **180.0** (kidney), and **320.0 $\mathrm{s/mm}^2$** (tumor).
- **Rician Noise-Floor Ablation ($\mathrm{SNR}=15$, pooled across $K$):** Rician-aware Fisher weighting cuts deep noise-floor acquisitions ($S < 2\sigma$) by **47.06%** (**0.31%** vs. **0.59%** Gaussian-naive, Wilcoxon $p = 0.0269$; kidney **1.25%** vs. **2.36%**) and reduces near-floor waste ($S < 2.5\sigma$, $p = 0.0111$), while converging asymptotically to Gaussian-naive behavior for $\mathrm{SNR} \ge 40$.

## Installation & CLI Usage

```bash
pip install -e .

# 1. Step-by-step online scanner/simulator recommendation (--next-b)
compass-design --next-b \
  --history-csv history.csv \
  --candidates "0,10,20,40,80,150,250,400,600,850" \
  --snr 40 --rician-aware --format json

# 2. Single-voxel adaptive simulation
compass-design --tissue tumor --budget 8 --snr 40

# 3. Full deterministic reproduction (benchmark + CLI smoke check + consistency gate + pytest)
bash reproduce.sh
```

## Outputs

- `results/compass_metrics.json`, `results/compass_metrics.sha256`, `results/compass_summary.md`
- `data/cache/ivim_protocols.json`, `data/cache/manifest.json` (cached public OSIPI TF2.4 reference protocols)

## Citation

See `CITATION.cff` for full citation metadata (Avery Karlin, ORCID `0000-0003-3848-6782`, `ak5232@columbia.edu`).
