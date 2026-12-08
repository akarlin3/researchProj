# Compass v1.0.0 — Deterministic Benchmark & Rician Ablation Summary

- **Seed / RNG:** `20261205` (`PCG64`), paired bootstrap `B = 1000`
- **Data Source:** `public_cached` (cache SHA-256: `07eb121ef6651659a374850d7c04f9695a6b968270315e85deee42ce1c2d2567`)
- **2D Stress Grid:** `SNR in [15, 25, 40, 80]` x `K in [4, 6, 8, 12, 16]` (`48` voxels/cell across liver, pancreas, kidney, tumor)

## Budget Pareto Summary (Pooled Across All SNRs)

| Budget K | Method | D* RMSE | Railing Rate (%) | Floor Waste <2sigma (%) |
|---:|---|---:|---:|---:|
| 4 | Uniform Grid | 0.041487 | 73.44% | 0.39% |
| 4 | Clinical OSIPI | 0.024552 | 26.04% | 0.00% |
| 4 | Static CRLB-Optimal | 0.024150 | 29.69% | 0.00% |
| 4 | Compass Rician | 0.027580 | 32.29% | 0.00% |
| 4 | Compass Gaussian-Naive | 0.027519 | 31.25% | 0.13% |
| 6 | Uniform Grid | 0.039347 | 55.21% | 0.26% |
| 6 | Clinical OSIPI | 0.021499 | 23.96% | 0.00% |
| 6 | Static CRLB-Optimal | 0.021902 | 18.75% | 0.00% |
| 6 | Compass Rician | 0.023277 | 20.31% | 0.26% |
| 6 | Compass Gaussian-Naive | 0.023035 | 19.27% | 0.26% |
| 8 | Uniform Grid | 0.032995 | 44.27% | 0.20% |
| 8 | Clinical OSIPI | 0.019324 | 16.15% | 0.00% |
| 8 | Static CRLB-Optimal | 0.023219 | 22.40% | 0.00% |
| 8 | Compass Rician | 0.016907 | 12.50% | 0.13% |
| 8 | Compass Gaussian-Naive | 0.016461 | 11.98% | 0.20% |
| 12 | Uniform Grid | 0.031076 | 39.06% | 0.13% |
| 12 | Clinical OSIPI | 0.017000 | 15.10% | 0.13% |
| 12 | Static CRLB-Optimal | 0.019456 | 16.15% | 0.13% |
| 12 | Compass Rician | 0.015224 | 7.81% | 0.00% |
| 12 | Compass Gaussian-Naive | 0.014291 | 7.81% | 0.09% |
| 16 | Uniform Grid | 0.022405 | 23.96% | 0.13% |
| 16 | Clinical OSIPI | 0.019501 | 10.42% | 0.10% |
| 16 | Static CRLB-Optimal | 0.015416 | 10.94% | 0.10% |
| 16 | Compass Rician | 0.014294 | 6.25% | 0.00% |
| 16 | Compass Gaussian-Naive | 0.014301 | 5.21% | 0.07% |

## Rician Noise-Floor Ablation by SNR (Pooled Across Budgets K in {4, 6, 8, 12, 16})

| SNR | Rician D* RMSE | Gaussian D* RMSE | Rician Rail (%) | Gaussian Rail (%) | Rician Floor<2s (%) | Gaussian Floor<2s (%) | Floor Waste p |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 15 | 0.027184 | 0.026488 | 26.67% | 24.58% | 0.31% | 0.59% | 0.026857 |
| 25 | 0.022730 | 0.022583 | 21.67% | 20.83% | 0.00% | 0.00% | 1.000000 |
| 40 | 0.015670 | 0.015632 | 9.58% | 9.58% | 0.00% | 0.00% | 1.000000 |
| 80 | 0.010881 | 0.010869 | 5.42% | 5.42% | 0.00% | 0.00% | 1.000000 |

## Rician Noise-Floor Ablation by Tissue (Pooled Across All SNRs & Budgets)

| Tissue | Rician D* RMSE | Gaussian D* RMSE | Rician Rail (%) | Gaussian Rail (%) | Rician Floor<2s (%) | Gaussian Floor<2s (%) | RMSE Delta p |
|---|---:|---:|---:|---:|---:|---:|---:|
| liver | 0.018531 | 0.018697 | 12.92% | 11.67% | 0.00% | 0.00% | 0.169911 |
| pancreas | 0.018166 | 0.018505 | 7.92% | 7.92% | 0.00% | 0.00% | 0.189436 |
| kidney | 0.021021 | 0.019358 | 10.42% | 8.75% | 0.31% | 0.59% | 0.000496 |
| tumor | 0.022456 | 0.022525 | 32.08% | 32.08% | 0.00% | 0.00% | 0.000000 |

## Paired Statistical Tests (`B = 1000`, Two-Sided Wilcoxon Signed-Rank)

- **Matched Budget (`K=8` Compass Rician vs. `K=8` Clinical OSIPI):**
  - RMSE reduction delta: `0.002418` (95% CI `[-0.001267, 0.006134]`, Wilcoxon `p = 0.931782`)
  - Railing reduction delta: `0.036458` (95% CI `[-0.031250, 0.098958]`, Wilcoxon `p = 0.285751`)
- **Matched Budget (`K=8` Compass Rician vs. `K=8` Uniform Grid):**
  - RMSE reduction delta: `0.016088` (95% CI `[0.012717, 0.019384]`, Wilcoxon `p = 0.000000`)
  - Railing reduction delta: `0.317708` (95% CI `[0.244792, 0.385417]`, Wilcoxon `p = 0.000000`)
- **50% Budget Comparison (`K=8` Compass Rician vs. `K=16` Clinical OSIPI):**
  - RMSE delta (`Clin16 - Comp8`): `0.002594` (95% CI `[-0.001985, 0.006803]`)
  - Railing delta (`Clin16 - Comp8`): `-0.020833` (95% CI `[-0.078125, 0.036458]`)
- **Low-SNR Rician Noise-Floor Ablation (`SNR=15`, Gaussian-Naive minus Rician):**
  - Floor waste (`<2sigma`) reduction: `0.002778` (95% CI `[0.000608, 0.005642]`, Wilcoxon `p = 0.026857`)
  - Near-floor waste (`<2.5sigma`) reduction: `0.003559` (95% CI `[0.001300, 0.006686]`, Wilcoxon `p = 0.011109`)

## Adaptive Steering Medians (SNR 40, K = 8)

- Liver (fast D*): `15.0` s/mm^2
- Pancreas (moderate D*): `110.0` s/mm^2
- Kidney (high D): `180.0` s/mm^2
- Tumor (slow D*): `320.0` s/mm^2

## Submodularity & Exhaustive K-Subset Tightness Check (`PCG64`, seed=42, B=2000)

- Ground set: `osipi_clinical_16b` (`M = 16`), draws `N = 48`, Nemhauser--Wolsey floor `1 - 1/e = 0.632121`, violations = `0`

| Regime | SNR | Curvature c | CC Bound | K=4 Ratio | K=6 Ratio | K=8 Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Cold-Start | 15 | 0.9886 | 0.6351 | 0.98753 | 0.99775 | 0.99776 |
| Cold-Start | 25 | 0.9894 | 0.6349 | 0.98821 | 0.99779 | 0.99779 |
| Cold-Start | 40 | 0.9901 | 0.6347 | 0.98894 | 0.99796 | 0.99792 |
| Cold-Start | 80 | 0.9909 | 0.6345 | 0.99007 | 0.99815 | 0.99813 |
| Pilot-Anchored | 15 | 0.7860 | 0.6929 | 0.99942 | 0.99975 | 1.00000 |
| Pilot-Anchored | 25 | 0.7867 | 0.6926 | 0.99945 | 0.99980 | 1.00000 |
| Pilot-Anchored | 40 | 0.7871 | 0.6925 | 0.99952 | 0.99981 | 1.00000 |
| Pilot-Anchored | 80 | 0.7872 | 0.6925 | 0.99948 | 0.99981 | 1.00000 |
