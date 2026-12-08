# Project Quark — Jet Tagging & Calorimetry Conformal UQ Summary

- **Seed**: `20261127` | **Target Coverage**: `90.00%` (`alpha = 0.10`)
- **Data Source**: `synthetic_fallback:pythia_vs_herwig_seed_20261127`
- **Calibration / Eval Split**: `800` Pythia-like calibration jets / `1000` eval jets per regime

## 1. Global Calorimetry Conformal Regression

| Regime | Marginal Coverage | Worst pT-Bin Coverage | Interval Width (GeV) | Under-Coverage Gap |
| --- | ---: | ---: | ---: | ---: |
| Pythia-like (Nominal) | 92.00% | 40.00% | 34.03 | 0.00% |
| Herwig-like (Unweighted) | 75.60% | 41.38% | 34.03 | 14.40% |
| Herwig-like (Weighted Recal.) | 95.70% | 62.07% | 66.47 | 0.00% |

## 2. (pT, |eta|)-Stratified Mondrian & Multi-Generator / Pileup Stress Suite

| Regime | Global Unw. Cov. | Mondrian Unw. Cov. | Mondrian High-pT Cov. | Mondrian Weighted Cov. | Mondrian Weighted Worst-Bin | Mean Width (GeV, Mondrian Wgt.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia-like (Nominal, <mu>=25) | 92.00% | 90.90% | 86.67% | 90.30% | 80.00% | 31.51 |
| Herwig-like (Cluster Shift, <mu>=25) | 75.60% | 72.70% | 86.21% | 72.60% | 70.59% | 36.27 |
| Sherpa-like (ME+PS Recoil, <mu>=25) | 83.80% | 82.90% | 90.00% | 83.40% | 81.29% | 35.97 |
| Pythia High-Pileup (HL-LHC, <mu>=60) | 58.10% | 55.70% | 64.00% | 56.50% | 53.07% | 37.07 |

## 3. Boosted Jet Tagging Conformal Sets

- **Pythia-like Nominal**: coverage `88.90%`, avg set size `0.889`, singleton rate `88.90%`
- **Herwig-like Shifted**: coverage `81.70%`, avg set size `0.828`, singleton rate `82.80%`

## 4. Label-Free Multi-Regime Shift Monitor

| Comparison | Max PSI | Max KS | |eta| KS | Pileup W1 | Alert Level |
| --- | ---: | ---: | ---: | ---: | --- |
| Pythia vs. Pythia | 0.0324 | 0.0463 | 0.0378 | 0.00 | `nominal` |
| Pythia vs. Herwig | 1.2190 | 0.4245 | 0.0360 | 0.00 | `shift_detected` |
| Pythia vs. Sherpa | 0.5810 | 0.3198 | 0.1220 | 0.00 | `shift_detected` |
| Pythia vs. High-Pileup (<mu>=60) | 2.7412 | 0.6610 | 0.2220 | 34.94 | `shift_detected` |
