# Fair Common-Grid Mitigation Comparison (Checkpoint 3)

All four methods on the **identical** grid {5,10,15,…,60} dB, 500 realizations per cell, identical seeds (`int(snr)+42`), identical clean-derivative oracle scoring. Brackets are `[highest SNR that fails <95%, lowest SNR that succeeds ≥95%]`. Tikhonov $\lambda$ is SNR-tuned ($\log_{10}\lambda = 3.2 - 0.05\,\mathrm{SNR}$); Ensemble uses $B=10$ bootstraps.

## 1. Head-to-head brackets (fair grid)

| Method | $\alpha_t=0.5$ | $\alpha_t=0.7$ | $\alpha_t=0.9$ |
| :--- | :---: | :---: | :---: |
| Naive Pointwise GL | [30 dB, 35 dB] | [35 dB, 40 dB] | [40 dB, 45 dB] |
| Weak-Form GL SINDy | [15 dB, 20 dB] | [15 dB, 20 dB] | [15 dB, 20 dB] |
| Tikhonov-Regularized GL | [30 dB, 35 dB] | [25 dB, 30 dB] | [5 dB, 10 dB] |
| Ensemble-SINDy | [30 dB, 35 dB] | [35 dB, 40 dB] | [40 dB, 45 dB] |

State whether weak-form remains the best remedy under this fair comparison, and in particular whether Tikhonov (SNR-tuned) matches or beats it at any order (honesty guard 3).

## 2. Full sweep (success rate per cell)

### True $\alpha_t = 0.5$

| SNR (dB) | Naive Pointwise GL | Weak-Form GL SINDy | Tikhonov-Regularized GL | Ensemble-SINDy |
| :---: | :---: | :---: | :---: | :---: |
| 5 | 0.000 | 0.142 | 0.000 | 0.000 |
| 10 | 0.000 | 0.316 | 0.000 | 0.000 |
| 15 | 0.000 | 0.790 | 0.136 | 0.000 |
| 20 | 0.000 | 0.994 | 0.254 | 0.000 |
| 25 | 0.000 | 1.000 | 0.002 | 0.000 |
| 30 | 0.000 | 1.000 | 0.156 | 0.000 |
| 35 | 1.000 | 1.000 | 1.000 | 0.986 |
| 40 | 1.000 | 1.000 | 1.000 | 1.000 |
| 45 | 1.000 | 1.000 | 1.000 | 1.000 |
| 50 | 1.000 | 1.000 | 1.000 | 1.000 |
| 55 | 1.000 | 1.000 | 1.000 | 1.000 |
| 60 | 1.000 | 1.000 | 1.000 | 1.000 |

### True $\alpha_t = 0.7$

| SNR (dB) | Naive Pointwise GL | Weak-Form GL SINDy | Tikhonov-Regularized GL | Ensemble-SINDy |
| :---: | :---: | :---: | :---: | :---: |
| 5 | 0.000 | 0.272 | 0.000 | 0.000 |
| 10 | 0.000 | 0.332 | 0.134 | 0.000 |
| 15 | 0.000 | 0.880 | 0.874 | 0.000 |
| 20 | 0.000 | 1.000 | 0.168 | 0.000 |
| 25 | 0.000 | 1.000 | 0.612 | 0.000 |
| 30 | 0.000 | 1.000 | 1.000 | 0.000 |
| 35 | 0.000 | 1.000 | 1.000 | 0.002 |
| 40 | 1.000 | 1.000 | 1.000 | 0.998 |
| 45 | 1.000 | 1.000 | 1.000 | 1.000 |
| 50 | 1.000 | 1.000 | 1.000 | 1.000 |
| 55 | 1.000 | 1.000 | 1.000 | 1.000 |
| 60 | 1.000 | 1.000 | 1.000 | 1.000 |

### True $\alpha_t = 0.9$

| SNR (dB) | Naive Pointwise GL | Weak-Form GL SINDy | Tikhonov-Regularized GL | Ensemble-SINDy |
| :---: | :---: | :---: | :---: | :---: |
| 5 | 0.000 | 0.276 | 0.530 | 0.000 |
| 10 | 0.000 | 0.494 | 0.996 | 0.000 |
| 15 | 0.000 | 0.944 | 1.000 | 0.000 |
| 20 | 0.000 | 1.000 | 1.000 | 0.000 |
| 25 | 0.000 | 1.000 | 1.000 | 0.000 |
| 30 | 0.000 | 1.000 | 1.000 | 0.000 |
| 35 | 0.000 | 1.000 | 1.000 | 0.000 |
| 40 | 0.588 | 1.000 | 1.000 | 0.432 |
| 45 | 1.000 | 1.000 | 1.000 | 1.000 |
| 50 | 1.000 | 1.000 | 1.000 | 1.000 |
| 55 | 1.000 | 1.000 | 1.000 | 1.000 |
| 60 | 1.000 | 1.000 | 1.000 | 1.000 |
