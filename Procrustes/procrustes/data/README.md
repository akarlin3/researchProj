# Laboratory 1H NMR CPMG T2 Relaxometry Benchmark Archive

`nmr_cpmg_benchmark.npz` bundles real experimental laboratory proton (`1H`) nuclear magnetic resonance Carr-Purcell-Meiboom-Gill (CPMG) transverse (`T2`) relaxation echo trains for offline execution of Section 5.5 (`procrustes.physical.run_physical_cpmg_benchmark`).

## Provenance and Open Licenses

1. **Berea (`Ber1`) and Cottaer (`C1p`, `C1s`) Sandstone Rock-Core CPMG Suite (6 echo trains, 3,000-12,000 raw echoes each):**
   - Costabel, S., Hiller, T., Dlugosch, R., Kruschwitz, S., and Mueller-Petke, M. (2023), "On the trade-off between signal-to-noise ratio and resolution of nuclear magnetic resonance relaxation data," *Measurement Science and Technology* 34(1):015112, DOI: `10.1088/1361-6501/ac9800`.
   - Primary Zenodo dataset archive: DOI `10.5281/zenodo.6511549` (Creative Commons Attribution 4.0 International, CC-BY-4.0), packaged in `N2308490G/ACNR` (`MIT` License).
   - Includes matched homogeneous Halbach core-scanner (`CoS`) and single-sided NMR-MOUSE (`SiS`) CPMG `T2` decay traces.

2. **BGR / RWTH Porous Core, Drainage, and Depth-Stepped Lift CPMG Suite (27 echo trains, 499-2,999 raw echoes each, including 22 dual-channel real + quadrature coil recordings):**
   - Hiller, T. and Costabel, S., `ThoHiller/nmr-nucleus` laboratory `example_data/` reference suite (`MIT` License), Federal Institute for Geosciences and Natural Resources (BGR) & RWTH Aachen University.
   - Comprises saturated and partially drained rock cores (`RWTH_Core_Lab`, `RWTH_Drain_0bar`, `RWTH_Drain_2bar`, `BGR_Std_Core`), surface-coil `BGR_MouseCPMG` scans (`5, 6, 10, 11, 12`), and micrometer-stepped `BGR_Lift` depth profiles (`6, 8, 11` across `3500-8500 um`).

## Array Schema (`nmr_cpmg_benchmark.npz`)

- `spec_names` (`(33,)`, `U32`): Physical specimen / scan identifiers.
- `spec_raw_echo_counts` (`(33,)`, `int32`): Number of raw echoes in each full broadband echo train (`499` to `12,000`).
- `u` (`(261, 64)`, `float64`): Dimensionless window time `(t - t_start) / (t_end - t_start)` in `[0, 1]` for each 64-echo sub-train.
- `t_sec` (`(261, 64)`, `float64`): Physical echo times in seconds.
- `y` (`(261, 64)`, `float64`): Baseline-corrected, initial-amplitude-normalized real-channel CPMG relaxation voltages.
- `mu_ref` (`(261, 64)`, `float64`): Dense-echo broadband 3-exponential reference curve evaluated at `t_sec`.
- `r1_ora` (`(261,)`, `float64`): Dimensionless slow (macropore) reference relaxation rate `r_{1,slow} * (t_end - t_start)` determined from the full broadband echo train.
- `w_fast` (`(261,)`, `float64`): Active fast micropore / clay-bound water fraction at window start `t_start`, spanning `[0.001, 0.797]`.
- `spec_idx` (`(261,)`, `int32`): Parent physical specimen index in `[0, 32]` used for disjoint-specimen calibration/test splitting.
- `start_frac` (`(261,)`, `float64`): Pre-delay gate fraction relative to `T_{2,slow}`.
- `has_quad` (`(261,)`, `bool`): Whether simultaneous out-of-phase quadrature receiver-coil noise was recorded (`174` of `261` windows).
- `quad` (`(261, 64)`, `float64`): Zero-mean normalized imaginary quadrature channel recording pure spectrometer thermal noise.
