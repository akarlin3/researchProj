# ASSUMPTIONS.md — Quench

## 1. Scope
- **Study Subject:** *Atomistic-to-Continuum Coarse-Graining and Metastable Phase-Transition Survival Near Non-Equilibrium Quenches*

## 2. Core Research Question Alignment
`Quench` extends the non-equilibrium survival-aging and reduced-flow closure program (`Anneal`, `Ouroboros`) to 2D condensed-matter thermal quenches. It quantifies how Kadanoff block-spin coarse-graining fails to commute with nonlinear Landau–Ginzburg free-energy derivatives (`overline(phi^3) != overline(phi)^3`) near thermally activated metastable barriers, causing naive continuum ODE reductions to mispredict finite-lattice nucleation lifetimes.

## 3. Clean-Room & IP Boundary
- **Synthetic Core (CP1–CP2):** Generated deterministically via `numpy.random.default_rng(np.random.PCG64(42))` using periodic 2D stochastic Model-A Ginzburg–Landau lattice dynamics.
- **Public Community Benchmark (CP2b):** Open NIST PFHub Benchmark 1 (spinodal decomposition, variants 1a/1b) free-energy reference curves cached with SHA-256 verification in `data/cache/pfhub_bm1_reference.json` and `data/cache/manifest.json` (zero proprietary or private data).
- **Self-Contained Reproduction:** `bash reproduce.sh` regenerates SHA-256-locked `results/cp1_summary.json`, `results/cp2_sweep.json`, and `results/empirical_summary.json` (plus `.sha256` sidecars) and executes `pytest -q`.

## 4. Pre-Registered Falsification / Refutation Conditions (R1–R3)
- **R1 (Quench-Depth Metastable Barrier Scaling):** Deepening the ordered double-well quench (`r: 0.65 -> 1.35`, `T: 0.34 -> 0.14`) at `L = 24` must increase metastable survival fraction by `> 0.30` and prolong median first-passage lifetime.
- **R2 (Non-Exponential Aging Hazard):** Thermally activated droplet nucleation and coarsening at `L = 24` must exhibit aging survival hazard (`Weibull shape k > 1.15`) rather than memoryless Poisson escape (`k = 1`).
- **R3 (Sub-Grid Cubic Closure Non-Commutativity):** Block-spin cubic closure defect `<|overline(phi^3) - overline(phi)^3|>` must grow monotonically from `b = 2` to `b = 8` and exceed the deep-ordered quench defect alongside larger continuum-ODE trajectory RMSE.
