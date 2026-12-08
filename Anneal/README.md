# Anneal — Chimera Collapse Aging & Finite-Size Scaling

Reproducible simulation code, reduced-ODE tooling, hazard analysis scripts, serialized results, and unit tests for chimera collapse aging and topology-dependent finite-size scaling in mean-field and ring oscillator systems.

- **Code & Data Archive:** Zenodo DOI [`10.5281/zenodo.20564867`](https://doi.org/10.5281/zenodo.20564867)

## Repository Layout

- `anneal-hazard/` — Survival and hazard analysis modules (`src/survival.py`).
- `tools/` — Simulation, reduced-ODE, kinetic-probe, and absorption-recampaign harnesses.
- `absorption_results/`, `campaign_results/`, `kinetic_results/`, `manifold_results/`, `noise_results/`, `phase_results/`, `reduced_results/`, `results_revision/`, `transient_results/` — Serialized numerical JSON/CSV result artifacts.

## Verification

```bash
PYTHONPATH=anneal-hazard:. pytest -q tools/reduced-ode/test_core.py
node --test tools/absorption-recampaign/labeling.test.mjs
(cd anneal-hazard && python3 -m src.survival)
```
