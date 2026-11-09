# sextant-core

OSIPI-ready bi-exponential IVIM-DWI fitting (two-step segmented and bounded Trust-Region Reflective NLLS) with boundary-railing diagnostics and synthetic phantom generation.

## Installation

```bash
pip install -e ".[dev]"
```

## Quickstart

```python
from sextant_core import fit_ivim, generate_synthetic_phantom

phantom = generate_synthetic_phantom(
    D=0.001,
    D_star=0.02,
    f=0.15,
    snr=50.0,
    noise_type="rician",
    seed=42,
)
result = fit_ivim(phantom.bvals, phantom.signal, method="segmented")
print(result.D, result.D_star, result.f)
```
