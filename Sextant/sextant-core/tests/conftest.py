import os
import sys

# Make the sextant_core and sextant packages importable without installation.
_CORE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_CORE, "src")
for _p in (_SRC, _CORE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_EXTRACT = os.path.join(os.path.dirname(_CORE), "data", "osipi", "extracted")


def osipi_available() -> bool:
    return os.path.exists(os.path.join(_EXTRACT, "abdomen.nii.gz"))


def extract_dir() -> str:
    return _EXTRACT
