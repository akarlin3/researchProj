import os
import sys

# Make the sextant_core and sextant packages importable without installation.
_CORE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_CORE, "src")
_SUB_CORE = os.path.join(_CORE, "Sextant", "sextant-core")
_SUB_SRC = os.path.join(_SUB_CORE, "src")

for _p in (_SRC, _CORE, _SUB_SRC, _SUB_CORE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

_CAND_EXTRACTS = [
    os.path.join(os.path.dirname(_CORE), "data", "osipi", "extracted"),
    os.path.join(_CORE, "Sextant", "data", "osipi", "extracted"),
]
_EXTRACT = next((p for p in _CAND_EXTRACTS if os.path.exists(p)), _CAND_EXTRACTS[0])


def osipi_available() -> bool:
    return os.path.exists(os.path.join(_EXTRACT, "abdomen.nii.gz"))


def extract_dir() -> str:
    return _EXTRACT
