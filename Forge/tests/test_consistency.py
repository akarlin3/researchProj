"""Unit test verifying Project Forge manuscript consistency gate and benchmark traceability."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def test_forge_consistency_gate_passes():
    forge_root = Path(__file__).resolve().parent.parent
    consistency_script = forge_root / "paper" / "consistency.py"
    res = subprocess.run(
        [sys.executable, str(consistency_script)],
        cwd=str(forge_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"consistency.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "CONSISTENCY: PASS" in res.stdout
    assert (forge_root / "paper" / "numbers.tex").exists()
