#!/usr/bin/env python3
"""Generate deterministic results/cp2_sweep.json with embedded SHA-256 digest for Cadence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadence.acoustic_sim import DEFAULT_SEED  # noqa: E402
from cadence.spectral_wall import run_cadence_cp2_sweep  # noqa: E402


def compute_payload_sha256(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def main() -> int:
    t0 = time.perf_counter()
    sweep = run_cadence_cp2_sweep(seed=DEFAULT_SEED, n_notes=28)
    sweep["payload_sha256"] = compute_payload_sha256(sweep)
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cp2_sweep.json"
    out_bytes = (json.dumps(sweep, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(out_bytes)
    file_sha = hashlib.sha256(out_bytes).hexdigest()
    (out_dir / "cp2_sweep.sha256").write_text(f"{file_sha}  {out_path.name}\n", encoding="utf-8")
    dt = time.perf_counter() - t0
    print(
        f"Wrote {out_path.relative_to(ROOT)} in {dt:.2f}s "
        f"(payload_sha256={sweep['payload_sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
