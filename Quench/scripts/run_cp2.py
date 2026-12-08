#!/usr/bin/env python3
"""Generate deterministic CP2 2D phase-diagram sweep results/cp2_sweep.json for Quench."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quench.coarse_grain import run_cp2_phase_sweep  # noqa: E402
from quench.quench_sim import DEFAULT_SEED  # noqa: E402


def compute_payload_sha256(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def main() -> int:
    sweep = run_cp2_phase_sweep(seed=DEFAULT_SEED, n_replicas=32, n_steps=140)
    sweep["payload_sha256"] = compute_payload_sha256(sweep)
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cp2_sweep.json"
    blob = (json.dumps(sweep, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(blob)
    file_sha = hashlib.sha256(blob).hexdigest()
    (out_dir / "cp2_sweep.json.sha256").write_text(f"{file_sha}  {out_path.name}\n", encoding="utf-8")
    print(f"Wrote {out_path.relative_to(ROOT)} (payload_sha256={sweep['payload_sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
