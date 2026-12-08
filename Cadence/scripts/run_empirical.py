#!/usr/bin/env python3
"""CP2b: empirical OpenSLR SLR28 real-RIR validation -> results/empirical_summary.json (with payload_sha256)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadence.data_loader import load_benchmark  # noqa: E402
from cadence.empirical import run_empirical_validation  # noqa: E402


def compute_payload_sha256(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Fetch live from OpenSLR instead of the cache")
    args = parser.parse_args(argv)

    arrays, prov = load_benchmark(prefer_live=args.live)
    cp1 = json.loads((ROOT / "results" / "cp1_summary.json").read_text(encoding="utf-8"))
    result = run_empirical_validation(arrays, cp1)
    payload = {
        "project": "Cadence",
        "checkpoint": "CP2b",
        "benchmark": "OpenSLR SLR28 RIRS_NOISES real measured room impulse responses (AIR, RWCP, REVERB 2014)",
        "data_source": prov["data_source"],
        "dataset": prov["dataset"],
        "snapshot_sha256": prov.get("snapshot_sha256"),
        **result,
    }
    payload["payload_sha256"] = compute_payload_sha256(payload)
    out = ROOT / "results" / "empirical_summary.json"
    out_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    out.write_bytes(out_bytes)
    file_sha = hashlib.sha256(out_bytes).hexdigest()
    (ROOT / "results" / "empirical_summary.sha256").write_text(f"{file_sha}  {out.name}\n", encoding="utf-8")
    print(json.dumps({"data_source": payload["data_source"], "payload_sha256": payload["payload_sha256"][:16]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
