#!/usr/bin/env python3
"""Generate deterministic results/cp1_summary.json with embedded SHA-256 digest for Synapse."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from synapse.inverse_wall import evaluate_identifiability_wall  # noqa: E402
from synapse.neural_sim import DEFAULT_SEED  # noqa: E402


def compute_payload_sha256(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def main() -> int:
    summary = evaluate_identifiability_wall(seed=DEFAULT_SEED)
    summary["payload_sha256"] = compute_payload_sha256(summary)
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cp1_summary.json"
    out_bytes = (json.dumps(summary, indent=2, sort_keys=False) + "\n").encode("utf-8")
    out_path.write_bytes(out_bytes)
    file_sha = hashlib.sha256(out_bytes).hexdigest()
    (out_dir / "cp1_summary.sha256").write_text(f"{file_sha}  {out_path.name}\n", encoding="utf-8")
    print(f"Wrote {out_path.relative_to(ROOT)} (payload_sha256={summary['payload_sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
