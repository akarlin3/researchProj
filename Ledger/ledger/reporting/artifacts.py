"""Press: Deterministic JSON, Markdown table/summary, and consistency-locked artifact publisher."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

from ledger.data import AlignedForecastRecord
from ledger.scoring import verify_artifact_parity, verify_consistency


def write_metrics_json(payload: Mapping[str, object], path: Path | str) -> Path:
    """Serialize metrics payload deterministically to JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target


def render_markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    alignments: Optional[Sequence[str]] = None,
) -> str:
    """Render a deterministic GitHub-flavored Markdown table."""
    aligns = list(alignments) if alignments is not None else [":---"] + [
        "---:" for _ in range(len(headers) - 1)
    ]
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def render_markdown_summary(payload: Mapping[str, object]) -> str:
    """Render a compact consistency-locked Markdown report from ``ledger_metrics.json``."""
    metrics = payload["metrics"]
    overall = metrics["overall"]
    by_reg = metrics["by_origin_regime"]
    by_hor = metrics["by_horizon"]
    gate = payload.get("consistency_gate", {})

    reg_rows = [
        [
            f"`{reg}`",
            row["count"],
            f"{row['mae']:.4f}",
            f"{row['rmse']:.4f}",
            f"{row['brier_score']:.4f}",
            f"{row['empirical_coverage']:.4f}",
            f"{row['ece']:.4f}",
        ]
        for reg, row in sorted(by_reg.items())
    ]
    hor_rows = [
        [
            f"`{hor}`",
            row["count"],
            f"{row['mae']:.4f}",
            f"{row['rmse']:.4f}",
            f"{row['brier_score']:.4f}",
            f"{row['empirical_coverage']:.4f}",
            f"{row['ece']:.4f}",
        ]
        for hor, row in by_hor.items()
    ]

    sections: List[str] = [
        f"# {payload.get('project', 'Ledger')} Summary Report",
        "",
        f"- **Seed**: `{payload.get('seed')}`",
        f"- **Data source**: `{payload.get('data_source')}`",
        f"- **Aligned records**: `{overall['count']}`",
        f"- **Consistency gate**: `passed={gate.get('passed')}`",
        "",
        "## Regime Breakdown",
        "",
        render_markdown_table(
            ["Regime", "Count", "MAE", "RMSE", "Brier", "Coverage", "ECE"],
            reg_rows,
        ),
        "",
        "## Horizon Breakdown",
        "",
        render_markdown_table(
            ["Horizon", "Count", "MAE", "RMSE", "Brier", "Coverage", "ECE"],
            hor_rows,
        ),
        "",
    ]
    return "\n".join(sections)


def verify_and_lock_artifacts(
    records: Sequence[AlignedForecastRecord],
    payload: Mapping[str, object],
    metrics_path: Path | str,
    summary_path: Optional[Path | str] = None,
    paper_path: Optional[Path | str] = None,
    n_bins: int = 10,
) -> Dict[str, object]:
    """Run ``verify_consistency()``, serialize JSON/Markdown, and verify artifact parity."""
    gate = verify_consistency(records, payload, n_bins=n_bins, raise_on_error=True)
    locked_payload = dict(payload)
    locked_payload["consistency_gate"] = gate

    m_path = write_metrics_json(locked_payload, metrics_path)
    if summary_path is not None:
        s_path = Path(summary_path)
        s_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.write_text(render_markdown_summary(locked_payload), encoding="utf-8")

    parity = verify_artifact_parity(
        locked_payload,
        summary_path=summary_path,
        paper_path=paper_path,
        raise_on_error=True,
    )
    return {
        "metrics_path": str(m_path),
        "consistency_gate": gate,
        "artifact_parity": parity,
    }
