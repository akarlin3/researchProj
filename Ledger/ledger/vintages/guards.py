"""Chronicle causal guards and batch vintage look-ahead audit helpers."""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

from ledger.data import AlignedForecastRecord, assert_no_lookahead
from ledger.vintages.registry import VintageRecord


@dataclass(frozen=True)
class VintageAuditReport:
    """Structured result of a batch causal vintage audit."""

    passed: bool
    checked_count: int
    violation_count: int
    violations: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def audit_vintage_visibility(
    as_of_date: dt.date | str,
    records: Sequence[VintageRecord],
    raise_on_violation: bool = True,
) -> VintageAuditReport:
    """Verify every ``VintageRecord`` in a conditioning batch was released on or before ``as_of_date``."""
    violations: List[str] = []
    for idx, rec in enumerate(records):
        try:
            assert_no_lookahead(as_of_date, rec.release_date)
        except ValueError as exc:
            violations.append(
                f"index={idx} ({rec.series_id} {rec.period} {rec.vintage_id}): {exc}"
            )

    report = VintageAuditReport(
        passed=len(violations) == 0,
        checked_count=len(records),
        violation_count=len(violations),
        violations=tuple(violations),
    )
    if violations and raise_on_violation:
        raise ValueError(
            f"Chronicle vintage visibility audit failed ({len(violations)} violations): "
            + "; ".join(violations[:3])
        )
    return report


def audit_aligned_records(
    records: Sequence[AlignedForecastRecord],
    raise_on_violation: bool = True,
) -> VintageAuditReport:
    """Batch-audit aligned forecast records for strict causal vintage and target release bounds.

    Enforces two invariants on every record:
    1. ``known_release_date <= as_of_date`` (when ``known_release_date`` is present),
    2. ``as_of_date < target_end_release_date`` (strictly forward-looking target).
    """
    violations: List[str] = []
    for idx, rec in enumerate(records):
        as_of = rec.expectation.as_of_date
        if rec.known_release_date is not None:
            try:
                assert_no_lookahead(as_of, rec.known_release_date)
            except ValueError as exc:
                violations.append(
                    f"index={idx} ({rec.expectation.source_id} {rec.expectation.origin_period}): {exc}"
                )
        if as_of >= rec.target_end_release_date:
            violations.append(
                f"index={idx} ({rec.expectation.source_id} {rec.expectation.origin_period}): "
                f"target look-ahead as_of={as_of.isoformat()} >= target_end_release={rec.target_end_release_date.isoformat()}"
            )

    report = VintageAuditReport(
        passed=len(violations) == 0,
        checked_count=len(records),
        violation_count=len(violations),
        violations=tuple(violations),
    )
    if violations and raise_on_violation:
        raise ValueError(
            f"Chronicle aligned-record audit failed ({len(violations)} violations): "
            + "; ".join(violations[:3])
        )
    return report


__all__ = [
    "assert_no_lookahead",
    "VintageAuditReport",
    "audit_vintage_visibility",
    "audit_aligned_records",
]
