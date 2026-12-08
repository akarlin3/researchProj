"""Label-free covariate shift monitoring for Monte Carlo generator drift."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from quark.calibration import JetEvent


@dataclass(frozen=True)
class ShiftReport:
    """Summary of label-free covariate shift diagnostics across jet observables."""

    reference_regime: str
    target_regime: str
    psi_by_feature: dict[str, float]
    ks_by_feature: dict[str, float]
    wasserstein_by_feature: dict[str, float]
    max_psi: float
    max_ks: float
    alert_level: str  # "nominal", "watch", "shift_detected"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_psi(ref_vals: list[float], tgt_vals: list[float], n_bins: int = 10) -> float:
    """Population Stability Index (PSI) using quantile-spaced reference bins."""
    if not ref_vals or not tgt_vals:
        raise ValueError("Reference and target samples must be non-empty.")
    ordered = sorted(ref_vals)
    edges = [
        ordered[min(len(ordered) - 1, int(i * len(ordered) / n_bins))]
        for i in range(1, n_bins)
    ]

    def bin_counts(vals: list[float]) -> list[float]:
        counts = [0] * n_bins
        for v in vals:
            idx = 0
            while idx < len(edges) and v > edges[idx]:
                idx += 1
            counts[idx] += 1
        eps = 1e-6
        total = float(len(vals))
        return [max(eps, c / total) for c in counts]

    p = bin_counts(ref_vals)
    q = bin_counts(tgt_vals)
    return sum((qi - pi) * math.log(qi / pi) for pi, qi in zip(p, q))


def compute_ks_statistic(ref_vals: list[float], tgt_vals: list[float]) -> float:
    """Exact two-sample Kolmogorov-Smirnov statistic with proper tie handling."""
    if not ref_vals or not tgt_vals:
        raise ValueError("Reference and target samples must be non-empty.")
    a = sorted(ref_vals)
    b = sorted(tgt_vals)
    na, nb = len(a), len(b)
    i = j = 0
    max_diff = 0.0
    while i < na or j < nb:
        if i < na and j < nb:
            val = a[i] if a[i] <= b[j] else b[j]
        elif i < na:
            val = a[i]
        else:
            val = b[j]
        while i < na and a[i] <= val:
            i += 1
        while j < nb and b[j] <= val:
            j += 1
        diff = abs(i / na - j / nb)
        if diff > max_diff:
            max_diff = diff
    return max_diff


def compute_wasserstein_1d(ref_vals: list[float], tgt_vals: list[float]) -> float:
    """1D Wasserstein-1 (Earth Mover's) distance via quantile pairing."""
    if not ref_vals or not tgt_vals:
        raise ValueError("Reference and target samples must be non-empty.")
    a = sorted(ref_vals)
    b = sorted(tgt_vals)
    m = max(len(a), len(b))
    total = 0.0
    for k in range(m):
        u = (k + 0.5) / m
        qa = a[min(len(a) - 1, int(u * len(a)))]
        qb = b[min(len(b) - 1, int(u * len(b)))]
        total += abs(qa - qb)
    return total / m


def monitor_generator_shift(
    ref_events: list[JetEvent],
    tgt_events: list[JetEvent],
    psi_alert_threshold: float = 0.15,
    ks_alert_threshold: float = 0.12,
    include_rapidity_pileup: bool = False,
) -> ShiftReport:
    """Run label-free shift monitoring across observable jet kinematics and substructure."""
    extractors: dict[str, Any] = {
        "pt_gev": lambda e: e.pt_gev,
        "mass_gev": lambda e: e.mass_gev,
        "tau21": lambda e: e.tau21,
        "em_fraction": lambda e: e.em_fraction,
        "n_constituents": lambda e: float(e.n_constituents),
    }
    if include_rapidity_pileup:
        extractors["abs_eta"] = lambda e: e.abs_eta
        extractors["pileup_mu"] = lambda e: e.pileup_mu

    psi_map: dict[str, float] = {}
    ks_map: dict[str, float] = {}
    w1_map: dict[str, float] = {}
    for feat, fn in extractors.items():
        rv = [fn(e) for e in ref_events]
        tv = [fn(e) for e in tgt_events]
        psi_map[feat] = round(compute_psi(rv, tv), 4)
        ks_map[feat] = round(compute_ks_statistic(rv, tv), 4)
        w1_map[feat] = round(compute_wasserstein_1d(rv, tv), 4)

    max_psi = max(psi_map.values())
    max_ks = max(ks_map.values())
    if max_psi >= psi_alert_threshold or max_ks >= ks_alert_threshold:
        alert = "shift_detected"
    elif max_psi >= 0.5 * psi_alert_threshold or max_ks >= 0.5 * ks_alert_threshold:
        alert = "watch"
    else:
        alert = "nominal"

    return ShiftReport(
        reference_regime=ref_events[0].generator if ref_events else "unknown",
        target_regime=tgt_events[0].generator if tgt_events else "unknown",
        psi_by_feature=psi_map,
        ks_by_feature=ks_map,
        wasserstein_by_feature=w1_map,
        max_psi=round(max_psi, 4),
        max_ks=round(max_ks, 4),
        alert_level=alert,
    )


def monitor_multi_regime_shifts(
    ref_events: list[JetEvent],
    regime_events: dict[str, list[JetEvent]],
    eta_split: float = 0.45,
    psi_alert_threshold: float = 0.15,
    ks_alert_threshold: float = 0.12,
) -> dict[str, dict[str, Any]]:
    """Run extended multi-regime shift monitoring including |eta|, pileup, and central/forward strata."""
    ref_central = [e for e in ref_events if e.abs_eta < eta_split]
    ref_forward = [e for e in ref_events if e.abs_eta >= eta_split]

    diagnostics: dict[str, dict[str, Any]] = {}
    for name, tgt_events in regime_events.items():
        base_report = monitor_generator_shift(
            ref_events,
            tgt_events,
            psi_alert_threshold=psi_alert_threshold,
            ks_alert_threshold=ks_alert_threshold,
            include_rapidity_pileup=False,
        )
        eta_psi = round(compute_psi([e.abs_eta for e in ref_events], [e.abs_eta for e in tgt_events]), 4)
        eta_ks = round(compute_ks_statistic([e.abs_eta for e in ref_events], [e.abs_eta for e in tgt_events]), 4)
        eta_w1 = round(compute_wasserstein_1d([e.abs_eta for e in ref_events], [e.abs_eta for e in tgt_events]), 4)
        pileup_w1 = round(
            compute_wasserstein_1d([e.pileup_mu for e in ref_events], [e.pileup_mu for e in tgt_events]),
            4,
        )

        tgt_central = [e for e in tgt_events if e.abs_eta < eta_split]
        tgt_forward = [e for e in tgt_events if e.abs_eta >= eta_split]

        stratified: dict[str, dict[str, float]] = {}
        for region_name, r_sub, t_sub in (
            ("central", ref_central, tgt_central),
            ("forward", ref_forward, tgt_forward),
        ):
            if r_sub and t_sub:
                stratified[region_name] = {
                    "n_constituents_ks": round(
                        compute_ks_statistic(
                            [float(e.n_constituents) for e in r_sub],
                            [float(e.n_constituents) for e in t_sub],
                        ),
                        4,
                    ),
                    "pred_energy_w1_gev": round(
                        compute_wasserstein_1d(
                            [e.pred_energy_gev for e in r_sub],
                            [e.pred_energy_gev for e in t_sub],
                        ),
                        4,
                    ),
                }

        entry = base_report.to_dict()
        entry["abs_eta_diagnostics"] = {"psi": eta_psi, "ks": eta_ks, "wasserstein_1d": eta_w1}
        entry["pileup_mu_wasserstein_1d"] = pileup_w1
        entry["eta_stratified_shift"] = stratified
        diagnostics[name] = entry

    return diagnostics

