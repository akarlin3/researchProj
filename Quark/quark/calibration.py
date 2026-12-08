"""Jet tagging & calorimetry conformal uncertainty quantification under generator shift."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

DEFAULT_SEED = 20261127


SUPPORTED_GENERATORS: tuple[str, ...] = (
    "pythia_nominal",
    "herwig_shifted",
    "sherpa_cluster_shifted",
    "pythia_high_pileup",
)


@dataclass(frozen=True)
class JetEvent:
    """Single reconstructed collider jet record (public-schema compatible)."""

    pt_gev: float
    mass_gev: float
    tau21: float
    em_fraction: float
    n_constituents: int
    true_energy_gev: float
    pred_energy_gev: float
    true_label: int  # 0 = QCD multijet, 1 = boosted W/top signal
    tagger_prob: float
    generator: str  # "pythia_nominal", "herwig_shifted", "sherpa_cluster_shifted", or "pythia_high_pileup"
    abs_eta: float = 0.0
    pileup_mu: float = 25.0


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def generate_jet_dataset(
    n_events: int,
    generator: str = "pythia_nominal",
    seed: int = DEFAULT_SEED,
) -> list[JetEvent]:
    """Generate deterministic jet/calorimetry samples across generator and pileup regimes."""
    if generator not in SUPPORTED_GENERATORS:
        raise ValueError(f"Unsupported generator regime: {generator!r}")

    rng = random.Random(seed)
    events: list[JetEvent] = []

    if generator in {"pythia_nominal", "herwig_shifted"}:
        shifted = generator == "herwig_shifted"
        for _ in range(n_events):
            is_signal = 1 if rng.random() < 0.35 else 0
            # Falling power-law-like transverse momentum distribution in [100, 900] GeV
            u = max(1e-6, rng.random())
            pt_base = 100.0 * (u ** (-0.36))
            pt = min(900.0, pt_base * (1.06 if shifted else 1.0))

            # Jet mass, N-subjettiness tau21, EM fraction, and constituent multiplicity
            if is_signal:
                mass = max(40.0, rng.gauss(82.0 + (3.5 if shifted else 0.0), 10.5 if shifted else 8.0))
                tau21 = min(0.98, max(0.05, rng.gauss(0.32 + (0.07 if shifted else 0.0), 0.11 if shifted else 0.09)))
            else:
                mass = max(12.0, rng.gauss(42.0 + (5.0 if shifted else 0.0), 17.0 if shifted else 14.0))
                tau21 = min(0.98, max(0.05, rng.gauss(0.64 + (0.04 if shifted else 0.0), 0.14 if shifted else 0.12)))

            em_frac = min(0.98, max(0.05, rng.gauss(0.58 - (0.06 if shifted else 0.0), 0.12)))
            n_const = max(
                8,
                int(
                    round(
                        22.0
                        + 0.045 * pt
                        + (6.5 if shifted else 0.0)
                        + (4.0 if is_signal else 0.0)
                        + rng.gauss(0.0, 5.5 if shifted else 4.2)
                    )
                ),
            )

            # True calorimeter jet energy with slight pseudorapidity boost
            cosh_eta = 1.0 + 0.35 * (rng.random() ** 2)
            abs_eta = math.acosh(max(1.0, cosh_eta))
            true_energy = pt * cosh_eta

            # Calorimeter regression model trained on Pythia-like nominal shower response
            # Under Herwig-like shift: higher neutral-pion/hadronic variance + pT-dependent bias
            noise_scale = (0.042 * true_energy + 2.5) * (1.42 if shifted else 1.0)
            bias = (-0.028 * true_energy - 0.18 * (n_const - 35.0)) if shifted else 0.0
            pred_energy = max(20.0, true_energy + bias + rng.gauss(0.0, noise_scale))

            # Boosted jet tagger logit calibrated on Pythia-like features
            logit = (
                -0.35
                + 0.055 * (mass - 62.0)
                - 5.2 * (tau21 - 0.48)
                + 0.0012 * (pt - 250.0)
                + rng.gauss(0.0, 0.55 if shifted else 0.35)
            )
            tagger_prob = _sigmoid(logit)

            events.append(
                JetEvent(
                    pt_gev=pt,
                    mass_gev=mass,
                    tau21=tau21,
                    em_fraction=em_frac,
                    n_constituents=n_const,
                    true_energy_gev=true_energy,
                    pred_energy_gev=pred_energy,
                    true_label=is_signal,
                    tagger_prob=tagger_prob,
                    generator=generator,
                    abs_eta=abs_eta,
                    pileup_mu=25.0,
                )
            )
        return events

    if generator == "sherpa_cluster_shifted":
        # Sherpa-like CKKW-L ME+PS merging + cluster hadronization / dipole recoil shift
        for _ in range(n_events):
            is_signal = 1 if rng.random() < 0.35 else 0
            u = max(1e-6, rng.random())
            pt_base = 100.0 * (u ** (-0.36))
            pt = min(900.0, pt_base * 1.04)

            if is_signal:
                mass = max(40.0, rng.gauss(84.2, 9.6))
                tau21 = min(0.98, max(0.05, rng.gauss(0.365, 0.10)))
            else:
                mass = max(12.0, rng.gauss(45.5, 16.0))
                tau21 = min(0.98, max(0.05, rng.gauss(0.665, 0.13)))

            em_frac = min(0.98, max(0.05, rng.gauss(0.545, 0.125)))
            n_const = max(
                8,
                int(
                    round(
                        22.0
                        + 0.045 * pt
                        + 4.5
                        + (4.0 if is_signal else 0.0)
                        + rng.gauss(0.0, 5.0)
                    )
                ),
            )

            cosh_eta = 1.0 + 0.45 * (rng.random() ** 2)
            abs_eta = math.acosh(max(1.0, cosh_eta))
            true_energy = pt * cosh_eta

            noise_scale = (0.042 * true_energy + 2.5) * 1.26
            bias = -0.019 * true_energy - 0.13 * (n_const - 35.0)
            pred_energy = max(20.0, true_energy + bias + rng.gauss(0.0, noise_scale))

            logit = (
                -0.35
                + 0.055 * (mass - 62.0)
                - 5.2 * (tau21 - 0.48)
                + 0.0012 * (pt - 250.0)
                + rng.gauss(0.0, 0.46)
            )
            tagger_prob = _sigmoid(logit)

            events.append(
                JetEvent(
                    pt_gev=pt,
                    mass_gev=mass,
                    tau21=tau21,
                    em_fraction=em_frac,
                    n_constituents=n_const,
                    true_energy_gev=true_energy,
                    pred_energy_gev=pred_energy,
                    true_label=is_signal,
                    tagger_prob=tagger_prob,
                    generator=generator,
                    abs_eta=abs_eta,
                    pileup_mu=25.0,
                )
            )
        return events

    # generator == "pythia_high_pileup": HL-LHC <mu> = 60 pileup stress regime
    for _ in range(n_events):
        is_signal = 1 if rng.random() < 0.35 else 0
        ev_mu = max(25.0, rng.gauss(60.0, 7.5))
        delta_mu = ev_mu - 25.0

        u = max(1e-6, rng.random())
        pt_base = 100.0 * (u ** (-0.36))
        pt = min(900.0, pt_base + 0.32 * delta_mu)

        if is_signal:
            mass = max(40.0, rng.gauss(82.0 + 0.18 * delta_mu, 11.0))
            tau21 = min(0.98, max(0.05, rng.gauss(0.37, 0.11)))
        else:
            mass = max(12.0, rng.gauss(42.0 + 0.24 * delta_mu, 17.5))
            tau21 = min(0.98, max(0.05, rng.gauss(0.67, 0.13)))

        em_frac = min(0.98, max(0.05, rng.gauss(0.53, 0.13)))
        n_const = max(
            8,
            int(
                round(
                    22.0
                    + 0.045 * pt
                    + 0.34 * delta_mu
                    + (4.0 if is_signal else 0.0)
                    + rng.gauss(0.0, 6.0)
                )
            ),
        )

        # Extended forward rapidity reach under high-pileup acceptance
        cosh_eta = 1.0 + 0.58 * (rng.random() ** 2)
        abs_eta = math.acosh(max(1.0, cosh_eta))
        true_energy = pt * cosh_eta

        # Unsubtracted pileup energy pedestal and stochastic pileup noise increasing forward
        noise_scale = (0.042 * true_energy + 2.5) * 1.28 + 0.18 * delta_mu
        bias = 0.22 * delta_mu * (1.0 + 0.30 * abs_eta)
        pred_energy = max(20.0, true_energy + bias + rng.gauss(0.0, noise_scale))

        logit = (
            -0.35
            + 0.055 * (mass - 62.0)
            - 5.2 * (tau21 - 0.48)
            + 0.0012 * (pt - 250.0)
            + rng.gauss(0.0, 0.50)
        )
        tagger_prob = _sigmoid(logit)

        events.append(
            JetEvent(
                pt_gev=pt,
                mass_gev=mass,
                tau21=tau21,
                em_fraction=em_frac,
                n_constituents=n_const,
                true_energy_gev=true_energy,
                pred_energy_gev=pred_energy,
                true_label=is_signal,
                tagger_prob=tagger_prob,
                generator=generator,
                abs_eta=abs_eta,
                pileup_mu=round(ev_mu, 4),
            )
        )

    return events


def conformal_quantile(scores: list[float], alpha: float) -> float:
    """Finite-sample split-conformal quantile at level ceil((n+1)*(1-alpha))/n."""
    if not scores:
        raise ValueError("Calibration scores must be non-empty.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1).")
    ordered = sorted(scores)
    n = len(ordered)
    rank = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha))))
    return ordered[rank - 1]


def weighted_conformal_quantile(
    scores: list[float],
    weights: list[float],
    alpha: float,
) -> float:
    """Importance-weighted conformal quantile for covariate shift recalibration."""
    if len(scores) != len(weights) or not scores:
        raise ValueError("scores and weights must be non-empty and equal length.")
    total_w = sum(max(0.0, w) for w in weights)
    if total_w <= 0.0:
        return conformal_quantile(scores, alpha)
    pairs = sorted(zip(scores, weights), key=lambda x: x[0])
    threshold = (1.0 - alpha) * total_w
    cumulative = 0.0
    for s, w in pairs:
        cumulative += max(0.0, w)
        if cumulative >= threshold:
            return s
    return pairs[-1][0]


def _estimate_shift_weights(
    cal_events: list[JetEvent],
    target_events: list[JetEvent],
) -> list[float]:
    """Estimate smooth Gaussian-ratio importance weights on (n_constituents, tau21, em_fraction)."""
    def stats(vals: list[float]) -> tuple[float, float]:
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals) - 1)
        return mean, max(var, 1e-6)

    cal_n, cal_nv = stats([float(e.n_constituents) for e in cal_events])
    tgt_n, tgt_nv = stats([float(e.n_constituents) for e in target_events])
    cal_t, cal_tv = stats([e.tau21 for e in cal_events])
    tgt_t, tgt_tv = stats([e.tau21 for e in target_events])

    weights: list[float] = []
    for e in cal_events:
        log_r = (
            -0.5 * ((e.n_constituents - tgt_n) ** 2 / tgt_nv - (e.n_constituents - cal_n) ** 2 / cal_nv)
            - 0.5 * ((e.tau21 - tgt_t) ** 2 / tgt_tv - (e.tau21 - cal_t) ** 2 / cal_tv)
            + 0.5 * math.log((cal_nv * cal_tv) / (tgt_nv * tgt_tv))
        )
        # Clip log-ratios for finite-sample stability
        weights.append(math.exp(max(-2.5, min(2.5, log_r))))
    return weights


def evaluate_calorimetry_conformal(
    cal_events: list[JetEvent],
    eval_events: list[JetEvent],
    alpha: float = 0.10,
    weighted: bool = False,
) -> dict[str, Any]:
    """Evaluate marginal and pT-binned conditional coverage and interval width."""
    cal_scores = [abs(e.true_energy_gev - e.pred_energy_gev) for e in cal_events]
    if weighted:
        weights = _estimate_shift_weights(cal_events, eval_events)
        q_hat = weighted_conformal_quantile(cal_scores, weights, alpha=alpha)
    else:
        q_hat = conformal_quantile(cal_scores, alpha=alpha)

    covered = [abs(e.true_energy_gev - e.pred_energy_gev) <= q_hat for e in eval_events]
    marginal_cov = sum(covered) / len(eval_events)
    width = 2.0 * q_hat

    # Conditional coverage across three pT bins: [100,200), [200,400), [400,inf)
    bins = [
        ("pt_100_200", 0.0, 200.0),
        ("pt_200_400", 200.0, 400.0),
        ("pt_400_plus", 400.0, 1e9),
    ]
    conditional_cov: dict[str, float] = {}
    for label, lo, hi in bins:
        in_bin = [
            abs(e.true_energy_gev - e.pred_energy_gev) <= q_hat
            for e in eval_events
            if lo <= e.pt_gev < hi
        ]
        conditional_cov[label] = round(sum(in_bin) / len(in_bin), 4) if in_bin else 0.0

    worst_bin_cov = min(conditional_cov.values())
    target_cov = 1.0 - alpha

    return {
        "target_coverage": round(target_cov, 4),
        "q_hat_gev": round(q_hat, 4),
        "interval_width_gev": round(width, 4),
        "marginal_coverage": round(marginal_cov, 4),
        "undercoverage_gap": round(max(0.0, target_cov - marginal_cov), 4),
        "conditional_coverage_by_pt": conditional_cov,
        "worst_bin_coverage": round(worst_bin_cov, 4),
        "weighted_recalibration": weighted,
        "n_eval": len(eval_events),
    }


def conformal_jet_tagging_eval(
    cal_events: list[JetEvent],
    eval_events: list[JetEvent],
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Evaluate split-conformal prediction sets for binary jet tagging (QCD vs. signal)."""
    cal_scores = [
        (1.0 - e.tagger_prob) if e.true_label == 1 else e.tagger_prob
        for e in cal_events
    ]
    q_hat = conformal_quantile(cal_scores, alpha=alpha)

    covered = 0
    set_sizes: list[int] = []
    singleton_count = 0
    for e in eval_events:
        pred_set = []
        if e.tagger_prob <= q_hat:  # nonconformity for label 0 is tagger_prob
            pred_set.append(0)
        if (1.0 - e.tagger_prob) <= q_hat:  # nonconformity for label 1 is 1 - tagger_prob
            pred_set.append(1)
        if e.true_label in pred_set:
            covered += 1
        set_sizes.append(len(pred_set))
        if len(pred_set) == 1:
            singleton_count += 1

    return {
        "target_coverage": round(1.0 - alpha, 4),
        "q_hat_score": round(q_hat, 4),
        "empirical_coverage": round(covered / len(eval_events), 4),
        "avg_set_size": round(sum(set_sizes) / len(set_sizes), 4),
        "singleton_rate": round(singleton_count / len(eval_events), 4),
        "n_eval": len(eval_events),
    }


PT_BINS: tuple[tuple[str, float, float], ...] = (
    ("pt_100_200", 0.0, 200.0),
    ("pt_200_400", 200.0, 400.0),
    ("pt_400_plus", 400.0, 1e9),
)


def _pt_bin_label(pt_gev: float) -> str:
    for label, lo, hi in PT_BINS:
        if lo <= pt_gev < hi:
            return label
    return PT_BINS[-1][0]


def _eta_region_label(abs_eta: float, eta_split: float = 0.45) -> str:
    return "central" if abs_eta < eta_split else "forward"


def evaluate_mondrian_calorimetry_conformal(
    cal_events: list[JetEvent],
    eval_events: list[JetEvent],
    alpha: float = 0.10,
    weighted: bool = False,
    min_cell_count: int = 12,
    eta_split: float = 0.45,
) -> dict[str, Any]:
    """Evaluate (pT, |eta|)-stratified Mondrian conformal calorimetry intervals with hierarchical fallback."""
    if not cal_events or not eval_events:
        raise ValueError("cal_events and eval_events must be non-empty.")

    cal_scores = [abs(e.true_energy_gev - e.pred_energy_gev) for e in cal_events]
    cal_weights = _estimate_shift_weights(cal_events, eval_events) if weighted else [1.0] * len(cal_events)

    def _quant(indices: list[int]) -> float:
        sub_scores = [cal_scores[i] for i in indices]
        if weighted:
            sub_weights = [cal_weights[i] for i in indices]
            return weighted_conformal_quantile(sub_scores, sub_weights, alpha=alpha)
        return conformal_quantile(sub_scores, alpha=alpha)

    global_q = _quant(list(range(len(cal_events))))

    pt_indices: dict[str, list[int]] = {label: [] for label, _, _ in PT_BINS}
    cell_indices: dict[str, list[int]] = {}
    for label, _, _ in PT_BINS:
        for reg in ("central", "forward"):
            cell_indices[f"{label}_{reg}"] = []

    for idx, ev in enumerate(cal_events):
        b_label = _pt_bin_label(ev.pt_gev)
        r_label = _eta_region_label(ev.abs_eta, eta_split=eta_split)
        pt_indices[b_label].append(idx)
        cell_indices[f"{b_label}_{r_label}"].append(idx)

    pt_quantiles: dict[str, float] = {}
    for label, _, _ in PT_BINS:
        idxs = pt_indices[label]
        pt_quantiles[label] = _quant(idxs) if len(idxs) >= min_cell_count else global_q

    cell_quantiles: dict[str, float] = {}
    cell_cal_counts: dict[str, int] = {}
    cell_fallback_level: dict[str, str] = {}
    for label, _, _ in PT_BINS:
        for reg in ("central", "forward"):
            cell_key = f"{label}_{reg}"
            idxs = cell_indices[cell_key]
            cell_cal_counts[cell_key] = len(idxs)
            if len(idxs) >= min_cell_count:
                cell_quantiles[cell_key] = _quant(idxs)
                cell_fallback_level[cell_key] = "cell"
            elif len(pt_indices[label]) >= min_cell_count:
                cell_quantiles[cell_key] = pt_quantiles[label]
                cell_fallback_level[cell_key] = "pt_bin"
            else:
                cell_quantiles[cell_key] = global_q
                cell_fallback_level[cell_key] = "global"

    covered_flags: list[bool] = []
    widths: list[float] = []
    cov_by_pt_lists: dict[str, list[bool]] = {label: [] for label, _, _ in PT_BINS}
    cov_by_cell_lists: dict[str, list[bool]] = {k: [] for k in cell_quantiles}

    for ev in eval_events:
        b_label = _pt_bin_label(ev.pt_gev)
        r_label = _eta_region_label(ev.abs_eta, eta_split=eta_split)
        cell_key = f"{b_label}_{r_label}"
        q_cell = cell_quantiles[cell_key]
        is_cov = abs(ev.true_energy_gev - ev.pred_energy_gev) <= q_cell
        covered_flags.append(is_cov)
        widths.append(2.0 * q_cell)
        cov_by_pt_lists[b_label].append(is_cov)
        cov_by_cell_lists[cell_key].append(is_cov)

    marginal_cov = sum(covered_flags) / len(eval_events)
    mean_width = sum(widths) / len(widths)

    conditional_cov_pt: dict[str, float] = {
        label: (round(sum(vals) / len(vals), 4) if vals else 0.0)
        for label, vals in cov_by_pt_lists.items()
    }
    conditional_cov_cell: dict[str, float] = {
        cell_key: (round(sum(vals) / len(vals), 4) if vals else 0.0)
        for cell_key, vals in cov_by_cell_lists.items()
    }
    non_empty_cells = [
        round(sum(vals) / len(vals), 4)
        for vals in cov_by_cell_lists.values()
        if vals
    ]
    worst_bin_cov = min(conditional_cov_pt.values())
    worst_cell_cov = min(non_empty_cells) if non_empty_cells else 0.0
    target_cov = 1.0 - alpha

    return {
        "target_coverage": round(target_cov, 4),
        "mean_interval_width_gev": round(mean_width, 4),
        "marginal_coverage": round(marginal_cov, 4),
        "undercoverage_gap": round(max(0.0, target_cov - marginal_cov), 4),
        "conditional_coverage_by_pt": conditional_cov_pt,
        "conditional_coverage_by_pt_eta": conditional_cov_cell,
        "worst_bin_coverage": round(worst_bin_cov, 4),
        "worst_cell_coverage": round(worst_cell_cov, 4),
        "cell_quantiles_gev": {k: round(v, 4) for k, v in cell_quantiles.items()},
        "cell_cal_counts": cell_cal_counts,
        "cell_fallback_level": cell_fallback_level,
        "weighted_recalibration": weighted,
        "min_cell_count": min_cell_count,
        "eta_split": eta_split,
        "n_eval": len(eval_events),
    }


def evaluate_multi_generator_pileup_stress(
    cal_events: list[JetEvent] | None = None,
    seed: int = DEFAULT_SEED,
    n_cal: int = 800,
    n_eval: int = 1000,
    alpha: float = 0.10,
    min_cell_count: int = 12,
) -> dict[str, dict[str, Any]]:
    """Evaluate global, weighted, and Mondrian conformal intervals across multi-generator and high-pileup regimes."""
    cal = cal_events if cal_events is not None else generate_jet_dataset(
        n_cal, generator="pythia_nominal", seed=seed
    )
    regime_seeds = (
        ("pythia_nominal", seed + 1),
        ("herwig_shifted", seed + 2),
        ("sherpa_cluster_shifted", seed + 3),
        ("pythia_high_pileup", seed + 4),
    )
    results: dict[str, dict[str, Any]] = {}
    for regime, r_seed in regime_seeds:
        ev_ds = generate_jet_dataset(n_eval, generator=regime, seed=r_seed)
        results[regime] = {
            "seed": r_seed,
            "mean_pileup_mu": round(sum(e.pileup_mu for e in ev_ds) / len(ev_ds), 2),
            "mean_abs_eta": round(sum(e.abs_eta for e in ev_ds) / len(ev_ds), 4),
            "global_unweighted": evaluate_calorimetry_conformal(cal, ev_ds, alpha=alpha, weighted=False),
            "global_weighted": evaluate_calorimetry_conformal(cal, ev_ds, alpha=alpha, weighted=True),
            "mondrian_unweighted": evaluate_mondrian_calorimetry_conformal(
                cal, ev_ds, alpha=alpha, weighted=False, min_cell_count=min_cell_count
            ),
            "mondrian_weighted": evaluate_mondrian_calorimetry_conformal(
                cal, ev_ds, alpha=alpha, weighted=True, min_cell_count=min_cell_count
            ),
            "jet_tagging": conformal_jet_tagging_eval(cal, ev_ds, alpha=alpha),
        }
    return results


def generate_pileup_jet_dataset(
    n_events: int,
    target_mu: float = 60.0,
    seed: int = DEFAULT_SEED,
) -> list[JetEvent]:
    """Generate deterministic jets at an arbitrary mean pileup level <mu> >= 0."""
    if n_events <= 0:
        raise ValueError("n_events must be positive.")
    if target_mu < 0.0:
        raise ValueError("target_mu must be non-negative.")

    rng = random.Random(seed)
    events: list[JetEvent] = []
    mu_sigma = 0.0 if target_mu == 25.0 else max(2.5, 0.125 * target_mu)

    for _ in range(n_events):
        is_signal = 1 if rng.random() < 0.35 else 0
        ev_mu = 25.0 if mu_sigma == 0.0 else max(0.0, rng.gauss(target_mu, mu_sigma))
        delta_mu = max(0.0, ev_mu - 25.0)

        u = max(1e-6, rng.random())
        pt_base = 100.0 * (u ** (-0.36))
        pt = min(900.0, pt_base + 0.32 * delta_mu)

        if is_signal:
            mass = max(40.0, rng.gauss(82.0 + 0.18 * delta_mu, 8.0 + 0.085 * delta_mu))
            tau21 = min(0.98, max(0.05, rng.gauss(0.32 + 0.0014 * delta_mu, 0.09 + 0.00055 * delta_mu)))
        else:
            mass = max(12.0, rng.gauss(42.0 + 0.24 * delta_mu, 14.0 + 0.10 * delta_mu))
            tau21 = min(0.98, max(0.05, rng.gauss(0.64 + 0.00085 * delta_mu, 0.12 + 0.0003 * delta_mu)))

        em_frac = min(0.98, max(0.05, rng.gauss(0.58 - 0.0014 * delta_mu, 0.12 + 0.0003 * delta_mu)))
        n_const = max(
            8,
            int(
                round(
                    22.0
                    + 0.045 * pt
                    + 0.34 * delta_mu
                    + (4.0 if is_signal else 0.0)
                    + rng.gauss(0.0, 4.2 + 0.05 * delta_mu)
                )
            ),
        )

        cosh_eta = 1.0 + (0.35 + 0.0065 * delta_mu) * (rng.random() ** 2)
        abs_eta = math.acosh(max(1.0, cosh_eta))
        true_energy = pt * cosh_eta

        noise_scale = (0.042 * true_energy + 2.5) * (1.0 + 0.008 * delta_mu) + 0.18 * delta_mu
        bias = 0.22 * delta_mu * (1.0 + 0.30 * abs_eta)
        pred_energy = max(20.0, true_energy + bias + rng.gauss(0.0, noise_scale))

        logit = (
            -0.35
            + 0.055 * (mass - 62.0)
            - 5.2 * (tau21 - 0.48)
            + 0.0012 * (pt - 250.0)
            + rng.gauss(0.0, 0.35 + 0.0042 * delta_mu)
        )
        tagger_prob = _sigmoid(logit)

        events.append(
            JetEvent(
                pt_gev=pt,
                mass_gev=mass,
                tau21=tau21,
                em_fraction=em_frac,
                n_constituents=n_const,
                true_energy_gev=true_energy,
                pred_energy_gev=pred_energy,
                true_label=is_signal,
                tagger_prob=tagger_prob,
                generator=f"pythia_mu_{int(round(target_mu))}",
                abs_eta=abs_eta,
                pileup_mu=round(ev_mu, 4),
            )
        )
    return events


def sweep_mondrian_pt_rapidity_grid(
    cal_events: list[JetEvent],
    eval_events: list[JetEvent],
    alpha: float = 0.10,
    eta_splits: tuple[float, ...] = (0.30, 0.45, 0.65),
    min_cell_counts: tuple[int, ...] = (8, 12, 24),
    weighted: bool = False,
) -> dict[str, dict[str, Any]]:
    """Sweep (eta_split, min_cell_count) hyperparameters for (pT, |eta|)-Mondrian calorimetry calibration."""
    if not eta_splits or not min_cell_counts:
        raise ValueError("eta_splits and min_cell_counts must be non-empty.")

    grid_results: dict[str, dict[str, Any]] = {}
    for eta_s in eta_splits:
        if eta_s <= 0.0:
            raise ValueError("eta_split must be positive.")
        for m_cnt in min_cell_counts:
            if m_cnt < 1:
                raise ValueError("min_cell_count must be >= 1.")
            res = evaluate_mondrian_calorimetry_conformal(
                cal_events,
                eval_events,
                alpha=alpha,
                weighted=weighted,
                min_cell_count=m_cnt,
                eta_split=eta_s,
            )
            levels = list(res["cell_fallback_level"].values())
            key = f"eta_{eta_s:.2f}_min_{m_cnt}"
            grid_results[key] = {
                "eta_split": eta_s,
                "min_cell_count": m_cnt,
                "marginal_coverage": res["marginal_coverage"],
                "worst_bin_coverage": res["worst_bin_coverage"],
                "worst_cell_coverage": res["worst_cell_coverage"],
                "high_pt_coverage": res["conditional_coverage_by_pt"]["pt_400_plus"],
                "mean_interval_width_gev": res["mean_interval_width_gev"],
                "n_cell_level": levels.count("cell"),
                "n_pt_bin_fallback": levels.count("pt_bin"),
                "n_global_fallback": levels.count("global"),
            }
    return grid_results


def sweep_pileup_mu_stress(
    cal_events: list[JetEvent] | None = None,
    mu_levels: tuple[float, ...] = (25.0, 40.0, 60.0, 80.0),
    seed: int = DEFAULT_SEED,
    n_cal: int = 800,
    n_eval: int = 1000,
    alpha: float = 0.10,
    min_cell_count: int = 12,
) -> dict[str, dict[str, Any]]:
    """Sweep mean pileup <mu> levels to track conformal coverage decay and label-free shift growth."""
    from quark.shift_monitor import compute_wasserstein_1d, monitor_generator_shift

    if not mu_levels:
        raise ValueError("mu_levels must be non-empty.")

    cal = (
        cal_events
        if cal_events is not None
        else generate_jet_dataset(n_cal, generator="pythia_nominal", seed=seed)
    )
    sweep_out: dict[str, dict[str, Any]] = {}
    for idx, mu_val in enumerate(mu_levels):
        ev_seed = seed + 200 + idx
        ev_ds = generate_pileup_jet_dataset(n_eval, target_mu=mu_val, seed=ev_seed)
        shift_rep = monitor_generator_shift(cal, ev_ds, include_rapidity_pileup=False)
        mu_w1 = compute_wasserstein_1d([e.pileup_mu for e in cal], [e.pileup_mu for e in ev_ds])
        key = f"mu_{int(round(mu_val))}"
        sweep_out[key] = {
            "target_mu": mu_val,
            "mean_pileup_mu": round(sum(e.pileup_mu for e in ev_ds) / len(ev_ds), 2),
            "pileup_mu_wasserstein_1d": round(mu_w1, 4),
            "shift_max_psi": shift_rep.max_psi,
            "shift_max_ks": shift_rep.max_ks,
            "shift_alert_level": shift_rep.alert_level,
            "global_unweighted": evaluate_calorimetry_conformal(cal, ev_ds, alpha=alpha, weighted=False),
            "global_weighted": evaluate_calorimetry_conformal(cal, ev_ds, alpha=alpha, weighted=True),
            "mondrian_unweighted": evaluate_mondrian_calorimetry_conformal(
                cal, ev_ds, alpha=alpha, weighted=False, min_cell_count=min_cell_count
            ),
        }
    return sweep_out


def conformal_mondrian_jet_tagging_eval(
    cal_events: list[JetEvent],
    eval_events: list[JetEvent],
    alpha: float = 0.10,
    min_cell_count: int = 12,
    eta_split: float = 0.45,
) -> dict[str, Any]:
    """Evaluate (pT, |eta|)-stratified Mondrian conformal prediction sets for binary boosted-jet tagging."""
    if not cal_events or not eval_events:
        raise ValueError("cal_events and eval_events must be non-empty.")

    cal_scores = [
        (1.0 - e.tagger_prob) if e.true_label == 1 else e.tagger_prob
        for e in cal_events
    ]
    global_q = conformal_quantile(cal_scores, alpha=alpha)

    pt_indices: dict[str, list[int]] = {label: [] for label, _, _ in PT_BINS}
    cell_indices: dict[str, list[int]] = {
        f"{label}_{reg}": []
        for label, _, _ in PT_BINS
        for reg in ("central", "forward")
    }
    for idx, ev in enumerate(cal_events):
        b_label = _pt_bin_label(ev.pt_gev)
        r_label = _eta_region_label(ev.abs_eta, eta_split=eta_split)
        pt_indices[b_label].append(idx)
        cell_indices[f"{b_label}_{r_label}"].append(idx)

    pt_q = {
        label: (
            conformal_quantile([cal_scores[i] for i in idxs], alpha=alpha)
            if len(idxs) >= min_cell_count
            else global_q
        )
        for label, idxs in pt_indices.items()
    }
    cell_q: dict[str, float] = {}
    cell_fallback: dict[str, str] = {}
    for label, _, _ in PT_BINS:
        for reg in ("central", "forward"):
            ck = f"{label}_{reg}"
            idxs = cell_indices[ck]
            if len(idxs) >= min_cell_count:
                cell_q[ck] = conformal_quantile([cal_scores[i] for i in idxs], alpha=alpha)
                cell_fallback[ck] = "cell"
            elif len(pt_indices[label]) >= min_cell_count:
                cell_q[ck] = pt_q[label]
                cell_fallback[ck] = "pt_bin"
            else:
                cell_q[ck] = global_q
                cell_fallback[ck] = "global"

    covered_flags: list[bool] = []
    set_sizes: list[int] = []
    singleton_count = 0
    cov_by_pt: dict[str, list[bool]] = {label: [] for label, _, _ in PT_BINS}

    for ev in eval_events:
        b_label = _pt_bin_label(ev.pt_gev)
        r_label = _eta_region_label(ev.abs_eta, eta_split=eta_split)
        q_c = cell_q[f"{b_label}_{r_label}"]
        pred_set = []
        if ev.tagger_prob <= q_c:
            pred_set.append(0)
        if (1.0 - ev.tagger_prob) <= q_c:
            pred_set.append(1)
        is_cov = ev.true_label in pred_set
        covered_flags.append(is_cov)
        set_sizes.append(len(pred_set))
        if len(pred_set) == 1:
            singleton_count += 1
        cov_by_pt[b_label].append(is_cov)

    cond_pt = {
        label: (round(sum(vals) / len(vals), 4) if vals else 0.0)
        for label, vals in cov_by_pt.items()
    }
    return {
        "target_coverage": round(1.0 - alpha, 4),
        "empirical_coverage": round(sum(covered_flags) / len(eval_events), 4),
        "conditional_coverage_by_pt": cond_pt,
        "worst_bin_coverage": round(min(cond_pt.values()), 4),
        "avg_set_size": round(sum(set_sizes) / len(set_sizes), 4),
        "singleton_rate": round(singleton_count / len(eval_events), 4),
        "cell_quantiles_score": {k: round(v, 4) for k, v in cell_q.items()},
        "cell_fallback_level": cell_fallback,
        "n_eval": len(eval_events),
    }


