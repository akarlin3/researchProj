"""Parameter identifiability, subsurface aliasing, boundary-railing, and causal EWS diagnostics.

Supports both single-basin series and multi-basin panels across Theme 2 (causal
AR(1)/variance early-warning signals vs. self-healing transients) and Theme 3
(sensitivity Jacobian conditioning, storage-vs.-recession aliasing ratios, and
bounded NLLS boundary-railing rates).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from monsoon.data import (
    HydroObservation,
    MonsoonDataset,
    assert_no_lookahead,
    select_causal_observations_as_of,
    simulate_water_balance_step,
)
from monsoon.regimes import HYDRO_REGIMES, CausalRegimeState

PARAMETER_NAMES: tuple[str, ...] = (
    "s_max_mm",
    "k_recession",
    "beta_nonlinear",
    "eta_evap",
)

PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    "s_max_mm": (90.0, 560.0),
    "k_recession": (0.04, 0.48),
    "beta_nonlinear": (0.90, 4.20),
    "eta_evap": (0.02, 0.30),
}


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Jacobian conditioning, collinearity, and storage-vs.-recession aliasing summary."""

    n_steps: int
    parameter_names: tuple[str, ...]
    singular_values: tuple[float, ...]
    jacobian_condition_number: float
    fisher_condition_number: float
    effective_rank: float
    collinearity_index: float
    max_pairwise_abs_cosine: float
    storage_recession_abs_cosine: float
    storage_recession_aliasing_ratio: float
    parameter_column_norms: dict[str, float]
    identifiability_status: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["parameter_names"] = list(self.parameter_names)
        payload["singular_values"] = list(self.singular_values)
        return payload


@dataclass(frozen=True)
class EarlyWarningPoint:
    """Strictly causal rolling early-warning point at period ``t``."""

    period: str
    step_index: int
    lag1_autocorrelation: float
    rolling_variance: float
    storage_lag1_autocorrelation: float
    storage_rolling_variance: float
    ews_alert: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def simulate_catchment_trajectory(
    precip_mm: Sequence[float],
    months_of_year: Sequence[int],
    params: Mapping[str, float],
    initial_storage_mm: float = 145.0,
) -> tuple[list[float], list[float]]:
    """Run forward nonlinear water-balance trajectory returning ``(storages_mm, runoffs_mm)``."""
    if len(precip_mm) != len(months_of_year):
        raise ValueError("precip_mm and months_of_year must have equal length.")

    storage = float(initial_storage_mm)
    storages: list[float] = []
    runoffs: list[float] = []
    recent_s: list[float] = []

    for p_val, month in zip(precip_mm, months_of_year):
        ant_dry = 0.0
        if len(recent_s) >= 3:
            mean_prev = sum(recent_s[-4:]) / len(recent_s[-4:])
            ant_dry = max(0.0, (125.0 - mean_prev) / 90.0)
        storage, runoff = simulate_water_balance_step(
            prev_storage_mm=storage,
            precip_mm=float(p_val),
            month_of_year=int(month),
            params=params,
            antecedent_dry_deficit=ant_dry,
        )
        storages.append(storage)
        runoffs.append(runoff)
        recent_s.append(storage)

    return storages, runoffs


def compute_sensitivity_jacobian(
    precip_mm: Sequence[float],
    months_of_year: Sequence[int],
    params: Mapping[str, float],
    initial_storage_mm: float = 145.0,
    rel_step: float = 1e-4,
    active_indices: Sequence[int] | None = None,
) -> list[list[float]]:
    """Compute dimensionless logarithmic sensitivity Jacobian ``J[t, j] = theta_j * dQ_t / dtheta_j``."""
    if not precip_mm:
        raise ValueError("precip_mm must be non-empty.")

    n_total = len(precip_mm)
    eval_idx = list(active_indices) if active_indices is not None else list(range(n_total))
    if not eval_idx:
        raise ValueError("active_indices must be non-empty when provided.")

    cols_by_param: list[list[float]] = []
    for p_name in PARAMETER_NAMES:
        base_val = float(params[p_name])
        delta = max(1e-7, abs(base_val) * rel_step)

        p_plus = dict(params)
        p_minus = dict(params)
        p_plus[p_name] = base_val + delta
        p_minus[p_name] = max(1e-6, base_val - delta)
        denom = p_plus[p_name] - p_minus[p_name]

        _, q_plus = simulate_catchment_trajectory(
            precip_mm, months_of_year, p_plus, initial_storage_mm=initial_storage_mm
        )
        _, q_minus = simulate_catchment_trajectory(
            precip_mm, months_of_year, p_minus, initial_storage_mm=initial_storage_mm
        )

        scale = abs(base_val) if abs(base_val) > 1e-9 else 1.0
        col = [scale * (q_plus[i] - q_minus[i]) / denom for i in eval_idx]
        cols_by_param.append(col)

    n_rows = len(eval_idx)
    n_cols = len(PARAMETER_NAMES)
    return [[cols_by_param[j][i] for j in range(n_cols)] for i in range(n_rows)]


def _jacobi_eigenvalues_symmetric(matrix: Sequence[Sequence[float]], max_iter: int = 80) -> list[float]:
    """Exact symmetric eigenvalue solver via classical Jacobi rotations (descending order)."""
    n = len(matrix)
    a = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
    if n == 0:
        return []
    if n == 1:
        return [a[0][0]]

    for _ in range(max_iter * n * n):
        p, q = 0, 1
        max_off = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(a[i][j])
                if val > max_off:
                    max_off = val
                    p, q = i, j
        if max_off < 1e-14:
            break

        diff = a[q][q] - a[p][p]
        if abs(diff) < 1e-15:
            phi = 0.25 * math.pi
        else:
            phi = 0.5 * math.atan2(2.0 * a[p][q], diff)

        c = math.cos(phi)
        s = math.sin(phi)

        app = c * c * a[p][p] - 2.0 * s * c * a[p][q] + s * s * a[q][q]
        aqq = s * s * a[p][p] + 2.0 * s * c * a[p][q] + c * c * a[q][q]
        a[p][p] = app
        a[q][q] = aqq
        a[p][q] = 0.0
        a[q][p] = 0.0

        for k in range(n):
            if k != p and k != q:
                akp = c * a[k][p] - s * a[k][q]
                akq = s * a[k][p] + c * a[k][q]
                a[k][p] = akp
                a[p][k] = akp
                a[k][q] = akq
                a[q][k] = akq

    eigs = [max(0.0, a[i][i]) for i in range(n)]
    eigs.sort(reverse=True)
    return eigs


def _gram_matrix(jacobian: Sequence[Sequence[float]]) -> list[list[float]]:
    n_cols = len(jacobian[0])
    gram = [[0.0 for _ in range(n_cols)] for _ in range(n_cols)]
    for row in jacobian:
        for i in range(n_cols):
            ri = row[i]
            for j in range(i, n_cols):
                gram[i][j] += ri * row[j]
    for i in range(n_cols):
        for j in range(i):
            gram[i][j] = gram[j][i]
    return gram


def _solve_linear_4x4(mat: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for small regularized normal equations."""
    n = len(rhs)
    aug = [[float(mat[i][j]) for j in range(n)] + [float(rhs[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for r in range(n):
            if r != col:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def compute_storage_recession_aliasing(
    jacobian: Sequence[Sequence[float]],
    storage_col: int = 0,
    recession_col: int = 1,
) -> dict[str, float]:
    """Quantify subsurface aliasing between active storage ``s_max_mm`` and recession ``k_recession``."""
    g00 = sum(row[storage_col] * row[storage_col] for row in jacobian)
    g11 = sum(row[recession_col] * row[recession_col] for row in jacobian)
    g01 = sum(row[storage_col] * row[recession_col] for row in jacobian)

    norm_s = math.sqrt(max(0.0, g00))
    norm_k = math.sqrt(max(0.0, g11))
    denom = max(1e-12, norm_s * norm_k)
    abs_cos = min(1.0, abs(g01) / denom)

    aliasing_ratio = math.sqrt((1.0 + abs_cos) / max(1e-12, 1.0 - abs_cos))
    scale_imbalance = max(norm_s, norm_k) / max(1e-12, min(norm_s, norm_k))

    return {
        "storage_norm": round(norm_s, 6),
        "recession_norm": round(norm_k, 6),
        "abs_cosine": round(abs_cos, 6),
        "aliasing_ratio": round(aliasing_ratio, 6),
        "scale_imbalance_ratio": round(scale_imbalance, 6),
    }


def diagnose_parameter_identifiability(
    jacobian: Sequence[Sequence[float]],
    parameter_names: Sequence[str] = PARAMETER_NAMES,
) -> IdentifiabilityReport:
    """Evaluate Jacobian conditioning, Brun collinearity index, and subsurface aliasing."""
    if not jacobian or not jacobian[0]:
        raise ValueError("jacobian must be a non-empty 2D sequence.")

    n_rows = len(jacobian)
    n_cols = len(jacobian[0])
    if n_cols != len(parameter_names):
        raise ValueError("jacobian column count does not match parameter_names.")

    gram = _gram_matrix(jacobian)
    eigs = _jacobi_eigenvalues_symmetric(gram)
    svs = [math.sqrt(max(0.0, lam)) for lam in eigs]

    sv_max = svs[0]
    sv_min = max(1e-12, svs[-1])
    jac_cond = sv_max / sv_min
    fisher_cond = (sv_max * sv_max) / max(1e-24, sv_min * sv_min)

    sv_sum = sum(svs)
    if sv_sum > 1e-15:
        probs = [s / sv_sum for s in svs if s > 1e-15]
        entropy = -sum(p * math.log(p) for p in probs)
        eff_rank = math.exp(entropy)
    else:
        eff_rank = 1.0

    col_norms = [math.sqrt(max(0.0, gram[j][j])) for j in range(n_cols)]
    norm_gram = [[0.0 for _ in range(n_cols)] for _ in range(n_cols)]
    max_cos = 0.0
    for i in range(n_cols):
        norm_gram[i][i] = 1.0
        for j in range(i + 1, n_cols):
            denom = max(1e-12, col_norms[i] * col_norms[j])
            c_ij = max(-1.0, min(1.0, gram[i][j] / denom))
            norm_gram[i][j] = c_ij
            norm_gram[j][i] = c_ij
            if abs(c_ij) > max_cos:
                max_cos = abs(c_ij)

    norm_eigs = _jacobi_eigenvalues_symmetric(norm_gram)
    min_norm_eig = max(1e-12, norm_eigs[-1])
    collinearity_idx = 1.0 / math.sqrt(min_norm_eig)

    aliasing = compute_storage_recession_aliasing(jacobian, storage_col=0, recession_col=1)

    if jac_cond <= 25.0 and collinearity_idx <= 10.0:
        status = "well_identified"
    elif jac_cond <= 120.0 and collinearity_idx <= 20.0:
        status = "moderately_collinear"
    else:
        status = "ill_conditioned_aliased"

    return IdentifiabilityReport(
        n_steps=n_rows,
        parameter_names=tuple(parameter_names),
        singular_values=tuple(round(s, 6) for s in svs),
        jacobian_condition_number=round(jac_cond, 6),
        fisher_condition_number=round(fisher_cond, 6),
        effective_rank=round(eff_rank, 6),
        collinearity_index=round(collinearity_idx, 6),
        max_pairwise_abs_cosine=round(max_cos, 6),
        storage_recession_abs_cosine=aliasing["abs_cosine"],
        storage_recession_aliasing_ratio=aliasing["aliasing_ratio"],
        parameter_column_norms={
            parameter_names[j]: round(col_norms[j], 6) for j in range(n_cols)
        },
        identifiability_status=status,
    )


def estimate_bounded_hydro_parameters(
    precip_mm: Sequence[float],
    months_of_year: Sequence[int],
    target_runoff_mm: Sequence[float],
    initial_storage_mm: float = 145.0,
    bounds: Mapping[str, tuple[float, float]] = PARAMETER_BOUNDS,
    n_iter: int = 6,
) -> dict[str, Any]:
    """Fit water-balance parameters via projected Gauss-Newton NLLS and flag box-boundary railing."""
    theta = {
        "s_max_mm": 300.0,
        "k_recession": 0.19,
        "beta_nonlinear": 2.10,
        "eta_evap": 0.12,
    }
    damping = 1e-2

    for _ in range(n_iter):
        _, pred_q = simulate_catchment_trajectory(
            precip_mm, months_of_year, theta, initial_storage_mm=initial_storage_mm
        )
        residuals = [yt - yp for yt, yp in zip(target_runoff_mm, pred_q)]
        sse = sum(r * r for r in residuals)

        jac = compute_sensitivity_jacobian(
            precip_mm, months_of_year, theta, initial_storage_mm=initial_storage_mm, rel_step=1e-3
        )
        gram = _gram_matrix(jac)
        for j in range(len(PARAMETER_NAMES)):
            gram[j][j] += damping * max(1.0, gram[j][j])
        rhs = [
            sum(jac[t][j] * residuals[t] for t in range(len(residuals)))
            for j in range(len(PARAMETER_NAMES))
        ]
        delta_rel = _solve_linear_4x4(gram, rhs)

        cand: dict[str, float] = {}
        for j, name in enumerate(PARAMETER_NAMES):
            lb, ub = bounds[name]
            step = max(-0.45, min(0.45, delta_rel[j]))
            updated = theta[name] * (1.0 + step)
            cand[name] = min(ub, max(lb, updated))

        _, cand_q = simulate_catchment_trajectory(
            precip_mm, months_of_year, cand, initial_storage_mm=initial_storage_mm
        )
        cand_sse = sum((yt - yp) ** 2 for yt, yp in zip(target_runoff_mm, cand_q))
        if cand_sse <= sse:
            theta = cand
            damping = max(1e-4, damping * 0.5)
        else:
            damping = min(10.0, damping * 2.5)

    railed_flags: dict[str, bool] = {}
    for name in PARAMETER_NAMES:
        lb, ub = bounds[name]
        tol = 0.015 * (ub - lb)
        railed_flags[name] = (theta[name] - lb <= tol) or (ub - theta[name] <= tol)

    return {
        "estimates": {k: round(v, 6) for k, v in theta.items()},
        "railed": railed_flags,
        "any_railed": any(railed_flags.values()),
    }


def compute_boundary_railing_rates(
    observations: Sequence[HydroObservation],
    regime_states: Mapping[str, CausalRegimeState],
    window_months: int = 18,
    stride: int = 2,
    basin_id: str | None = None,
) -> dict[str, Any]:
    """Compute strictly causal rolling NLLS boundary-railing rates overall and by hydroclimatic regime."""
    if window_months < 8:
        raise ValueError("window_months must be >= 8.")

    ordered_periods = sorted(regime_states.keys())
    inferred_basin = basin_id
    if inferred_basin is None and ordered_periods:
        sample_b = regime_states[ordered_periods[0]].basin_id
        inferred_basin = sample_b if sample_b else None

    per_param_hits = {name: 0 for name in PARAMETER_NAMES}
    regime_totals = {r: 0 for r in HYDRO_REGIMES}
    regime_railed = {r: 0 for r in HYDRO_REGIMES}
    total_windows = 0
    any_hits = 0

    for idx in range(window_months - 1, len(ordered_periods), max(1, stride)):
        period = ordered_periods[idx]
        st = regime_states[period]
        as_of = st.as_of_date

        causal_obs = [
            o
            for o in select_causal_observations_as_of(observations, as_of, basin_id=inferred_basin)
            if o.period <= period
        ]
        for o in causal_obs:
            assert_no_lookahead(as_of, o.release_date, context="boundary_railing")

        if len(causal_obs) < window_months + 1:
            continue
        win_ext = causal_obs[-(window_months + 1) :]
        win = win_ext[1:]
        precip = [o.precip_mm for o in win]
        months = [int(o.period.split("-")[1]) for o in win]
        init_s = win_ext[0].soil_storage_mm

        target_q_mm: list[float] = []
        for step_k, o in enumerate(win):
            prev_s = win_ext[step_k].soil_storage_mm
            mo = months[step_k]
            seasonal_pet = 1.0 + 0.30 * math.sin(2.0 * math.pi * (mo - 4) / 12.0)
            est_evap = 0.11 * prev_s * seasonal_pet
            gauge_pert = 6.8 * math.sin(1.7 * o.step_index + 0.9 * o.runoff_anomaly_z)
            q_mass = max(1.0, prev_s + o.precip_mm - o.soil_storage_mm - est_evap + gauge_pert)
            target_q_mm.append(q_mass)

        fit = estimate_bounded_hydro_parameters(
            precip_mm=precip,
            months_of_year=months,
            target_runoff_mm=target_q_mm,
            initial_storage_mm=init_s,
        )

        total_windows += 1
        regime_totals[st.regime] = regime_totals.get(st.regime, 0) + 1
        if fit["any_railed"]:
            any_hits += 1
            regime_railed[st.regime] = regime_railed.get(st.regime, 0) + 1
        for name in PARAMETER_NAMES:
            if fit["railed"][name]:
                per_param_hits[name] += 1

    denom = max(1, total_windows)
    by_reg_rates = {
        reg: round(regime_railed[reg] / regime_totals[reg], 6)
        if regime_totals.get(reg, 0) > 0
        else 0.0
        for reg in HYDRO_REGIMES
    }

    return {
        "window_months": window_months,
        "evaluated_windows": total_windows,
        "any_railed_count": any_hits,
        "overall_any_railing_rate": round(any_hits / denom, 6),
        "per_parameter_railing_rate": {
            name: round(per_param_hits[name] / denom, 6) for name in PARAMETER_NAMES
        },
        "railing_rate_by_regime": by_reg_rates,
        "railed_counts_by_regime": regime_railed,
        "window_counts_by_regime": regime_totals,
    }


def diagnose_identifiability_by_regime(
    observations: Sequence[HydroObservation],
    regime_states: Mapping[str, CausalRegimeState],
    params: Mapping[str, float],
    vintage_id: str = "final",
    include_boundary_railing: bool = True,
    basin_id: str | None = None,
) -> dict[str, Any]:
    """Compare full-trajectory and regime-stratified Jacobian conditioning, aliasing, and boundary railing."""
    series = sorted(
        [
            o
            for o in observations
            if o.vintage_id == vintage_id and (basin_id is None or o.basin_id == basin_id)
        ],
        key=lambda o: o.step_index,
    )
    if not series:
        raise ValueError(f"No observations found for vintage_id={vintage_id!r}, basin_id={basin_id!r}.")

    precip = [o.precip_mm for o in series]
    months = [int(o.period.split("-")[1]) for o in series]
    full_jac = compute_sensitivity_jacobian(precip, months, params, initial_storage_mm=series[0].soil_storage_mm)
    overall = diagnose_parameter_identifiability(full_jac)

    by_regime: dict[str, Any] = {}
    for regime in HYDRO_REGIMES:
        idx = [
            i
            for i, obs in enumerate(series)
            if obs.period in regime_states and regime_states[obs.period].regime == regime
        ]
        if len(idx) < 4:
            continue
        sub_jac = [full_jac[i] for i in idx]
        by_regime[regime] = diagnose_parameter_identifiability(sub_jac).to_dict()

    drought_alias = (
        float(by_regime["drought_dry"]["storage_recession_aliasing_ratio"])
        if "drought_dry" in by_regime
        else overall.storage_recession_aliasing_ratio
    )
    wet_alias = (
        float(by_regime["wet_surge"]["storage_recession_aliasing_ratio"])
        if "wet_surge" in by_regime
        else overall.storage_recession_aliasing_ratio
    )

    result: dict[str, Any] = {
        "overall": overall.to_dict(),
        "by_regime": by_regime,
        "drought_to_wet_aliasing_amplification": round(
            drought_alias / max(1e-6, wet_alias), 6
        ),
    }
    if include_boundary_railing and regime_states:
        result["boundary_railing"] = compute_boundary_railing_rates(
            observations=observations,
            regime_states=regime_states,
            basin_id=series[0].basin_id,
        )
    return result


def diagnose_multi_basin_identifiability(
    datasets_by_basin: Mapping[str, MonsoonDataset],
    states_by_basin: Mapping[str, Mapping[str, CausalRegimeState]],
    vintage_id: str = "final",
) -> dict[str, Any]:
    """Evaluate per-basin and stacked-Jacobian pooled identifiability, aliasing, and boundary railing."""
    per_basin: dict[str, Any] = {}
    stacked_jac: list[list[float]] = []
    stacked_by_regime: dict[str, list[list[float]]] = {r: [] for r in HYDRO_REGIMES}

    for b_id in sorted(datasets_by_basin.keys()):
        ds = datasets_by_basin[b_id]
        st_map = states_by_basin[b_id]
        per_basin[b_id] = diagnose_identifiability_by_regime(
            observations=ds.observations,
            regime_states=st_map,
            params=ds.true_parameters,
            vintage_id=vintage_id,
            include_boundary_railing=True,
            basin_id=b_id,
        )
        series = sorted(
            [o for o in ds.observations if o.vintage_id == vintage_id],
            key=lambda o: o.step_index,
        )
        b_jac = compute_sensitivity_jacobian(
            [o.precip_mm for o in series],
            [int(o.period.split("-")[1]) for o in series],
            ds.true_parameters,
            initial_storage_mm=series[0].soil_storage_mm,
        )
        stacked_jac.extend(b_jac)
        for i, obs in enumerate(series):
            if obs.period in st_map:
                stacked_by_regime[st_map[obs.period].regime].append(b_jac[i])

    overall = diagnose_parameter_identifiability(stacked_jac)
    pooled_by_regime: dict[str, Any] = {}
    for reg in HYDRO_REGIMES:
        if len(stacked_by_regime[reg]) >= 4:
            pooled_by_regime[reg] = diagnose_parameter_identifiability(stacked_by_regime[reg]).to_dict()

    # Pool boundary-railing counts across basins
    tot_win = sum(per_basin[b]["boundary_railing"]["evaluated_windows"] for b in per_basin)
    tot_any = sum(per_basin[b]["boundary_railing"]["any_railed_count"] for b in per_basin)
    pooled_param_rail: dict[str, float] = {}
    for p_name in PARAMETER_NAMES:
        hits = sum(
            per_basin[b]["boundary_railing"]["per_parameter_railing_rate"][p_name]
            * per_basin[b]["boundary_railing"]["evaluated_windows"]
            for b in per_basin
        )
        pooled_param_rail[p_name] = round(hits / max(1, tot_win), 6)

    pooled_reg_tot = {r: 0 for r in HYDRO_REGIMES}
    pooled_reg_rail = {r: 0 for r in HYDRO_REGIMES}
    for b in per_basin:
        br = per_basin[b]["boundary_railing"]
        for r in HYDRO_REGIMES:
            pooled_reg_tot[r] += int(br["window_counts_by_regime"].get(r, 0))
            pooled_reg_rail[r] += int(br["railed_counts_by_regime"].get(r, 0))

    drought_alias = (
        float(pooled_by_regime["drought_dry"]["storage_recession_aliasing_ratio"])
        if "drought_dry" in pooled_by_regime
        else overall.storage_recession_aliasing_ratio
    )
    wet_alias = (
        float(pooled_by_regime["wet_surge"]["storage_recession_aliasing_ratio"])
        if "wet_surge" in pooled_by_regime
        else overall.storage_recession_aliasing_ratio
    )

    return {
        "n_basins": len(per_basin),
        "overall": overall.to_dict(),
        "by_regime": pooled_by_regime,
        "drought_to_wet_aliasing_amplification": round(drought_alias / max(1e-6, wet_alias), 6),
        "boundary_railing": {
            "window_months": 18,
            "evaluated_windows": tot_win,
            "any_railed_count": tot_any,
            "overall_any_railing_rate": round(tot_any / max(1, tot_win), 6),
            "per_parameter_railing_rate": pooled_param_rail,
            "railing_rate_by_regime": {
                r: round(pooled_reg_rail[r] / pooled_reg_tot[r], 6)
                if pooled_reg_tot[r] > 0
                else 0.0
                for r in HYDRO_REGIMES
            },
            "window_counts_by_regime": pooled_reg_tot,
        },
        "by_basin": per_basin,
    }


def _sample_variance(vals: Sequence[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    mean = sum(vals) / n
    return sum((v - mean) ** 2 for v in vals) / (n - 1)


def _sample_lag1_autocorr(vals: Sequence[float]) -> float:
    n = len(vals)
    if n < 3:
        return 0.0
    x0 = vals[:-1]
    x1 = vals[1:]
    m0 = sum(x0) / len(x0)
    m1 = sum(x1) / len(x1)
    num = sum((a - m0) * (b - m1) for a, b in zip(x0, x1))
    d0 = sum((a - m0) ** 2 for a in x0)
    d1 = sum((b - m1) ** 2 for b in x1)
    denom = math.sqrt(max(0.0, d0 * d1))
    if denom < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / denom))


def compute_early_warning_signals(
    observations: Sequence[HydroObservation],
    regime_states: Mapping[str, CausalRegimeState] | None = None,
    window: int = 12,
    vintage_id: str = "provisional",
    alert_quantile: float = 0.72,
    basin_id: str | None = None,
) -> dict[str, Any]:
    """Compute strictly causal rolling AR(1) and variance EWS for a single basin."""
    if window < 4:
        raise ValueError("window must be at least 4.")

    series = sorted(
        [
            o
            for o in observations
            if o.vintage_id == vintage_id and (basin_id is None or o.basin_id == basin_id)
        ],
        key=lambda o: o.step_index,
    )
    if not series:
        series = sorted(
            [o for o in observations if basin_id is None or o.basin_id == basin_id],
            key=lambda o: (o.step_index, o.release_date),
        )

    raw_ar1: list[float] = []
    raw_var: list[float] = []
    raw_s_ar1: list[float] = []
    raw_s_var: list[float] = []

    for i in range(len(series)):
        start = max(0, i - window + 1)
        win_obs = series[start : i + 1]
        q_vals = [o.runoff_anomaly_z for o in win_obs]
        s_vals = [o.soil_storage_mm for o in win_obs]
        raw_ar1.append(_sample_lag1_autocorr(q_vals))
        raw_var.append(_sample_variance(q_vals))
        raw_s_ar1.append(_sample_lag1_autocorr(s_vals))
        raw_s_var.append(_sample_variance(s_vals))

    points: list[EarlyWarningPoint] = []
    composite_scores: list[float] = []

    for i in range(len(series)):
        if i < window + 4:
            score = 0.0
            alert = False
        else:
            hist_ar1 = raw_ar1[window - 1 : i]
            hist_var = raw_var[window - 1 : i]
            m_a = sum(hist_ar1) / len(hist_ar1)
            sd_a = max(0.05, math.sqrt(_sample_variance(hist_ar1)))
            m_v = sum(hist_var) / len(hist_var)
            sd_v = max(0.05, math.sqrt(_sample_variance(hist_var)))
            score = 0.5 * ((raw_ar1[i] - m_a) / sd_a) + 0.5 * ((raw_var[i] - m_v) / sd_v)
            prior_scores = sorted(composite_scores[window + 4 : i])
            if len(prior_scores) >= 4:
                q_idx = min(len(prior_scores) - 1, max(0, int(math.floor(alert_quantile * len(prior_scores)))))
                thresh = prior_scores[q_idx]
                alert = score >= thresh
            else:
                alert = score >= 0.65

        composite_scores.append(score)
        points.append(
            EarlyWarningPoint(
                period=series[i].period,
                step_index=series[i].step_index,
                lag1_autocorrelation=round(raw_ar1[i], 6),
                rolling_variance=round(raw_var[i], 6),
                storage_lag1_autocorrelation=round(raw_s_ar1[i], 6),
                storage_rolling_variance=round(raw_s_var[i], 6),
                ews_alert=alert,
            )
        )

    mature = points[window - 1 :] if len(points) >= window else points
    mean_ar1 = sum(p.lag1_autocorrelation for p in mature) / max(1, len(mature))
    mean_var = sum(p.rolling_variance for p in mature) / max(1, len(mature))
    mean_s_ar1 = sum(p.storage_lag1_autocorrelation for p in mature) / max(1, len(mature))

    transition_var: list[float] = []
    steady_var: list[float] = []
    pre_transition_ar1: list[float] = []
    pre_transition_var: list[float] = []
    transient_ar1: list[float] = []
    transient_var: list[float] = []

    true_transition_steps = 0
    self_healing_transients = 0
    ews_hits = 0
    ews_alerts_total = 0
    ews_false_alarms = 0
    total_weather_excursions = 0

    if regime_states:
        state_by_period = dict(regime_states)
        for idx in range(window - 1, len(series)):
            per = series[idx].period
            st = state_by_period.get(per)
            if st is None:
                continue
            pt = points[idx]
            if st.is_transition_window:
                transition_var.append(pt.rolling_variance)
            else:
                steady_var.append(pt.rolling_variance)

            future_slice = [
                state_by_period[series[k].period]
                for k in range(idx + 1, min(len(series), idx + 4))
                if series[k].period in state_by_period
            ]
            if not future_slice:
                continue

            impending_shift = any(f.regime != st.regime for f in future_slice) or (
                st.regime == "whiplash_transition"
            )
            weather_blip = abs(st.precip_z_causal) >= 0.85 or abs(series[idx].runoff_anomaly_z) >= 0.95

            if weather_blip:
                total_weather_excursions += 1
                if not impending_shift:
                    self_healing_transients += 1
                    transient_ar1.append(pt.lag1_autocorrelation)
                    transient_var.append(pt.rolling_variance)

            if impending_shift:
                true_transition_steps += 1
                pre_transition_ar1.append(pt.lag1_autocorrelation)
                pre_transition_var.append(pt.rolling_variance)
                if pt.ews_alert:
                    ews_hits += 1

            if pt.ews_alert:
                ews_alerts_total += 1
                if not impending_shift:
                    ews_false_alarms += 1

    t_var_mean = sum(transition_var) / len(transition_var) if transition_var else mean_var
    s_var_mean = sum(steady_var) / len(steady_var) if steady_var else mean_var
    pre_ar1_mean = sum(pre_transition_ar1) / len(pre_transition_ar1) if pre_transition_ar1 else mean_ar1
    tr_ar1_mean = sum(transient_ar1) / len(transient_ar1) if transient_ar1 else mean_ar1
    pre_v_mean = sum(pre_transition_var) / len(pre_transition_var) if pre_transition_var else t_var_mean
    tr_v_mean = sum(transient_var) / len(transient_var) if transient_var else s_var_mean

    return {
        "window_months": window,
        "evaluated_points": len(mature),
        "mean_runoff_lag1_autocorr": round(mean_ar1, 6),
        "mean_runoff_rolling_variance": round(mean_var, 6),
        "mean_storage_lag1_autocorr": round(mean_s_ar1, 6),
        "transition_window_mean_variance": round(t_var_mean, 6),
        "steady_regime_mean_variance": round(s_var_mean, 6),
        "transition_variance_ratio": round(t_var_mean / max(1e-6, s_var_mean), 6),
        "transient_vs_transition_audit": {
            "true_transition_windows": true_transition_steps,
            "weather_excursion_count": total_weather_excursions,
            "self_healing_transient_count": self_healing_transients,
            "self_healing_fraction": round(
                self_healing_transients / max(1, total_weather_excursions), 6
            ),
            "pre_transition_mean_ar1": round(pre_ar1_mean, 6),
            "self_healing_transient_mean_ar1": round(tr_ar1_mean, 6),
            "pre_transition_mean_variance": round(pre_v_mean, 6),
            "self_healing_transient_mean_variance": round(tr_v_mean, 6),
            "ews_alert_count": ews_alerts_total,
            "ews_hits": ews_hits,
            "ews_false_alarms": ews_false_alarms,
            "ews_transition_hit_rate": round(ews_hits / max(1, true_transition_steps), 6),
            "ews_false_alarm_rate": round(ews_false_alarms / max(1, ews_alerts_total), 6),
        },
        "series": [p.to_dict() for p in points],
    }


def compute_multi_basin_early_warning_signals(
    datasets_by_basin: Mapping[str, MonsoonDataset],
    states_by_basin: Mapping[str, Mapping[str, CausalRegimeState]],
    window: int = 12,
    vintage_id: str = "provisional",
) -> dict[str, Any]:
    """Compute per-basin and pooled early-warning AR(1)/variance diagnostics across a panel."""
    per_basin: dict[str, Any] = {}
    for b_id in sorted(datasets_by_basin.keys()):
        res = compute_early_warning_signals(
            observations=datasets_by_basin[b_id].observations,
            regime_states=states_by_basin[b_id],
            window=window,
            vintage_id=vintage_id,
            basin_id=b_id,
        )
        per_basin[b_id] = {k: v for k, v in res.items() if k != "series"}

    tot_pts = sum(r["evaluated_points"] for r in per_basin.values())
    mean_ar1 = sum(r["mean_runoff_lag1_autocorr"] * r["evaluated_points"] for r in per_basin.values()) / max(1, tot_pts)
    mean_var = sum(r["mean_runoff_rolling_variance"] * r["evaluated_points"] for r in per_basin.values()) / max(1, tot_pts)
    mean_s_ar1 = sum(r["mean_storage_lag1_autocorr"] * r["evaluated_points"] for r in per_basin.values()) / max(1, tot_pts)
    t_var = sum(r["transition_window_mean_variance"] * r["evaluated_points"] for r in per_basin.values()) / max(1, tot_pts)
    s_var = sum(r["steady_regime_mean_variance"] * r["evaluated_points"] for r in per_basin.values()) / max(1, tot_pts)

    tot_true = sum(r["transient_vs_transition_audit"]["true_transition_windows"] for r in per_basin.values())
    tot_exc = sum(r["transient_vs_transition_audit"]["weather_excursion_count"] for r in per_basin.values())
    tot_sh = sum(r["transient_vs_transition_audit"]["self_healing_transient_count"] for r in per_basin.values())
    tot_alerts = sum(r["transient_vs_transition_audit"]["ews_alert_count"] for r in per_basin.values())
    tot_hits = sum(r["transient_vs_transition_audit"]["ews_hits"] for r in per_basin.values())
    tot_fa = sum(r["transient_vs_transition_audit"]["ews_false_alarms"] for r in per_basin.values())

    pre_ar1 = sum(
        r["transient_vs_transition_audit"]["pre_transition_mean_ar1"]
        * max(1, r["transient_vs_transition_audit"]["true_transition_windows"])
        for r in per_basin.values()
    ) / max(1, tot_true)
    sh_ar1 = sum(
        r["transient_vs_transition_audit"]["self_healing_transient_mean_ar1"]
        * max(1, r["transient_vs_transition_audit"]["self_healing_transient_count"])
        for r in per_basin.values()
    ) / max(1, tot_sh)
    pre_var = sum(
        r["transient_vs_transition_audit"]["pre_transition_mean_variance"]
        * max(1, r["transient_vs_transition_audit"]["true_transition_windows"])
        for r in per_basin.values()
    ) / max(1, tot_true)
    sh_var = sum(
        r["transient_vs_transition_audit"]["self_healing_transient_mean_variance"]
        * max(1, r["transient_vs_transition_audit"]["self_healing_transient_count"])
        for r in per_basin.values()
    ) / max(1, tot_sh)

    return {
        "n_basins": len(per_basin),
        "window_months": window,
        "evaluated_points": tot_pts,
        "mean_runoff_lag1_autocorr": round(mean_ar1, 6),
        "mean_runoff_rolling_variance": round(mean_var, 6),
        "mean_storage_lag1_autocorr": round(mean_s_ar1, 6),
        "transition_window_mean_variance": round(t_var, 6),
        "steady_regime_mean_variance": round(s_var, 6),
        "transition_variance_ratio": round(t_var / max(1e-6, s_var), 6),
        "transient_vs_transition_audit": {
            "true_transition_windows": tot_true,
            "weather_excursion_count": tot_exc,
            "self_healing_transient_count": tot_sh,
            "self_healing_fraction": round(tot_sh / max(1, tot_exc), 6),
            "pre_transition_mean_ar1": round(pre_ar1, 6),
            "self_healing_transient_mean_ar1": round(sh_ar1, 6),
            "pre_transition_mean_variance": round(pre_var, 6),
            "self_healing_transient_mean_variance": round(sh_var, 6),
            "ews_alert_count": tot_alerts,
            "ews_hits": tot_hits,
            "ews_false_alarms": tot_fa,
            "ews_transition_hit_rate": round(tot_hits / max(1, tot_true), 6),
            "ews_false_alarm_rate": round(tot_fa / max(1, tot_alerts), 6),
        },
        "by_basin": per_basin,
    }
