"""Hydrological & climate schemas, synthetic generator, multi-basin USGS/NOAA loaders, and cross-scale diagnostics.

Supports:
1. ``--source fixture``: Deterministic synthetic benchmark (``seed = 20261127``, 240 months).
2. ``--source live``: Multi-basin public panel querying USGS Water Data OGC API / NWIS
   daily streamflow (``00060``) and NOAA NCEI Climate-at-a-Glance state precipitation
   (``pcp``) and Palmer Hydrological Drought Index (``phdi``) across four distinct US
   hydroclimatic regimes (Sierra AR/snowmelt whiplash, Rocky Mountain continental
   snowmelt, Southwest arid monsoon flashy, and Humid Appalachian pluvial), with
   local caching under ``Monsoon/data/cache/`` and deterministic offline fallback.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_SEED = 20261127
DEFAULT_NOMINAL_LEVEL = 0.80
DEFAULT_TAIL_THRESHOLD_Z = 1.35
SPINUP_MONTHS = 24
HORIZON_MONTHS: tuple[int, ...] = (1, 3, 6, 12)

ENSEMBLE_SOURCE_GROUPS: tuple[tuple[str, int], ...] = (
    ("dynamical_atmos", 8),
    ("conceptual_bucket", 6),
    ("statistical_analog", 6),
)


@dataclass(frozen=True)
class BasinSpec:
    """Metadata for a public USGS streamflow + NOAA NCEI hydroclimatic benchmark basin."""

    usgs_site: str
    basin_id: str
    name: str
    hydro_archetype: str
    noaa_state_code: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


PUBLIC_BASIN_PANEL: tuple[BasinSpec, ...] = (
    BasinSpec(
        usgs_site="11266500",
        basin_id="USGS-11266500",
        name="Merced River at Happy Isles Bridge near Yosemite, CA",
        hydro_archetype="sierra_ar_whiplash",
        noaa_state_code="4",
    ),
    BasinSpec(
        usgs_site="06191500",
        basin_id="USGS-06191500",
        name="Yellowstone River at Corwin Springs, MT",
        hydro_archetype="continental_snowmelt",
        noaa_state_code="24",
    ),
    BasinSpec(
        usgs_site="09498500",
        basin_id="USGS-09498500",
        name="Salt River near Roosevelt, AZ",
        hydro_archetype="arid_monsoon_flashy",
        noaa_state_code="2",
    ),
    BasinSpec(
        usgs_site="03460000",
        basin_id="USGS-03460000",
        name="Cataloochee Creek near Cataloochee, NC",
        hydro_archetype="humid_appalachian_pluvial",
        noaa_state_code="31",
    ),
)

USGS_OGC_DAILY_URL = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/items"
USGS_NWIS_DAILY_URL = "https://waterservices.usgs.gov/nwis/dv/"
NOAA_NCEI_BASE_URL = "https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/statewide/time-series"
NOAA_NCEI_PCP_URL = f"{NOAA_NCEI_BASE_URL}/4/pcp/all/1/2005-2024.json"
NOAA_NCEI_PHDI_URL = f"{NOAA_NCEI_BASE_URL}/4/phdi/all/1/2005-2024.json"


def noaa_state_series_url(state_code: str, param: str, start_year: int = 2005, end_year: int = 2024) -> str:
    """Build NOAA NCEI Climate-at-a-Glance statewide monthly JSON endpoint."""
    clean_state = str(int(state_code))
    return f"{NOAA_NCEI_BASE_URL}/{clean_state}/{param}/all/1/{start_year}-{end_year}.json"


PUBLIC_HYDRO_SCHEMA: dict[str, Any] = {
    "streamflow_source": {
        "provider": "USGS Water Data OGC API / NWIS Daily Streamflow",
        "ogc_endpoint": USGS_OGC_DAILY_URL,
        "legacy_nwis_endpoint": USGS_NWIS_DAILY_URL,
        "default_site": "11266500",
        "panel_basins": [b.to_dict() for b in PUBLIC_BASIN_PANEL],
        "parameter_cd": "00060",
        "statistic_id": "00003",
        "vintages": {
            "provisional": {"release_lag_days": 12},
            "final_approved": {"release_lag_days": 45},
            "final_unapproved": {"release_lag_days": 60},
        },
    },
    "climate_drought_source": {
        "provider": "NOAA NCEI Climate-at-a-Glance",
        "base_endpoint": NOAA_NCEI_BASE_URL,
        "indices": ["pcp (mm)", "phdi (Palmer Hydrological Drought Index)"],
        "release_lag_days": 15,
    },
    "horizons_months": list(HORIZON_MONTHS),
    "nominal_interval_level": DEFAULT_NOMINAL_LEVEL,
    "tail_threshold_z": DEFAULT_TAIL_THRESHOLD_Z,
    "ensemble_sources": {name: count for name, count in ENSEMBLE_SOURCE_GROUPS},
}


def default_member_sources(n_members: int) -> tuple[str, ...]:
    """Assign each ensemble member to one of the three epistemic forecasting model families."""
    base: list[str] = []
    for name, cnt in ENSEMBLE_SOURCE_GROUPS:
        base.extend([name] * cnt)
    if n_members == len(base):
        return tuple(base)
    names = [g[0] for g in ENSEMBLE_SOURCE_GROUPS]
    return tuple(names[i % len(names)] for i in range(n_members))


def horizon_bucket(horizon_months: int) -> str:
    """Classify lead time into short (1M-3M) vs. multi-season (6M-12M) lag horizons."""
    return "short_1m_3m" if horizon_months <= 3 else "multi_season_6m_12m"


@dataclass(frozen=True)
class HydroObservation:
    """Monthly basin hydrological state and streamflow observation with vintage metadata."""

    basin_id: str
    period: str  # "YYYY-MM"
    step_index: int
    precip_mm: float
    soil_storage_mm: float
    runoff_anomaly_z: float
    climate_index: float  # Slow teleconnection / Palmer Hydrological Drought Index
    vintage_id: str  # "provisional" or "final"
    release_date: str  # "YYYY-MM-DD" causal availability timestamp
    true_regime: str = "empirical"
    daily_flashiness: float = 1.5  # Fine-scale daily peak-to-mean discharge ratio

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EnsembleForecastRecord:
    """Multi-horizon, multi-source hydro-climate ensemble forecast issued at ``as_of_date``."""

    basin_id: str
    origin_period: str
    origin_index: int
    as_of_date: str
    horizon_months: int
    horizon_label: str
    target_period: str
    target_index: int
    ensemble_members: tuple[float, ...]
    point_forecast: float
    ensemble_std: float
    lower_bound: float
    upper_bound: float
    nominal_level: float
    tail_threshold_z: float
    prob_exceed_tail: float
    member_sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.member_sources:
            object.__setattr__(
                self, "member_sources", default_member_sources(len(self.ensemble_members))
            )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ensemble_members"] = list(self.ensemble_members)
        payload["member_sources"] = list(self.member_sources)
        return payload


@dataclass(frozen=True)
class AlignedHydroRecord:
    """Vintage-aligned forecast and target realization with causal origin features."""

    forecast: EnsembleForecastRecord
    realized_runoff_z: float
    realized_exceed_tail: int
    realized_release_date: str
    origin_precip_mm: float
    origin_storage_mm: float
    origin_regime: str = "unlabeled"
    is_transition_window: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "forecast": self.forecast.to_dict(),
            "realized_runoff_z": self.realized_runoff_z,
            "realized_exceed_tail": self.realized_exceed_tail,
            "realized_release_date": self.realized_release_date,
            "origin_precip_mm": self.origin_precip_mm,
            "origin_storage_mm": self.origin_storage_mm,
            "origin_regime": self.origin_regime,
            "is_transition_window": self.is_transition_window,
        }


@dataclass(frozen=True)
class MonsoonDataset:
    """Container for hydrological observations, multi-horizon ensembles, and metadata."""

    observations: tuple[HydroObservation, ...]
    forecasts: tuple[EnsembleForecastRecord, ...]
    true_parameters: dict[str, float]
    metadata: dict[str, Any]


def _period_from_index(start_year: int, start_month: int, step_index: int) -> tuple[int, int, str]:
    total_months = (start_year * 12 + (start_month - 1)) + step_index
    year = total_months // 12
    month = (total_months % 12) + 1
    return year, month, f"{year:04d}-{month:02d}"


def _month_end_date(year: int, month: int) -> date:
    if month == 12:
        return date(year, 12, 31)
    return date(year, month + 1, 1) - timedelta(days=1)


def _release_date_for_period(year: int, month: int, lag_days: int) -> str:
    return (_month_end_date(year, month) + timedelta(days=lag_days)).isoformat()


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _normal_z_for_nominal(nominal_level: float) -> float:
    """Two-sided Gaussian z-multiplier via Acklam rational approximation."""
    if not (0.0 < nominal_level < 1.0):
        raise ValueError(f"nominal_level must lie strictly in (0, 1); got {nominal_level!r}")
    p = 0.5 * (1.0 + nominal_level)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    q = p - 0.5
    r = q * q
    num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    return num / den


def assert_no_lookahead(as_of_date: str, release_date: str, context: str = "") -> None:
    """Enforce strict vintage causality: ``release_date`` must not exceed ``as_of_date``."""
    if release_date > as_of_date:
        detail = f" ({context})" if context else ""
        raise ValueError(
            f"Look-ahead violation{detail}: release_date={release_date!r} > as_of_date={as_of_date!r}"
        )


def select_causal_observations_as_of(
    observations: Sequence[HydroObservation],
    as_of_date: str,
    basin_id: str | None = None,
) -> list[HydroObservation]:
    """Return latest causally released observation per ``(basin_id, period)`` with ``release_date <= as_of_date``."""
    latest_by_key: dict[tuple[str, str], HydroObservation] = {}
    for obs in observations:
        if basin_id is not None and obs.basin_id != basin_id:
            continue
        if obs.release_date > as_of_date:
            continue
        key = (obs.basin_id, obs.period)
        prev = latest_by_key.get(key)
        if prev is None or (obs.release_date, obs.vintage_id) >= (prev.release_date, prev.vintage_id):
            latest_by_key[key] = obs
    return [latest_by_key[k] for k in sorted(latest_by_key.keys())]


def simulate_water_balance_step(
    prev_storage_mm: float,
    precip_mm: float,
    month_of_year: int,
    params: Mapping[str, float],
    antecedent_dry_deficit: float = 0.0,
) -> tuple[float, float]:
    """Advance nonlinear catchment water balance by one month, returning ``(new_storage_mm, runoff_mm)``."""
    s_max = max(20.0, float(params["s_max_mm"]))
    k_rec = max(1e-4, float(params["k_recession"]))
    beta_nl = max(0.5, float(params["beta_nonlinear"]))
    eta_et = max(0.0, float(params["eta_evap"]))

    rel_sat = min(1.0, max(0.0, prev_storage_mm / s_max))
    quickflow = precip_mm * (rel_sat ** beta_nl)

    crust_flash = 0.0
    if antecedent_dry_deficit > 0.0 and precip_mm > 95.0:
        crust_flash = 0.24 * (precip_mm - 95.0) * min(1.5, antecedent_dry_deficit)

    baseflow = k_rec * prev_storage_mm
    seasonal_pet = 1.0 + 0.30 * math.sin(2.0 * math.pi * (month_of_year - 4) / 12.0)
    evap = eta_et * prev_storage_mm * seasonal_pet

    raw_storage = prev_storage_mm + precip_mm - quickflow - crust_flash - baseflow - evap
    spill = max(0.0, raw_storage - s_max)
    new_storage = min(s_max, max(5.0, raw_storage - spill))
    total_runoff = max(0.5, quickflow + crust_flash + baseflow + spill)
    return new_storage, total_runoff


def _build_multi_source_members(
    rng: random.Random,
    n_members: int,
    member_sources: Sequence[str],
    dyn_center: float,
    bucket_center: float,
    stat_center: float,
    shared_err: float,
    source_err_scale: float,
    idio_scale: float,
) -> tuple[float, ...]:
    """Draw ensemble members across 3 epistemic forecast sources with hierarchical error correlation."""
    source_shifts = {
        "dynamical_atmos": rng.gauss(0.0, source_err_scale),
        "conceptual_bucket": rng.gauss(0.0, 0.90 * source_err_scale),
        "statistical_analog": rng.gauss(0.0, 0.85 * source_err_scale),
    }
    source_centers = {
        "dynamical_atmos": dyn_center,
        "conceptual_bucket": bucket_center,
        "statistical_analog": stat_center,
    }
    members: list[float] = []
    for idx in range(n_members):
        src = member_sources[idx]
        center = source_centers.get(src, dyn_center)
        s_err = source_shifts.get(src, 0.0)
        val = center + shared_err + s_err + rng.gauss(0.0, idio_scale)
        members.append(round(val, 6))
    return tuple(members)


_ARCHETYPE_PRESETS: dict[str, dict[str, float]] = {
    "sierra_ar_whiplash": {
        "s_max_mm": 320.0,
        "k_recession": 0.18,
        "beta_nonlinear": 2.20,
        "eta_evap": 0.11,
        "precip_scale": 1.00,
        "flash_mult": 1.00,
    },
    "continental_snowmelt": {
        "s_max_mm": 390.0,
        "k_recession": 0.13,
        "beta_nonlinear": 1.85,
        "eta_evap": 0.08,
        "precip_scale": 0.85,
        "flash_mult": 0.72,
    },
    "arid_monsoon_flashy": {
        "s_max_mm": 220.0,
        "k_recession": 0.24,
        "beta_nonlinear": 2.75,
        "eta_evap": 0.16,
        "precip_scale": 0.62,
        "flash_mult": 1.65,
    },
    "humid_appalachian_pluvial": {
        "s_max_mm": 350.0,
        "k_recession": 0.20,
        "beta_nonlinear": 1.95,
        "eta_evap": 0.10,
        "precip_scale": 1.28,
        "flash_mult": 1.12,
    },
}


def generate_synthetic_monsoon_dataset(
    seed: int = DEFAULT_SEED,
    n_months: int = 240,
    n_members: int = 20,
    horizons: Sequence[int] = HORIZON_MONTHS,
    nominal_level: float = DEFAULT_NOMINAL_LEVEL,
    tail_threshold_z: float = DEFAULT_TAIL_THRESHOLD_Z,
    start_year: int = 2005,
    basin_id: str = "MONSOON-SYNTH-01",
    hydro_archetype: str = "sierra_ar_whiplash",
) -> MonsoonDataset:
    """Generate deterministic cross-scale hydrological series and multi-source ensembles."""
    if n_months < 42:
        raise ValueError("n_months must be at least 42 for spin-up + multi-season lag evaluation.")
    if n_members < 3:
        raise ValueError("n_members must be at least 3.")

    preset = _ARCHETYPE_PRESETS.get(hydro_archetype, _ARCHETYPE_PRESETS["sierra_ar_whiplash"])
    rng = random.Random(seed)
    true_params = {
        "s_max_mm": preset["s_max_mm"],
        "k_recession": preset["k_recession"],
        "beta_nonlinear": preset["beta_nonlinear"],
        "eta_evap": preset["eta_evap"],
    }
    p_scale = preset["precip_scale"]
    f_mult = preset["flash_mult"]

    climate_idx: list[float] = []
    latent_regimes: list[str] = []
    precip_series: list[float] = []
    storage_series: list[float] = []
    raw_runoff_mm: list[float] = []
    flashiness_series: list[float] = []

    c_state = -0.25
    storage = 0.45 * true_params["s_max_mm"]
    drought_streak = 0

    for t in range(n_months):
        year, month, _ = _period_from_index(start_year, 1, t)
        enso_wave = 0.85 * math.sin(2.0 * math.pi * t / 46.0 - 0.7) + 0.40 * math.cos(
            2.0 * math.pi * t / 84.0
        )
        c_state = 0.74 * c_state + 0.26 * enso_wave + rng.gauss(0.0, 0.28)
        climate_idx.append(c_state)

        seasonal_amp = 1.0 + 0.42 * math.cos(2.0 * math.pi * (month - 1) / 12.0)

        whiplash_shock = False
        transient_blip = False
        if drought_streak >= 5 and (rng.random() < 0.22 or t in {47, 108, 169, 214}):
            whiplash_shock = True
        elif drought_streak <= 2 and t in {33, 64, 93, 131, 154, 191, 223}:
            transient_blip = True

        if whiplash_shock:
            regime = "whiplash_transition"
            precip = p_scale * seasonal_amp * rng.uniform(160.0, 238.0)
            flashiness = max(1.1, f_mult * rng.uniform(4.2, 7.5))
            drought_streak = 0
        elif transient_blip:
            regime = "normal_baseline"
            precip = p_scale * max(92.0, seasonal_amp * rng.uniform(105.0, 138.0))
            flashiness = max(1.1, f_mult * rng.uniform(2.8, 4.4))
            drought_streak = 0
        elif c_state <= -0.52:
            regime = "drought_dry"
            precip = max(3.0, p_scale * seasonal_amp * rng.gauss(34.0, 11.0))
            flashiness = max(1.05, f_mult * rng.uniform(1.15, 1.75))
            drought_streak += 1
        elif c_state >= 0.62:
            regime = "wet_surge"
            precip = max(25.0, p_scale * seasonal_amp * rng.gauss(132.0, 26.0))
            flashiness = max(1.1, f_mult * rng.uniform(2.6, 4.9))
            drought_streak = 0
        else:
            regime = "normal_baseline"
            precip = max(10.0, p_scale * seasonal_amp * rng.gauss(74.0, 18.0))
            flashiness = max(1.05, f_mult * rng.uniform(1.5, 2.7))
            drought_streak = max(0, drought_streak - 1)

        dry_deficit = (
            max(0.0, (0.40 * true_params["s_max_mm"] - storage) / 90.0)
            if regime == "whiplash_transition"
            else 0.0
        )
        storage, runoff_mm = simulate_water_balance_step(
            prev_storage_mm=storage,
            precip_mm=precip,
            month_of_year=month,
            params=true_params,
            antecedent_dry_deficit=dry_deficit,
        )
        runoff_mm = max(1.0, runoff_mm + rng.gauss(0.0, 2.6))

        latent_regimes.append(regime)
        precip_series.append(precip)
        storage_series.append(storage)
        raw_runoff_mm.append(runoff_mm)
        flashiness_series.append(flashiness)

    spin = min(SPINUP_MONTHS, n_months // 2)
    ref_slice = raw_runoff_mm[:spin]
    ref_mean = sum(ref_slice) / len(ref_slice)
    ref_std = max(
        4.0,
        math.sqrt(sum((q - ref_mean) ** 2 for q in ref_slice) / max(1, len(ref_slice) - 1)),
    )
    final_runoff_z = [(q - ref_mean) / ref_std for q in raw_runoff_mm]

    observations: list[HydroObservation] = []
    for t in range(n_months):
        year, month, period = _period_from_index(start_year, 1, t)
        prov_release = _release_date_for_period(year, month, lag_days=12)
        final_release = _release_date_for_period(year, month, lag_days=45)

        stage_rev = rng.gauss(-0.04, 0.05) if final_runoff_z[t] > 1.2 else rng.gauss(0.0, 0.02)
        prov_z = final_runoff_z[t] + stage_rev

        observations.append(
            HydroObservation(
                basin_id=basin_id,
                period=period,
                step_index=t,
                precip_mm=round(precip_series[t], 4),
                soil_storage_mm=round(storage_series[t], 4),
                runoff_anomaly_z=round(prov_z, 6),
                climate_index=round(climate_idx[t], 6),
                vintage_id="provisional",
                release_date=prov_release,
                true_regime=latent_regimes[t],
                daily_flashiness=round(flashiness_series[t], 4),
            )
        )
        observations.append(
            HydroObservation(
                basin_id=basin_id,
                period=period,
                step_index=t,
                precip_mm=round(precip_series[t], 4),
                soil_storage_mm=round(storage_series[t], 4),
                runoff_anomaly_z=round(final_runoff_z[t], 6),
                climate_index=round(climate_idx[t], 6),
                vintage_id="final",
                release_date=final_release,
                true_regime=latent_regimes[t],
                daily_flashiness=round(flashiness_series[t], 4),
            )
        )

    z_mult = _normal_z_for_nominal(nominal_level)
    member_sources = default_member_sources(n_members)
    forecasts: list[EnsembleForecastRecord] = []

    prov_runoff_by_t = [obs.runoff_anomaly_z for obs in observations if obs.vintage_id == "provisional"]
    s_ref = 0.45 * true_params["s_max_mm"]

    for t in range(spin, n_months - max(horizons)):
        orig_year, orig_month, orig_period = _period_from_index(start_year, 1, t)
        as_of_date = _release_date_for_period(orig_year, orig_month, lag_days=15)

        s_now = storage_series[t]
        c_now = climate_idx[t]
        q_prov_now = prov_runoff_by_t[t]

        for h in horizons:
            tgt_idx = t + h
            _, _, tgt_period = _period_from_index(start_year, 1, tgt_idx)
            tgt_true_z = final_runoff_z[tgt_idx]
            tgt_regime = latent_regimes[tgt_idx]

            skill_weight = math.exp(-0.17 * h)
            storage_mem = 0.50 * q_prov_now + 0.35 * ((s_now - s_ref) / 65.0)
            clim_mem = 0.42 * c_now + 0.25 * q_prov_now

            structural_bias = 0.0
            if tgt_regime == "whiplash_transition":
                structural_bias = -0.62 * (1.0 - 0.30 * skill_weight)
            elif latent_regimes[t] == "drought_dry" and h >= 6:
                structural_bias = -0.18

            dyn_center = skill_weight * tgt_true_z + (1.0 - skill_weight) * (0.6 * storage_mem + 0.4 * clim_mem) + structural_bias
            bucket_center = (0.85 * skill_weight) * tgt_true_z + (1.0 - 0.85 * skill_weight) * storage_mem + 1.15 * structural_bias
            stat_center = (0.70 * skill_weight) * tgt_true_z + (1.0 - 0.70 * skill_weight) * clim_mem + 0.90 * structural_bias

            true_err_scale = 0.34 + 0.065 * h + (0.40 if tgt_regime == "whiplash_transition" else 0.0)
            shared_err = rng.gauss(0.0, 0.58 * true_err_scale)
            source_err_scale = 0.25 * true_err_scale
            idio_scale = 0.24 + 0.052 * h

            members = _build_multi_source_members(
                rng=rng,
                n_members=n_members,
                member_sources=member_sources,
                dyn_center=dyn_center,
                bucket_center=bucket_center,
                stat_center=stat_center,
                shared_err=shared_err,
                source_err_scale=source_err_scale,
                idio_scale=idio_scale,
            )

            ens_mean = sum(members) / n_members
            ens_var = sum((m - ens_mean) ** 2 for m in members) / max(1, n_members - 1)
            ens_std = max(0.05, math.sqrt(ens_var))

            lower = ens_mean - z_mult * ens_std
            upper = ens_mean + z_mult * ens_std

            emp_tail = sum(1 for m in members if m >= tail_threshold_z) / n_members
            raw_prob = min(0.995, max(0.005, emp_tail))

            forecasts.append(
                EnsembleForecastRecord(
                    basin_id=basin_id,
                    origin_period=orig_period,
                    origin_index=t,
                    as_of_date=as_of_date,
                    horizon_months=h,
                    horizon_label=f"{h}M",
                    target_period=tgt_period,
                    target_index=tgt_idx,
                    ensemble_members=members,
                    point_forecast=round(ens_mean, 6),
                    ensemble_std=round(ens_std, 6),
                    lower_bound=round(lower, 6),
                    upper_bound=round(upper, 6),
                    nominal_level=nominal_level,
                    tail_threshold_z=tail_threshold_z,
                    prob_exceed_tail=round(raw_prob, 6),
                    member_sources=member_sources,
                )
            )

    metadata = {
        "source_mode": "fixture",
        "seed": seed,
        "basin_id": basin_id,
        "hydro_archetype": hydro_archetype,
        "n_months": n_months,
        "spinup_months": spin,
        "n_members": n_members,
        "ensemble_sources": {k: v for k, v in ENSEMBLE_SOURCE_GROUPS},
        "horizons_months": list(horizons),
        "nominal_level": nominal_level,
        "tail_threshold_z": tail_threshold_z,
        "vintage_policy": "provisional_12d_final_45d",
        "fallback_used": False,
    }
    return MonsoonDataset(
        observations=tuple(observations),
        forecasts=tuple(forecasts),
        true_parameters=true_params,
        metadata=metadata,
    )


def align_forecasts_with_realized(
    forecasts: Sequence[EnsembleForecastRecord],
    observations: Sequence[HydroObservation],
    target_vintage: str = "final",
    strict_no_lookahead: bool = True,
) -> list[AlignedHydroRecord]:
    """Align multi-horizon forecasts with causal origin states and target realizations."""
    target_lookup: dict[tuple[str, str], HydroObservation] = {}
    for obs in observations:
        if obs.vintage_id == target_vintage:
            target_lookup[(obs.basin_id, obs.period)] = obs

    origin_candidates: dict[tuple[str, str], list[HydroObservation]] = {}
    for obs in observations:
        origin_candidates.setdefault((obs.basin_id, obs.period), []).append(obs)

    aligned: list[AlignedHydroRecord] = []
    for fc in forecasts:
        tgt_obs = target_lookup.get((fc.basin_id, fc.target_period))
        if tgt_obs is None:
            continue

        orig_list = [
            o
            for o in origin_candidates.get((fc.basin_id, fc.origin_period), [])
            if o.release_date <= fc.as_of_date
        ]
        if not orig_list:
            if strict_no_lookahead:
                raise ValueError(
                    f"No causally released origin observation available for basin={fc.basin_id!r}, "
                    f"period={fc.origin_period!r}, as_of={fc.as_of_date!r}."
                )
            continue

        orig_list.sort(key=lambda o: (o.release_date, o.vintage_id))
        orig_obs = orig_list[-1]
        if strict_no_lookahead:
            assert_no_lookahead(fc.as_of_date, orig_obs.release_date, context="origin_observation")
            if tgt_obs.release_date <= fc.as_of_date:
                raise ValueError(
                    f"Target realization for {fc.target_period!r} released on {tgt_obs.release_date!r} "
                    f"on or before forecast issue {fc.as_of_date!r}."
                )

        exceed = 1 if tgt_obs.runoff_anomaly_z >= fc.tail_threshold_z else 0
        aligned.append(
            AlignedHydroRecord(
                forecast=fc,
                realized_runoff_z=tgt_obs.runoff_anomaly_z,
                realized_exceed_tail=exceed,
                realized_release_date=tgt_obs.release_date,
                origin_precip_mm=orig_obs.precip_mm,
                origin_storage_mm=orig_obs.soil_storage_mm,
            )
        )

    return aligned


def _lag_corr(xs: Sequence[float], ys: Sequence[float], lag: int = 0) -> float:
    if lag > 0:
        a = xs[:-lag]
        b = ys[lag:]
    else:
        a = xs
        b = ys
    n = len(a)
    if n < 3 or len(b) != n:
        return 0.0
    ma = sum(a) / n
    mb = sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = sum((x - ma) ** 2 for x in a)
    db = sum((y - mb) ** 2 for y in b)
    den = math.sqrt(max(0.0, da * db))
    if den < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / den))


def _efolding_months(r1: float) -> float:
    """Convert lag-1 autocorrelation into continuous-time e-folding memory scale ``-1 / ln(r1)``."""
    if r1 <= 0.02:
        return 0.25
    if r1 >= 0.985:
        return 66.0
    return -1.0 / math.log(r1)


def _single_basin_cross_scale(series: Sequence[HydroObservation]) -> dict[str, Any]:
    if len(series) < 12:
        raise ValueError("Need at least 12 monthly observations per basin for cross-scale diagnostics.")

    precip = [o.precip_mm for o in series]
    storage = [o.soil_storage_mm for o in series]
    runoff_z = [o.runoff_anomaly_z for o in series]
    drought_idx = [o.climate_index for o in series]
    flashiness = [o.daily_flashiness for o in series]

    p_r1 = _lag_corr(precip, precip, lag=1)
    p_r3 = _lag_corr(precip, precip, lag=3)
    s_r1 = _lag_corr(storage, storage, lag=1)
    s_r3 = _lag_corr(storage, storage, lag=3)
    s_r6 = _lag_corr(storage, storage, lag=6)
    q_r1 = _lag_corr(runoff_z, runoff_z, lag=1)
    q_r3 = _lag_corr(runoff_z, runoff_z, lag=3)
    d_r1 = _lag_corr(drought_idx, drought_idx, lag=1)

    def _norm_diff_var(vals: Sequence[float]) -> float:
        mu = sum(vals) / len(vals)
        sd = max(1e-6, math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)))
        diffs = [(vals[i] - vals[i - 1]) / sd for i in range(1, len(vals))]
        d_mu = sum(diffs) / len(diffs)
        return sum((d - d_mu) ** 2 for d in diffs) / max(1, len(diffs) - 1)

    attenuation = _norm_diff_var(storage) / max(1e-8, _norm_diff_var(precip))

    return {
        "n_months": len(series),
        "fine_scale_forcing": {
            "mean_precip_mm": round(sum(precip) / len(precip), 4),
            "mean_daily_flashiness": round(sum(flashiness) / len(flashiness), 4),
            "max_daily_flashiness": round(max(flashiness), 4),
            "precip_lag1_autocorr": round(p_r1, 6),
            "precip_lag3_autocorr": round(p_r3, 6),
            "precip_efolding_months": round(_efolding_months(p_r1), 4),
        },
        "subsurface_storage_memory": {
            "mean_storage_mm": round(sum(storage) / len(storage), 4),
            "storage_lag1_autocorr": round(s_r1, 6),
            "storage_lag3_autocorr": round(s_r3, 6),
            "storage_lag6_autocorr": round(s_r6, 6),
            "storage_efolding_months": round(_efolding_months(s_r1), 4),
            "storage_variance_attenuation_ratio": round(attenuation, 6),
        },
        "basin_scale_summaries": {
            "runoff_lag1_autocorr": round(q_r1, 6),
            "runoff_lag3_autocorr": round(q_r3, 6),
            "runoff_efolding_months": round(_efolding_months(q_r1), 4),
            "drought_index_lag1_autocorr": round(d_r1, 6),
            "drought_index_efolding_months": round(_efolding_months(d_r1), 4),
        },
        "cross_scale_coupling": {
            "precip_to_runoff_corr": round(_lag_corr(precip, runoff_z, lag=0), 6),
            "storage_to_runoff_corr": round(_lag_corr(storage, runoff_z, lag=0), 6),
            "lagged_storage_to_runoff_corr": round(_lag_corr(storage, runoff_z, lag=1), 6),
            "storage_to_drought_index_corr": round(_lag_corr(storage, drought_idx, lag=0), 6),
            "flashiness_to_runoff_corr": round(_lag_corr(flashiness, runoff_z, lag=0), 6),
            "memory_amplification_storage_vs_precip": round(
                _efolding_months(s_r1) / max(0.1, _efolding_months(p_r1)), 4
            ),
        },
    }


def compute_cross_scale_diagnostics(
    observations: Sequence[HydroObservation],
    vintage_id: str = "final",
) -> dict[str, Any]:
    """Compare fine-scale precip/flashiness/storage vs. basin runoff/drought (single- or multi-basin)."""
    by_basin: dict[str, list[HydroObservation]] = {}
    for obs in observations:
        if obs.vintage_id == vintage_id:
            by_basin.setdefault(obs.basin_id, []).append(obs)
    if not by_basin:
        raise ValueError(f"No observations found for vintage_id={vintage_id!r}.")

    for b_id in by_basin:
        by_basin[b_id].sort(key=lambda o: o.step_index)

    if len(by_basin) == 1:
        only_series = next(iter(by_basin.values()))
        return _single_basin_cross_scale(only_series)

    per_basin_res = {b_id: _single_basin_cross_scale(by_basin[b_id]) for b_id in sorted(by_basin.keys())}
    total_months = sum(r["n_months"] for r in per_basin_res.values())

    def _wmean(section: str, key: str) -> float:
        return sum(r[section][key] * r["n_months"] for r in per_basin_res.values()) / max(1, total_months)

    return {
        "n_months": total_months,
        "n_basins": len(per_basin_res),
        "fine_scale_forcing": {
            "mean_precip_mm": round(_wmean("fine_scale_forcing", "mean_precip_mm"), 4),
            "mean_daily_flashiness": round(_wmean("fine_scale_forcing", "mean_daily_flashiness"), 4),
            "max_daily_flashiness": round(
                max(r["fine_scale_forcing"]["max_daily_flashiness"] for r in per_basin_res.values()), 4
            ),
            "precip_lag1_autocorr": round(_wmean("fine_scale_forcing", "precip_lag1_autocorr"), 6),
            "precip_lag3_autocorr": round(_wmean("fine_scale_forcing", "precip_lag3_autocorr"), 6),
            "precip_efolding_months": round(_wmean("fine_scale_forcing", "precip_efolding_months"), 4),
        },
        "subsurface_storage_memory": {
            "mean_storage_mm": round(_wmean("subsurface_storage_memory", "mean_storage_mm"), 4),
            "storage_lag1_autocorr": round(_wmean("subsurface_storage_memory", "storage_lag1_autocorr"), 6),
            "storage_lag3_autocorr": round(_wmean("subsurface_storage_memory", "storage_lag3_autocorr"), 6),
            "storage_lag6_autocorr": round(_wmean("subsurface_storage_memory", "storage_lag6_autocorr"), 6),
            "storage_efolding_months": round(_wmean("subsurface_storage_memory", "storage_efolding_months"), 4),
            "storage_variance_attenuation_ratio": round(
                _wmean("subsurface_storage_memory", "storage_variance_attenuation_ratio"), 6
            ),
        },
        "basin_scale_summaries": {
            "runoff_lag1_autocorr": round(_wmean("basin_scale_summaries", "runoff_lag1_autocorr"), 6),
            "runoff_lag3_autocorr": round(_wmean("basin_scale_summaries", "runoff_lag3_autocorr"), 6),
            "runoff_efolding_months": round(_wmean("basin_scale_summaries", "runoff_efolding_months"), 4),
            "drought_index_lag1_autocorr": round(
                _wmean("basin_scale_summaries", "drought_index_lag1_autocorr"), 6
            ),
            "drought_index_efolding_months": round(
                _wmean("basin_scale_summaries", "drought_index_efolding_months"), 4
            ),
        },
        "cross_scale_coupling": {
            "precip_to_runoff_corr": round(_wmean("cross_scale_coupling", "precip_to_runoff_corr"), 6),
            "storage_to_runoff_corr": round(_wmean("cross_scale_coupling", "storage_to_runoff_corr"), 6),
            "lagged_storage_to_runoff_corr": round(
                _wmean("cross_scale_coupling", "lagged_storage_to_runoff_corr"), 6
            ),
            "storage_to_drought_index_corr": round(
                _wmean("cross_scale_coupling", "storage_to_drought_index_corr"), 6
            ),
            "flashiness_to_runoff_corr": round(
                _wmean("cross_scale_coupling", "flashiness_to_runoff_corr"), 6
            ),
            "memory_amplification_storage_vs_precip": round(
                _wmean("cross_scale_coupling", "memory_amplification_storage_vs_precip"), 4
            ),
        },
        "by_basin": per_basin_res,
    }


def _observations_from_monthly_hydro_table(
    monthly_rows: Sequence[Mapping[str, Any]],
    noaa_pcp_mm: Mapping[str, float] | None = None,
    noaa_phdi: Mapping[str, float] | None = None,
    basin_id: str = "USGS-11266500",
    params: Mapping[str, float] | None = None,
) -> list[HydroObservation]:
    """Build vintage-stamped ``HydroObservation`` records from monthly streamflow + NOAA series."""
    ordered = sorted(monthly_rows, key=lambda r: str(r["period"]))
    if len(ordered) < 24:
        raise ValueError("Need at least 24 monthly streamflow records for causal spin-up.")

    log_flows = [math.log1p(max(0.0, float(r["mean_cfs"]))) for r in ordered]
    spin = min(SPINUP_MONTHS, len(log_flows) // 2)

    mu_global = sum(log_flows[:spin]) / spin
    sd_global = max(
        0.20,
        math.sqrt(sum((x - mu_global) ** 2 for x in log_flows[:spin]) / max(1, spin - 1)),
    )

    wb_params = dict(params) if params is not None else {
        "s_max_mm": 320.0,
        "k_recession": 0.18,
        "beta_nonlinear": 2.20,
        "eta_evap": 0.11,
    }
    storage = 0.45 * float(wb_params["s_max_mm"])
    parsed: list[HydroObservation] = []

    for idx, row in enumerate(ordered):
        period = str(row["period"])
        year_s, month_s = period.split("-")
        year, month = int(year_s), int(month_s)

        same_month_past = [
            log_flows[k]
            for k in range(idx)
            if ordered[k]["period"].endswith(f"-{month:02d}")
        ]
        if len(same_month_past) >= 2:
            m_mean = sum(same_month_past) / len(same_month_past)
            m_sd = max(
                0.25,
                math.sqrt(
                    sum((v - m_mean) ** 2 for v in same_month_past) / (len(same_month_past) - 1)
                ),
            )
            runoff_z = (log_flows[idx] - m_mean) / m_sd
        else:
            runoff_z = (log_flows[idx] - mu_global) / sd_global

        precip_mm = (
            float(noaa_pcp_mm[period])
            if noaa_pcp_mm and period in noaa_pcp_mm
            else max(5.0, 58.0 + 34.0 * runoff_z)
        )
        phdi_val = (
            float(noaa_phdi[period])
            if noaa_phdi and period in noaa_phdi
            else round(1.25 * runoff_z, 4)
        )
        flashiness = max(1.0, float(row.get("daily_flashiness", 1.8)))

        ant_dry = (
            max(0.0, (0.40 * float(wb_params["s_max_mm"]) - storage) / 90.0)
            if phdi_val < -2.0
            else 0.0
        )
        storage, _ = simulate_water_balance_step(
            storage, precip_mm, month, wb_params, antecedent_dry_deficit=ant_dry
        )

        is_approved = bool(row.get("is_approved", True))
        prov_rel = _release_date_for_period(year, month, lag_days=12)
        final_rel = _release_date_for_period(year, month, lag_days=45 if is_approved else 60)
        prov_offset = -0.03 if abs(runoff_z) > 1.5 else 0.0

        parsed.append(
            HydroObservation(
                basin_id=basin_id,
                period=period,
                step_index=idx,
                precip_mm=round(precip_mm, 4),
                soil_storage_mm=round(storage, 4),
                runoff_anomaly_z=round(runoff_z + prov_offset, 6),
                climate_index=round(phdi_val, 6),
                vintage_id="provisional",
                release_date=prov_rel,
                true_regime="empirical",
                daily_flashiness=round(flashiness, 4),
            )
        )
        parsed.append(
            HydroObservation(
                basin_id=basin_id,
                period=period,
                step_index=idx,
                precip_mm=round(precip_mm, 4),
                soil_storage_mm=round(storage, 4),
                runoff_anomaly_z=round(runoff_z, 6),
                climate_index=round(phdi_val, 6),
                vintage_id="final",
                release_date=final_rel,
                true_regime="empirical",
                daily_flashiness=round(flashiness, 4),
            )
        )

    return parsed


def parse_usgs_ogc_json(
    ogc_payload: Mapping[str, Any],
    noaa_precip_by_period: Mapping[str, float] | None = None,
    noaa_phdi_by_period: Mapping[str, float] | None = None,
    basin_id: str = "USGS-11266500",
    params: Mapping[str, float] | None = None,
) -> tuple[list[HydroObservation], list[dict[str, Any]]]:
    """Parse USGS Water Data OGC GeoJSON ``FeatureCollection`` into monthly observations & cache rows."""
    features = ogc_payload.get("features", [])
    if not features:
        raise ValueError("USGS OGC payload contains no features.")

    monthly_cfs: dict[str, list[float]] = {}
    monthly_approved: dict[str, bool] = {}

    for feat in features:
        props = feat.get("properties", {})
        dt_raw = str(props.get("time", ""))[:7]
        val_raw = props.get("value")
        if len(dt_raw) != 7 or val_raw in (None, ""):
            continue
        try:
            cfs = float(val_raw)
        except (TypeError, ValueError):
            continue
        if cfs < 0.0:
            continue
        monthly_cfs.setdefault(dt_raw, []).append(cfs)
        status = str(props.get("approval_status", "Provisional")).lower()
        prev_app = monthly_approved.get(dt_raw, True)
        monthly_approved[dt_raw] = prev_app and ("approved" in status)

    monthly_rows: list[dict[str, Any]] = []
    for period in sorted(monthly_cfs.keys()):
        vals = monthly_cfs[period]
        mean_q = sum(vals) / len(vals)
        max_q = max(vals)
        monthly_rows.append(
            {
                "period": period,
                "mean_cfs": round(mean_q, 4),
                "max_cfs": round(max_q, 4),
                "daily_flashiness": round(max_q / max(1.0, mean_q), 4),
                "n_days": len(vals),
                "is_approved": monthly_approved.get(period, False),
            }
        )

    obs = _observations_from_monthly_hydro_table(
        monthly_rows,
        noaa_pcp_mm=noaa_precip_by_period,
        noaa_phdi=noaa_phdi_by_period,
        basin_id=basin_id,
        params=params,
    )
    return obs, monthly_rows


def parse_usgs_daily_json(
    usgs_payload: Mapping[str, Any],
    noaa_precip_by_period: Mapping[str, float] | None = None,
    noaa_phdi_by_period: Mapping[str, float] | None = None,
    basin_id: str = "USGS-11447650",
) -> list[HydroObservation]:
    """Parse USGS NWIS ``dv`` JSON or OGC ``FeatureCollection`` JSON into ``HydroObservation`` rows."""
    if "features" in usgs_payload:
        obs, _ = parse_usgs_ogc_json(
            usgs_payload,
            noaa_precip_by_period=noaa_precip_by_period,
            noaa_phdi_by_period=noaa_phdi_by_period,
            basin_id=basin_id,
        )
        return obs

    ts_list = usgs_payload.get("value", {}).get("timeSeries", [])
    if not ts_list:
        raise ValueError("USGS payload contains no timeSeries entries.")

    values = ts_list[0].get("values", [{}])[0].get("value", [])
    monthly_cfs: dict[str, list[float]] = {}
    monthly_qualifiers: dict[str, set[str]] = {}

    for entry in values:
        dt_raw = str(entry.get("dateTime", ""))[:7]
        val_raw = entry.get("value")
        if len(dt_raw) != 7 or val_raw in (None, "", "-999999"):
            continue
        try:
            cfs = float(val_raw)
        except (TypeError, ValueError):
            continue
        if cfs < 0.0:
            continue
        monthly_cfs.setdefault(dt_raw, []).append(cfs)
        quals = {str(q) for q in entry.get("qualifiers", [])}
        monthly_qualifiers.setdefault(dt_raw, set()).update(quals)

    monthly_rows: list[dict[str, Any]] = []
    for period in sorted(monthly_cfs.keys()):
        vals = monthly_cfs[period]
        mean_q = sum(vals) / len(vals)
        max_q = max(vals)
        quals = monthly_qualifiers.get(period, {"P"})
        monthly_rows.append(
            {
                "period": period,
                "mean_cfs": round(mean_q, 4),
                "max_cfs": round(max_q, 4),
                "daily_flashiness": round(max_q / max(1.0, mean_q), 4),
                "n_days": len(vals),
                "is_approved": ("A" in quals and "P" not in quals),
            }
        )

    if len(monthly_rows) < 24:
        if len(monthly_rows) < 12:
            raise ValueError("Insufficient monthly USGS observations parsed (need >= 12 months).")
        log_flows = [math.log1p(r["mean_cfs"]) for r in monthly_rows]
        mu = sum(log_flows[:6]) / 6
        sd = max(0.2, math.sqrt(sum((x - mu) ** 2 for x in log_flows[:6]) / 5))
        params = {"s_max_mm": 320.0, "k_recession": 0.18, "beta_nonlinear": 2.20, "eta_evap": 0.11}
        storage = 140.0
        compact_obs: list[HydroObservation] = []
        for idx, r in enumerate(monthly_rows):
            yr, mo = (int(x) for x in r["period"].split("-"))
            rz = (log_flows[idx] - mu) / sd
            pmm = (
                float(noaa_precip_by_period[r["period"]])
                if noaa_precip_by_period and r["period"] in noaa_precip_by_period
                else max(8.0, 55.0 + 30.0 * rz)
            )
            storage, _ = simulate_water_balance_step(storage, pmm, mo, params)
            for vid, lag in (("provisional", 12), ("final", 45 if r["is_approved"] else 60)):
                compact_obs.append(
                    HydroObservation(
                        basin_id=basin_id,
                        period=r["period"],
                        step_index=idx,
                        precip_mm=round(pmm, 4),
                        soil_storage_mm=round(storage, 4),
                        runoff_anomaly_z=round(rz, 6),
                        climate_index=round(0.8 * rz, 6),
                        vintage_id=vid,
                        release_date=_release_date_for_period(yr, mo, lag),
                        true_regime="empirical",
                        daily_flashiness=r["daily_flashiness"],
                    )
                )
        return compact_obs

    return _observations_from_monthly_hydro_table(
        monthly_rows,
        noaa_pcp_mm=noaa_precip_by_period,
        noaa_phdi=noaa_phdi_by_period,
        basin_id=basin_id,
    )


def build_causal_ensembles_from_observations(
    observations: Sequence[HydroObservation],
    seed: int = DEFAULT_SEED,
    n_members: int = 20,
    horizons: Sequence[int] = HORIZON_MONTHS,
    nominal_level: float = DEFAULT_NOMINAL_LEVEL,
    tail_threshold_z: float = DEFAULT_TAIL_THRESHOLD_Z,
) -> list[EnsembleForecastRecord]:
    """Construct strictly causal multi-source hydroclimatic ensembles per basin from released observations."""
    by_basin: dict[str, list[HydroObservation]] = {}
    for o in observations:
        if o.vintage_id == "provisional":
            by_basin.setdefault(o.basin_id, []).append(o)

    z_mult = _normal_z_for_nominal(nominal_level)
    member_sources = default_member_sources(n_members)
    forecasts: list[EnsembleForecastRecord] = []

    for b_idx, b_id in enumerate(sorted(by_basin.keys())):
        rng = random.Random(seed + b_idx * 97)
        prov_obs = sorted(by_basin[b_id], key=lambda o: o.step_index)
        start_idx = min(SPINUP_MONTHS, max(12, len(prov_obs) // 4))

        for i in range(start_idx, len(prov_obs) - max(horizons)):
            orig = prov_obs[i]
            year_s, month_s = orig.period.split("-")
            as_of = _release_date_for_period(int(year_s), int(month_s), lag_days=15)
            assert_no_lookahead(as_of, orig.release_date, context="empirical_ensemble_origin")

            past_q = [prov_obs[k].runoff_anomaly_z for k in range(max(0, i - 11), i + 1)]
            past_s = [prov_obs[k].soil_storage_mm for k in range(max(0, i - 23), i + 1)]
            q_mean = sum(past_q) / len(past_q)
            s_mean = sum(past_s) / len(past_s)
            s_sd = max(12.0, math.sqrt(sum((v - s_mean) ** 2 for v in past_s) / max(1, len(past_s) - 1)))
            s_anom = (orig.soil_storage_mm - s_mean) / s_sd
            phdi_scaled = orig.climate_index / 3.0

            for h in horizons:
                tgt = prov_obs[i + h]
                decay = math.exp(-0.24 * h)
                dyn_center = decay * (0.55 * orig.runoff_anomaly_z + 0.45 * phdi_scaled) + (1.0 - decay) * 0.25 * q_mean
                bucket_center = decay * (0.65 * s_anom + 0.35 * orig.runoff_anomaly_z) + (1.0 - decay) * 0.20 * s_anom
                stat_center = decay * (0.50 * q_mean + 0.50 * phdi_scaled)

                shared_err = rng.gauss(0.0, 0.22 + 0.035 * h)
                source_err = 0.14 + 0.02 * h
                idio_sd = 0.24 + 0.045 * h

                members = _build_multi_source_members(
                    rng=rng,
                    n_members=n_members,
                    member_sources=member_sources,
                    dyn_center=dyn_center,
                    bucket_center=bucket_center,
                    stat_center=stat_center,
                    shared_err=shared_err,
                    source_err_scale=source_err,
                    idio_scale=idio_sd,
                )
                ens_mean = sum(members) / n_members
                ens_std = max(
                    0.05,
                    math.sqrt(sum((m - ens_mean) ** 2 for m in members) / max(1, n_members - 1)),
                )
                emp_tail = sum(1 for m in members if m >= tail_threshold_z) / n_members
                prob = min(0.995, max(0.005, emp_tail))

                forecasts.append(
                    EnsembleForecastRecord(
                        basin_id=orig.basin_id,
                        origin_period=orig.period,
                        origin_index=orig.step_index,
                        as_of_date=as_of,
                        horizon_months=h,
                        horizon_label=f"{h}M",
                        target_period=tgt.period,
                        target_index=tgt.step_index,
                        ensemble_members=members,
                        point_forecast=round(ens_mean, 6),
                        ensemble_std=round(ens_std, 6),
                        lower_bound=round(ens_mean - z_mult * ens_std, 6),
                        upper_bound=round(ens_mean + z_mult * ens_std, 6),
                        nominal_level=nominal_level,
                        tail_threshold_z=tail_threshold_z,
                        prob_exceed_tail=round(prob, 6),
                        member_sources=member_sources,
                    )
                )
    return forecasts


def _noaa_cache_filename(noaa_state_code: str) -> str:
    clean = str(int(noaa_state_code))
    if clean == "4":
        return "noaa_ca_climate_2005_2024.json"
    return f"noaa_state_{clean}_climate_2005_2024.json"


def _write_usgs_noaa_cache(
    cache_dir: Path,
    usgs_site: str,
    noaa_state_code: str,
    monthly_rows: Sequence[Mapping[str, Any]],
    noaa_pcp_mm: Mapping[str, float],
    noaa_phdi: Mapping[str, float],
) -> tuple[Path, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / f"usgs_{usgs_site}_monthly.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["period", "mean_cfs", "max_cfs", "daily_flashiness", "n_days", "is_approved"],
        )
        writer.writeheader()
        for row in monthly_rows:
            writer.writerow(row)

    noaa_path = cache_dir / _noaa_cache_filename(noaa_state_code)
    noaa_payload = {
        "provider": "NOAA NCEI Climate-at-a-Glance",
        "state_code": str(int(noaa_state_code)),
        "release_lag_days": 15,
        "precip_mm": {k: round(v, 4) for k, v in sorted(noaa_pcp_mm.items())},
        "phdi": {k: round(v, 4) for k, v in sorted(noaa_phdi.items())},
    }
    noaa_path.write_text(json.dumps(noaa_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return csv_path, noaa_path


def _load_usgs_noaa_cache_pair(
    csv_path: Path,
    noaa_path: Path | None,
    basin_id: str,
    hydro_archetype: str,
    seed: int,
    n_members: int,
    horizons: Sequence[int],
    nominal_level: float,
    tail_threshold_z: float,
) -> MonsoonDataset:
    monthly_rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            monthly_rows.append(
                {
                    "period": str(row["period"]),
                    "mean_cfs": float(row["mean_cfs"]),
                    "max_cfs": float(row.get("max_cfs", row["mean_cfs"])),
                    "daily_flashiness": float(row.get("daily_flashiness", 1.5)),
                    "n_days": int(row.get("n_days", 30)),
                    "is_approved": str(row.get("is_approved", "True")).lower() in {"true", "1", "yes"},
                }
            )

    pcp_mm: dict[str, float] = {}
    phdi: dict[str, float] = {}
    if noaa_path is not None and noaa_path.is_file():
        n_data = json.loads(noaa_path.read_text(encoding="utf-8"))
        pcp_mm = {str(k): float(v) for k, v in n_data.get("precip_mm", {}).items()}
        phdi = {str(k): float(v) for k, v in n_data.get("phdi", {}).items()}

    preset = _ARCHETYPE_PRESETS.get(hydro_archetype, _ARCHETYPE_PRESETS["sierra_ar_whiplash"])
    true_params = {
        "s_max_mm": preset["s_max_mm"],
        "k_recession": preset["k_recession"],
        "beta_nonlinear": preset["beta_nonlinear"],
        "eta_evap": preset["eta_evap"],
    }

    obs = _observations_from_monthly_hydro_table(
        monthly_rows,
        noaa_pcp_mm=pcp_mm or None,
        noaa_phdi=phdi or None,
        basin_id=basin_id,
        params=true_params,
    )
    fcs = build_causal_ensembles_from_observations(
        obs,
        seed=seed,
        n_members=n_members,
        horizons=horizons,
        nominal_level=nominal_level,
        tail_threshold_z=tail_threshold_z,
    )
    return MonsoonDataset(
        observations=tuple(obs),
        forecasts=tuple(fcs),
        true_parameters=true_params,
        metadata={
            "source_mode": f"live_cache:{csv_path.name}",
            "seed": seed,
            "basin_id": basin_id,
            "hydro_archetype": hydro_archetype,
            "n_months": len(monthly_rows),
            "n_members": n_members,
            "ensemble_sources": {k: v for k, v in ENSEMBLE_SOURCE_GROUPS},
            "horizons_months": list(horizons),
            "nominal_level": nominal_level,
            "tail_threshold_z": tail_threshold_z,
            "noaa_months_merged": len(pcp_mm),
            "phdi_months_merged": len(phdi),
            "vintage_policy": "usgs_approval_provisional_12d_final_45d",
            "fallback_used": False,
        },
    )


def _load_cached_dataset_file(
    path: Path,
    seed: int = DEFAULT_SEED,
    n_members: int = 20,
    horizons: Sequence[int] = HORIZON_MONTHS,
    nominal_level: float = DEFAULT_NOMINAL_LEVEL,
    tail_threshold_z: float = DEFAULT_TAIL_THRESHOLD_Z,
) -> MonsoonDataset:
    """Load arbitrary cached JSON or CSV hydroclimatic file."""
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if ("value" in payload and "timeSeries" in payload.get("value", {})) or (
            "features" in payload
        ):
            obs = parse_usgs_daily_json(payload)
            fcs = build_causal_ensembles_from_observations(
                obs,
                seed=seed,
                n_members=n_members,
                horizons=horizons,
                nominal_level=nominal_level,
                tail_threshold_z=tail_threshold_z,
            )
            return MonsoonDataset(
                observations=tuple(obs),
                forecasts=tuple(fcs),
                true_parameters={
                    "s_max_mm": 320.0,
                    "k_recession": 0.18,
                    "beta_nonlinear": 2.20,
                    "eta_evap": 0.11,
                },
                metadata={
                    "source_mode": f"live_cache:{path.name}",
                    "seed": seed,
                    "n_members": n_members,
                    "nominal_level": nominal_level,
                    "tail_threshold_z": tail_threshold_z,
                    "vintage_policy": "usgs_qualifier_provisional_vs_approved",
                    "fallback_used": False,
                },
            )
        obs = [HydroObservation(**row) for row in payload["observations"]]
        fcs = [
            EnsembleForecastRecord(
                **{
                    **row,
                    "ensemble_members": tuple(row["ensemble_members"]),
                    "member_sources": tuple(row.get("member_sources", ())),
                }
            )
            for row in payload["forecasts"]
        ]
        return MonsoonDataset(
            observations=tuple(obs),
            forecasts=tuple(fcs),
            true_parameters=dict(payload.get("true_parameters", {})),
            metadata={**payload.get("metadata", {}), "source_mode": f"live_cache:{path.name}"},
        )

    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            headers = set(reader.fieldnames or [])
        if "mean_cfs" in headers:
            noaa_sibling = path.parent / "noaa_ca_climate_2005_2024.json"
            return _load_usgs_noaa_cache_pair(
                path,
                noaa_sibling if noaa_sibling.is_file() else None,
                basin_id="USGS-11266500",
                hydro_archetype="sierra_ar_whiplash",
                seed=seed,
                n_members=n_members,
                horizons=horizons,
                nominal_level=nominal_level,
                tail_threshold_z=tail_threshold_z,
            )
        obs_rows: list[HydroObservation] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                obs_rows.append(
                    HydroObservation(
                        basin_id=str(row.get("basin_id", "USGS-CUSTOM")),
                        period=str(row["period"]),
                        step_index=int(row.get("step_index", idx)),
                        precip_mm=float(row["precip_mm"]),
                        soil_storage_mm=float(row["soil_storage_mm"]),
                        runoff_anomaly_z=float(row["runoff_anomaly_z"]),
                        climate_index=float(row.get("climate_index", 0.0)),
                        vintage_id=str(row.get("vintage_id", "final")),
                        release_date=str(row["release_date"]),
                        true_regime=str(row.get("true_regime", "empirical")),
                        daily_flashiness=float(row.get("daily_flashiness", 1.5)),
                    )
                )
        fcs = build_causal_ensembles_from_observations(
            obs_rows,
            seed=seed,
            n_members=n_members,
            horizons=horizons,
            nominal_level=nominal_level,
            tail_threshold_z=tail_threshold_z,
        )
        return MonsoonDataset(
            observations=tuple(obs_rows),
            forecasts=tuple(fcs),
            true_parameters={
                "s_max_mm": 320.0,
                "k_recession": 0.18,
                "beta_nonlinear": 2.20,
                "eta_evap": 0.11,
            },
            metadata={
                "source_mode": f"live_csv:{path.name}",
                "seed": seed,
                "n_members": n_members,
                "nominal_level": nominal_level,
                "tail_threshold_z": tail_threshold_z,
                "vintage_policy": "explicit_csv_release_date",
                "fallback_used": False,
            },
        )

    raise ValueError(f"Unsupported dataset cache format: {path.suffix!r}")


def _fetch_json_url(url: str, timeout: float = 10.0) -> Mapping[str, Any]:
    req = urllib.request.Request(
        url, headers={"User-Agent": "MonsoonHydrologyWorkspace/0.3", "Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_noaa_cag_series(raw: Mapping[str, Any], scale: float = 1.0) -> dict[str, float]:
    out: dict[str, float] = {}
    for ym_key, rec in raw.get("data", {}).items():
        ym = str(ym_key)
        if len(ym) != 6:
            continue
        period = f"{ym[:4]}-{ym[4:6]}"
        val = float(rec.get("value", -99.0) if isinstance(rec, Mapping) else rec)
        if val > -90.0:
            out[period] = val * scale
    return out


def _load_single_basin_live_or_cache(
    spec: BasinSpec,
    seed: int,
    n_months: int,
    n_members: int,
    horizons: Sequence[int],
    nominal_level: float,
    tail_threshold_z: float,
    resolved_cache: Path,
    allow_network: bool,
) -> tuple[MonsoonDataset, str]:
    """Resolve a single ``BasinSpec`` via live USGS+NOAA API, local cache, or archetype fallback."""
    preset = _ARCHETYPE_PRESETS.get(spec.hydro_archetype, _ARCHETYPE_PRESETS["sierra_ar_whiplash"])
    true_params = {
        "s_max_mm": preset["s_max_mm"],
        "k_recession": preset["k_recession"],
        "beta_nonlinear": preset["beta_nonlinear"],
        "eta_evap": preset["eta_evap"],
    }

    if allow_network:
        ogc_params = urllib.parse.urlencode(
            {
                "monitoring_location_id": f"USGS-{spec.usgs_site}",
                "parameter_code": "00060",
                "statistic_id": "00003",
                "time": "2005-01-01/2024-12-31",
                "limit": "10000",
                "f": "json",
            }
        )
        ogc_url = f"{USGS_OGC_DAILY_URL}?{ogc_params}"
        pcp_url = noaa_state_series_url(spec.noaa_state_code, "pcp")
        phdi_url = noaa_state_series_url(spec.noaa_state_code, "phdi")
        try:
            usgs_raw = _fetch_json_url(ogc_url, timeout=12.0)
            noaa_pcp_mm: dict[str, float] = {}
            noaa_phdi: dict[str, float] = {}
            try:
                noaa_pcp_mm = _parse_noaa_cag_series(_fetch_json_url(pcp_url, timeout=8.0), scale=25.4)
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
                noaa_pcp_mm = {}

            try:
                noaa_phdi = _parse_noaa_cag_series(_fetch_json_url(phdi_url, timeout=8.0), scale=1.0)
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
                noaa_phdi = {}

            obs, monthly_rows = parse_usgs_ogc_json(
                usgs_raw,
                noaa_precip_by_period=noaa_pcp_mm or None,
                noaa_phdi_by_period=noaa_phdi or None,
                basin_id=spec.basin_id,
                params=true_params,
            )
            _write_usgs_noaa_cache(
                resolved_cache,
                usgs_site=spec.usgs_site,
                noaa_state_code=spec.noaa_state_code,
                monthly_rows=monthly_rows,
                noaa_pcp_mm=noaa_pcp_mm,
                noaa_phdi=noaa_phdi,
            )
            fcs = build_causal_ensembles_from_observations(
                obs,
                seed=seed,
                n_members=n_members,
                horizons=horizons,
                nominal_level=nominal_level,
                tail_threshold_z=tail_threshold_z,
            )
            source_tag = f"live_usgs_noaa:{spec.usgs_site}"
            ds = MonsoonDataset(
                observations=tuple(obs),
                forecasts=tuple(fcs),
                true_parameters=true_params,
                metadata={
                    "source_mode": source_tag,
                    "seed": seed,
                    "basin_id": spec.basin_id,
                    "basin_name": spec.name,
                    "hydro_archetype": spec.hydro_archetype,
                    "noaa_state_code": spec.noaa_state_code,
                    "n_months": len(monthly_rows),
                    "daily_observations_ingested": len(usgs_raw.get("features", [])),
                    "noaa_precip_months_merged": len(noaa_pcp_mm),
                    "noaa_phdi_months_merged": len(noaa_phdi),
                    "n_members": n_members,
                    "ensemble_sources": {k: v for k, v in ENSEMBLE_SOURCE_GROUPS},
                    "horizons_months": list(horizons),
                    "nominal_level": nominal_level,
                    "tail_threshold_z": tail_threshold_z,
                    "usgs_endpoint": ogc_url,
                    "noaa_pcp_endpoint": pcp_url,
                    "noaa_phdi_endpoint": phdi_url,
                    "vintage_policy": "usgs_approval_provisional_12d_final_45d",
                    "fallback_used": False,
                },
            )
            return ds, source_tag
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
            pass

    cached_csv = resolved_cache / f"usgs_{spec.usgs_site}_monthly.csv"
    cached_noaa = resolved_cache / _noaa_cache_filename(spec.noaa_state_code)
    if cached_csv.is_file():
        ds = _load_usgs_noaa_cache_pair(
            cached_csv,
            cached_noaa if cached_noaa.is_file() else None,
            basin_id=spec.basin_id,
            hydro_archetype=spec.hydro_archetype,
            seed=seed,
            n_members=n_members,
            horizons=horizons,
            nominal_level=nominal_level,
            tail_threshold_z=tail_threshold_z,
        )
        enriched_meta = {**ds.metadata, "basin_name": spec.name, "noaa_state_code": spec.noaa_state_code}
        return (
            MonsoonDataset(ds.observations, ds.forecasts, ds.true_parameters, enriched_meta),
            str(ds.metadata["source_mode"]),
        )

    if resolved_cache.is_dir():
        raw_dv = resolved_cache / f"usgs_{spec.usgs_site}_dv.json"
        if raw_dv.is_file():
            ds = _load_cached_dataset_file(
                raw_dv,
                seed=seed,
                n_members=n_members,
                horizons=horizons,
                nominal_level=nominal_level,
                tail_threshold_z=tail_threshold_z,
            )
            return ds, str(ds.metadata["source_mode"])

    fb = generate_synthetic_monsoon_dataset(
        seed=seed,
        n_months=n_months,
        n_members=n_members,
        horizons=horizons,
        nominal_level=nominal_level,
        tail_threshold_z=tail_threshold_z,
        basin_id=spec.basin_id,
        hydro_archetype=spec.hydro_archetype,
    )
    fb_meta = {
        **fb.metadata,
        "source_mode": f"live_fallback_fixture:{spec.usgs_site}",
        "basin_name": spec.name,
        "noaa_state_code": spec.noaa_state_code,
        "requested_source": "live",
        "fallback_used": True,
        "allow_network": allow_network,
    }
    return (
        MonsoonDataset(fb.observations, fb.forecasts, fb.true_parameters, fb_meta),
        "live_fallback_fixture",
    )


def load_multi_basin_monsoon_dataset(
    basins: Sequence[BasinSpec] = PUBLIC_BASIN_PANEL,
    seed: int = DEFAULT_SEED,
    n_months: int = 240,
    n_members: int = 20,
    horizons: Sequence[int] = HORIZON_MONTHS,
    nominal_level: float = DEFAULT_NOMINAL_LEVEL,
    tail_threshold_z: float = DEFAULT_TAIL_THRESHOLD_Z,
    cache_dir: str | Path | None = None,
    allow_network: bool = True,
) -> tuple[dict[str, MonsoonDataset], MonsoonDataset, str]:
    """Load multi-basin USGS/NOAA hydrological panel returning ``(by_basin, pooled_dataset, source_mode)``."""
    if not basins:
        raise ValueError("basins sequence must be non-empty.")

    resolved_cache = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(__file__).resolve().parents[1] / "data" / "cache"
    )

    by_basin: dict[str, MonsoonDataset] = {}
    all_obs: list[HydroObservation] = []
    all_fcs: list[EnsembleForecastRecord] = []
    source_modes: list[str] = []
    any_fallback = False

    for idx, spec in enumerate(basins):
        b_seed = seed + idx * 131
        ds, src = _load_single_basin_live_or_cache(
            spec=spec,
            seed=b_seed,
            n_months=n_months,
            n_members=n_members,
            horizons=horizons,
            nominal_level=nominal_level,
            tail_threshold_z=tail_threshold_z,
            resolved_cache=resolved_cache,
            allow_network=allow_network,
        )
        by_basin[spec.basin_id] = ds
        all_obs.extend(ds.observations)
        all_fcs.extend(ds.forecasts)
        source_modes.append(src)
        if ds.metadata.get("fallback_used"):
            any_fallback = True

    if all(s.startswith("live_usgs_noaa:") for s in source_modes):
        summary_source = f"live_usgs_noaa_panel_{len(basins)}basins"
    elif all(s.startswith("live_cache:") for s in source_modes):
        summary_source = f"live_cache_panel_{len(basins)}basins"
    elif any_fallback and all(s == "live_fallback_fixture" for s in source_modes):
        summary_source = "live_fallback_fixture"
    else:
        summary_source = f"live_mixed_panel_{len(basins)}basins"

    pooled_meta: dict[str, Any] = {
        "source_mode": summary_source,
        "seed": seed,
        "basin_id": f"PANEL-{len(basins)}-BASINS",
        "basin_ids": [b.basin_id for b in basins],
        "basins": [
            {
                **b.to_dict(),
                "resolved_source": by_basin[b.basin_id].metadata["source_mode"],
                "n_months": by_basin[b.basin_id].metadata["n_months"],
                "fallback_used": by_basin[b.basin_id].metadata.get("fallback_used", False),
            }
            for b in basins
        ],
        "n_basins": len(basins),
        "n_months_per_basin": n_months,
        "n_months": sum(int(by_basin[b.basin_id].metadata["n_months"]) for b in basins),
        "n_members": n_members,
        "ensemble_sources": {k: v for k, v in ENSEMBLE_SOURCE_GROUPS},
        "horizons_months": list(horizons),
        "nominal_level": nominal_level,
        "tail_threshold_z": tail_threshold_z,
        "vintage_policy": "usgs_approval_provisional_12d_final_45d",
        "fallback_used": any_fallback,
    }
    pooled = MonsoonDataset(
        observations=tuple(all_obs),
        forecasts=tuple(all_fcs),
        true_parameters={
            "s_max_mm": 320.0,
            "k_recession": 0.18,
            "beta_nonlinear": 2.20,
            "eta_evap": 0.11,
        },
        metadata=pooled_meta,
    )
    return by_basin, pooled, summary_source


def load_monsoon_dataset(
    source: str = "fixture",
    seed: int = DEFAULT_SEED,
    n_months: int = 240,
    n_members: int = 20,
    horizons: Sequence[int] = HORIZON_MONTHS,
    nominal_level: float = DEFAULT_NOMINAL_LEVEL,
    tail_threshold_z: float = DEFAULT_TAIL_THRESHOLD_Z,
    cache_dir: str | Path | None = None,
    allow_network: bool = True,
    usgs_site: str = "11266500",
) -> tuple[MonsoonDataset, str]:
    """Load single-basin dataset via ``--source fixture`` or ``--source live`` with cache/fallback."""
    if source not in {"fixture", "live"}:
        raise ValueError(f"source must be 'fixture' or 'live'; got {source!r}")

    if source == "fixture":
        ds = generate_synthetic_monsoon_dataset(
            seed=seed,
            n_months=n_months,
            n_members=n_members,
            horizons=horizons,
            nominal_level=nominal_level,
            tail_threshold_z=tail_threshold_z,
        )
        return ds, "fixture"

    env_path = os.environ.get("MONSOON_DATA_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            ds = _load_cached_dataset_file(
                p,
                seed=seed,
                n_members=n_members,
                horizons=horizons,
                nominal_level=nominal_level,
                tail_threshold_z=tail_threshold_z,
            )
            return ds, str(ds.metadata["source_mode"])

    resolved_cache = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(__file__).resolve().parents[1] / "data" / "cache"
    )

    matching_specs = [b for b in PUBLIC_BASIN_PANEL if b.usgs_site == usgs_site]
    spec = matching_specs[0] if matching_specs else BasinSpec(
        usgs_site=usgs_site,
        basin_id=f"USGS-{usgs_site}",
        name=f"USGS Gauge {usgs_site}",
        hydro_archetype="sierra_ar_whiplash",
        noaa_state_code="4",
    )

    # Also check legacy arbitrary *_dv.json if custom site cache was dropped in cache_dir
    ds, src = _load_single_basin_live_or_cache(
        spec=spec,
        seed=seed,
        n_months=n_months,
        n_members=n_members,
        horizons=horizons,
        nominal_level=nominal_level,
        tail_threshold_z=tail_threshold_z,
        resolved_cache=resolved_cache,
        allow_network=allow_network,
    )
    if src == "live_fallback_fixture" and resolved_cache.is_dir():
        for candidate in sorted(resolved_cache.glob("usgs_*_dv.json")):
            cached_ds = _load_cached_dataset_file(
                candidate,
                seed=seed,
                n_members=n_members,
                horizons=horizons,
                nominal_level=nominal_level,
                tail_threshold_z=tail_threshold_z,
            )
            return cached_ds, str(cached_ds.metadata["source_mode"])
    return ds, src
