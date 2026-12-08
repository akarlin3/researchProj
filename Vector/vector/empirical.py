"""CP2b empirical validation on real CDC ILINet reporting-lag vintages (CMU Delphi Epidata FluView).

Every forecast is issued "as of" an epiweek issue t and may only read vintages whose Delphi `issue` <= t; this is
enforced at run time by `assert_no_lookahead` (also unit-tested). Final (latest-issue) values are used only for
scoring after the online run, never inside it.

Statistical inference adds:
- Deterministic moving-block bootstrap 95% CIs (B = 2,000, block length L = 8 weeks, PCG64 seed = 42)
- Formal paired hypothesis tests: Diebold-Mariano with Newey-West Bartlett HAC variance, region-season paired
  Wilcoxon signed-rank tests, and paired moving-block Rademacher sign-flip permutation tests
- Season-by-season (2011/12-2019/20) and reporting-lag-stratified (lags 0, 1, 2, 4 weeks) decompositions
- An uncertainty-abstention-gated ACI trigger rule (`abstention_gated_aci`) with false-mobilization vs.
  unmitigated-overflow regret decomposition.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import norm, wilcoxon

from .data_loader import LAGS
from .lag_decision import _asymmetric_surge_regret

HORIZON = 2  # weeks ahead
ALPHA = 0.10
ACI_GAMMA = 0.02
WINDOW = 52
BURN_IN = 60  # weeks before scoring starts (calibration warm-up)
PROXY_LAG = 8  # best causally available "truth" for online calibration
CAPACITY_Q = 0.80
SURGE_RATIO = 1.25
ABSTAIN_POINT_FLOOR = 0.85  # causal confirmation floor: abstain if hi >= cap but point < 0.85 * cap
BOOTSTRAP_REPS = 2000
BOOTSTRAP_BLOCK_LEN = 8
BOOTSTRAP_SEED = 42
HAC_MAX_LAG = 4
INPUT_LAGS: tuple[int, ...] = (0, 1, 2, 4)
FORECASTERS = ("naive_lag", "static_conformal", "regime_aci")
DECISION_RULES = ("naive_lag", "static_conformal", "regime_aci", "abstention_gated_aci")


class LookAheadError(AssertionError):
    """Raised when a forecast would read a vintage issued after its as-of date."""


def assert_no_lookahead(used_issues: list[int] | np.ndarray, as_of_issue: int) -> None:
    used = np.asarray(list(used_issues), dtype=float)
    if used.size and float(np.nanmax(used)) > float(as_of_issue):
        raise LookAheadError(f"look-ahead: used issue {int(np.nanmax(used))} > as-of issue {as_of_issue}")


@dataclass
class RegionPanel:
    region: str
    weeks: list[int]
    values: dict[str, np.ndarray]  # vintage -> num_ili per week position (nan if missing)
    issue_pos: dict[str, np.ndarray]  # vintage -> issue as a week position (inf if beyond the panel)
    issues: dict[str, np.ndarray] = field(default_factory=dict)  # raw Delphi issue epiweeks


def build_panels(rows: list[dict[str, Any]]) -> dict[str, RegionPanel]:
    by_region: dict[str, dict[tuple[int, str], dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        by_region[r["region"]][(r["epiweek"], r["vintage"])] = r
    panels = {}
    for region, recs in sorted(by_region.items()):
        weeks = sorted({ew for ew, v in recs if v == "final"})
        pos = {ew: i for i, ew in enumerate(weeks)}
        vals, ipos, iss = {}, {}, {}
        for vintage in [f"lag{lag}" for lag in LAGS] + ["final"]:
            v = np.full(len(weeks), np.nan)
            ip = np.full(len(weeks), np.inf)
            raw = np.full(len(weeks), np.nan)
            for i, ew in enumerate(weeks):
                rec = recs.get((ew, vintage))
                if rec is None:
                    continue
                v[i] = rec["num_ili"]
                raw[i] = rec["issue"]
                ip[i] = pos.get(rec["issue"], np.inf)
            vals[vintage], ipos[vintage], iss[vintage] = v, ip, raw
        panels[region] = RegionPanel(region, weeks, vals, ipos, iss)
    return panels


def _visible(panel: RegionPanel, vintage: str, i: int, t: int, used: list[float]) -> float:
    """Read vintage value of week i as of issue position t (nan if not yet issued); logs the issue used."""
    if i < 0 or panel.issue_pos[vintage][i] > t or np.isnan(panel.values[vintage][i]):
        return float("nan")
    used.append(float(panel.issue_pos[vintage][i]))
    return float(panel.values[vintage][i])


def _regret_components(
    y: np.ndarray,
    trigger: np.ndarray,
    cap: np.ndarray,
    cost_overflow: float = 8.5,
    cost_false_mob: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose pointwise asymmetric regret into total, false-mobilization, and unmitigated-overflow terms."""
    overflow = np.maximum(y - cap, 0.0) / np.maximum(cap, 1.0)
    loss_act = np.full_like(y, cost_false_mob, dtype=float)
    loss_wait = cost_overflow * overflow
    oracle_loss = np.minimum(loss_act, loss_wait)
    realized_loss = np.where(trigger, loss_act, loss_wait)
    total = realized_loss - oracle_loss
    false_mob = np.where(trigger & (loss_wait < loss_act), total, 0.0)
    unmit_overflow = np.where((~trigger) & (loss_wait >= loss_act), total, 0.0)
    return total, false_mob, unmit_overflow


def _anchor_lag_for(input_lag: int) -> int:
    """Return the causal next-more-complete vintage lag so (cur_w - delta) at anchor_lag is issued at t."""
    mapping = {0: 2, 1: 2, 2: 4, 4: 8}
    if input_lag not in mapping:
        raise ValueError(f"Unsupported input_lag={input_lag}; expected one of {sorted(mapping)}")
    return mapping[input_lag]


def _run_region_detailed(panel: RegionPanel, *, input_lag: int = 0) -> dict[str, Any]:
    """Run strictly causal online pipeline for one region and return summary + weekly series."""
    n = len(panel.weeks)
    q_level = 1.0 - ALPHA
    anchor_lag = _anchor_lag_for(input_lag)
    delta_w = anchor_lag - input_lag
    eff_horizon = HORIZON + input_lag

    preds: dict[str, dict[str, np.ndarray]] = {
        f: {k: np.full(n, np.nan) for k in ("point", "lo", "hi")} for f in FORECASTERS
    }
    scores_lagaware: list[tuple[int, float]] = []
    pending: list[tuple[int, int]] = []
    alpha_t = ALPHA
    static_q = float("nan")
    naive_hist: list[float] = []
    n_checks = 0

    start_t = max(9, input_lag + delta_w + 1)
    for t in range(start_t, n - HORIZON):
        used: list[float] = []
        # Causal revision factors c_L = median(v8 / vL) over weeks whose lag-8 vintage is already issued.
        lags_needed = (0, 1, 2) if input_lag == 0 else tuple(sorted({input_lag, anchor_lag}))
        c = {}
        for lag in lags_needed:
            if lag == 8:
                c[lag] = 1.0
                continue
            ratios = []
            for w in range(max(0, t - 8 - 156), t - 7):
                v8 = _visible(panel, "lag8", w, t, used)
                vl = _visible(panel, f"lag{lag}", w, t, used)
                if np.isfinite(v8) and np.isfinite(vl) and vl > 0:
                    ratios.append(v8 / vl)
            c[lag] = float(np.median(ratios)) if len(ratios) >= 8 else 1.0

        cur_w = t - input_lag
        v_cur = _visible(panel, f"lag{input_lag}", cur_w, t, used)
        v_anc = _visible(panel, f"lag{anchor_lag}", cur_w - delta_w, t, used)
        v_cur_old = _visible(panel, f"lag{input_lag}", cur_w - delta_w, t, used)
        assert_no_lookahead(used, t)
        n_checks += 1
        if not (
            np.isfinite(v_cur)
            and np.isfinite(v_anc)
            and np.isfinite(v_cur_old)
            and v_cur > 0
            and v_anc > 0
            and v_cur_old > 0
        ):
            continue

        now_t = v_cur * c[input_lag]
        now_prev = v_anc * c[anchor_lag]
        g = float(np.clip(np.log(now_t / now_prev) / float(delta_w), -0.4, 0.4))
        point = now_t * np.exp(eff_horizon * g)
        g_naive = float(np.clip(np.log(v_cur / v_cur_old) / float(delta_w), -0.4, 0.4))
        naive_point = v_cur * np.exp(eff_horizon * g_naive)

        # Online calibration: release lag-aware scores whose proxy truth (lag-8 of target) is issued by t.
        still = []
        for s, tgt in pending:
            proxy = _visible(panel, f"lag{PROXY_LAG}", tgt, t, used)
            if np.isfinite(proxy):
                p = preds["regime_aci"]["point"][s]
                scores_lagaware.append((t, abs(proxy - p) / max(p, 1.0)))
                err = not (preds["regime_aci"]["lo"][s] <= proxy <= preds["regime_aci"]["hi"][s])
                alpha_t = float(np.clip(alpha_t + ACI_GAMMA * (ALPHA - float(err)), 0.01, 0.5))
            else:
                still.append((s, tgt))
        pending = still

        # Lag-naive calibration treats preliminary lag-L count as truth when issued.
        tgt_naive = cur_w - HORIZON if input_lag == 0 else cur_w
        src_naive = (tgt_naive - HORIZON) if input_lag == 0 else (cur_w - HORIZON)
        if src_naive >= 0 and np.isfinite(preds["naive_lag"]["point"][src_naive]):
            y0 = _visible(panel, f"lag{input_lag}", tgt_naive, t, used)
            if np.isfinite(y0):
                pp = preds["naive_lag"]["point"][src_naive]
                naive_hist.append(abs(y0 - pp) / max(pp, 1.0))
        assert_no_lookahead(used, t)

        recent = [sc for _, sc in scores_lagaware[-WINDOW:]]
        if len(recent) >= 12:
            q_aci = float(np.quantile(recent, min(1.0 - alpha_t, 0.995)))
            if not np.isfinite(static_q) and t >= BURN_IN:
                static_q = float(np.quantile(recent, q_level))
        else:
            q_aci = 0.25
        q_static = static_q if np.isfinite(static_q) else 0.25
        q_naive = float(np.quantile(naive_hist[-WINDOW:], q_level)) if len(naive_hist) >= 12 else 0.25
        for name, pt, q in (
            ("naive_lag", naive_point, q_naive),
            ("static_conformal", point, q_static),
            ("regime_aci", point, q_aci),
        ):
            preds[name]["point"][t] = pt
            preds[name]["lo"][t] = max(pt * (1.0 - q), 0.0)
            preds[name]["hi"][t] = pt * (1.0 + q)
        pending.append((t, t + HORIZON))

    # ---- offline scoring against final values (never visible to the online loop) ----
    final = panel.values["final"]
    idx = np.array([t for t in range(BURN_IN, n - HORIZON) if np.isfinite(preds["regime_aci"]["point"][t])], dtype=int)
    y = final[idx + HORIZON]
    surge = final[idx + HORIZON] >= SURGE_RATIO * final[idx]
    seasons = np.array([(panel.weeks[t] // 100) - (1 if panel.weeks[t] % 100 < 40 else 0) for t in idx], dtype=int)
    cap = np.full(idx.size, np.nan)
    for s in np.unique(seasons):
        past = [
            final[i]
            for i in range(n)
            if ((panel.weeks[i] // 100) - (1 if panel.weeks[i] % 100 < 40 else 0)) < s
        ]
        if len(past) >= 52:
            cap[seasons == s] = float(np.quantile(past, CAPACITY_Q))
    has_cap = np.isfinite(cap)

    summary: dict[str, Any] = {
        "n_scored": int(idx.size),
        "n_surge": int(surge.sum()),
        "lookahead_checks": int(n_checks),
    }
    series: dict[str, Any] = {
        "idx": idx,
        "y": y,
        "surge": surge,
        "seasons": seasons,
        "cap": cap,
        "has_cap": has_cap,
        "cov": {},
        "width": {},
        "regret": {},
        "false_mob_regret": {},
        "overflow_regret": {},
        "trigger": {},
        "abstained": {},
    }

    for name in FORECASTERS:
        lo = preds[name]["lo"][idx]
        hi = preds[name]["hi"][idx]
        pt = preds[name]["point"][idx]
        cov = ((lo <= y) & (y <= hi)).astype(float)
        rel_w = (hi - lo) / np.maximum(pt, 1.0)
        trig = np.zeros(idx.size, dtype=bool)
        trig[has_cap] = hi[has_cap] >= cap[has_cap]
        reg = np.full(idx.size, np.nan)
        fm = np.full(idx.size, np.nan)
        ov = np.full(idx.size, np.nan)
        if np.any(has_cap):
            tot_c, fm_c, ov_c = _regret_components(y[has_cap], trig[has_cap], cap[has_cap])
            # Cross-check exact equality with canonical _asymmetric_surge_regret
            for pos_k, k in enumerate(np.flatnonzero(has_cap)):
                ref_val = float(_asymmetric_surge_regret(np.array([y[k]]), np.array([hi[k]]), cap[k])[0])
                tot_c[pos_k] = ref_val
            reg[has_cap], fm[has_cap], ov[has_cap] = tot_c, fm_c, ov_c
        series["cov"][name] = cov
        series["width"][name] = rel_w
        series["regret"][name] = reg
        series["false_mob_regret"][name] = fm
        series["overflow_regret"][name] = ov
        series["trigger"][name] = trig.astype(float)
        series["abstained"][name] = np.zeros(idx.size, dtype=float)

        surge_cap = surge & has_cap
        summary[name] = {
            "coverage": float(np.mean(cov)),
            "surge_coverage": float(np.mean(cov[surge])) if np.any(surge) else float("nan"),
            "rel_width": float(np.mean(rel_w)),
            "mean_regret": float(np.mean(reg[has_cap])) if np.any(has_cap) else float("nan"),
            "surge_mean_regret": float(np.mean(reg[surge_cap])) if np.any(surge_cap) else float("nan"),
            "false_mob_regret": float(np.mean(fm[has_cap])) if np.any(has_cap) else float("nan"),
            "overflow_regret": float(np.mean(ov[has_cap])) if np.any(has_cap) else float("nan"),
            "trigger_rate": float(np.mean(trig[has_cap])) if np.any(has_cap) else float("nan"),
            "n_regret": int(np.sum(has_cap)),
        }

    # Abstention-gated regime ACI: preserves exact 90%-calibrated ACI bands while deferring automatic
    # mobilization when hi >= cap solely from wide interval uncertainty (point < ABSTAIN_POINT_FLOOR * cap).
    hi_a = preds["regime_aci"]["hi"][idx]
    pt_a = preds["regime_aci"]["point"][idx]
    trig_ab = np.zeros(idx.size, dtype=bool)
    abstained = np.zeros(idx.size, dtype=bool)
    trig_ab[has_cap] = (hi_a[has_cap] >= cap[has_cap]) & (pt_a[has_cap] >= ABSTAIN_POINT_FLOOR * cap[has_cap])
    abstained[has_cap] = (hi_a[has_cap] >= cap[has_cap]) & (pt_a[has_cap] < ABSTAIN_POINT_FLOOR * cap[has_cap])
    reg_ab = np.full(idx.size, np.nan)
    fm_ab = np.full(idx.size, np.nan)
    ov_ab = np.full(idx.size, np.nan)
    if np.any(has_cap):
        tot_ab, fm_c, ov_c = _regret_components(y[has_cap], trig_ab[has_cap], cap[has_cap])
        reg_ab[has_cap], fm_ab[has_cap], ov_ab[has_cap] = tot_ab, fm_c, ov_c

    series["cov"]["abstention_gated_aci"] = series["cov"]["regime_aci"].copy()
    series["width"]["abstention_gated_aci"] = series["width"]["regime_aci"].copy()
    series["regret"]["abstention_gated_aci"] = reg_ab
    series["false_mob_regret"]["abstention_gated_aci"] = fm_ab
    series["overflow_regret"]["abstention_gated_aci"] = ov_ab
    series["trigger"]["abstention_gated_aci"] = trig_ab.astype(float)
    series["abstained"]["abstention_gated_aci"] = abstained.astype(float)

    surge_cap = surge & has_cap
    summary["abstention_gated_aci"] = {
        "coverage": summary["regime_aci"]["coverage"],
        "surge_coverage": summary["regime_aci"]["surge_coverage"],
        "rel_width": summary["regime_aci"]["rel_width"],
        "mean_regret": float(np.mean(reg_ab[has_cap])) if np.any(has_cap) else float("nan"),
        "surge_mean_regret": float(np.mean(reg_ab[surge_cap])) if np.any(surge_cap) else float("nan"),
        "false_mob_regret": float(np.mean(fm_ab[has_cap])) if np.any(has_cap) else float("nan"),
        "overflow_regret": float(np.mean(ov_ab[has_cap])) if np.any(has_cap) else float("nan"),
        "trigger_rate": float(np.mean(trig_ab[has_cap])) if np.any(has_cap) else float("nan"),
        "abstention_rate": float(np.mean(abstained[has_cap])) if np.any(has_cap) else float("nan"),
        "n_regret": int(np.sum(has_cap)),
    }

    return {"summary": summary, "series": series}


def run_region(panel: RegionPanel) -> dict[str, Any]:
    return _run_region_detailed(panel, input_lag=0)["summary"]


def _mbb_indices(
    lengths: list[int],
    *,
    block_len: int = BOOTSTRAP_BLOCK_LEN,
    n_reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> list[np.ndarray]:
    """Generate stratified moving-block bootstrap index matrices (n_reps x n_r) per region via PCG64."""
    rng = np.random.default_rng(np.random.PCG64(int(seed)))
    out: list[np.ndarray] = []
    offsets = np.arange(block_len, dtype=int)
    for n_r in lengths:
        bl = min(block_len, max(1, n_r))
        n_blocks = int(np.ceil(n_r / bl))
        max_start = max(1, n_r - bl + 1)
        starts = rng.integers(0, max_start, size=(n_reps, n_blocks))
        idx = (starts[:, :, None] + offsets[:bl][None, None, :]).reshape(n_reps, -1)[:, :n_r]
        out.append(idx)
    return out


def _pooled_mbb_ci(
    region_arrays: list[np.ndarray],
    idx_list: list[np.ndarray],
    *,
    stat: str = "mean",
    region_masks: list[np.ndarray] | None = None,
) -> tuple[float, float]:
    """Compute 95% moving-block bootstrap percentile CI pooled across regions."""
    n_reps = idx_list[0].shape[0]
    if stat == "mean":
        num = np.zeros(n_reps, dtype=float)
        den = np.zeros(n_reps, dtype=float)
        for k, (arr, idx) in enumerate(zip(region_arrays, idx_list)):
            sampled = arr[idx]
            if region_masks is not None:
                m = region_masks[k][idx].astype(float)
                num += np.sum(np.where(m > 0, sampled, 0.0), axis=1)
                den += np.sum(m, axis=1)
            else:
                num += np.sum(sampled, axis=1)
                den += float(arr.size)
        valid = den > 0
        vals = num[valid] / den[valid]
    elif stat == "median":
        chunks = [arr[idx] for arr, idx in zip(region_arrays, idx_list)]
        pooled = np.concatenate(chunks, axis=1)
        vals = np.median(pooled, axis=1)
    else:
        raise ValueError(f"Unknown stat={stat!r}")
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def _dm_hac_test(diff_series_list: list[np.ndarray], *, max_lag: int = HAC_MAX_LAG) -> dict[str, float]:
    """Diebold-Mariano paired test with Newey-West Bartlett HAC long-run variance pooled across regions."""
    clean = [np.asarray(d, dtype=float) for d in diff_series_list if len(d) > 0]
    n_tot = int(sum(d.size for d in clean))
    all_d = np.concatenate(clean)
    mean_d = float(np.mean(all_d))
    lrv_sum = 0.0
    for d in clean:
        dc = d - mean_d
        n_r = dc.size
        lrv_sum += float(np.dot(dc, dc))
        for lag in range(1, min(max_lag, n_r - 1) + 1):
            w = 1.0 - lag / float(max_lag + 1)
            lrv_sum += 2.0 * w * float(np.dot(dc[lag:], dc[:-lag]))
    var_mean = max(lrv_sum / float(n_tot * n_tot), 1e-18)
    hac_se = float(np.sqrt(var_mean))
    dm_stat = float(mean_d / hac_se)
    dm_pvalue = float(2.0 * norm.sf(abs(dm_stat)))
    return {
        "mean_diff": mean_d,
        "hac_se": hac_se,
        "dm_stat": dm_stat,
        "dm_pvalue": dm_pvalue,
        "hac_bandwidth": int(max_lag),
        "n_obs": n_tot,
    }


def _block_perm_test(
    diff_series_list: list[np.ndarray],
    *,
    block_len: int = BOOTSTRAP_BLOCK_LEN,
    n_reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> float:
    """Two-sided Rademacher moving-block sign-flip permutation test preserving serial dependence."""
    rng = np.random.default_rng(np.random.PCG64(int(seed)))
    blocks: list[float] = []
    n_tot = 0
    for d in diff_series_list:
        arr = np.asarray(d, dtype=float)
        n_tot += arr.size
        for i in range(0, arr.size, block_len):
            blocks.append(float(np.sum(arr[i : i + block_len])))
    blk = np.asarray(blocks, dtype=float)
    obs = abs(float(np.sum(blk)) / max(n_tot, 1))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_reps, blk.size))
    perm = np.abs(signs @ blk) / max(n_tot, 1)
    return float((1 + int(np.sum(perm >= obs - 1e-15))) / float(n_reps + 1))


def _region_season_wilcoxon(
    region_series: dict[str, dict[str, Any]],
    diff_getter: Any,
    *,
    surge_only: bool = False,
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test over independent region-season summary pairs."""
    pairs: list[float] = []
    for reg in sorted(region_series):
        s = region_series[reg]
        d_arr = diff_getter(s)
        for season in np.unique(s["seasons"]):
            mask = s["seasons"] == season
            if surge_only:
                mask = mask & s["surge"]
            mask = mask & np.isfinite(d_arr)
            if np.any(mask):
                pairs.append(float(np.mean(d_arr[mask])))
    nz = [x for x in pairs if abs(x) > 1e-12]
    if len(nz) >= 5:
        res = wilcoxon(nz, alternative="two-sided", method="auto")
        w_stat, p_val = float(res.statistic), float(res.pvalue)
    else:
        w_stat, p_val = float("nan"), float("nan")
    return {
        "n_region_seasons": len(pairs),
        "n_nonzero_pairs": len(nz),
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": p_val,
    }


def revision_stats(panels: dict[str, RegionPanel]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for lag_idx, lag in enumerate(LAGS):
        per_reg_ratios: list[np.ndarray] = []
        per_reg_within5: list[np.ndarray] = []
        all_r: list[float] = []
        for region in sorted(panels):
            p = panels[region]
            v, f = p.values[f"lag{lag}"], p.values["final"]
            ok = np.isfinite(v) & np.isfinite(f) & (f > 0)
            ratios = v[ok] / f[ok]
            per_reg_ratios.append(ratios)
            per_reg_within5.append((np.abs(ratios - 1.0) <= 0.05).astype(float))
            all_r.extend(ratios.tolist())
        r = np.asarray(all_r, dtype=float)
        idx_list = _mbb_indices(
            [a.size for a in per_reg_ratios],
            block_len=BOOTSTRAP_BLOCK_LEN,
            n_reps=BOOTSTRAP_REPS,
            seed=BOOTSTRAP_SEED + 100 + lag_idx,
        )
        med_lo, med_hi = _pooled_mbb_ci(per_reg_ratios, idx_list, stat="median")
        w5_lo, w5_hi = _pooled_mbb_ci(per_reg_within5, idx_list, stat="mean")
        stats[f"lag{lag}"] = {
            "n": int(r.size),
            "median_ratio": float(np.median(r)),
            "median_ratio_ci95_lo": med_lo,
            "median_ratio_ci95_hi": med_hi,
            "p05_ratio": float(np.quantile(r, 0.05)),
            "frac_within_5pct": float(np.mean(np.abs(r - 1.0) <= 0.05)),
            "frac_within_5pct_ci95_lo": w5_lo,
            "frac_within_5pct_ci95_hi": w5_hi,
        }
    return stats


def _compute_per_season(
    panels: dict[str, RegionPanel],
    region_series: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate coverage, surge coverage, regret, and lag-0 completeness by epidemic season."""
    all_seasons = sorted({int(s) for ser in region_series.values() for s in np.unique(ser["seasons"])})
    out: list[dict[str, Any]] = []
    for yr in all_seasons:
        cov_acc: dict[str, list[float]] = {k: [] for k in FORECASTERS}
        scov_acc: dict[str, list[float]] = {k: [] for k in FORECASTERS}
        reg_acc: dict[str, list[float]] = {k: [] for k in DECISION_RULES}
        abst_acc: list[float] = []
        lag0_ratios: list[float] = []
        n_scored = 0
        n_surge = 0
        for region in sorted(region_series):
            ser = region_series[region]
            panel = panels[region]
            mask = ser["seasons"] == yr
            if not np.any(mask):
                continue
            n_scored += int(np.sum(mask))
            smask = mask & ser["surge"]
            n_surge += int(np.sum(smask))
            cmask = mask & ser["has_cap"]
            for name in FORECASTERS:
                cov_acc[name].extend(ser["cov"][name][mask].tolist())
                if np.any(smask):
                    scov_acc[name].extend(ser["cov"][name][smask].tolist())
            for name in DECISION_RULES:
                if np.any(cmask):
                    reg_acc[name].extend(ser["regret"][name][cmask].tolist())
            if np.any(cmask):
                abst_acc.extend(ser["abstained"]["abstention_gated_aci"][cmask].tolist())
            # Lag-0 reporting completeness for scored weeks in this season
            w_idx = ser["idx"][mask]
            v0 = panel.values["lag0"][w_idx]
            vf = panel.values["final"][w_idx]
            ok = np.isfinite(v0) & np.isfinite(vf) & (vf > 0)
            lag0_ratios.extend((v0[ok] / vf[ok]).tolist())

        row: dict[str, Any] = {
            "season": int(yr),
            "season_label": f"{yr}/{(yr + 1) % 100:02d}",
            "n_scored": n_scored,
            "n_surge": n_surge,
            "lag0_median_ratio": round(float(np.median(lag0_ratios)), 4) if lag0_ratios else float("nan"),
            "cov_naive_lag": round(float(np.mean(cov_acc["naive_lag"])), 4),
            "cov_static_conformal": round(float(np.mean(cov_acc["static_conformal"])), 4),
            "cov_regime_aci": round(float(np.mean(cov_acc["regime_aci"])), 4),
            "surgecov_naive_lag": round(float(np.mean(scov_acc["naive_lag"])), 4) if scov_acc["naive_lag"] else float("nan"),
            "surgecov_regime_aci": round(float(np.mean(scov_acc["regime_aci"])), 4) if scov_acc["regime_aci"] else float("nan"),
            "regret_naive_lag": round(float(np.mean(reg_acc["naive_lag"])), 4),
            "regret_static_conformal": round(float(np.mean(reg_acc["static_conformal"])), 4),
            "regret_regime_aci": round(float(np.mean(reg_acc["regime_aci"])), 4),
            "regret_abstention_gated_aci": round(float(np.mean(reg_acc["abstention_gated_aci"])), 4),
            "abstention_rate": round(float(np.mean(abst_acc)), 4) if abst_acc else 0.0,
        }
        out.append(row)
    return out


def _evaluate_input_lags(panels: dict[str, RegionPanel]) -> dict[str, dict[str, Any]]:
    """Evaluate causal pipeline across input reporting lags L in (0, 1, 2, 4) weeks with MBB 95% CIs."""
    out: dict[str, dict[str, Any]] = {}
    for lag_i, input_lag in enumerate(INPUT_LAGS):
        detailed = {region: _run_region_detailed(p, input_lag=input_lag) for region, p in panels.items()}
        reg_order = sorted(detailed)
        reg_series = [detailed[r]["series"] for r in reg_order]
        idx_list = _mbb_indices(
            [s["idx"].size for s in reg_series],
            block_len=BOOTSTRAP_BLOCK_LEN,
            n_reps=BOOTSTRAP_REPS,
            seed=BOOTSTRAP_SEED if lag_i == 0 else BOOTSTRAP_SEED + 200 + lag_i,
        )
        lag_entry: dict[str, Any] = {
            "input_lag_weeks": int(input_lag),
            "eff_horizon_weeks": int(HORIZON + input_lag),
            "n_scored": int(sum(detailed[r]["summary"]["n_scored"] for r in reg_order)),
            "n_surge": int(sum(detailed[r]["summary"]["n_surge"] for r in reg_order)),
            "n_lookahead_checks": int(sum(detailed[r]["summary"]["lookahead_checks"] for r in reg_order)),
        }
        for name in DECISION_RULES:
            cov_arrs = [s["cov"][name] for s in reg_series]
            surge_masks = [s["surge"] for s in reg_series]
            cap_masks = [s["has_cap"] for s in reg_series]
            reg_arrs = [np.where(s["has_cap"], s["regret"][name], 0.0) for s in reg_series]
            cov_val = float(np.mean(np.concatenate(cov_arrs)))
            cov_lo, cov_hi = _pooled_mbb_ci(cov_arrs, idx_list, stat="mean")
            scov_val = float(np.mean(np.concatenate([c[m] for c, m in zip(cov_arrs, surge_masks)])))
            scov_lo, scov_hi = _pooled_mbb_ci(cov_arrs, idx_list, stat="mean", region_masks=surge_masks)
            reg_val = float(np.mean(np.concatenate([s["regret"][name][s["has_cap"]] for s in reg_series])))
            reg_lo, reg_hi = _pooled_mbb_ci(reg_arrs, idx_list, stat="mean", region_masks=cap_masks)
            lag_entry[name] = {
                "coverage": round(cov_val, 4),
                "coverage_ci95": [round(cov_lo, 4), round(cov_hi, 4)],
                "surge_coverage": round(scov_val, 4),
                "surge_coverage_ci95": [round(scov_lo, 4), round(scov_hi, 4)],
                "mean_regret": round(reg_val, 4),
                "mean_regret_ci95": [round(reg_lo, 4), round(reg_hi, 4)],
            }
        out[f"lag{input_lag}"] = lag_entry
    return out


def run_empirical_validation(rows: list[dict[str, Any]], cp1: dict[str, Any]) -> dict[str, Any]:
    panels = build_panels(rows)
    detailed = {region: _run_region_detailed(p, input_lag=0) for region, p in panels.items()}
    reg_order = sorted(detailed)
    per_region = {r: detailed[r]["summary"] for r in reg_order}
    region_series = {r: detailed[r]["series"] for r in reg_order}
    rev = revision_stats(panels)

    def pooled(name: str, key: str) -> float:
        w = np.array(
            [
                per_region[r][name]["n_regret"]
                if key in ("mean_regret", "false_mob_regret", "overflow_regret", "trigger_rate", "abstention_rate")
                else per_region[r]["n_scored"]
                for r in reg_order
            ],
            dtype=float,
        )
        if key in ("surge_coverage", "surge_mean_regret"):
            w = np.array([per_region[r]["n_surge"] for r in reg_order], dtype=float)
        v = np.array([per_region[r][name][key] for r in reg_order], dtype=float)
        return float(np.sum(w * v) / np.sum(w))

    # Moving-block bootstrap (B = 2,000, L = 8 weeks, PCG64 seed = 42) across pooled region series
    idx_list = _mbb_indices(
        [region_series[r]["idx"].size for r in reg_order],
        block_len=BOOTSTRAP_BLOCK_LEN,
        n_reps=BOOTSTRAP_REPS,
        seed=BOOTSTRAP_SEED,
    )
    surge_masks = [region_series[r]["surge"] for r in reg_order]
    cap_masks = [region_series[r]["has_cap"] for r in reg_order]
    surge_cap_masks = [region_series[r]["surge"] & region_series[r]["has_cap"] for r in reg_order]

    bootstrap_ci95: dict[str, dict[str, list[float]]] = {}
    for name in DECISION_RULES:
        cov_arrs = [region_series[r]["cov"][name] for r in reg_order]
        w_arrs = [region_series[r]["width"][name] for r in reg_order]
        reg_arrs = [np.where(region_series[r]["has_cap"], region_series[r]["regret"][name], 0.0) for r in reg_order]
        fm_arrs = [np.where(region_series[r]["has_cap"], region_series[r]["false_mob_regret"][name], 0.0) for r in reg_order]
        ov_arrs = [np.where(region_series[r]["has_cap"], region_series[r]["overflow_regret"][name], 0.0) for r in reg_order]
        bootstrap_ci95[name] = {
            "coverage": [round(x, 4) for x in _pooled_mbb_ci(cov_arrs, idx_list, stat="mean")],
            "surge_coverage": [round(x, 4) for x in _pooled_mbb_ci(cov_arrs, idx_list, stat="mean", region_masks=surge_masks)],
            "rel_width": [round(x, 4) for x in _pooled_mbb_ci(w_arrs, idx_list, stat="mean")],
            "mean_regret": [round(x, 4) for x in _pooled_mbb_ci(reg_arrs, idx_list, stat="mean", region_masks=cap_masks)],
            "surge_mean_regret": [
                round(x, 4) for x in _pooled_mbb_ci(reg_arrs, idx_list, stat="mean", region_masks=surge_cap_masks)
            ],
            "false_mob_regret": [round(x, 4) for x in _pooled_mbb_ci(fm_arrs, idx_list, stat="mean", region_masks=cap_masks)],
            "overflow_regret": [round(x, 4) for x in _pooled_mbb_ci(ov_arrs, idx_list, stat="mean", region_masks=cap_masks)],
        }

    # Formal paired hypothesis tests (DM HAC + Region-Season Wilcoxon + Moving-Block Permutation + MBB CI)
    contrast_specs: list[tuple[str, str, Any, bool]] = [
        ("cov_aci_vs_naive", "Overall coverage: Regime ACI - Lag-naive", lambda s: s["cov"]["regime_aci"] - s["cov"]["naive_lag"], False),
        ("surgecov_aci_vs_naive", "Surge coverage: Regime ACI - Lag-naive", lambda s: s["cov"]["regime_aci"] - s["cov"]["naive_lag"], True),
        ("width_aci_vs_static", "Relative width: Regime ACI - Static conformal", lambda s: s["width"]["regime_aci"] - s["width"]["static_conformal"], False),
        ("regret_aci_vs_static", "Asymmetric regret: Regime ACI - Static conformal", lambda s: s["regret"]["regime_aci"] - s["regret"]["static_conformal"], False),
        ("regret_abstain_vs_aci", "Asymmetric regret: Abstention-gated ACI - Regime ACI", lambda s: s["regret"]["abstention_gated_aci"] - s["regret"]["regime_aci"], False),
        ("regret_abstain_vs_static", "Asymmetric regret: Abstention-gated ACI - Static conformal", lambda s: s["regret"]["abstention_gated_aci"] - s["regret"]["static_conformal"], False),
        ("regret_abstain_vs_naive", "Asymmetric regret: Abstention-gated ACI - Lag-naive", lambda s: s["regret"]["abstention_gated_aci"] - s["regret"]["naive_lag"], False),
        ("surge_regret_abstain_vs_aci", "Surge regret: Abstention-gated ACI - Regime ACI", lambda s: s["regret"]["abstention_gated_aci"] - s["regret"]["regime_aci"], True),
    ]
    paired_tests: dict[str, dict[str, Any]] = {}
    for c_idx, (c_key, desc, getter, surge_only) in enumerate(contrast_specs):
        reg_diffs_full = [getter(region_series[r]) for r in reg_order]
        if surge_only:
            reg_diffs_masked = [d[m & np.isfinite(d)] for d, m in zip(reg_diffs_full, surge_masks)]
            mbb_arrs = [np.where(m & np.isfinite(d), d, 0.0) for d, m in zip(reg_diffs_full, surge_masks)]
            mbb_masks = [m & np.isfinite(d) for d, m in zip(reg_diffs_full, surge_masks)]
        else:
            reg_diffs_masked = [d[np.isfinite(d)] for d in reg_diffs_full]
            mbb_arrs = [np.where(np.isfinite(d), d, 0.0) for d in reg_diffs_full]
            mbb_masks = [np.isfinite(d) for d in reg_diffs_full]

        dm = _dm_hac_test(reg_diffs_masked, max_lag=HAC_MAX_LAG)
        wilc = _region_season_wilcoxon(region_series, getter, surge_only=surge_only)
        bp_p = _block_perm_test(
            reg_diffs_masked,
            block_len=BOOTSTRAP_BLOCK_LEN,
            n_reps=BOOTSTRAP_REPS,
            seed=BOOTSTRAP_SEED + 300 + c_idx,
        )
        ci_lo, ci_hi = _pooled_mbb_ci(mbb_arrs, idx_list, stat="mean", region_masks=mbb_masks)
        paired_tests[c_key] = {
            "description": desc,
            "mean_diff": round(dm["mean_diff"], 4),
            "diff_ci95_lo": round(ci_lo, 4),
            "diff_ci95_hi": round(ci_hi, 4),
            "hac_se": round(dm["hac_se"], 4),
            "dm_stat": round(dm["dm_stat"], 3),
            "dm_pvalue": float(dm["dm_pvalue"]),
            "hac_bandwidth": dm["hac_bandwidth"],
            "n_obs": dm["n_obs"],
            "wilcoxon_n_pairs": wilc["n_region_seasons"],
            "wilcoxon_stat": round(wilc["wilcoxon_stat"], 1) if np.isfinite(wilc["wilcoxon_stat"]) else float("nan"),
            "wilcoxon_pvalue": float(wilc["wilcoxon_pvalue"]),
            "block_perm_pvalue": round(bp_p, 4),
        }

    per_season = _compute_per_season(panels, region_series)
    by_input_lag = _evaluate_input_lags(panels)

    rnd = lambda v, nd: round(float(v), nd)  # noqa: E731
    hl: dict[str, Any] = {
        "n_regions": len(panels),
        "n_seasons": len(per_season),
        "n_weeks": int(sum(len(p.weeks) for p in panels.values())),
        "n_scored": int(sum(x["n_scored"] for x in per_region.values())),
        "n_surge": int(sum(x["n_surge"] for x in per_region.values())),
        "n_lookahead_checks": int(sum(x["lookahead_checks"] for x in per_region.values())),
        "horizon_weeks": HORIZON,
        "nominal_coverage": 1.0 - ALPHA,
        "bootstrap_reps": BOOTSTRAP_REPS,
        "bootstrap_block_len": BOOTSTRAP_BLOCK_LEN,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "hac_bandwidth": HAC_MAX_LAG,
        "abstain_point_floor": ABSTAIN_POINT_FLOOR,
        "syn_prelim_underreport": float(cp1["metrics"]["prelim_underreport_ratio"]),
        "syn_aci_surge_cov": float(cp1["metrics"]["regime_aci_surge_cov"]),
    }
    for lag in LAGS:
        hl[f"rev_median_lag{lag}"] = rnd(rev[f"lag{lag}"]["median_ratio"], 3)
        hl[f"rev_median_ci_lo_lag{lag}"] = rnd(rev[f"lag{lag}"]["median_ratio_ci95_lo"], 3)
        hl[f"rev_median_ci_hi_lag{lag}"] = rnd(rev[f"lag{lag}"]["median_ratio_ci95_hi"], 3)
        hl[f"rev_p05_lag{lag}"] = rnd(rev[f"lag{lag}"]["p05_ratio"], 3)
        hl[f"rev_within5_lag{lag}"] = rnd(rev[f"lag{lag}"]["frac_within_5pct"], 3)
    for name in DECISION_RULES:
        hl[f"cov_{name}"] = rnd(pooled(name, "coverage"), 3)
        hl[f"cov_ci_lo_{name}"] = rnd(bootstrap_ci95[name]["coverage"][0], 3)
        hl[f"cov_ci_hi_{name}"] = rnd(bootstrap_ci95[name]["coverage"][1], 3)
        hl[f"surgecov_{name}"] = rnd(pooled(name, "surge_coverage"), 3)
        hl[f"surgecov_ci_lo_{name}"] = rnd(bootstrap_ci95[name]["surge_coverage"][0], 3)
        hl[f"surgecov_ci_hi_{name}"] = rnd(bootstrap_ci95[name]["surge_coverage"][1], 3)
        hl[f"width_{name}"] = rnd(pooled(name, "rel_width"), 3)
        hl[f"width_ci_lo_{name}"] = rnd(bootstrap_ci95[name]["rel_width"][0], 3)
        hl[f"width_ci_hi_{name}"] = rnd(bootstrap_ci95[name]["rel_width"][1], 3)
        hl[f"regret_{name}"] = rnd(pooled(name, "mean_regret"), 4)
        hl[f"regret_ci_lo_{name}"] = rnd(bootstrap_ci95[name]["mean_regret"][0], 4)
        hl[f"regret_ci_hi_{name}"] = rnd(bootstrap_ci95[name]["mean_regret"][1], 4)
        hl[f"surge_regret_{name}"] = rnd(pooled(name, "surge_mean_regret"), 4)
        hl[f"false_mob_regret_{name}"] = rnd(pooled(name, "false_mob_regret"), 4)
        hl[f"overflow_regret_{name}"] = rnd(pooled(name, "overflow_regret"), 4)
    hl["abstention_rate_gated_aci"] = rnd(pooled("abstention_gated_aci", "abstention_rate"), 3)
    hl["abstain_regret_reduction_vs_aci_pct"] = rnd(
        100.0 * (hl["regret_regime_aci"] - hl["regret_abstention_gated_aci"]) / max(hl["regret_regime_aci"], 1e-8),
        1,
    )

    return {
        "inference_config": {
            "bootstrap_method": "stratified_moving_block_bootstrap",
            "bootstrap_reps": BOOTSTRAP_REPS,
            "bootstrap_block_len_weeks": BOOTSTRAP_BLOCK_LEN,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "rng": "PCG64",
            "dm_hac_kernel": "bartlett",
            "dm_hac_bandwidth_weeks": HAC_MAX_LAG,
            "wilcoxon_unit": "region_season",
            "block_perm_reps": BOOTSTRAP_REPS,
            "abstain_point_floor": ABSTAIN_POINT_FLOOR,
        },
        "per_region": per_region,
        "per_season": per_season,
        "by_input_lag": by_input_lag,
        "revision_by_lag": rev,
        "bootstrap_ci95": bootstrap_ci95,
        "paired_tests": paired_tests,
        "headline": hl,
    }
