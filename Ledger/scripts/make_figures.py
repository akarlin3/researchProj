#!/usr/bin/env python3
"""Generate summary SVG figures for Project Ledger directly from ledger_metrics.json.

Produces four deterministic, publication-ready vector figures in ``Ledger/figures/``:
1. ``fig1_regime_error_coverage.svg``: Regime-stratified point error (MAE & RMSE)
   and empirical interval coverage vs. nominal level for market vs. survey expectations.
2. ``fig2_horizon_threshold_calibration.svg``: Threshold probability calibration
   (Brier score, ECE, and log loss) and interval coverage across 1Y, 3Y, 5Y, and 10Y horizons.
3. ``fig3_transition_stress_and_calibration.svg``: Regime-transition vs. steady stress
   and causal regime-aware recalibration comparison.
4. ``fig4_oos_baseline_comparison.svg``: Strictly out-of-sample 3-way baseline comparison.

Uses only the Python standard library so figure generation is 100% reproducible
without external plotting dependencies.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

LEDGER_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METRICS = LEDGER_ROOT / "results" / "ledger_metrics.json"
DEFAULT_FIGURES_DIR = LEDGER_ROOT / "figures"

# Clean, colorblind-safe Okabe-Ito inspired palette
COLOR_MARKET = "#1f5a8a"
COLOR_SURVEY = "#d96b27"
COLOR_THRESHOLD = "#2b7a5f"
COLOR_ECE = "#7a4d9f"
COLOR_LOGLOSS = "#c0392b"
COLOR_NOMINAL = "#334155"
COLOR_GRID = "#e2e8f0"
COLOR_AXIS = "#475569"
COLOR_TEXT = "#0f172a"
COLOR_MUTED = "#475569"


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _svg_header(width: int, height: int, title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; }",
        f"  .title {{ font-size: 16px; font-weight: 700; fill: {COLOR_TEXT}; }}",
        f"  .subtitle {{ font-size: 11.5px; fill: {COLOR_MUTED}; }}",
        f"  .panel-title {{ font-size: 13px; font-weight: 600; fill: {COLOR_TEXT}; }}",
        f"  .axis-label {{ font-size: 11px; fill: {COLOR_MUTED}; }}",
        f"  .tick {{ font-size: 10px; fill: {COLOR_MUTED}; }}",
        f"  .val {{ font-size: 9.5px; font-weight: 600; fill: {COLOR_TEXT}; }}",
        f"  .legend {{ font-size: 10.5px; fill: {COLOR_TEXT}; }}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]


def _draw_grouped_bar_panel(
    lines: List[str],
    x0: float,
    y0: float,
    w: float,
    h: float,
    panel_title: str,
    y_label: str,
    categories: Sequence[str],
    category_sublabels: Sequence[str],
    series: Sequence[Tuple[str, str, Sequence[Optional[float]]]],
    y_max: float,
    y_ticks: Sequence[float],
    ref_line: Optional[Tuple[float, str]] = None,
    val_fmt: str = "{:.2f}",
    markers: Optional[Sequence[Tuple[str, str, Sequence[Optional[float]]]]] = None,
) -> None:
    """Render a clean grouped bar panel with optional reference line and overlay markers."""
    lines.append(
        f'<text x="{x0:.1f}" y="{y0 - 14:.1f}" class="panel-title">{_esc(panel_title)}</text>'
    )
    # Y-axis label (rotated)
    lines.append(
        f'<text x="{x0 - 40:.1f}" y="{y0 + h / 2:.1f}" class="axis-label" '
        f'text-anchor="middle" transform="rotate(-90 {x0 - 40:.1f} {y0 + h / 2:.1f})">'
        f"{_esc(y_label)}</text>"
    )

    # Horizontal gridlines and y-ticks
    for tick in y_ticks:
        ty = y0 + h - (tick / y_max) * h
        lines.append(
            f'<line x1="{x0:.1f}" y1="{ty:.1f}" x2="{x0 + w:.1f}" y2="{ty:.1f}" '
            f'stroke="{COLOR_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{x0 - 7:.1f}" y="{ty + 3.5:.1f}" class="tick" text-anchor="end">'
            f"{val_fmt.format(tick)}</text>"
        )

    # Axes
    lines.append(
        f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y0 + h:.1f}" '
        f'stroke="{COLOR_AXIS}" stroke-width="1.2"/>'
    )
    lines.append(
        f'<line x1="{x0:.1f}" y1="{y0 + h:.1f}" x2="{x0 + w:.1f}" y2="{y0 + h:.1f}" '
        f'stroke="{COLOR_AXIS}" stroke-width="1.2"/>'
    )

    n_cats = max(len(categories), 1)
    n_ser = max(len(series), 1)
    group_w = w / n_cats
    bar_area = group_w * 0.68
    bar_w = bar_area / n_ser

    for ci, cat in enumerate(categories):
        gx = x0 + ci * group_w + (group_w - bar_area) / 2.0
        cx = x0 + (ci + 0.5) * group_w

        for si, (_, color, values) in enumerate(series):
            val = values[ci]
            if val is None:
                continue
            bx = gx + si * bar_w
            bh = max(0.0, min(val, y_max) / y_max * h)
            by = y0 + h - bh
            lines.append(
                f'<rect x="{bx + 1.5:.1f}" y="{by:.1f}" width="{max(bar_w - 3.0, 2.0):.1f}" '
                f'height="{bh:.1f}" fill="{color}" rx="2"/>'
            )
            lines.append(
                f'<text x="{bx + bar_w / 2.0:.1f}" y="{max(by - 4.0, y0 + 10.0):.1f}" '
                f'class="val" text-anchor="middle">{val_fmt.format(val)}</text>'
            )

        if markers:
            for si, (_, color, mvals) in enumerate(markers):
                mval = mvals[ci]
                if mval is None:
                    continue
                mx = gx + si * bar_w + bar_w / 2.0
                my = y0 + h - min(mval, y_max) / y_max * h
                lines.append(
                    f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="4.0" '
                    f'fill="#ffffff" stroke="{color}" stroke-width="2"/>'
                )

        # Category label + sublabel (e.g., sample count)
        lines.append(
            f'<text x="{cx:.1f}" y="{y0 + h + 16:.1f}" class="tick" text-anchor="middle">'
            f"{_esc(cat)}</text>"
        )
        if ci < len(category_sublabels) and category_sublabels[ci]:
            lines.append(
                f'<text x="{cx:.1f}" y="{y0 + h + 29:.1f}" class="tick" text-anchor="middle" '
                f'fill="{COLOR_MUTED}">{_esc(category_sublabels[ci])}</text>'
            )

    if ref_line is not None:
        rval, rlabel = ref_line
        ry = y0 + h - (rval / y_max) * h
        lines.append(
            f'<line x1="{x0:.1f}" y1="{ry:.1f}" x2="{x0 + w:.1f}" y2="{ry:.1f}" '
            f'stroke="{COLOR_NOMINAL}" stroke-width="1.4" stroke-dasharray="5,4"/>'
        )
        lines.append(
            f'<text x="{x0 + w - 4:.1f}" y="{ry - 5:.1f}" class="tick" text-anchor="end" '
            f'font-weight="600" fill="{COLOR_NOMINAL}">{_esc(rlabel)}</text>'
        )


def _draw_legend(
    lines: List[str],
    x_start: float,
    y: float,
    items: Sequence[Tuple[str, str, str]],
) -> None:
    """Draw a horizontal legend; item kind is 'rect' or 'circle'."""
    cursor = x_start
    for label, color, kind in items:
        if kind == "circle":
            lines.append(
                f'<circle cx="{cursor + 5:.1f}" cy="{y - 3.5:.1f}" r="4" '
                f'fill="#ffffff" stroke="{color}" stroke-width="2"/>'
            )
        else:
            lines.append(
                f'<rect x="{cursor:.1f}" y="{y - 8.5:.1f}" width="11" height="9" '
                f'fill="{color}" rx="1.5"/>'
            )
        lines.append(
            f'<text x="{cursor + 16:.1f}" y="{y:.1f}" class="legend">{_esc(label)}</text>'
        )
        cursor += 24 + len(label) * 6.4


def render_fig1_regime_error_coverage(payload: Mapping[str, object]) -> str:
    """Render Figure 1: Regime-stratified point error (MAE/RMSE) & interval coverage."""
    metrics = payload["metrics"]
    cross = metrics["cross_slice_comparisons"]
    by_reg = metrics["by_origin_regime"]
    m_reg = cross["slices"].get("market", {}).get("by_origin_regime", {})
    s_reg = cross["slices"].get("survey", {}).get("by_origin_regime", {})

    preferred_order = ["anchored_low", "disinflation", "policy_pivot", "surge"]
    regimes = [r for r in preferred_order if r in by_reg] + [
        r for r in sorted(by_reg.keys()) if r not in preferred_order
    ]
    labels = [r.replace("_", " ") for r in regimes]
    sublabels = [f"n={by_reg[r]['count']}" for r in regimes]

    m_mae = [float(m_reg[r]["mae"]) if r in m_reg else None for r in regimes]
    s_mae = [float(s_reg[r]["mae"]) if r in s_reg else None for r in regimes]
    m_rmse = [float(m_reg[r]["rmse"]) if r in m_reg else None for r in regimes]
    s_rmse = [float(s_reg[r]["rmse"]) if r in s_reg else None for r in regimes]

    m_cov = [float(m_reg[r]["empirical_coverage"]) if r in m_reg else None for r in regimes]
    s_cov = [float(s_reg[r]["empirical_coverage"]) if r in s_reg else None for r in regimes]
    nominal = float(metrics["overall"]["nominal_level"])

    max_err_val = max(
        [v for v in m_mae + s_mae + m_rmse + s_rmse if v is not None] or [2.0]
    )
    y_max_err = max(2.0, float(int(max_err_val + 0.75) + 0.5))
    err_ticks = [round(y_max_err * i / 5.0, 2) for i in range(6)]

    width, height = 980, 420
    lines = _svg_header(
        width, height, "Project Ledger: Regime-Stratified Error and Interval Coverage"
    )
    lines.append(
        '<text x="32" y="30" class="title">'
        "Project Ledger: Regime-Stratified Forecast Error and Interval Coverage</text>"
    )
    lines.append(
        f'<text x="32" y="48" class="subtitle">'
        f"Source={_esc(str(payload.get('data_source', 'fixture')))} | "
        f"Seed={_esc(str(payload.get('seed', '')))} | "
        f"N={metrics['overall']['count']} aligned observations</text>"
    )

    _draw_legend(
        lines,
        32,
        72,
        [
            ("Market MAE / Coverage", COLOR_MARKET, "rect"),
            ("Survey MAE / Coverage", COLOR_SURVEY, "rect"),
            ("RMSE (circle marker)", COLOR_AXIS, "circle"),
        ],
    )

    _draw_grouped_bar_panel(
        lines=lines,
        x0=72,
        y0=112,
        w=390,
        h=240,
        panel_title="A. Point Error by Regime (MAE bars, RMSE circles)",
        y_label="Error (pp)",
        categories=labels,
        category_sublabels=sublabels,
        series=[
            ("Market", COLOR_MARKET, m_mae),
            ("Survey", COLOR_SURVEY, s_mae),
        ],
        y_max=y_max_err,
        y_ticks=err_ticks,
        val_fmt="{:.2f}",
        markers=[
            ("Market RMSE", COLOR_MARKET, m_rmse),
            ("Survey RMSE", COLOR_SURVEY, s_rmse),
        ],
    )

    _draw_grouped_bar_panel(
        lines=lines,
        x0=548,
        y0=112,
        w=390,
        h=240,
        panel_title="B. Empirical Interval Coverage vs. Nominal Level",
        y_label="Coverage",
        categories=labels,
        category_sublabels=sublabels,
        series=[
            ("Market", COLOR_MARKET, m_cov),
            ("Survey", COLOR_SURVEY, s_cov),
        ],
        y_max=1.0,
        y_ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ref_line=(nominal, f"Nominal {int(round(nominal * 100))}%"),
        val_fmt="{:.2f}",
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_fig2_horizon_threshold_calibration(payload: Mapping[str, object]) -> str:
    """Render Figure 2: Horizon threshold Brier/ECE and Market vs. Survey coverage."""
    metrics = payload["metrics"]
    cross = metrics["cross_slice_comparisons"]
    by_hor = metrics["by_horizon"]
    thresh_hor = cross["slices"]["threshold"]["by_horizon"]
    m_hor = cross["slices"].get("market", {}).get("by_horizon", {})
    s_hor = cross["slices"].get("survey", {}).get("by_horizon", {})

    horizons = sorted(by_hor.keys(), key=lambda h: int(h.rstrip("Y")))
    sublabels = [f"n={by_hor[h]['count']}" for h in horizons]

    brier_vals = [float(thresh_hor[h]["brier_score"]) for h in horizons]
    ece_vals = [float(thresh_hor[h]["ece"]) for h in horizons]
    m_cov = [float(m_hor[h]["empirical_coverage"]) if h in m_hor else None for h in horizons]
    s_cov = [float(s_hor[h]["empirical_coverage"]) if h in s_hor else None for h in horizons]
    nominal = float(metrics["overall"]["nominal_level"])

    max_prob_val = max(brier_vals + ece_vals + [0.30])
    y_max_prob = round(min(1.0, max(0.35, max_prob_val + 0.08)), 2)
    prob_ticks = [round(y_max_prob * i / 5.0, 2) for i in range(6)]

    width, height = 980, 420
    lines = _svg_header(
        width, height, "Project Ledger: Horizon Threshold Calibration and Coverage"
    )
    lines.append(
        '<text x="32" y="30" class="title">'
        "Project Ledger: Horizon Threshold Calibration and Coverage (1Y&#x2013;10Y)</text>"
    )
    lines.append(
        f'<text x="32" y="48" class="subtitle">'
        f"Threshold event: realized inflation &gt; {payload['dataset'].get('threshold_pct', 3.0)}% | "
        f"Overall Brier={metrics['overall']['brier_score']:.3f} | "
        f"LogLoss={metrics['overall']['log_loss']:.3f} | "
        f"ECE={metrics['overall']['ece']:.3f}</text>"
    )

    _draw_legend(
        lines,
        32,
        72,
        [
            ("Threshold Brier Score", COLOR_THRESHOLD, "rect"),
            ("Threshold ECE", COLOR_ECE, "rect"),
            ("Market Coverage", COLOR_MARKET, "rect"),
            ("Survey Coverage", COLOR_SURVEY, "rect"),
        ],
    )

    _draw_grouped_bar_panel(
        lines=lines,
        x0=72,
        y0=112,
        w=390,
        h=240,
        panel_title="A. Threshold Probability Scoring across Horizons",
        y_label="Score (lower is better)",
        categories=horizons,
        category_sublabels=sublabels,
        series=[
            ("Brier", COLOR_THRESHOLD, brier_vals),
            ("ECE", COLOR_ECE, ece_vals),
        ],
        y_max=y_max_prob,
        y_ticks=prob_ticks,
        val_fmt="{:.3f}",
    )

    _draw_grouped_bar_panel(
        lines=lines,
        x0=548,
        y0=112,
        w=390,
        h=240,
        panel_title="B. Market vs. Survey Interval Coverage across Horizons",
        y_label="Coverage",
        categories=horizons,
        category_sublabels=sublabels,
        series=[
            ("Market", COLOR_MARKET, m_cov),
            ("Survey", COLOR_SURVEY, s_cov),
        ],
        y_max=1.0,
        y_ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ref_line=(nominal, f"Nominal {int(round(nominal * 100))}%"),
        val_fmt="{:.2f}",
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_fig3_transition_stress_and_calibration(payload: Mapping[str, object]) -> str:
    """Render Figure 3: Regime-transition vs. steady stress and causal calibration Brier/Coverage."""
    metrics = payload["metrics"]
    comp = payload["calibration_comparison"]
    by_trans_comp = comp["by_transition_status"]

    categories = ["Steady Regime", "Regime Transition", "Overall"]
    keys = ["steady_regime", "regime_transition", "overall"]
    slices_unadj = [
        by_trans_comp["steady_regime"]["unadjusted"],
        by_trans_comp["regime_transition"]["unadjusted"],
        comp["unadjusted_overall"],
    ]
    slices_cal = [
        by_trans_comp["steady_regime"]["calibrated"],
        by_trans_comp["regime_transition"]["calibrated"],
        comp["calibrated_overall"],
    ]
    sublabels = [f"n={s['count']}" for s in slices_unadj]
    _ = keys

    unadj_cov = [float(s["empirical_coverage"]) for s in slices_unadj]
    cal_cov = [float(s["empirical_coverage"]) for s in slices_cal]
    unadj_brier = [float(s["brier_score"]) for s in slices_unadj]
    cal_brier = [float(s["brier_score"]) for s in slices_cal]
    nominal = float(metrics["overall"]["nominal_level"])

    max_brier = max(unadj_brier + cal_brier + [0.30])
    y_max_brier = round(min(1.0, max(0.35, max_brier + 0.08)), 2)
    brier_ticks = [round(y_max_brier * i / 5.0, 2) for i in range(6)]

    width, height = 980, 420
    lines = _svg_header(
        width,
        height,
        "Project Ledger: Regime-Transition Stress and Causal Calibration Comparison",
    )
    lines.append(
        '<text x="32" y="30" class="title">'
        "Project Ledger: Regime-Transition Stress &amp; Causal Recalibration Baseline</text>"
    )
    lines.append(
        f'<text x="32" y="48" class="subtitle">'
        f"Transition MAE={slices_unadj[1]['mae']:.2f} vs Steady MAE={slices_unadj[0]['mae']:.2f} | "
        f"Causal method: {_esc(str(comp.get('method', 'causal_regime_calibration')))}</text>"
    )

    _draw_legend(
        lines,
        32,
        72,
        [
            ("Unadjusted Baseline", COLOR_MARKET, "rect"),
            ("Causal Regime-Aware Calibration", COLOR_SURVEY, "rect"),
        ],
    )

    _draw_grouped_bar_panel(
        lines=lines,
        x0=72,
        y0=112,
        w=390,
        h=240,
        panel_title="A. Interval Coverage: Steady vs. Regime Transition",
        y_label="Coverage",
        categories=categories,
        category_sublabels=sublabels,
        series=[
            ("Unadjusted", COLOR_MARKET, unadj_cov),
            ("Causal Calibrated", COLOR_SURVEY, cal_cov),
        ],
        y_max=1.0,
        y_ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ref_line=(nominal, f"Nominal {int(round(nominal * 100))}%"),
        val_fmt="{:.2f}",
    )

    _draw_grouped_bar_panel(
        lines=lines,
        x0=548,
        y0=112,
        w=390,
        h=240,
        panel_title="B. Threshold Brier Score: Unadjusted vs. Causal Calibrated",
        y_label="Brier Score (lower is better)",
        categories=categories,
        category_sublabels=sublabels,
        series=[
            ("Unadjusted", COLOR_MARKET, unadj_brier),
            ("Causal Calibrated", COLOR_SURVEY, cal_brier),
        ],
        y_max=y_max_brier,
        y_ticks=brier_ticks,
        val_fmt="{:.3f}",
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_fig4_oos_baseline_comparison(payload: Mapping[str, object]) -> str:
    """Render Figure 4: Strictly out-of-sample 3-way baseline comparison (MAE & Coverage)."""
    oos = payload["out_of_sample_comparison"]
    b = oos["baselines"]
    unadj = b["unadjusted"]
    cal = b["causal_regime_calibrated"]
    hist = b["causal_historical"]

    categories = ["Overall", "Anchored Low", "Disinflation", "Surge", "Transition"]

    def _pick(rep: Mapping[str, object], metric: str) -> List[Optional[float]]:
        out: List[Optional[float]] = [float(rep["overall"][metric])]
        for reg in ("anchored_low", "disinflation", "surge"):
            out.append(
                float(rep["by_origin_regime"][reg][metric])
                if reg in rep["by_origin_regime"]
                else None
            )
        out.append(
            float(rep["by_transition_status"]["regime_transition"][metric])
            if "regime_transition" in rep["by_transition_status"]
            else None
        )
        return out

    sublabels = [
        f"n={unadj['overall']['count']}",
        f"n={unadj['by_origin_regime'].get('anchored_low', {}).get('count', 0)}",
        f"n={unadj['by_origin_regime'].get('disinflation', {}).get('count', 0)}",
        f"n={unadj['by_origin_regime'].get('surge', {}).get('count', 0)}",
        f"n={unadj['by_transition_status'].get('regime_transition', {}).get('count', 0)}",
    ]

    mae_u = _pick(unadj, "mae")
    mae_c = _pick(cal, "mae")
    mae_h = _pick(hist, "mae")

    cov_u = _pick(unadj, "empirical_coverage")
    cov_c = _pick(cal, "empirical_coverage")
    cov_h = _pick(hist, "empirical_coverage")
    nominal = float(unadj["overall"]["nominal_level"])

    max_mae = max([v for v in mae_u + mae_c + mae_h if v is not None] or [2.0])
    y_max_mae = max(2.0, float(int(max_mae + 0.75) + 0.5))
    mae_ticks = [round(y_max_mae * i / 5.0, 2) for i in range(6)]

    width, height = 1040, 420
    lines = _svg_header(
        width,
        height,
        "Project Ledger: Out-of-Sample 3-Way Baseline Comparison",
    )
    lines.append(
        '<text x="32" y="30" class="title">'
        "Project Ledger: Strictly Out-of-Sample 3-Way Baseline Comparison</text>"
    )
    lines.append(
        f'<text x="32" y="48" class="subtitle">'
        f"N_OOS={oos['oos_record_count']} | "
        f"Brier: Unadj={unadj['overall']['brier_score']:.3f}, "
        f"Regime-Cal={cal['overall']['brier_score']:.3f}, "
        f"Historical={hist['overall']['brier_score']:.3f} | "
        f"LogLoss: Unadj={unadj['overall']['log_loss']:.3f}, "
        f"Regime-Cal={cal['overall']['log_loss']:.3f}, "
        f"Historical={hist['overall']['log_loss']:.3f}</text>"
    )

    _draw_legend(
        lines,
        32,
        72,
        [
            ("Unadjusted Expectations", COLOR_MARKET, "rect"),
            ("Causal Regime-Aware Calibrated", COLOR_SURVEY, "rect"),
            ("Causal Rolling Historical", COLOR_THRESHOLD, "rect"),
        ],
    )

    _draw_grouped_bar_panel(
        lines=lines,
        x0=72,
        y0=112,
        w=420,
        h=240,
        panel_title="A. Out-of-Sample MAE (pp, lower is better)",
        y_label="MAE (pp)",
        categories=categories,
        category_sublabels=sublabels,
        series=[
            ("Unadjusted", COLOR_MARKET, mae_u),
            ("Regime-Cal", COLOR_SURVEY, mae_c),
            ("Historical", COLOR_THRESHOLD, mae_h),
        ],
        y_max=y_max_mae,
        y_ticks=mae_ticks,
        val_fmt="{:.2f}",
    )

    _draw_grouped_bar_panel(
        lines=lines,
        x0=580,
        y0=112,
        w=420,
        h=240,
        panel_title="B. Out-of-Sample Interval Coverage vs. Nominal",
        y_label="Coverage",
        categories=categories,
        category_sublabels=sublabels,
        series=[
            ("Unadjusted", COLOR_MARKET, cov_u),
            ("Regime-Cal", COLOR_SURVEY, cov_c),
            ("Historical", COLOR_THRESHOLD, cov_h),
        ],
        y_max=1.0,
        y_ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ref_line=(nominal, f"Nominal {int(round(nominal * 100))}%"),
        val_fmt="{:.2f}",
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def generate_figures(
    metrics_path: Path = DEFAULT_METRICS,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
) -> Dict[str, Path]:
    """Read ``ledger_metrics.json`` and write all summary SVG figures."""
    payload = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig1_path = out_dir / "fig1_regime_error_coverage.svg"
    fig2_path = out_dir / "fig2_horizon_threshold_calibration.svg"
    fig3_path = out_dir / "fig3_transition_stress_and_calibration.svg"
    fig4_path = out_dir / "fig4_oos_baseline_comparison.svg"

    fig1_path.write_text(render_fig1_regime_error_coverage(payload), encoding="utf-8")
    fig2_path.write_text(
        render_fig2_horizon_threshold_calibration(payload), encoding="utf-8"
    )
    fig3_path.write_text(
        render_fig3_transition_stress_and_calibration(payload), encoding="utf-8"
    )
    fig4_path.write_text(render_fig4_oos_baseline_comparison(payload), encoding="utf-8")
    return {
        "fig1_regime_error_coverage": fig1_path,
        "fig2_horizon_threshold_calibration": fig2_path,
        "fig3_transition_stress_and_calibration": fig3_path,
        "fig4_oos_baseline_comparison": fig4_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Project Ledger summary figures from ledger_metrics.json."
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=DEFAULT_METRICS,
        help="Path to ledger_metrics.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Output directory for generated SVG figures.",
    )
    args = parser.parse_args()

    outputs = generate_figures(metrics_path=args.metrics, figures_dir=args.out_dir)
    for name, path in outputs.items():
        print(f"Generated {name}: {path}")


if __name__ == "__main__":
    main()
