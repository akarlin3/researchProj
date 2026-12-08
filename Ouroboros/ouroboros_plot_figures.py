"""
Publication-grade figure renderer for Figures 3 and 5 of NLS-D-26-00471.

Generates high-resolution 300 DPI PNGs (via SVG + rsvg-convert, or matplotlib when available)
from the 500-trial Monte Carlo datasets:
  - Figure 3 (`figures/fractional_sindy_sensitivity.png`): Pointwise GL vs. Weak-Form GL
    recovered temporal order hat{alpha}_t (mean ± 1 SD and 95% CI) from 80 dB down to 5 dB,
    highlighting the sub-25 dB breakdown and floor-railing regime (alpha_min = 0.20).
  - Figure 5 (`figures/mitigation_fairgrid.png`): Head-to-head exact-recovery rate hat{p}
    (with 95% Wilson score confidence intervals) across {5, 10, ..., 60} dB for Naive
    Pointwise GL, Weak-Form GL, Tikhonov-Regularized GL (SNR-tuned and GCV), and Ensemble-SINDy.
"""
import os
import json
import subprocess
import numpy as np


def _svg_escape(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _convert_svg_to_png(svg_path, png_path, dpi=300):
    os.makedirs(os.path.dirname(png_path) or ".", exist_ok=True)
    subprocess.run(
        ["rsvg-convert", "-d", str(dpi), "-p", str(dpi), "-o", png_path, svg_path],
        check=True,
    )


def render_figure3_sensitivity(
    fs_json_path="data/fine_snr_sweep_results.json",
    out_png="figures/fractional_sindy_sensitivity.png",
):
    with open(fs_json_path) as f:
        fs_data = json.load(f)

    snrs = [80, 60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5]
    alphas = [0.5, 0.7, 0.9]
    panel_labels = ["(a)", "(b)", "(c)"]

    W, H = 1860, 580
    pad_l, pad_r, pad_t, pad_b = 78, 30, 88, 92
    gap_x = 68
    pw = (W - pad_l - pad_r - 2 * gap_x) / 3.0
    ph = H - pad_t - pad_b

    # Map SNR in [80..5] linearly by index or reversed linear scale [80 -> left, 5 -> right]
    def x_map(snr, x0):
        # Reversed linear scale: 80 dB on left (0.0), 5 dB on right (1.0)
        frac = (80.0 - float(snr)) / (80.0 - 5.0)
        return x0 + frac * pw

    def y_map(val, y0):
        # y in [0.15, 1.05]
        ymin, ymax = 0.15, 1.05
        frac = (float(val) - ymin) / (ymax - ymin)
        return y0 + ph * (1.0 - np.clip(frac, 0.0, 1.0))

    lines = []
    A = lines.append
    A(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    A('<rect width="100%" height="100%" fill="#ffffff"/>')
    A('<style>')
    A('  .title { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 20px; font-weight: bold; fill: #0f172a; }')
    A('  .subtitle { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 16px; font-weight: bold; fill: #1e293b; }')
    A('  .axis-lbl { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 14px; font-weight: bold; fill: #1e293b; }')
    A('  .tick { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 12px; fill: #334155; }')
    A('  .leg { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 12px; fill: #1e293b; }')
    A('  .zone { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 11px; font-weight: bold; fill: #991b1b; }')
    A('</style>')

    A(f'<text x="{W/2:.1f}" y="34" text-anchor="middle" class="title">'
      f'Fractional-SINDy Temporal Order Recovery vs. Noise Across Extended SNR Spectrum (80 dB to 5 dB, N = 500 Trials)</text>')

    y_ticks = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    x_ticks = [80, 60, 50, 40, 30, 25, 20, 15, 10, 5]

    for idx, alpha in enumerate(alphas):
        a_str = str(alpha)
        x0 = pad_l + idx * (pw + gap_x)
        y0 = pad_t

        # Shaded sub-25 dB breakdown region (from SNR=25 to SNR=5)
        x_25 = x_map(25, x0)
        x_5 = x_map(5, x0)
        A(f'<rect x="{x_25:.1f}" y="{y0:.1f}" width="{x_5 - x_25:.1f}" height="{ph:.1f}" fill="#fff1f2" opacity="0.85"/>')
        A(f'<line x1="{x_25:.1f}" y1="{y0:.1f}" x2="{x_25:.1f}" y2="{y0+ph:.1f}" stroke="#e11d48" stroke-width="1.4" stroke-dasharray="5,4"/>')
        A(f'<text x="{(x_25 + x_5)/2:.1f}" y="{y0 + 16:.1f}" text-anchor="middle" class="zone">&lt;25 dB Breakdown</text>')

        # Grid lines
        for yt in y_ticks:
            yy = y_map(yt, y0)
            A(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0+pw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            A(f'<text x="{x0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{yt:.1f}</text>')

        for xt in x_ticks:
            xx = x_map(xt, x0)
            A(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y0+ph:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            A(f'<line x1="{xx:.1f}" y1="{y0+ph:.1f}" x2="{xx:.1f}" y2="{y0+ph+5:.1f}" stroke="#334155" stroke-width="1.2"/>')
            A(f'<text x="{xx:.1f}" y="{y0+ph+20:.1f}" text-anchor="middle" class="tick">{xt}</text>')

        # Candidate floor line alpha_min = 0.20
        y_floor = y_map(0.20, y0)
        A(f'<line x1="{x0:.1f}" y1="{y_floor:.1f}" x2="{x0+pw:.1f}" y2="{y_floor:.1f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="3,3"/>')

        # True alpha reference line
        y_true = y_map(alpha, y0)
        A(f'<line x1="{x0:.1f}" y1="{y_true:.1f}" x2="{x0+pw:.1f}" y2="{y_true:.1f}" stroke="#15803d" stroke-width="2.2" stroke-dasharray="7,5"/>')

        # Extract pointwise and weak curves
        for method, color, fill_col in [("weak", "#2563eb", "#93c5fd"), ("pointwise", "#dc2626", "#fca5a5")]:
            pts_mean = []
            pts_upper = []
            pts_lower = []
            for s in snrs:
                cell = fs_data[a_str][method][str(s)]
                m_val = cell.get("mean_alpha", float(np.mean(cell["selections"])))
                sd_val = cell.get("std_alpha", float(np.std(cell["selections"], ddof=1)))
                xx = x_map(s, x0)
                pts_mean.append((xx, y_map(m_val, y0), m_val, sd_val))
                pts_upper.append((xx, y_map(min(1.02, m_val + sd_val), y0)))
                pts_lower.append((xx, y_map(max(0.18, m_val - sd_val), y0)))

            # Shaded ±1 SD band
            poly_pts = [f"{x:.1f},{y:.1f}" for x, y in pts_upper] + [f"{x:.1f},{y:.1f}" for x, y in reversed(pts_lower)]
            A(f'<polygon points="{" ".join(poly_pts)}" fill="{fill_col}" opacity="0.32"/>')

            # Mean line
            path_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts_mean)
            A(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.6"/>')

            # Error bars (±1 SD) and markers
            for xx, yy, m_val, sd_val in pts_mean:
                if sd_val > 1e-4:
                    y_hi = y_map(min(1.02, m_val + sd_val), y0)
                    y_lo = y_map(max(0.18, m_val - sd_val), y0)
                    A(f'<line x1="{xx:.1f}" y1="{y_hi:.1f}" x2="{xx:.1f}" y2="{y_lo:.1f}" stroke="{color}" stroke-width="1.5"/>')
                    A(f'<line x1="{xx-3.5:.1f}" y1="{y_hi:.1f}" x2="{xx+3.5:.1f}" y2="{y_hi:.1f}" stroke="{color}" stroke-width="1.5"/>')
                    A(f'<line x1="{xx-3.5:.1f}" y1="{y_lo:.1f}" x2="{xx+3.5:.1f}" y2="{y_lo:.1f}" stroke="{color}" stroke-width="1.5"/>')
                if method == "pointwise":
                    A(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>')
                else:
                    A(f'<rect x="{xx-4.2:.1f}" y="{yy-4.2:.1f}" width="8.4" height="8.4" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>')

        # Panel border and titles
        A(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="none" stroke="#1e293b" stroke-width="1.5"/>')
        A(f'<text x="{x0 + pw/2:.1f}" y="{y0 - 14:.1f}" text-anchor="middle" class="subtitle">'
          f'{panel_labels[idx]} True Order α_t = {alpha:.1f} Recovery (N = 500)</text>')
        A(f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + 44:.1f}" text-anchor="middle" class="axis-lbl">Signal-to-Noise Ratio, SNR (dB) [High → Low]</text>')
        if idx == 0:
            A(f'<text x="{x0 - 46:.1f}" y="{y0 + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {x0 - 46:.1f} {y0 + ph/2:.1f})" class="axis-lbl">'
              f'Recovered Fractional Order α̂_t (Mean ± SD)</text>')

        # Panel legend box (bottom-left of panel)
        lx, ly = x0 + 12, y0 + ph - 98
        A(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="248" height="86" rx="5" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1" stroke-width="1.2"/>')
        # Item 1: Pointwise GL
        A(f'<line x1="{lx+10:.1f}" y1="{ly+16:.1f}" x2="{lx+34:.1f}" y2="{ly+16:.1f}" stroke="#dc2626" stroke-width="2.5"/>')
        A(f'<circle cx="{lx+22:.1f}" cy="{ly+16:.1f}" r="4" fill="#dc2626"/>')
        A(f'<text x="{lx+42:.1f}" y="{ly+20:.1f}" class="leg">Pointwise GL D_t^α (Mean ± SD)</text>')
        # Item 2: Weak-Form GL
        A(f'<line x1="{lx+10:.1f}" y1="{ly+36:.1f}" x2="{lx+34:.1f}" y2="{ly+36:.1f}" stroke="#2563eb" stroke-width="2.5"/>')
        A(f'<rect x="{lx+18:.1f}" y="{ly+32:.1f}" width="8" height="8" fill="#2563eb"/>')
        A(f'<text x="{lx+42:.1f}" y="{ly+40:.1f}" class="leg">Weak-Form GL (Mean ± SD)</text>')
        # Item 3: True alpha
        A(f'<line x1="{lx+10:.1f}" y1="{ly+56:.1f}" x2="{lx+34:.1f}" y2="{ly+56:.1f}" stroke="#15803d" stroke-width="2.2" stroke-dasharray="6,4"/>')
        A(f'<text x="{lx+42:.1f}" y="{ly+60:.1f}" class="leg">True Order α_t = {alpha:.1f}</text>')
        # Item 4: Floor
        A(f'<line x1="{lx+10:.1f}" y1="{ly+74:.1f}" x2="{lx+34:.1f}" y2="{ly+74:.1f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="3,3"/>')
        A(f'<text x="{lx+42:.1f}" y="{ly+78:.1f}" class="leg">Candidate Floor α_min = 0.20</text>')

    A('</svg>')
    svg_path = out_png.replace(".png", ".svg")
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    with open(svg_path, "w") as f:
        f.write("\n".join(lines))
    _convert_svg_to_png(svg_path, out_png, dpi=300)
    if os.path.exists(svg_path):
        os.remove(svg_path)
    print(f"Rendered Figure 3 -> {out_png}")


def render_figure5_mitigation(
    cp3_json_path="data/cp3_fairgrid.json",
    cp1_fl_json_path="data/cp1_fairlambda.json",
    out_png="figures/mitigation_fairgrid.png",
):
    with open(cp3_json_path) as f:
        cp3 = json.load(f)
    cp1_fl = json.load(open(cp1_fl_json_path)) if os.path.exists(cp1_fl_json_path) else None

    snrs = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    alphas = [0.5, 0.7, 0.9]
    panel_labels = ["(a)", "(b)", "(c)"]

    W, H = 1860, 590
    pad_l, pad_r, pad_t, pad_b = 78, 30, 88, 96
    gap_x = 68
    pw = (W - pad_l - pad_r - 2 * gap_x) / 3.0
    ph = H - pad_t - pad_b

    def x_map(snr, x0):
        frac = (float(snr) - 5.0) / (60.0 - 5.0)
        return x0 + frac * pw

    def y_map(val, y0):
        ymin, ymax = -0.04, 1.09
        frac = (float(val) - ymin) / (ymax - ymin)
        return y0 + ph * (1.0 - np.clip(frac, 0.0, 1.0))

    lines = []
    A = lines.append
    A(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    A('<rect width="100%" height="100%" fill="#ffffff"/>')
    A('<style>')
    A('  .title { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 20px; font-weight: bold; fill: #0f172a; }')
    A('  .subtitle { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 16px; font-weight: bold; fill: #1e293b; }')
    A('  .axis-lbl { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 14px; font-weight: bold; fill: #1e293b; }')
    A('  .tick { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 12px; fill: #334155; }')
    A('  .leg { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 11px; fill: #1e293b; }')
    A('  .zone { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10.5px; font-weight: bold; fill: #991b1b; }')
    A('</style>')

    A(f'<text x="{W/2:.1f}" y="34" text-anchor="middle" class="title">'
      f'Fair Common-Grid Mitigation Comparison Across Extended Low-SNR Spectrum (5–60 dB, N = 500 Trials, 95% Wilson CIs)</text>')

    y_ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0]
    x_ticks = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]

    method_specs = [
        ("weak", "Weak-Form GL SINDy", "#2563eb", "square", "none"),
        ("tikhonov_fixed", "Tikhonov GL (fixed λ = 28.2)", "#0891b2", "utri", "6,3"),
        ("tikhonov", "Tikhonov GL (SNR-tuned λ)", "#9333ea", "diamond", "none"),
        ("tikhonov_gcv", "Tikhonov GL (GCV λ, no SNR)", "#d97706", "vtri", "5,4"),
        ("pointwise", "Naive Pointwise GL", "#dc2626", "circle", "none"),
        ("ensemble", "Ensemble-SINDy (B = 10)", "#16a34a", "utri", "2,3"),
    ]

    for idx, alpha in enumerate(alphas):
        a_str = str(alpha)
        x0 = pad_l + idx * (pw + gap_x)
        y0 = pad_t

        # Shaded sub-25 dB region (from SNR=5 to SNR=25)
        x_5 = x_map(5, x0)
        x_25 = x_map(25, x0)
        A(f'<rect x="{x_5:.1f}" y="{y0:.1f}" width="{x_25 - x_5:.1f}" height="{ph:.1f}" fill="#fff1f2" opacity="0.85"/>')
        A(f'<line x1="{x_25:.1f}" y1="{y0:.1f}" x2="{x_25:.1f}" y2="{y0+ph:.1f}" stroke="#e11d48" stroke-width="1.4" stroke-dasharray="5,4"/>')
        A(f'<text x="{(x_5 + x_25)/2:.1f}" y="{y0 + 14:.1f}" text-anchor="middle" class="zone">Low-SNR (&lt;25 dB)</text>')

        # Grid lines
        for yt in y_ticks:
            yy = y_map(yt, y0)
            stroke = "#475569" if abs(yt - 0.95) < 1e-4 else "#e2e8f0"
            dash = ' stroke-dasharray="4,4"' if abs(yt - 0.95) < 1e-4 else ""
            sw = "1.4" if abs(yt - 0.95) < 1e-4 else "1"
            A(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0+pw:.1f}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
            lbl = "0.95" if abs(yt - 0.95) < 1e-4 else f"{yt:.1f}"
            A(f'<text x="{x0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{lbl}</text>')

        for xt in x_ticks:
            xx = x_map(xt, x0)
            A(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y0+ph:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            A(f'<line x1="{xx:.1f}" y1="{y0+ph:.1f}" x2="{xx:.1f}" y2="{y0+ph+5:.1f}" stroke="#334155" stroke-width="1.2"/>')
            A(f'<text x="{xx:.1f}" y="{y0+ph+20:.1f}" text-anchor="middle" class="tick">{xt}</text>')

        for m_key, m_lbl, color, marker, dash in method_specs:
            if m_key in ("tikhonov_gcv", "tikhonov_fixed"):
                if cp1_fl is None or a_str not in cp1_fl.get("sweep", {}):
                    continue
                src_cells = cp1_fl["sweep"][a_str][m_key]
            else:
                src_cells = cp3["sweep"][a_str][m_key]

            pts = []
            for s in snrs:
                if str(s) not in src_cells:
                    continue
                c = src_cells[str(s)]
                p_val = c["success_rate"]
                lo = c.get("wilson_ci_lo", p_val)
                hi = c.get("wilson_ci_hi", p_val)
                pts.append((x_map(s, x0), y_map(p_val, y0), y_map(lo, y0), y_map(hi, y0), p_val, lo, hi))

            if not pts:
                continue

            dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
            path_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y, _, _, _, _, _ in pts)
            A(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.4"{dash_attr}/>')

            for xx, yy, y_lo, y_hi, p_val, lo, hi in pts:
                if (hi - lo) > 0.015:
                    A(f'<line x1="{xx:.1f}" y1="{y_hi:.1f}" x2="{xx:.1f}" y2="{y_lo:.1f}" stroke="{color}" stroke-width="1.4"/>')
                    A(f'<line x1="{xx-3:.1f}" y1="{y_hi:.1f}" x2="{xx+3:.1f}" y2="{y_hi:.1f}" stroke="{color}" stroke-width="1.4"/>')
                    A(f'<line x1="{xx-3:.1f}" y1="{y_lo:.1f}" x2="{xx+3:.1f}" y2="{y_lo:.1f}" stroke="{color}" stroke-width="1.4"/>')
                if marker == "circle":
                    A(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.3" fill="{color}" stroke="#ffffff" stroke-width="1"/>')
                elif marker == "square":
                    A(f'<rect x="{xx-4:.1f}" y="{yy-4:.1f}" width="8" height="8" fill="{color}" stroke="#ffffff" stroke-width="1"/>')
                elif marker == "diamond":
                    d_pts = f"{xx:.1f},{yy-5.2:.1f} {xx+5.2:.1f},{yy:.1f} {xx:.1f},{yy+5.2:.1f} {xx-5.2:.1f},{yy:.1f}"
                    A(f'<polygon points="{d_pts}" fill="{color}" stroke="#ffffff" stroke-width="1"/>')
                elif marker == "utri":
                    t_pts = f"{xx:.1f},{yy-5:.1f} {xx+4.8:.1f},{yy+4.2:.1f} {xx-4.8:.1f},{yy+4.2:.1f}"
                    A(f'<polygon points="{t_pts}" fill="{color}" stroke="#ffffff" stroke-width="1"/>')
                elif marker == "vtri":
                    t_pts = f"{xx:.1f},{yy+5:.1f} {xx+4.8:.1f},{yy-4.2:.1f} {xx-4.8:.1f},{yy-4.2:.1f}"
                    A(f'<polygon points="{t_pts}" fill="{color}" stroke="#ffffff" stroke-width="1"/>')

        # Panel border and titles
        A(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="none" stroke="#1e293b" stroke-width="1.5"/>')
        A(f'<text x="{x0 + pw/2:.1f}" y="{y0 - 14:.1f}" text-anchor="middle" class="subtitle">'
          f'{panel_labels[idx]} True Order α_t = {alpha:.1f} (N = 500 Trials)</text>')
        A(f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + 44:.1f}" text-anchor="middle" class="axis-lbl">Signal-to-Noise Ratio, SNR (dB)</text>')
        if idx == 0:
            A(f'<text x="{x0 - 46:.1f}" y="{y0 + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {x0 - 46:.1f} {y0 + ph/2:.1f})" class="axis-lbl">'
              f'Exact-Recovery Rate p̂ (95% Wilson CI)</text>')

        # Legend box in bottom-right of each panel
        lx, ly = x0 + pw - 246, y0 + ph - 130
        A(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="236" height="120" rx="5" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1" stroke-width="1.2"/>')
        for m_idx, (m_key, m_lbl, color, marker, dash) in enumerate(method_specs):
            yy_l = ly + 15 + m_idx * 18
            dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
            A(f'<line x1="{lx+8:.1f}" y1="{yy_l:.1f}" x2="{lx+32:.1f}" y2="{yy_l:.1f}" stroke="{color}" stroke-width="2.3"{dash_attr}/>')
            cx_l = lx + 20
            if marker == "circle":
                A(f'<circle cx="{cx_l:.1f}" cy="{yy_l:.1f}" r="3.8" fill="{color}"/>')
            elif marker == "square":
                A(f'<rect x="{cx_l-3.6:.1f}" y="{yy_l-3.6:.1f}" width="7.2" height="7.2" fill="{color}"/>')
            elif marker == "diamond":
                A(f'<polygon points="{cx_l:.1f},{yy_l-4.6:.1f} {cx_l+4.6:.1f},{yy_l:.1f} {cx_l:.1f},{yy_l+4.6:.1f} {cx_l-4.6:.1f},{yy_l:.1f}" fill="{color}"/>')
            elif marker == "utri":
                A(f'<polygon points="{cx_l:.1f},{yy_l-4.4:.1f} {cx_l+4.2:.1f},{yy_l+3.8:.1f} {cx_l-4.2:.1f},{yy_l+3.8:.1f}" fill="{color}"/>')
            elif marker == "vtri":
                A(f'<polygon points="{cx_l:.1f},{yy_l+4.4:.1f} {cx_l+4.2:.1f},{yy_l-3.8:.1f} {cx_l-4.2:.1f},{yy_l-3.8:.1f}" fill="{color}"/>')
            A(f'<text x="{lx+38:.1f}" y="{yy_l+4:.1f}" class="leg">{_svg_escape(m_lbl)}</text>')

    A('</svg>')
    svg_path = out_png.replace(".png", ".svg")
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    with open(svg_path, "w") as f:
        f.write("\n".join(lines))
    _convert_svg_to_png(svg_path, out_png, dpi=300)
    if os.path.exists(svg_path):
        os.remove(svg_path)
    print(f"Rendered Figure 5 -> {out_png}")


if __name__ == "__main__":
    render_figure3_sensitivity()
    render_figure5_mitigation()
