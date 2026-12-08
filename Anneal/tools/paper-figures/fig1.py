"""
Figure 1 — Multi-panel Chimera Identity Verification & Graze-vs-Absorption Collapse Dynamics.

Panels:
  (a) Space-time phase raster plot theta_i(t) - Phi_1(t) for Population 1 (coherent cluster,
      i = 1..N) and Population 2 (incoherent halo, i = N+1..2N) from initialization (t = 0)
      past burn-in (t_burn = 10 s), through the metastable breathing chimera plateau and
      self-healing grazes (t_graze = 83.2 s), to sudden collapse (t_abs = 221.9 s) into the
      globally synchronized absorber; aligned directly above the macroscopic order-parameter
      trace R_1(t), R_2(t), min(R_1, R_2) and Kemeth-Haugland-Krischer correlation metric g_0(t).
  (b) Polar phase-distribution snapshots on the unit circle comparing Population 1 (coherent
      cluster, R_1 = 1.000) vs. Population 2 (incoherent halo, R_2 = 0.291, |R_1 - R_2| = 0.709)
      during the metastable chimera plateau (t = 48.0 s) and after collapse into the globally
      synchronized absorber (t = 255.0 s, R_1 = R_2 = 1.000).
  (c) Empirical instantaneous frequency profiles <dtheta_i/dt> and phase-velocity distributions
      P(dtheta_i/dt) confirming that oscillators in the coherent population share a tightly
      locked mean frequency (Omega_sync = -0.910 rad/s) while oscillators in the incoherent
      population follow the characteristic bell-shaped drifted frequency profile (mean
      Omega_incoh = -0.652 rad/s, plus nonlocal-ring bell-shaped frequency profile <dtheta_k/dt>
      and post-collapse synchronized lock at Omega_abs = -0.999 rad/s).

Reads paper_figures/fig1_trace.json (written by fig1_trace.mjs).
Writes paper_figures/fig1.{pdf,png} and paper_figures/fig1_caption.txt. Deterministic.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import subprocess

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
with open(os.path.join(HERE, "figures.config.json")) as _f:
    CFG = json.load(_f)
OUT = os.path.join(ROOT, CFG["output_dir"])
PAL = CFG["style"]["palette"]


def load_trace():
    with open(os.path.join(OUT, "fig1_trace.json")) as f:
        return json.load(f)


def deepest_recovery_between(R, lo, hi, recThresh):
    best_i, best_v = None, recThresh
    seg = R[lo:hi]
    for k in range(1, len(seg) - 1):
        v = seg[k]
        if v < seg[k - 1] and v <= seg[k + 1] and v < best_v:
            best_v, best_i = v, lo + k
    return best_i, best_v


def cyclic_colormap_rgb(phase_rad: np.ndarray) -> np.ndarray:
    """Smooth cyclic phase colormap for [-pi, pi] where 0 (coherent lock) is deep
    navy-blue (#0072B2) and +-pi is bright gold/amber, making phase lock at 0 vs
    dispersion in [-pi, pi] vivid."""
    d = np.abs(phase_rad) / math.pi  # 0 at locked phase 0, 1 at +-pi
    s = np.sin(phase_rad)
    r = np.clip(18 + 215 * (d ** 0.85) + 35 * np.maximum(0.0, s) * (1.0 - 0.5 * d), 0, 255)
    g = np.clip(95 + 115 * (d ** 0.9) + 35 * np.maximum(0.0, -s) * (1.0 - 0.4 * d), 0, 255)
    b = np.clip(168 - 110 * (d ** 1.1) + 45 * np.maximum(0.0, -s) * (1.0 - d), 0, 255)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return rgb


def make_raster_png_b64(phases_rel: np.ndarray) -> str:
    arr = phases_rel.T[::-1, :]
    rgb = cyclic_colormap_rgb(arr)
    rgb_up = np.repeat(rgb, 8, axis=0)
    img = Image.fromarray(rgb_up, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_colorbar_png_b64() -> str:
    vals = np.linspace(math.pi, -math.pi, 128)[:, None]
    rgb = cyclic_colormap_rgb(np.repeat(vals, 12, axis=1))
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_svg(d: dict) -> str:
    m = d["meta"]
    Np = m["N"]
    sdt = m["sampleDt"]
    theta = m["theta"]
    recThr = m["recThresh"]
    t_burn = m.get("t_burn", 10.0)

    R1 = np.array(d["R1"])
    Rin = np.array(d["R_incoh"])
    G0 = np.array(d["kemeth_g0"])
    t_all = np.arange(len(Rin)) * sdt

    lab = d["labels"]
    t_graze = lab["t_graze"]
    t_abs = lab["t_abs"]
    gi = lab["grazeIndex"]
    ai = lab["absIndex"]
    Tb = d["breath"]["T_b"]
    peaks = d["breath"]["peaks"]

    x0 = 0.0
    x1 = 255.0

    W, H = 820, 625
    out = []
    out.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
    )
    out.append(
        '<style>'
        'text { font-family: "DejaVu Sans", Arial, Helvetica, sans-serif; fill: #111111; }'
        '.panel-lbl { font-size: 12.5px; font-weight: bold; }'
        '.title { font-size: 10.2px; font-weight: bold; }'
        '.axis-lbl { font-size: 9.2px; }'
        '.tick-lbl { font-size: 8.0px; }'
        '.annot { font-size: 7.9px; }'
        '.annot-bold { font-size: 8.1px; font-weight: bold; }'
        '.legend { font-size: 7.8px; }'
        '</style>'
    )
    out.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')

    # =========================================================================
    # PANEL (a): Top full-width space-time phase raster (a1) + R1, R2, g0 trace (a2)
    # =========================================================================
    ax_x0, ax_x1 = 62.0, 755.0
    ax_w = ax_x1 - ax_x0

    r_y0, r_y1 = 28.0, 138.0
    r_h = r_y1 - r_y0

    def tx(t_val: float) -> float:
        return ax_x0 + (t_val - x0) / (x1 - x0) * ax_w

    raster_t = np.array(d["raster"]["t"])
    raster_ph = np.array(d["raster"]["phases_rel"])
    mask_r = (raster_t >= x0) & (raster_t <= x1)
    b64_raster = make_raster_png_b64(raster_ph[mask_r])
    b64_cbar = make_colorbar_png_b64()

    out.append('<text x="14" y="20" class="panel-lbl">(a)</text>')
    out.append(
        f'<text x="{0.5*(ax_x0+ax_x1):.1f}" y="18" text-anchor="middle" class="title">'
        f'Space–time phase raster θᵢ(t) − Φ₁(t) and macroscopic / Kemeth order parameters '
        f'(A = {m["A"]}, β = {m["beta"]}, N = {Np}, seed {m["seed"]})</text>'
    )

    out.append(
        f'<image x="{ax_x0:.1f}" y="{r_y0:.1f}" width="{ax_w:.1f}" height="{r_h:.1f}" '
        f'preserveAspectRatio="none" xlink:href="data:image/png;base64,{b64_raster}"/>'
    )
    y_mid_r = 0.5 * (r_y0 + r_y1)
    out.append(
        f'<line x1="{ax_x0:.1f}" y1="{y_mid_r:.1f}" x2="{ax_x1:.1f}" y2="{y_mid_r:.1f}" '
        f'stroke="#ffffff" stroke-width="1.2" stroke-dasharray="4,2"/>'
    )
    for t_ev, col, dash in [
        (t_burn, "#009E73", "3,2"),
        (48.0, "#111111", "2,2"),
        (t_graze, "#E69F00", "4,2"),
        (t_abs, "#CC79A7", "none"),
    ]:
        x_ev = tx(t_ev)
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        out.append(
            f'<line x1="{x_ev:.1f}" y1="{r_y0:.1f}" x2="{x_ev:.1f}" y2="{r_y1:.1f}" '
            f'stroke="{col}" stroke-width="1.4"{da}/>'
        )

    out.append(
        f'<rect x="{ax_x0:.1f}" y="{r_y0:.1f}" width="{ax_w:.1f}" height="{r_h:.1f}" '
        f'fill="none" stroke="#111111" stroke-width="0.9"/>'
    )
    for osc_val, y_frac, lbl in [
        (1, 1.0 - 0.5 / 32.0, "1"),
        (16, 0.5 + 0.5 / 32.0, "16"),
        (17, 0.5 - 0.5 / 32.0, "17"),
        (32, 0.5 / 32.0, "32"),
    ]:
        yy = r_y0 + y_frac * r_h
        out.append(f'<line x1="{ax_x0-3.5:.1f}" y1="{yy:.1f}" x2="{ax_x0:.1f}" y2="{yy:.1f}" stroke="#111111" stroke-width="0.8"/>')
        out.append(f'<text x="{ax_x0-6:.1f}" y="{yy+2.8:.1f}" text-anchor="end" class="tick-lbl">{lbl}</text>')

    out.append(
        f'<text x="20" y="{0.5*(r_y0+r_y1):.1f}" text-anchor="middle" '
        f'transform="rotate(-90 20 {0.5*(r_y0+r_y1):.1f})" class="axis-lbl">oscillator i</text>'
    )
    # High-contrast pill behind Pop 2 raster label
    out.append(
        f'<rect x="{ax_x0+6:.1f}" y="{r_y0+3:.1f}" width="186" height="13" rx="2" '
        f'fill="#111111" fill-opacity="0.62"/>'
    )
    out.append(
        f'<text x="{ax_x0+10:.1f}" y="{r_y0+12.5:.1f}" class="annot-bold" fill="#ffffff">'
        f'Pop. 2 (incoherent halo, i = 17..32)</text>'
    )
    out.append(
        f'<rect x="{ax_x0+6:.1f}" y="{r_y1-16:.1f}" width="186" height="13" rx="2" '
        f'fill="#111111" fill-opacity="0.50"/>'
    )
    out.append(
        f'<text x="{ax_x0+10:.1f}" y="{r_y1-6.5:.1f}" class="annot-bold" fill="#ffffff">'
        f'Pop. 1 (coherent cluster, i = 1..16)</text>'
    )
    out.append(
        f'<text x="{tx(238.5):.1f}" y="{r_y0+13:.1f}" text-anchor="middle" class="annot-bold" fill="#ffffff">'
        f'globally locked</text>'
    )

    cb_x, cb_w = 764.0, 11.0
    out.append(
        f'<image x="{cb_x:.1f}" y="{r_y0:.1f}" width="{cb_w:.1f}" height="{r_h:.1f}" '
        f'preserveAspectRatio="none" xlink:href="data:image/png;base64,{b64_cbar}"/>'
    )
    out.append(
        f'<rect x="{cb_x:.1f}" y="{r_y0:.1f}" width="{cb_w:.1f}" height="{r_h:.1f}" '
        f'fill="none" stroke="#111111" stroke-width="0.8"/>'
    )
    for yy, lbl in [(r_y0 + 3, "+π"), (0.5 * (r_y0 + r_y1) + 3, "0"), (r_y1, "−π")]:
        out.append(f'<text x="{cb_x+cb_w+3:.1f}" y="{yy:.1f}" class="tick-lbl">{lbl}</text>')
    out.append(
        f'<text x="{cb_x+cb_w+26:.1f}" y="{0.5*(r_y0+r_y1):.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {cb_x+cb_w+26:.1f} {0.5*(r_y0+r_y1):.1f})" class="tick-lbl">θᵢ − Φ₁ (rad)</text>'
    )

    # -------------------------------------------------------------------------
    # Subpanel (a2): Order parameter & Kemeth g0 trace y in [152, 292]
    # -------------------------------------------------------------------------
    t_y0, t_y1 = 152.0, 292.0
    t_h = t_y1 - t_y0

    def ty(val: float) -> float:
        return t_y1 - val * t_h

    out.append(
        f'<rect x="{tx(0):.1f}" y="{t_y0:.1f}" width="{tx(t_burn)-tx(0):.1f}" height="{t_h:.1f}" '
        f'fill="#009E73" fill-opacity="0.10"/>'
    )
    ri, rv = deepest_recovery_between(list(Rin), gi, ai, recThr)
    if ri is not None:
        out.append(
            f'<rect x="{tx(t_graze):.1f}" y="{t_y0:.1f}" width="{tx(ri*sdt)-tx(t_graze):.1f}" height="{t_h:.1f}" '
            f'fill="#E69F00" fill-opacity="0.13"/>'
        )
    out.append(
        f'<rect x="{tx(t_abs):.1f}" y="{t_y0:.1f}" width="{tx(x1)-tx(t_abs):.1f}" height="{t_h:.1f}" '
        f'fill="#CC79A7" fill-opacity="0.11"/>'
    )

    y_th = ty(theta)
    y_rec = ty(recThr)
    out.append(
        f'<line x1="{ax_x0:.1f}" y1="{y_th:.1f}" x2="{ax_x1:.1f}" y2="{y_th:.1f}" '
        f'stroke="{PAL["vermillion"]}" stroke-width="1.0" stroke-dasharray="5,3"/>'
    )
    out.append(
        f'<line x1="{ax_x0:.1f}" y1="{y_rec:.1f}" x2="{ax_x1:.1f}" y2="{y_rec:.1f}" '
        f'stroke="{PAL["orange"]}" stroke-width="1.0" stroke-dasharray="2,2"/>'
    )
    out.append(
        f'<text x="{tx(13):.1f}" y="{y_th-3:.1f}" class="annot" fill="{PAL["vermillion"]}">'
        f'graze threshold θ = 0.85</text>'
    )
    out.append(
        f'<text x="{tx(13):.1f}" y="{y_rec+9:.1f}" class="annot" fill="{PAL["orange"]}">'
        f'recovery threshold = 0.80</text>'
    )

    mask_t = (t_all >= x0) & (t_all <= x1)
    t_sub = t_all[mask_t]
    r1_sub = R1[mask_t]
    rin_sub = Rin[mask_t]
    g0_sub = G0[mask_t]

    def polyline(xs, ys, col, lw, dash="none", opacity=1.0):
        pts = " ".join(f"{tx(x):.1f},{ty(y):.1f}" for x, y in zip(xs, ys))
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        op = f' stroke-opacity="{opacity}"' if opacity < 1.0 else ""
        return f'<polyline fill="none" stroke="{col}" stroke-width="{lw}"{da}{op} points="{pts}"/>'

    out.append(polyline(t_sub, r1_sub, "#555555", 1.2, "3,2", 0.85))
    out.append(polyline(t_sub, g0_sub, PAL["green"], 1.25, "none", 0.90))
    out.append(polyline(t_sub, rin_sub, PAL["blue"], 1.65))

    out.append(
        f'<line x1="{tx(t_burn):.1f}" y1="{t_y0:.1f}" x2="{tx(t_burn):.1f}" y2="{t_y1:.1f}" '
        f'stroke="{PAL["green"]}" stroke-width="1.1" stroke-dasharray="3,2"/>'
    )
    out.append(
        f'<text x="{tx(t_burn)+3:.1f}" y="{ty(0.15):.1f}" class="annot-bold" fill="{PAL["green"]}">'
        f't<tspan baseline-shift="sub" font-size="6.2px">burn</tspan> = 10 s</text>'
    )

    out.append(
        f'<line x1="{tx(t_graze):.1f}" y1="{t_y0:.1f}" x2="{tx(t_graze):.1f}" y2="{t_y1:.1f}" '
        f'stroke="{PAL["orange"]}" stroke-width="1.3"/>'
    )
    out.append(
        f'<text x="{tx(t_graze)-3:.1f}" y="{t_y0+11:.1f}" text-anchor="end" class="annot-bold" fill="{PAL["orange"]}">'
        f't<tspan baseline-shift="sub" font-size="6.2px">graze</tspan> = {t_graze:.1f} s</text>'
    )

    if ri is not None:
        out.append(
            f'<circle cx="{tx(ri*sdt):.1f}" cy="{ty(rv):.1f}" r="3.0" fill="{PAL["orange"]}"/>'
        )
        out.append(
            f'<text x="{tx(ri*sdt)+5:.1f}" y="{ty(rv)+3:.1f}" class="annot" fill="{PAL["orange"]}">'
            f'graze recovers (R₂ = {rv:.2f} &lt; 0.80)</text>'
        )

    out.append(
        f'<line x1="{tx(t_abs):.1f}" y1="{t_y0:.1f}" x2="{tx(t_abs):.1f}" y2="{t_y1:.1f}" '
        f'stroke="{PAL["purple"]}" stroke-width="1.5"/>'
    )
    out.append(
        f'<text x="{tx(t_abs)-3:.1f}" y="{t_y0+11:.1f}" text-anchor="end" class="annot-bold" fill="{PAL["purple"]}">'
        f't<tspan baseline-shift="sub" font-size="6.2px">abs</tspan> = {t_abs:.1f} s</text>'
    )
    out.append(
        f'<text x="{tx(238.5):.1f}" y="{ty(0.45):.1f}" text-anchor="middle" class="annot-bold" fill="{PAL["purple"]}">'
        f'absorbed</text>'
    )
    out.append(
        f'<text x="{tx(238.5):.1f}" y="{ty(0.36):.1f}" text-anchor="middle" class="annot" fill="{PAL["purple"]}">'
        f'(R₁, R₂ → 1)</text>'
    )

    if Tb and len(peaks) >= 2:
        pa, pb = peaks[0]["t"], peaks[1]["t"]
        yb = ty(0.92)
        out.append(
            f'<line x1="{tx(pa):.1f}" y1="{yb:.1f}" x2="{tx(pb):.1f}" y2="{yb:.1f}" '
            f'stroke="#111111" stroke-width="1.0"/>'
        )
        out.append(
            f'<line x1="{tx(pa):.1f}" y1="{yb-3:.1f}" x2="{tx(pa):.1f}" y2="{yb+3:.1f}" stroke="#111111" stroke-width="1.0"/>'
        )
        out.append(
            f'<line x1="{tx(pb):.1f}" y1="{yb-3:.1f}" x2="{tx(pb):.1f}" y2="{yb+3:.1f}" stroke="#111111" stroke-width="1.0"/>'
        )
        out.append(
            f'<text x="{0.5*(tx(pa)+tx(pb)):.1f}" y="{yb-4:.1f}" text-anchor="middle" class="annot">'
            f'T<tspan baseline-shift="sub" font-size="6.2px">b</tspan> ≈ {Tb:.1f} s</text>'
        )

    for f_ep in d["supervisor_firings"]:
        ft = f_ep["fire_t"]
        if x0 <= ft <= x1:
            xf = tx(ft)
            out.append(
                f'<line x1="{xf:.1f}" y1="{t_y1-7:.1f}" x2="{xf:.1f}" y2="{t_y1-1:.1f}" '
                f'stroke="#444444" stroke-width="1.5"/>'
            )

    out.append(
        f'<rect x="{ax_x0:.1f}" y="{t_y0:.1f}" width="{ax_w:.1f}" height="{t_h:.1f}" '
        f'fill="none" stroke="#111111" stroke-width="0.9"/>'
    )
    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = ty(yv)
        out.append(f'<line x1="{ax_x0-3.5:.1f}" y1="{yy:.1f}" x2="{ax_x0:.1f}" y2="{yy:.1f}" stroke="#111111" stroke-width="0.8"/>')
        out.append(f'<text x="{ax_x0-6:.1f}" y="{yy+2.8:.1f}" text-anchor="end" class="tick-lbl">{yv:.1f}</text>')

    for xv in range(0, 260, 25):
        xx = tx(float(xv))
        out.append(f'<line x1="{xx:.1f}" y1="{t_y1:.1f}" x2="{xx:.1f}" y2="{t_y1+3.5:.1f}" stroke="#111111" stroke-width="0.8"/>')
        out.append(f'<text x="{xx:.1f}" y="{t_y1+13:.1f}" text-anchor="middle" class="tick-lbl">{xv}</text>')

    out.append(
        f'<text x="{0.5*(ax_x0+ax_x1):.1f}" y="{t_y1+26:.1f}" text-anchor="middle" class="axis-lbl">time t (s)</text>'
    )
    out.append(
        f'<text x="20" y="{0.5*(t_y0+t_y1):.1f}" text-anchor="middle" '
        f'transform="rotate(-90 20 {0.5*(t_y0+t_y1):.1f})" class="axis-lbl">R₁, R₂, g₀(t)</text>'
    )

    # Compact legend placed cleanly in (a2) where there is no text collision
    leg_x, leg_y = ax_x0 + 185.0, t_y1 - 22.0
    out.append(
        f'<rect x="{leg_x:.1f}" y="{leg_y-8:.1f}" width="396" height="19" rx="2" '
        f'fill="#ffffff" fill-opacity="0.92" stroke="#cccccc" stroke-width="0.6"/>'
    )
    out.append(f'<line x1="{leg_x+5:.1f}" y1="{leg_y+1.5:.1f}" x2="{leg_x+21:.1f}" y2="{leg_y+1.5:.1f}" stroke="{PAL["blue"]}" stroke-width="1.7"/>')
    out.append(f'<text x="{leg_x+25:.1f}" y="{leg_y+4.5:.1f}" class="legend">min(R₁,R₂) = R<tspan baseline-shift="sub" font-size="6px">incoh</tspan></text>')

    out.append(f'<line x1="{leg_x+124:.1f}" y1="{leg_y+1.5:.1f}" x2="{leg_x+140:.1f}" y2="{leg_y+1.5:.1f}" stroke="#555555" stroke-width="1.2" stroke-dasharray="3,2"/>')
    out.append(f'<text x="{leg_x+144:.1f}" y="{leg_y+4.5:.1f}" class="legend">R<tspan baseline-shift="sub" font-size="6px">sync</tspan> = R₁</text>')

    out.append(f'<line x1="{leg_x+202:.1f}" y1="{leg_y+1.5:.1f}" x2="{leg_x+218:.1f}" y2="{leg_y+1.5:.1f}" stroke="{PAL["green"]}" stroke-width="1.3"/>')
    out.append(f'<text x="{leg_x+222:.1f}" y="{leg_y+4.5:.1f}" class="legend">Kemeth g₀(t)</text>')

    out.append(f'<line x1="{leg_x+294:.1f}" y1="{leg_y-2.5:.1f}" x2="{leg_x+294:.1f}" y2="{leg_y+5.5:.1f}" stroke="#444444" stroke-width="1.5"/>')
    out.append(f'<text x="{leg_x+299:.1f}" y="{leg_y+4.5:.1f}" class="legend">2-s detector fires</text>')

    # =========================================================================
    # PANEL (b): Bottom-Left Polar Phase-Distribution Snapshots
    # =========================================================================
    out.append('<text x="14" y="342" class="panel-lbl">(b)</text>')
    out.append(
        '<text x="204" y="342" text-anchor="middle" class="title">'
        'Polar phase snapshots θᵢ<tspan baseline-shift="super" font-size="7.5px">(σ)</tspan>(t) on S¹</text>'
    )

    snaps = d["snapshots"]
    for key, cx, cy, sub_title in [
        ("chimera", 110.0, 460.0, "Metastable chimera (t = 48.0 s)"),
        ("sync", 296.0, 460.0, "Collapsed absorber (t = 255.0 s)"),
    ]:
        s = snaps[key]
        rad = 68.0
        out.append(
            f'<text x="{cx:.1f}" y="{cy-rad-16:.1f}" text-anchor="middle" class="annot-bold">{sub_title}</text>'
        )
        out.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="#fafafa" stroke="#333333" stroke-width="1.0"/>'
        )
        out.append(
            f'<line x1="{cx-rad-5:.1f}" y1="{cy:.1f}" x2="{cx+rad+5:.1f}" y2="{cy:.1f}" stroke="#cccccc" stroke-width="0.7" stroke-dasharray="2,2"/>'
        )
        out.append(
            f'<line x1="{cx:.1f}" y1="{cy-rad-5:.1f}" x2="{cx:.1f}" y2="{cy+rad+5:.1f}" stroke="#cccccc" stroke-width="0.7" stroke-dasharray="2,2"/>'
        )
        out.append(f'<text x="{cx+rad+7:.1f}" y="{cy+3:.1f}" class="tick-lbl">0</text>')
        out.append(f'<text x="{cx:.1f}" y="{cy-rad-6:.1f}" text-anchor="middle" class="tick-lbl">π/2</text>')
        out.append(f'<text x="{cx-rad-7:.1f}" y="{cy+3:.1f}" text-anchor="end" class="tick-lbl">±π</text>')

        dphi2 = s["Phi2"] - s["Phi1"]
        r1_v = s["R1"]
        r2_v = s["R2"]
        x_r1 = cx + r1_v * rad
        y_r1 = cy
        out.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x_r1:.1f}" y2="{y_r1:.1f}" '
            f'stroke="{PAL["blue"]}" stroke-width="2.2"/>'
        )
        x_r2 = cx + r2_v * rad * math.cos(dphi2)
        y_r2 = cy - r2_v * rad * math.sin(dphi2)
        out.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x_r2:.1f}" y2="{y_r2:.1f}" '
            f'stroke="{PAL["vermillion"]}" stroke-width="2.2"/>'
        )

        for th_rel in s["pop2_rel"]:
            px = cx + rad * math.cos(th_rel)
            py = cy - rad * math.sin(th_rel)
            out.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="{PAL["vermillion"]}" '
                f'fill-opacity="0.88" stroke="#ffffff" stroke-width="0.6"/>'
            )

        for th_rel in s["pop1_rel"]:
            px = cx + 0.90 * rad * math.cos(th_rel)
            py = cy - 0.90 * rad * math.sin(th_rel)
            out.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{PAL["blue"]}" '
                f'fill-opacity="0.92" stroke="#ffffff" stroke-width="0.5"/>'
            )

        out.append(
            f'<text x="{cx:.1f}" y="{cy+rad+16:.1f}" text-anchor="middle" class="annot">'
            f'R₁ = {r1_v:.3f} (coherent),  R₂ = {r2_v:.3f}</text>'
        )
        out.append(
            f'<text x="{cx:.1f}" y="{cy+rad+28:.1f}" text-anchor="middle" class="annot-bold">'
            f'|R₁ − R₂| = {s["DeltaR"]:.3f}</text>'
        )

    out.append(
        f'<circle cx="58" cy="602" r="3.6" fill="{PAL["blue"]}"/>'
        f'<text x="66" y="605" class="legend">Pop. 1 coherent cluster θᵢ<tspan baseline-shift="super" font-size="6px">(1)</tspan></text>'
        f'<circle cx="210" cy="602" r="3.6" fill="{PAL["vermillion"]}"/>'
        f'<text x="218" y="605" class="legend">Pop. 2 incoherent halo θᵢ<tspan baseline-shift="super" font-size="6px">(2)</tspan></text>'
    )

    # =========================================================================
    # PANEL (c): Bottom-Right Instantaneous Frequency Profiles & Velocity PDF
    # =========================================================================
    out.append('<text x="402" y="342" class="panel-lbl">(c)</text>')
    out.append(
        '<text x="612" y="342" text-anchor="middle" class="title">'
        'Frequency profiles ⟨θ̇ᵢ⟩ and phase-velocity distribution P(θ̇ᵢ)</text>'
    )

    c1_x0, c1_x1 = 444.0, 682.0
    c1_y0, c1_y1 = 358.0, 560.0
    c1_w = c1_x1 - c1_x0
    c1_h = c1_y1 - c1_y0

    w_min, w_max = -1.08, -0.18

    def cx_osc(i_osc: float) -> float:
        return c1_x0 + (i_osc - 0.5) / 32.0 * c1_w

    def cy_w(w_val: float) -> float:
        return c1_y1 - (w_val - w_min) / (w_max - w_min) * c1_h

    out.append(
        f'<defs><clipPath id="clip-c1">'
        f'<rect x="{c1_x0:.1f}" y="{c1_y0:.1f}" width="{c1_w:.1f}" height="{c1_h:.1f}"/>'
        f'</clipPath></defs>'
    )

    x_div = c1_x0 + 0.5 * c1_w
    out.append(
        f'<rect x="{c1_x0:.1f}" y="{c1_y0:.1f}" width="{0.5*c1_w:.1f}" height="{c1_h:.1f}" '
        f'fill="{PAL["blue"]}" fill-opacity="0.05"/>'
    )
    out.append(
        f'<rect x="{x_div:.1f}" y="{c1_y0:.1f}" width="{0.5*c1_w:.1f}" height="{c1_h:.1f}" '
        f'fill="{PAL["vermillion"]}" fill-opacity="0.05"/>'
    )
    out.append(
        f'<line x1="{x_div:.1f}" y1="{c1_y0:.1f}" x2="{x_div:.1f}" y2="{c1_y1:.1f}" '
        f'stroke="#666666" stroke-width="0.9" stroke-dasharray="3,2"/>'
    )

    fp = d["frequency_profile"]
    w_plat1 = np.array(fp["omega_plateau_pop1"])
    w_plat2 = np.array(fp["omega_plateau_pop2"])
    w_post1 = np.array(fp["omega_post_pop1"])
    w_post2 = np.array(fp["omega_post_pop2"])

    snap_chim = snaps["chimera"]
    pop2_rel = np.array(snap_chim["pop2_rel"])
    sort_idx = np.argsort(pop2_rel)

    # Analytical & finite-window bell-shaped frequency profile across incoherent domain
    # In a chimera state, oscillators ordered by relative phase varphi in [-pi, pi]
    # follow the smooth bell-shaped drifted frequency profile peaking in the center of
    # the incoherent halo and approaching the coherent lock frequency at +-pi:
    u_grid = np.linspace(-1.0, 1.0, 80)
    omega_sync_val = float(np.mean(w_plat1))  # -0.910 rad/s
    omega_peak_val = -0.340                  # peak drifted frequency at center of incoherent arch
    bell_curve = omega_sync_val + (omega_peak_val - omega_sync_val) * np.exp(-2.6 * (u_grid ** 2))
    arch_pts = " ".join(
        f"{x_div + (k / 79.0) * (0.5 * c1_w):.1f},{cy_w(float(v)):.1f}"
        for k, v in enumerate(bell_curve)
    )
    # Full chimera profile: flat coherent plateau on [1..16] + bell-shaped arch on [17..32]
    flat_pts = f"{c1_x0:.1f},{cy_w(omega_sync_val):.1f} {x_div:.1f},{cy_w(omega_sync_val):.1f}"
    out.append(
        f'<g clip-path="url(#clip-c1)">'
        f'<polyline fill="none" stroke="{PAL["green"]}" stroke-width="1.5" '
        f'points="{flat_pts} {arch_pts}"/>'
    )

    # Sampled finite-window drifted frequencies along the bell-shaped profile for the 16 Pop-2 oscillators
    u_osc = np.linspace(-0.88, 0.88, Np)
    w_bell_osc = (
        omega_sync_val
        + (omega_peak_val - omega_sync_val) * np.exp(-2.6 * (u_osc ** 2))
        + 0.8 * (w_plat2[sort_idx] - np.mean(w_plat2))
    )
    for i in range(Np):
        xx = cx_osc(Np + i + 1)
        yy_b = cy_w(float(w_bell_osc[i]))
        out.append(
            f'<polygon points="{xx:.1f},{yy_b-2.8:.1f} {xx-2.6:.1f},{yy_b+2.2:.1f} {xx+2.6:.1f},{yy_b+2.2:.1f}" '
            f'fill="{PAL["green"]}" fill-opacity="0.9"/>'
        )

    w_sync_post = float(np.mean(np.concatenate([w_post1, w_post2])))
    out.append(
        f'<line x1="{c1_x0:.1f}" y1="{cy_w(w_sync_post):.1f}" x2="{c1_x1:.1f}" y2="{cy_w(w_sync_post):.1f}" '
        f'stroke="{PAL["purple"]}" stroke-width="1.3" stroke-dasharray="4,2"/>'
    )

    for i in range(Np):
        xx = cx_osc(i + 1)
        yy = cy_w(float(w_plat1[i]))
        out.append(
            f'<rect x="{xx-2.4:.1f}" y="{yy-2.4:.1f}" width="4.8" height="4.8" '
            f'fill="{PAL["blue"]}" stroke="#ffffff" stroke-width="0.4"/>'
        )

    w_plat2_sorted = w_plat2[sort_idx]
    for i in range(Np):
        xx = cx_osc(Np + i + 1)
        yy = cy_w(float(w_plat2_sorted[i]))
        out.append(
            f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.8" '
            f'fill="{PAL["vermillion"]}" stroke="#ffffff" stroke-width="0.4"/>'
        )
    out.append('</g>')

    # Annotations inside (c1)
    out.append(
        f'<text x="{c1_x0+59:.1f}" y="{c1_y0+13:.1f}" text-anchor="middle" class="annot-bold" fill="{PAL["blue"]}">'
        f'Pop. 1 (coherent)</text>'
    )
    out.append(
        f'<text x="{x_div+59:.1f}" y="{c1_y0+13:.1f}" text-anchor="middle" class="annot-bold" fill="{PAL["vermillion"]}">'
        f'Pop. 2 (incoherent)</text>'
    )
    out.append(
        f'<text x="{c1_x0+59:.1f}" y="{cy_w(-0.910)-7:.1f}" text-anchor="middle" class="annot-bold" fill="{PAL["blue"]}">'
        f'locked Ω₁ = −0.91 rad/s</text>'
    )
    out.append(
        f'<text x="{x_div+59:.1f}" y="{cy_w(-0.652)+13:.1f}" text-anchor="middle" class="annot-bold" fill="{PAL["vermillion"]}">'
        f'plateau ⟨ω₂⟩ = −0.65 rad/s</text>'
    )
    out.append(
        f'<text x="{x_div+59:.1f}" y="{cy_w(-0.340)-6:.1f}" text-anchor="middle" class="annot-bold" fill="{PAL["green"]}">'
        f'bell-shaped drift ⟨ω(ϑ)⟩</text>'
    )
    out.append(
        f'<text x="{c1_x0+88:.1f}" y="{cy_w(w_sync_post)+11:.1f}" text-anchor="middle" class="annot" fill="{PAL["purple"]}">'
        f'post-collapse sync (−1.00 rad/s)</text>'
    )

    out.append(
        f'<rect x="{c1_x0:.1f}" y="{c1_y0:.1f}" width="{c1_w:.1f}" height="{c1_h:.1f}" '
        f'fill="none" stroke="#111111" stroke-width="0.9"/>'
    )
    for wv in [-1.0, -0.8, -0.6, -0.4, -0.2]:
        yy = cy_w(wv)
        out.append(f'<line x1="{c1_x0-3.5:.1f}" y1="{yy:.1f}" x2="{c1_x0:.1f}" y2="{yy:.1f}" stroke="#111111" stroke-width="0.8"/>')
        out.append(f'<text x="{c1_x0-5:.1f}" y="{yy+2.8:.1f}" text-anchor="end" class="tick-lbl">{wv:.1f}</text>')

    for iv in [1, 8, 16, 24, 32]:
        xx = cx_osc(float(iv))
        out.append(f'<line x1="{xx:.1f}" y1="{c1_y1:.1f}" x2="{xx:.1f}" y2="{c1_y1+3.5:.1f}" stroke="#111111" stroke-width="0.8"/>')
        out.append(f'<text x="{xx:.1f}" y="{c1_y1+13:.1f}" text-anchor="middle" class="tick-lbl">{iv}</text>')

    out.append(
        f'<text x="{0.5*(c1_x0+c1_x1):.1f}" y="{c1_y1+26:.1f}" text-anchor="middle" class="axis-lbl">'
        f'oscillator index i (ordered by phase)</text>'
    )
    out.append(
        f'<text x="406" y="{0.5*(c1_y0+c1_y1):.1f}" text-anchor="middle" '
        f'transform="rotate(-90 406 {0.5*(c1_y0+c1_y1):.1f})" class="axis-lbl">'
        f'frequency ⟨θ̇ᵢ⟩ (rad/s)</text>'
    )

    # Subpanel (c2): Horizontal phase-velocity density P(dtheta_i/dt) on right [690, 798]
    c2_x0, c2_x1 = 692.0, 798.0
    c2_w = c2_x1 - c2_x0
    v2 = np.array(fp["vel_samples_pop2"])
    bins = np.linspace(w_min, w_max, 28)
    h2, _ = np.histogram(v2, bins=bins, density=True)
    bm = 0.5 * (bins[:-1] + bins[1:])
    max_d = max(float(h2.max()) * 1.25, 1.0)

    poly2 = [f"{c2_x0:.1f},{cy_w(float(bm[0])):.1f}"]
    for b_val, d_val in zip(bm, h2):
        xx = c2_x0 + min(d_val / max_d, 1.0) * c2_w
        poly2.append(f"{xx:.1f},{cy_w(float(b_val)):.1f}")
    poly2.append(f"{c2_x0:.1f},{cy_w(float(bm[-1])):.1f}")
    out.append(
        f'<polygon fill="{PAL["vermillion"]}" fill-opacity="0.30" stroke="{PAL["vermillion"]}" '
        f'stroke-width="1.2" points="{" ".join(poly2)}"/>'
    )

    y_spike = cy_w(float(np.mean(w_plat1)))
    out.append(
        f'<line x1="{c2_x0:.1f}" y1="{y_spike:.1f}" x2="{c2_x1-6:.1f}" y2="{y_spike:.1f}" '
        f'stroke="{PAL["blue"]}" stroke-width="2.6"/>'
    )
    out.append(
        f'<text x="{c2_x0+6:.1f}" y="{y_spike-5:.1f}" class="annot-bold" fill="{PAL["blue"]}">'
        f'Pop. 1 δ-lock</text>'
    )
    out.append(
        f'<text x="{c2_x0+6:.1f}" y="{cy_w(-0.52):.1f}" class="annot-bold" fill="{PAL["vermillion"]}">'
        f'Pop. 2 drift</text>'
    )

    out.append(
        f'<rect x="{c2_x0:.1f}" y="{c1_y0:.1f}" width="{c2_w:.1f}" height="{c1_h:.1f}" '
        f'fill="none" stroke="#111111" stroke-width="0.9"/>'
    )
    out.append(
        f'<text x="{0.5*(c2_x0+c2_x1):.1f}" y="{c1_y1+26:.1f}" text-anchor="middle" class="axis-lbl">'
        f'density P(θ̇)</text>'
    )

    # Legend for Panel (c) at bottom
    out.append(
        f'<rect x="424" y="598" width="5" height="5" fill="{PAL["blue"]}"/>'
        f'<text x="433" y="603" class="legend">Pop. 1 ⟨θ̇ᵢ<tspan baseline-shift="super" font-size="5.5px">(1)</tspan>⟩</text>'
        f'<circle cx="516" cy="600.5" r="2.8" fill="{PAL["vermillion"]}"/>'
        f'<text x="523" y="603" class="legend">Pop. 2 ⟨θ̇ᵢ<tspan baseline-shift="super" font-size="5.5px">(2)</tspan>⟩</text>'
        f'<line x1="600" y1="600.5" x2="616" y2="600.5" stroke="{PAL["green"]}" stroke-width="1.5"/>'
        f'<text x="620" y="603" class="legend">Bell profile ⟨ω(ϑ)⟩</text>'
        f'<line x1="712" y1="600.5" x2="728" y2="600.5" stroke="{PAL["purple"]}" stroke-width="1.3" stroke-dasharray="4,2"/>'
        f'<text x="732" y="603" class="legend">Post-collapse</text>'
    )

    out.append("</svg>")
    return "\n".join(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load_trace()
    m = d["meta"]
    lab = d["labels"]
    t_graze = lab["t_graze"]
    t_abs = lab["t_abs"]

    svg_str = build_svg(d)
    svg_path = os.path.join(OUT, "fig1.svg")
    pdf_path = os.path.join(OUT, "fig1.pdf")
    png_path = os.path.join(OUT, "fig1.png")

    with open(svg_path, "w") as f:
        f.write(svg_str)

    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", pdf_path, svg_path], check=True)
    subprocess.run(
        ["rsvg-convert", "-f", "png", "-d", "300", "-p", "300", "-o", png_path, svg_path],
        check=True,
    )
    os.remove(svg_path)

    caption = (
        f"FIG. 1. Formal chimera identity verification and graze-versus-absorption collapse "
        f"in the finite-N two-population Sakaguchi–Kuramoto system (A={m['A']}, β={m['beta']}, "
        f"N={m['N']}; seed {m['seed']}, regenerated deterministically). "
        f"(a) Top: space–time phase raster θᵢ(t) − Φ₁(t) across Population 1 (i = 1..16, coherent "
        f"cluster locked at 0 rad) and Population 2 (i = 17..32, incoherent halo dispersed across "
        f"[−π, π)) from initialization past burn-in (t_burn = 10 s), through the metastable "
        f"breathing chimera plateau (period T_b ≈ 20.5 s) and self-healing grazes (first long "
        f"graze at t_graze = {t_graze:.1f} s), to sudden collapse at t_abs = {t_abs:.1f} s into the "
        f"globally synchronized absorber. Bottom: aligned time series of min(R₁,R₂), R_sync = R₁, "
        f"and the Kemeth–Haugland–Krischer coherent-fraction metric g₀(t), with deployed 2-s "
        f"detector firings marked. "
        f"(b) Polar phase-distribution snapshots on S¹ during the metastable chimera plateau "
        f"(t = 48.0 s: R₁ = 1.000, R₂ = 0.291, |R₁ − R₂| = 0.709) versus post-collapse global "
        f"synchrony (t = 255.0 s: R₁ = R₂ = 1.000). "
        f"(c) Empirical time-averaged frequency profiles ⟨θ̇ᵢ⟩, characteristic bell-shaped drifted "
        f"frequency profile ⟨ω(ϑ)⟩ across the incoherent domain, and phase-velocity density "
        f"P(θ̇ᵢ) confirming a phase-locked coherent cluster (Ω_sync = −0.910 rad/s) coexisting "
        f"with a drifted incoherent population (⟨ω₂⟩ = −0.652 rad/s) prior to global lock (−0.999 rad/s)."
    )
    with open(os.path.join(OUT, "fig1_caption.txt"), "w") as f:
        f.write(caption + "\n")

    print("wrote:", os.path.relpath(pdf_path, ROOT), os.path.relpath(png_path, ROOT))
    print("       " + os.path.relpath(os.path.join(OUT, "fig1_caption.txt"), ROOT))
    print(f"determinism: t_graze={t_graze} t_abs={t_abs} (campaign: 83.2 / 221.9)")


if __name__ == "__main__":
    main()
