"""R2 Publication Figures: NLLS-vs-ML Bias & Tradeoff, T2 Mismatch, and 16-Seed Acquisition Wall.

All figures use print-scale >=9.5-11pt fonts via ``gauge.plot_style`` and export
to ``gauge/figures/``.
"""
import json
import os

import numpy as np

from gauge.plot_style import apply_mrm_style, save_dual_pdf

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RESULTS = os.path.join(_ROOT, "results")


def plot_nls_vs_ml_tradeoff():
    """Generate ``nls_vs_ml_tradeoff.pdf`` from 16-seed nls_vs_ml & multiseed JSONs."""
    import matplotlib.pyplot as plt

    bi_path = os.path.join(_RESULTS, "nls_vs_ml_multiseed.json")
    ms_path = os.path.join(_RESULTS, "multiseed.json")
    if not os.path.exists(bi_path):
        print("[r2_figures] nls_vs_ml_multiseed.json missing -> skip nls_vs_ml_tradeoff.pdf")
        return None
    agg = json.load(open(bi_path))
    e22 = agg["estimators_22b"]
    tr = agg["tradeoff"]
    ms = json.load(open(ms_path))["items"] if os.path.exists(ms_path) else {}

    apply_mrm_style(plt, base=10.5)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.7))

    bin_names = list(e22["CQR (conformalized HGB)"]["bins"].keys())
    centers = np.array([0.5 * sum(int(x) for x in bn.strip("[]").split(",")) for bn in bin_names])

    curves = [
        ("Seg-NLLS [10,100] (Split-Conf)", "Seg-NLLS (phys Split)", "#1b9e77", "-o"),
        ("Sim-NLLS [10,100] (Split-Conf)", "Sim-NLLS (phys Split)", "#d95f02", "-s"),
        ("Sim-NLLS [10,100] (Wald)", "Sim-NLLS (Wald 90%)", "#e7298a", ":^"),
        ("CQR (conformalized HGB)", "CQR (HGB)", "#2980b9", "-D"),
        ("conformalized-MDN", "Conf-MDN", "#6c3483", "-v"),
    ]

    # (a) Signed bias vs true D*
    ax1.axvspan(70, 100, color="#f2f3f4", zorder=0, label="High-$D^*$ tercile")
    ax1.axhline(0.0, ls="--", c="#333333", lw=1.0)
    for key, lbl, col, fmt in curves:
        if "Wald" in key:
            continue
        ys = np.array([e22[key]["bins"][bn]["bias"]["mean"] for bn in bin_names])
        sd = np.array([e22[key]["bins"][bn]["bias"]["sd"] for bn in bin_names])
        ax1.errorbar(centers, ys, yerr=sd, fmt=fmt, color=col, lw=1.9, ms=5.0,
                     capsize=2.5, label=lbl)
    ax1.set_xlabel(r"True $D^*$ bin ($10^{-3}\ \mathrm{mm}^2/\mathrm{s}$)")
    ax1.set_ylabel(r"Signed bias $\mathbb{E}[\hat{D}^* - D^*]$ ($10^{-3}\ \mathrm{mm}^2/\mathrm{s}$)")
    ax1.set_title("(A) Estimation Bias Across Estimators")
    ax1.set_xlim(10, 100)
    ax1.legend(loc="upper right", fontsize=9.2)
    ax1.grid(alpha=0.22)

    # (b) Realized conditional coverage vs true D*
    ax2.axvspan(70, 100, color="#f2f3f4", zorder=0)
    ax2.axhline(0.90, ls="--", c="k", lw=1.1, label="Nominal 0.90")
    for key, lbl, col, fmt in curves:
        ys = np.array([e22[key]["bins"][bn]["cov"]["mean"] for bn in bin_names])
        sd = np.array([e22[key]["bins"][bn]["cov"]["sd"] for bn in bin_names])
        ax2.errorbar(centers, ys, yerr=sd, fmt=fmt, color=col, lw=1.9, ms=5.0,
                     capsize=2.5, label=lbl)
    ax2.set_xlabel(r"True $D^*$ bin ($10^{-3}\ \mathrm{mm}^2/\mathrm{s}$)")
    ax2.set_ylabel("Realized bin coverage")
    ax2.set_title(r"(B) Conditional Coverage vs. True $D^*$")
    ax2.set_xlim(10, 100)
    ax2.set_ylim(0.25, 1.03)
    ax2.legend(loc="lower left", fontsize=9.0)
    ax2.grid(alpha=0.22)

    # (c) Empirical Coverage-Sharpness Cost (% of [10,100] domain)
    strat_cfgs = [
        ("standard_marginal", "pct_domain_clip", "Standard\nMarginal"),
        ("asymmetric_upper_tail", "pct_domain_clip", "Asym. Upper\n(90% hi-$D^*$)"),
        ("symmetric_inflation", "pct_domain_clip", "Symmetric\n(90% hi-$D^*$)"),
        ("response_dependent_mondrianY", "pct_domain_hull", "Mondrian-in-Y\n(Hull width)"),
    ]
    x = np.arange(len(strat_cfgs))
    cqr_vals = [tr["CQR"][sk][fk]["mean"] for sk, fk, _ in strat_cfgs]
    cqr_sds = [tr["CQR"][sk][fk]["sd"] for sk, fk, _ in strat_cfgs]
    mdn_vals = [tr["conformalized-MDN"][sk][fk]["mean"] for sk, fk, _ in strat_cfgs]
    mdn_sds = [tr["conformalized-MDN"][sk][fk]["sd"] for sk, fk, _ in strat_cfgs]

    w_bar = 0.34
    b1 = ax3.bar(x - w_bar / 2, cqr_vals, w_bar, yerr=cqr_sds, capsize=3,
                 color="#2980b9", label="CQR (single-echo)")
    b2 = ax3.bar(x + w_bar / 2, mdn_vals, w_bar, yerr=mdn_sds, capsize=3,
                 color="#6c3483", label="Conf-MDN (single-echo)")
    # Reference dashed line for 2D (b, TE) CQR mean width (% domain)
    me_key = "acq_full/joint-(b,TE) (22: 11bx2TE)/cqr/mean_w_Dstar"
    if me_key in ms:
        me_pct = 100.0 * ms[me_key]["mean"] / 90.0
        ax3.axhline(me_pct, ls="--", c="#1b9e77", lw=1.4,
                    label=f"2D $(b,\\mathrm{{TE}})$ CQR ({me_pct:.1f}%)")
    for rect in b1:
        ax3.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5,
                 f"{rect.get_height():.0f}%", ha="center", va="bottom", fontsize=8.8)
    for rect in b2:
        ax3.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5,
                 f"{rect.get_height():.0f}%", ha="center", va="bottom", fontsize=8.8)

    ax3.set_xticks(x)
    ax3.set_xticklabels([lbl for _, _, lbl in strat_cfgs], fontsize=9.2)
    ax3.set_ylabel(r"Mean width (% of $[10, 100]$ $D^*$ domain)")
    ax3.set_ylim(0, 96)
    ax3.set_title(r"(C) Width Cost of 90% High-$D^*$ Coverage")
    ax3.legend(loc="upper left", fontsize=8.8)
    ax3.grid(axis="y", alpha=0.22)

    fig.tight_layout()
    return save_dual_pdf(fig, "nls_vs_ml_tradeoff.pdf")


def plot_t2_mismatch_sensitivity():
    """Generate ``t2_mismatch_sensitivity.pdf`` from 16-seed multiecho_t2_mismatch.json."""
    import matplotlib.pyplot as plt

    t2_path = os.path.join(_RESULTS, "multiecho_t2_mismatch.json")
    if not os.path.exists(t2_path):
        print("[r2_figures] multiecho_t2_mismatch.json missing -> skip t2_mismatch_sensitivity.pdf")
        return None
    agg = json.load(open(t2_path))
    s3 = agg["schemes"]["joint-(b,TE) (33: 11bx3TE)"]
    s2 = agg["schemes"]["joint-(b,TE) (22: 11bx2TE)"]
    rc = agg.get("recal", {}).get("joint-(b,TE) (33: 11bx3TE)", {})

    apply_mrm_style(plt, base=10.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    pcts = [-30, -20, -10, 0, 10, 20, 30]
    tis_labels = [
        ("nominal (0%, 0%)" if p == 0 else f"tissue {p:+d}%") for p in pcts
    ]
    bld_labels = [
        ("nominal (0%, 0%)" if p == 0 else f"blood {p:+d}%") for p in pcts
    ]

    # (a) Coverage sensitivity to T2_tissue & T2_blood perturbation (+ random CV=15/25%)
    ax1.axhline(0.90, ls="--", c="k", lw=1.1, label="Nominal 0.90")
    t3_m = [s3[lbl]["cqr_marg_cov"]["mean"] for lbl in tis_labels]
    t3_ms = [s3[lbl]["cqr_marg_cov"]["sd"] for lbl in tis_labels]
    t3_h = [s3[lbl]["cqr_hi_cov"]["mean"] for lbl in tis_labels]
    t3_hs = [s3[lbl]["cqr_hi_cov"]["sd"] for lbl in tis_labels]
    t2_m = [s2[lbl]["cqr_marg_cov"]["mean"] for lbl in tis_labels]
    b3_m = [s3[lbl]["cqr_marg_cov"]["mean"] for lbl in bld_labels]

    ax1.errorbar(pcts, t3_m, yerr=t3_ms, fmt="-o", color="#c0392b", lw=2.0, capsize=3,
                 label=r"3-echo Marg. ($T_{2,\mathrm{tis}}$ shift)")
    ax1.errorbar(pcts, t3_h, yerr=t3_hs, fmt="-s", color="#8e44ad", lw=2.0, capsize=3,
                 label=r"3-echo High-$D^*$ ($T_{2,\mathrm{tis}}$ shift)")
    ax1.plot(pcts, t2_m, "--o", color="#2980b9", lw=1.8, ms=4.8,
             label=r"2-echo Marg. ($T_{2,\mathrm{tis}}$ shift)")
    ax1.plot(pcts, b3_m, ":^", color="#16a085", lw=1.9, ms=5.2,
             label=r"3-echo Marg. ($T_{2,\mathrm{bld}}$ shift)")

    # Annotate random voxel T2 CV=15%, 25% on right edge / marker strip
    r15_m = s3["voxel random T2 (CV=15%)"]["cqr_marg_cov"]["mean"]
    r25_m = s3["voxel random T2 (CV=25%)"]["cqr_marg_cov"]["mean"]
    r25_rc = rc.get("voxel random T2 (CV=25%)", {}).get("cqr_marg_cov", {}).get("mean")
    ax1.scatter([35, 39], [r15_m, r25_m], marker="D", s=55, color="#d35400", zorder=5,
                label="Random $T_2$ (CV=15%, 25%)")
    if r25_rc is not None:
        ax1.scatter([39], [r25_rc], marker="*", s=110, color="#27ae60", zorder=6,
                    label="Within-cohort recal. (CV=25%)")
    ax1.set_xticks(pcts + [35, 39])
    ax1.set_xticklabels([f"{p:+d}%" if p != 0 else "0%" for p in pcts] + ["CV15", "CV25"],
                        fontsize=9.2, rotation=20)
    ax1.set_ylabel(r"Realized $D^*$ coverage")
    ax1.set_xlabel(r"Compartmental $T_2$ mismatch (fixed nominal 50 / 150 ms assumed)")
    ax1.set_ylim(0.28, 1.03)
    ax1.set_title(r"(A) Multi-Echo $D^*$ Coverage vs. $T_2$ Mismatch")
    ax1.legend(loc="lower left", fontsize=8.6)
    ax1.grid(alpha=0.22)

    # (b) Point error (D* RMSE) and perfusion bias f under tissue vs blood T2 mismatch
    ax2_r = ax2.twinx()
    rm_t3 = [s3[lbl]["cqr_rmse_dstar"]["mean"] for lbl in tis_labels]
    rm_t2 = [s2[lbl]["cqr_rmse_dstar"]["mean"] for lbl in tis_labels]
    rm_b3 = [s3[lbl]["cqr_rmse_dstar"]["mean"] for lbl in bld_labels]
    fb_t3 = [s3[lbl]["cqr_f_bias"]["mean"] for lbl in tis_labels]
    fb_b3 = [s3[lbl]["cqr_f_bias"]["mean"] for lbl in bld_labels]

    l1, = ax2.plot(pcts, rm_t3, "-o", color="#c0392b", lw=2.0, label=r"$D^*$ RMSE: 3-echo $T_{2,\mathrm{tis}}$")
    l2, = ax2.plot(pcts, rm_t2, "--s", color="#2980b9", lw=1.8, label=r"$D^*$ RMSE: 2-echo $T_{2,\mathrm{tis}}$")
    l3, = ax2.plot(pcts, rm_b3, ":^", color="#16a085", lw=1.8, label=r"$D^*$ RMSE: 3-echo $T_{2,\mathrm{bld}}$")
    l4, = ax2_r.plot(pcts, fb_b3, "-.d", color="#d35400", lw=1.8, label=r"$f$ bias (right): $T_{2,\mathrm{bld}}$")
    l5, = ax2_r.plot(pcts, fb_t3, "-.*", color="#7f8c8d", lw=1.6, ms=6, label=r"$f$ bias (right): $T_{2,\mathrm{tis}}$")
    ax2_r.axhline(0.0, ls=":", c="#999999", lw=0.9)

    ax2.set_xticks(pcts)
    ax2.set_xticklabels([f"{p:+d}%" if p != 0 else "0%" for p in pcts], fontsize=9.5)
    ax2.set_xlabel(r"Compartmental $T_2$ mismatch (true vs. assumed)")
    ax2.set_ylabel(r"$D^*$ RMSE ($10^{-3}\ \mathrm{mm}^2/\mathrm{s}$)")
    ax2_r.set_ylabel(r"Perfusion fraction bias $\mathbb{E}[\hat{f} - f]$")
    ax2_r.set_ylim(-0.045, 0.045)
    ax2.set_ylim(10, 32)
    ax2.set_title(r"(B) $D^*$ Error & Perfusion Bias Under $T_2$ Mismatch")
    lines = [l1, l2, l3, l4, l5]
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8.6)
    ax2.grid(alpha=0.22)

    fig.tight_layout()
    return save_dual_pdf(fig, "t2_mismatch_sensitivity.pdf")


def plot_acquisition_wall_16seed():
    """Regenerate ``acquisition_wall.pdf`` with complete 16-seed error bars, width contraction, and CRLB/w."""
    import matplotlib.pyplot as plt

    ms_path = os.path.join(_RESULTS, "multiseed.json")
    if not os.path.exists(ms_path):
        return None
    it = json.load(open(ms_path))["items"]
    if "acq_full/clinical (11 b)/cqr/hi_marg" not in it:
        return None

    schemes = [
        ("clinical (11 b)", "1D\nClin."),
        ("CRLB-optimal (11 b)", "1D\nCRLB"),
        ("dense (22 b)", "1D\nDense"),
        ("joint-(b,TE) (22: 11bx2TE)", "2D\n2-TE"),
        ("joint-(b,TE) (33: 11bx3TE)", "2D\n3-TE"),
        ("joint-(b,TE) closer-T2 (22)", "2D c-$T_2$\n2-TE"),
        ("joint-(b,TE) closer-T2 (33)", "2D c-$T_2$\n3-TE"),
    ]
    apply_mrm_style(plt, base=10.2)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14.2, 4.7))
    xx = np.arange(len(schemes))
    short_lbls = [lbl for _, lbl in schemes]

    hi_m = [it[f"acq_full/{s}/cqr/hi_marg"]["mean"] for s, _ in schemes]
    hi_ms = [it[f"acq_full/{s}/cqr/hi_marg"]["sd"] for s, _ in schemes]
    hi_w = [it[f"acq_full/{s}/cqr/hi_worst"]["mean"] for s, _ in schemes]
    hi_ws = [it[f"acq_full/{s}/cqr/hi_worst"]["sd"] for s, _ in schemes]

    a1.bar(xx - 0.19, hi_m, 0.36, yerr=hi_ms, capsize=2.5, label=r"High-$D^*$ tercile", color="#7d3c98")
    a1.bar(xx + 0.19, hi_w, 0.36, yerr=hi_ws, capsize=2.5, label="Worst-SNR cell", color="#e67e22")
    a1.axhline(0.90, ls="--", c="k", lw=1.1, label="Nominal 0.90")
    a1.axvline(2.5, ls=":", c="#7f8c8d", lw=1.2)
    a1.set_xticks(xx)
    a1.set_xticklabels(short_lbls, fontsize=9.3)
    a1.set_ylabel("Realized CQR coverage")
    a1.set_ylim(0.50, 1.07)
    a1.set_title(r"(A) High-$D^*$ Conditional Coverage (16 Seeds)")
    a1.legend(loc="upper right", ncol=2, fontsize=8.6)
    a1.grid(axis="y", alpha=0.20)

    mw = [it[f"acq_full/{s}/cqr/mean_w_Dstar"]["mean"] for s, _ in schemes]
    mws = [it[f"acq_full/{s}/cqr/mean_w_Dstar"]["sd"] for s, _ in schemes]
    hi_mw = [it[f"acq_full/{s}/cqr/hi_mean_w_Dstar"]["mean"] for s, _ in schemes]
    hi_mws = [it[f"acq_full/{s}/cqr/hi_mean_w_Dstar"]["sd"] for s, _ in schemes]
    a2.bar(xx - 0.19, mw, 0.36, yerr=mws, capsize=2.5, label="Overall mean width", color="#2980b9")
    a2.bar(xx + 0.19, hi_mw, 0.36, yerr=hi_mws, capsize=2.5, label=r"High-$D^*$ width", color="#16a085")
    a2.axvline(2.5, ls=":", c="#7f8c8d", lw=1.2)
    a2.set_xticks(xx)
    a2.set_xticklabels(short_lbls, fontsize=9.3)
    a2.set_ylabel(r"Conformal $D^*$ width ($10^{-3}\ \mathrm{mm}^2/\mathrm{s}$)")
    a2.set_ylim(0, max(mw) * 1.24)
    a2.set_title(r"(B) Interval Width Contraction Across Schemes")
    a2.legend(loc="upper right", fontsize=9.0)
    a2.grid(axis="y", alpha=0.20)

    cw = [it[f"acq_full/{s}/cqr/crlb_over_width"]["mean"] for s, _ in schemes]
    cws = [it[f"acq_full/{s}/cqr/crlb_over_width"]["sd"] for s, _ in schemes]
    bar_colors = ["#16a085" if "1D" in lbl else "#2980b9" for _, lbl in schemes]
    a3.bar(xx, cw, 0.52, yerr=cws, capsize=2.5, color=bar_colors)
    a3.axhline(1.0, ls="--", c="#c0392b", lw=1.2, label="CRLB = tercile width")
    a3.axvline(2.5, ls=":", c="#7f8c8d", lw=1.2)
    for xi, val, err_v in zip(xx, cw, cws):
        a3.text(xi, val + err_v + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="semibold")
    a3.set_xticks(xx)
    a3.set_xticklabels(short_lbls, fontsize=9.3)
    a3.set_ylabel(r"High-$D^*$ CRLB($D^*$) / tercile width")
    a3.set_ylim(0, (max(v + e for v, e in zip(cw, cws))) * 1.18)
    a3.set_title(r"(C) Local $\mathrm{CRLB}(D^*)$ / Width Ratio")
    a3.legend(loc="upper right", fontsize=9.0)
    a3.grid(axis="y", alpha=0.20)

    fig.tight_layout()
    return save_dual_pdf(fig, "acquisition_wall.pdf")


def build_all():
    paths = []
    for fn in (plot_nls_vs_ml_tradeoff, plot_t2_mismatch_sensitivity, plot_acquisition_wall_16seed):
        p = fn()
        if p:
            paths.append(p)
    print("[r2_figures] built:", paths)
    return paths


if __name__ == "__main__":
    build_all()
