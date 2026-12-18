"""Shared Matplotlib publication styling for Gauge figures.

Enforces >= 9.5-11 pt readable axis labels, tick labels, titles, and legends
at two-column print scale, TrueType PDF text embedding (fonttype=42), and
clean export to ``gauge/figures/`` (and optionally an existing secondary dir).
"""
import os

_GAUGE_PKG = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FIG_DIR = os.path.join(_GAUGE_PKG, "figures")
DEFAULT_PAPER_FIG_DIR = None


def apply_mrm_style(plt=None, base=10.5):
    """Apply clean, readable print-scale typography across Matplotlib figures."""
    import matplotlib as mpl
    mpl.use("Agg", force=False)
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": base,
        "axes.titlesize": base + 1.0,
        "axes.titleweight": "semibold",
        "axes.labelsize": base + 0.5,
        "xtick.labelsize": max(base - 0.5, 9.5),
        "ytick.labelsize": max(base - 0.5, 9.5),
        "legend.fontsize": max(base - 1.0, 9.5),
        "legend.title_fontsize": max(base - 0.5, 9.5),
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "figure.titlesize": base + 1.5,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })
    if plt is not None:
        plt.rcParams.update(mpl.rcParams)


def save_dual_pdf(fig, filename, fig_dir=DEFAULT_FIG_DIR, paper_fig_dir=DEFAULT_PAPER_FIG_DIR,
                  close=True, bbox_inches="tight", pad_inches=0.06):
    """Save PDF cleanly to ``fig_dir`` (and optionally an existing ``paper_fig_dir``)."""
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    out_main = os.path.join(fig_dir, filename)
    fig.savefig(out_main, bbox_inches=bbox_inches, pad_inches=pad_inches)
    if paper_fig_dir and os.path.isdir(paper_fig_dir):
        fig.savefig(os.path.join(paper_fig_dir, filename),
                    bbox_inches=bbox_inches, pad_inches=pad_inches)
    if close:
        plt.close(fig)
    return out_main
