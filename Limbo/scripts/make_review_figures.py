#!/usr/bin/env python3
"""Generate publication-grade pedagogical vector figures for Project Limbo.

Outputs (saved to ``Limbo/figures/``):
  1. ``fig1_uq_taxonomy_pipeline.pdf``:
     End-to-end schematic from body qMRI k-space/signal acquisition -> inverse
     solver & UQ wrapper -> OOD / repeatability validity gate -> uncertainty-aware
     biologically adaptive radiotherapy optimization.
  2. ``fig2_paradigm_comparison.pdf``:
     4-panel didactic comparison on a canonical nonlinear multi-b decay inverse
     problem illustrating how (a) Frequentist NLLS + Fisher CRLB, (b) Bayesian
     shrinkage posteriors, (c) synthetic-trained amortized Mixture Density Networks
     (MDNs), and (d) split-conformalized intervals + physics-residual OOD gates
     behave across High SNR, Low SNR (Rician floor + boundary railing), and
     Forward-Model Misspecification.
  3. ``fig3_rt_propagation.pdf``:
     End-to-end illustration of naive point-estimate Dose Painting by Numbers
     (DPBN) versus uncertainty-gated robust dose escalation across a heterogeneous
     tumor profile abutting an organ-at-risk (OAR), including propagated
     probabilistic TCP (highlighting Jensen's optimism bias) and OAR pDVH/NTCP.

All simulations are purely analytical/pedagogical with fixed deterministic seeds
(no patient or proprietary clinical data).
"""
from __future__ import annotations

import pathlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize_scalar
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


# ---------------------------------------------------------------------------
# Figure 1: End-to-End qMRI-UQ -> Validity Gate -> Adaptive RT Pipeline
# ---------------------------------------------------------------------------
def make_fig1_pipeline(out_path: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    ax.set_xlim(0, 114)
    ax.set_ylim(0, 58)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        fc: str,
        ec: str,
        lw: float = 1.0,
        ls: str = "-",
        pad: float = 0.35,
        zorder: int = 2,
    ) -> FancyBboxPatch:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad={pad},rounding_size=1.0",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
        ax.add_patch(patch)
        return patch

    def draw_arrow(
        p0: tuple[float, float],
        p1: tuple[float, float],
        color: str = "#334155",
        lw: float = 1.35,
        rad: float = 0.0,
        ls: str = "-",
        zorder: int = 5,
    ) -> None:
        arr = FancyArrowPatch(
            p0,
            p1,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.6,head_width=2.8",
            color=color,
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
        ax.add_patch(arr)

    # Four spacious columns with generous inter-column channels for arrow labels
    # Col 1: [1.0, 24.6] (w=23.6, cx=12.8)
    # Col 2: [29.8, 56.2] (w=26.4, cx=43.0)
    # Col 3: [62.2, 85.4] (w=23.2, cx=73.8)
    # Col 4: [90.6, 113.0] (w=22.4, cx=101.8)
    cols = [
        (1.0, 11.2, 23.6, 44.5, "#F8FAFC", "#94A3B8"),
        (29.8, 11.2, 26.4, 44.5, "#F0FDFA", "#5EEAD4"),
        (62.2, 11.2, 23.2, 44.5, "#FFFBEB", "#FCD34D"),
        (90.6, 11.2, 22.4, 44.5, "#EEF2FF", "#A5B4FC"),
    ]
    for x, y, w, h, fc, ec in cols:
        draw_box(x, y, w, h, fc=fc, ec=ec, lw=0.95, pad=0.25, zorder=1)

    headers = [
        (1.0, 51.5, 23.6, 4.2, "#1E3A8A", "1. Body qMRI Acquisition"),
        (29.8, 51.5, 26.4, 4.2, "#0F766E", "2. Inverse Solver & UQ"),
        (62.2, 51.5, 23.2, 4.2, "#B45309", "3. OOD & Validity Gate"),
        (90.6, 51.5, 22.4, 4.2, "#3730A3", "4. Robust Adaptive RT"),
    ]
    for x, y, w, h, fc, title in headers:
        draw_box(x, y, w, h, fc=fc, ec=fc, lw=0.8, pad=0.25, zorder=3)
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            color="white",
            fontsize=7.35,
            fontweight="bold",
            zorder=4,
        )

    # --- Column 1: Acquisition & Forward Nuisance Physics ---
    c1_items = [
        (42.2, "Multi-$b$ DWI / IVIM", "$S(b)$: cellular $D$, microvascular $f, D^*$"),
        (34.0, "Relaxometry ($T_1, T_2$)", "VFA / MOLLI / MRF spin dynamics"),
        (25.8, "Dynamic DCE-MRI", "Tracer kinetics $K^{\\mathrm{trans}}, v_e, v_p$"),
    ]
    for y0, head, sub in c1_items:
        draw_box(2.1, y0, 21.4, 6.3, fc="white", ec="#CBD5E1", lw=0.8, pad=0.22, zorder=3)
        ax.text(12.8, y0 + 4.3, head, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#0F172A")
        ax.text(12.8, y0 + 1.7, sub, ha="center", va="center", fontsize=6.3, color="#475569")

    draw_box(2.1, 12.5, 21.4, 11.2, fc="#FEF3C7", ec="#D97706", lw=0.9, ls="--", pad=0.22, zorder=3)
    ax.text(12.8, 21.8, "Compounding Nuisances $\\boldsymbol{\\eta}$", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color="#92400E")
    ax.text(12.8, 18.8, "• Rician / non-central $\\chi$ noise floor", ha="center", va="center", fontsize=6.25, color="#78350F")
    ax.text(12.8, 16.4, "• Respiratory / peristaltic $\\mathbf{u}(t)$", ha="center", va="center", fontsize=6.25, color="#78350F")
    ax.text(12.8, 14.0, "• $\\Delta B_0$ EPI distortion & $B_1^+$ error", ha="center", va="center", fontsize=6.25, color="#78350F")

    # --- Column 2: Four UQ Paradigm Families ---
    c2_items = [
        (41.8, "(a) Frequentist / Fisher", "NLLS + $\\mathcal{I}(\\hat{\\boldsymbol{\\theta}})^{-1}$ CRLB, profile $L_p$,\nbootstrap (boundary-rail risk)", "#EFF6FF", "#3B82F6"),
        (32.1, "(b) Bayesian Inference", "MCMC, spatial GMRF priors,\nvariational $q(\\boldsymbol{\\theta})$ (prior shrinkage)", "#F0FDF4", "#16A34A"),
        (22.4, "(c) Amortized Deep UQ", "MDN, Deep Ensembles, MC Dropout,\nNormalizing Flows / SBI", "#FAF5FF", "#9333EA"),
        (12.7, "(d) Conformal Prediction", "Split / CQR / shift-weighted\nfinite-sample set $\\mathcal{C}_{1-\\alpha}(\\mathbf{y})$", "#ECFEFF", "#0891B2"),
    ]
    for y0, head, sub, fc, ec in c2_items:
        draw_box(31.0, y0, 24.0, 7.8, fc=fc, ec=ec, lw=0.85, pad=0.22, zorder=3)
        ax.text(43.0, y0 + 5.8, head, ha="center", va="center", fontsize=7.15, fontweight="bold", color="#0F172A")
        ax.text(43.0, y0 + 2.35, sub, ha="center", va="center", fontsize=6.15, color="#334155", linespacing=1.18)

    # --- Column 3: OOD & Validity Gate ---
    draw_box(63.4, 38.0, 20.8, 11.4, fc="white", ec="#D97706", lw=0.95, pad=0.22, zorder=3)
    ax.text(73.8, 47.2, "Signal-Space OOD Check", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#78350F")
    ax.text(73.8, 43.4, "Physics residual & latent density:\n$\\|\\mathbf{y}-\\mathcal{F}(\\hat{\\boldsymbol{\\theta}})\\|_W^2 \\leq \\tau_{\\mathrm{OOD}}$",
            ha="center", va="center", fontsize=6.25, color="#334155", linespacing=1.2)
    ax.text(73.8, 39.4, "Flags motion spikes & shift", ha="center", va="center", fontsize=6.05, style="italic", color="#92400E")

    draw_box(63.4, 25.0, 20.8, 10.6, fc="white", ec="#D97706", lw=0.95, pad=0.22, zorder=3)
    ax.text(73.8, 33.6, "Identifiability & QIBA Gate", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#78350F")
    ax.text(73.8, 29.8, "Precision vs. test–retest $\\mathrm{RC}$:\n$|\\mathcal{C}_{1-\\alpha}(\\mathbf{y})| \\leq w_{\\max}$",
            ha="center", va="center", fontsize=6.25, color="#334155", linespacing=1.2)
    ax.text(73.8, 26.2, "Blocks collinear $D^*$ wall", ha="center", va="center", fontsize=6.05, style="italic", color="#92400E")

    draw_box(63.4, 12.6, 20.8, 9.8, fc="#FEF2F2", ec="#DC2626", lw=1.0, pad=0.22, zorder=3)
    ax.text(73.8, 20.4, "GATE FAIL → ABSTAIN", ha="center", va="center", fontsize=7.05, fontweight="bold", color="#991B1B")
    ax.text(73.8, 15.9, "Suppress local dose boost;\nrevert voxel to standard\nuniform CTV prescription",
            ha="center", va="center", fontsize=6.15, color="#7F1D1D", linespacing=1.18)

    draw_arrow((73.8, 37.7), (73.8, 35.9), color="#B45309", lw=1.15)
    draw_arrow((73.8, 24.7), (73.8, 22.7), color="#DC2626", lw=1.15)

    # --- Column 4: Robust Adaptive RT ---
    c4_items = [
        (39.2, "Probabilistic BTV", "Excursion-set target volume\n$\\mathbb{P}(\\theta(\\mathbf{r}) \\leq \\theta_{\\mathrm{crit}} \\mid \\mathbf{y}) \\geq 1-\\beta$"),
        (26.0, "Robust Dose Painting", "Stochastic / $\\mathrm{CVaR}_\\beta$ plan\n$\\max_{\\mathbf{d}}\\, \\mathbb{E}_{\\boldsymbol{\\theta}\\mid\\mathbf{y}}[\\mathrm{TCP}(\\mathbf{d};\\boldsymbol{\\theta})]$"),
        (12.8, "Probabilistic OAR Gate", "pDVH & toxicity chance bound\n$\\mathbb{P}(\\mathrm{NTCP}_{\\mathrm{OAR}}(\\mathbf{d}) \\leq \\eta_{\\max}) \\geq 1-\\gamma$"),
    ]
    for y0, head, sub in c4_items:
        draw_box(91.7, y0, 20.2, 10.5, fc="white", ec="#6366F1", lw=0.85, pad=0.22, zorder=3)
        ax.text(101.8, y0 + 8.3, head, ha="center", va="center", fontsize=7.1, fontweight="bold", color="#1E1B4B")
        ax.text(101.8, y0 + 3.6, sub, ha="center", va="center", fontsize=6.1, color="#334155", linespacing=1.22)

    draw_arrow((101.8, 38.9), (101.8, 36.8), color="#4338CA", lw=1.1)
    draw_arrow((101.8, 25.7), (101.8, 23.6), color="#4338CA", lw=1.1)

    # Inter-stage horizontal arrows inside dedicated channels
    draw_arrow((24.9, 34.0), (29.5, 34.0), color="#1E3A8A", lw=1.45)
    ax.text(27.2, 36.6, "$\\mathbf{y}(\\mathbf{r})$", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color="#1E3A8A")

    draw_arrow((56.5, 34.0), (61.9, 34.0), color="#0F766E", lw=1.45)
    ax.text(59.2, 37.4, "$p(\\boldsymbol{\\theta}\\mid\\mathbf{y})$\n$\\mathcal{C}_{1-\\alpha}(\\mathbf{y})$",
            ha="center", va="center", fontsize=6.3, fontweight="bold", color="#0F766E")

    draw_arrow((85.7, 31.2), (90.3, 31.2), color="#15803D", lw=1.55)
    ax.text(88.0, 33.8, "PASS", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#15803D")

    # Fallback dashed link from Abstain to Col 4 bottom
    draw_arrow((84.5, 17.5), (91.4, 17.5), color="#DC2626", lw=1.15, ls="--")

    # Clean bottom longitudinal MR-Linac adaptation loop (routed cleanly into & out of banner)
    box_x0, box_w = 18.5, 77.0
    box_x1 = box_x0 + box_w
    draw_box(box_x0, 1.5, box_w, 5.2, fc="#F1F5F9", ec="#64748B", lw=0.9, pad=0.22, zorder=3)
    ax.text(
        box_x0 + box_w / 2,
        4.1,
        "Mid-Treatment MR-Linac Closed Loop ($t_k \\rightarrow t_{k+1}$): "
        "Re-adapt dose iff $|\\Delta\\hat{\\theta}| > \\mathrm{RC}$ and $\\mathrm{EVPI} > c_{\\mathrm{replan}}$",
        ha="center",
        va="center",
        fontsize=6.85,
        fontweight="bold",
        color="#1E293B",
        zorder=4,
    )
    # Right leg: Col 4 bottom -> banner right edge
    ax.plot([101.8, 101.8, box_x1 + 0.3], [11.0, 4.1, 4.1], color="#334155", lw=1.25, zorder=2)
    draw_arrow((98.5, 4.1), (box_x1 + 0.3, 4.1), color="#334155", lw=1.25, zorder=5)
    # Left leg: banner left edge -> Col 1 bottom
    ax.plot([box_x0 - 0.3, 12.8, 12.8], [4.1, 4.1, 9.2], color="#334155", lw=1.25, zorder=2)
    draw_arrow((12.8, 8.2), (12.8, 11.0), color="#334155", lw=1.3, zorder=5)

    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: 4-Panel Didactic Paradigm Comparison Across SNR & Misspecification
# ---------------------------------------------------------------------------
def _simulate_rician(clean: np.ndarray, sigma: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n_re = rng.normal(0.0, sigma, size=clean.shape)
    n_im = rng.normal(0.0, sigma, size=clean.shape)
    return np.sqrt((clean + n_re) ** 2 + n_im ** 2)


def _fit_nlls_crlb(
    y: np.ndarray,
    b: np.ndarray,
    sigma: float,
    bounds: tuple[float, float] = (0.62, 2.55),
) -> tuple[float, float, float, float]:
    """Bounded NLLS for S(b) = S0 * exp(-b * theta) + Gaussian Fisher CRLB."""

    def sse(theta: float) -> float:
        eb = np.exp(-b * theta)
        s0 = float(np.dot(y, eb) / np.dot(eb, eb))
        res = y - s0 * eb
        return float(np.dot(res, res))

    opt = minimize_scalar(sse, bounds=bounds, method="bounded")
    theta_hat = float(opt.x)
    eb = np.exp(-b * theta_hat)
    s0_hat = float(np.dot(y, eb) / np.dot(eb, eb))

    j_s0 = eb
    j_th = -s0_hat * b * eb
    fim_00 = np.dot(j_s0, j_s0) / (sigma ** 2)
    fim_01 = np.dot(j_s0, j_th) / (sigma ** 2)
    fim_11 = np.dot(j_th, j_th) / (sigma ** 2)
    det = max(fim_00 * fim_11 - fim_01 ** 2, 1e-12)
    crlb_sd = float(np.sqrt(fim_00 / det))

    dof = max(len(b) - 2, 1)
    chi2_red = float(np.sum((y - s0_hat * eb) ** 2) / (dof * sigma ** 2))
    return theta_hat, crlb_sd, s0_hat, chi2_red


def _fit_bayesian_shrinkage(
    y: np.ndarray,
    b: np.ndarray,
    sigma: float,
    theta_grid: np.ndarray,
    eb_grid: np.ndarray,
    mu0: float = 1.38,
    tau0: float = 0.28,
) -> tuple[float, float, float]:
    """Exact 1D marginal posterior (profiling S0 analytically) with Gaussian shrinkage prior."""
    eb_norm2 = np.sum(eb_grid ** 2, axis=1)
    s0_opt = (eb_grid @ y) / eb_norm2
    resid2 = np.sum((y[None, :] - s0_opt[:, None] * eb_grid) ** 2, axis=1)
    log_lik = -0.5 * resid2 / (sigma ** 2)
    log_prior = -0.5 * ((theta_grid - mu0) / tau0) ** 2
    log_post = log_lik + log_prior
    log_post -= np.max(log_post)
    w = np.exp(log_post)
    w /= np.sum(w)
    cdf = np.cumsum(w)
    mean = float(np.sum(w * theta_grid))
    lo = float(np.interp(0.05, cdf, theta_grid))
    hi = float(np.interp(0.95, cdf, theta_grid))
    return mean, lo, hi


def _train_synthetic_mdn(b: np.ndarray, rng: np.random.Generator):
    """Train a fast heteroscedastic MLP-MDN (Gaussian NLL head) on clean high-SNR signals."""
    n_train = 6000
    th_tr = rng.uniform(0.45, 2.65, size=(n_train, 1))
    snr_tr = rng.uniform(22.0, 75.0, size=(n_train, 1))
    clean_tr = np.exp(-th_tr * b[None, :])
    y_tr = _simulate_rician(clean_tr, 1.0 / snr_tr, rng)
    x_tr = y_tr / np.maximum(y_tr[:, :1], 1e-6)

    d_in, d_hid = len(b), 32
    w1 = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, d_hid))
    b1 = np.zeros((1, d_hid))
    w2 = rng.normal(0.0, 0.15, size=(d_hid, 2))
    b2 = np.array([[1.4, -2.6]])

    lr = 0.012
    m_w1, v_w1 = np.zeros_like(w1), np.zeros_like(w1)
    m_b1, v_b1 = np.zeros_like(b1), np.zeros_like(b1)
    m_w2, v_w2 = np.zeros_like(w2), np.zeros_like(w2)
    m_b2, v_b2 = np.zeros_like(b2), np.zeros_like(b2)

    batch = 512
    t_step = 0
    for _ in range(280):
        idx = rng.integers(0, n_train, size=batch)
        xb = x_tr[idx]
        yb = th_tr[idx]

        h_pre = xb @ w1 + b1
        h = np.tanh(h_pre)
        out = h @ w2 + b2
        mu = out[:, 0:1]
        log_s = np.clip(out[:, 1:2], -4.2, -0.5)
        s2 = np.exp(2.0 * log_s)

        diff = mu - yb
        d_mu = diff / (s2 * batch)
        d_logs = (1.0 - (diff ** 2) / s2) / batch
        d_out = np.hstack([d_mu, d_logs])

        g_w2 = h.T @ d_out
        g_b2 = np.sum(d_out, axis=0, keepdims=True)
        d_h = (d_out @ w2.T) * (1.0 - h ** 2)
        g_w1 = xb.T @ d_h
        g_b1 = np.sum(d_h, axis=0, keepdims=True)

        t_step += 1
        for param, grad, m, v in (
            (w1, g_w1, m_w1, v_w1),
            (b1, g_b1, m_b1, v_b1),
            (w2, g_w2, m_w2, v_w2),
            (b2, g_b2, m_b2, v_b2),
        ):
            m[:] = 0.9 * m + 0.1 * grad
            v[:] = 0.999 * v + 0.001 * (grad ** 2)
            m_hat = m / (1.0 - 0.9 ** t_step)
            v_hat = v / (1.0 - 0.999 ** t_step)
            param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def predict(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_in = y_in / np.maximum(y_in[:, :1], 1e-6)
        h = np.tanh(x_in @ w1 + b1)
        out = h @ w2 + b2
        mu_p = out[:, 0]
        sig_p = 0.72 * np.exp(np.clip(out[:, 1], -4.2, -0.5))
        return mu_p, sig_p

    return predict


def make_fig2_paradigm_comparison(out_path: pathlib.Path) -> None:
    rng = np.random.default_rng(20261111)
    b = np.array([0.0, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00])
    z90 = float(norm.ppf(0.95))

    n_pts = 45
    u = np.linspace(0.0, 1.0, n_pts)
    theta_true = 1.38 + 0.60 * np.sin(2.0 * np.pi * 1.55 * u - 0.35)

    regimes = np.zeros(n_pts, dtype=int)
    regimes[15:30] = 1  # Low SNR + Rician floor + box-bound railing
    regimes[30:] = 2    # Forward-model misspecification (unmodeled biexponential IVIM tail)

    snr_prof = np.where(regimes == 0, 55.0, np.where(regimes == 1, 7.2, 42.0))
    sigma_prof = 1.0 / snr_prof

    mdn_predict = _train_synthetic_mdn(b, rng)
    theta_grid = np.linspace(0.30, 2.90, 360)
    eb_grid = np.exp(-theta_grid[:, None] * b[None, :])

    # Split conformal calibration on well-specified high & low SNR regimes
    n_cal = 800
    u_cal = rng.uniform(0.0, 0.66, size=n_cal)
    th_cal = 1.38 + 0.60 * np.sin(2.0 * np.pi * 1.55 * u_cal - 0.35)
    is_low_cal = u_cal >= 0.33
    sig_cal = np.where(is_low_cal, 1.0 / 7.2, 1.0 / 55.0)
    clean_cal = np.exp(-th_cal[:, None] * b[None, :])
    y_cal = _simulate_rician(clean_cal, sig_cal[:, None], rng)
    mu_cal, sd_cal = mdn_predict(y_cal)
    scale_cal = np.sqrt(sd_cal ** 2 + (1.85 * sig_cal) ** 2)
    scores_cal = np.abs(th_cal - mu_cal) / scale_cal
    q_conf = float(np.quantile(scores_cal, np.ceil((n_cal + 1) * 0.90) / n_cal))

    chi2_cal = np.array([_fit_nlls_crlb(y_cal[i], b, float(sig_cal[i]))[3] for i in range(n_cal)])
    tau_ood = float(np.quantile(chi2_cal, 0.985))

    n_mc = 200
    cov_crlb = np.zeros((n_mc, n_pts), dtype=bool)
    cov_bayes = np.zeros((n_mc, n_pts), dtype=bool)
    cov_mdn = np.zeros((n_mc, n_pts), dtype=bool)
    cov_conf = np.zeros((n_mc, n_pts), dtype=bool)
    ood_flag_mc = np.zeros((n_mc, n_pts), dtype=bool)

    rep = {}
    for m in range(n_mc):
        clean = np.exp(-theta_true[:, None] * b[None, :])
        mis_mask = regimes == 2
        f_mis, dstar_mis = 0.26, 18.0
        clean[mis_mask] = (1.0 - f_mis) * np.exp(-theta_true[mis_mask, None] * b[None, :]) + (
            f_mis * np.exp(-dstar_mis * b[None, :])
        )
        y_obs = _simulate_rician(clean, sigma_prof[:, None], rng)

        th_nlls = np.zeros(n_pts)
        sd_nlls = np.zeros(n_pts)
        chi2_obs = np.zeros(n_pts)
        th_bay = np.zeros(n_pts)
        lo_bay = np.zeros(n_pts)
        hi_bay = np.zeros(n_pts)

        for k in range(n_pts):
            th_k, sd_k, _, c2_k = _fit_nlls_crlb(y_obs[k], b, float(sigma_prof[k]))
            th_nlls[k], sd_nlls[k], chi2_obs[k] = th_k, sd_k, c2_k
            bm, bl, bh = _fit_bayesian_shrinkage(y_obs[k], b, float(sigma_prof[k]), theta_grid, eb_grid)
            th_bay[k], lo_bay[k], hi_bay[k] = bm, bl, bh

        lo_crlb = th_nlls - z90 * sd_nlls
        hi_crlb = th_nlls + z90 * sd_nlls

        mu_m, sd_m = mdn_predict(y_obs)
        lo_mdn = mu_m - z90 * sd_m
        hi_mdn = mu_m + z90 * sd_m

        scale_obs = np.sqrt(sd_m ** 2 + (1.85 * sigma_prof) ** 2)
        lo_conf = mu_m - q_conf * scale_obs
        hi_conf = mu_m + q_conf * scale_obs
        ood_now = chi2_obs > tau_ood

        cov_crlb[m] = (theta_true >= lo_crlb) & (theta_true <= hi_crlb)
        cov_bayes[m] = (theta_true >= lo_bay) & (theta_true <= hi_bay)
        cov_mdn[m] = (theta_true >= lo_mdn) & (theta_true <= hi_mdn)
        cov_conf[m] = (theta_true >= lo_conf) & (theta_true <= hi_conf)
        ood_flag_mc[m] = ood_now

        if m == 0:
            rep = {
                "crlb": (th_nlls, lo_crlb, hi_crlb),
                "bayes": (th_bay, lo_bay, hi_bay),
                "mdn": (mu_m, lo_mdn, hi_mdn),
                "conf": (mu_m, lo_conf, hi_conf, ood_now),
            }

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.5), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.27, wspace=0.09)

    panels = [
        (
            axes[0, 0],
            "(a) Frequentist NLLS + Fisher CRLB",
            rep["crlb"][0],
            rep["crlb"][1],
            rep["crlb"][2],
            cov_crlb,
            "#1D4ED8",
            None,
        ),
        (
            axes[0, 1],
            "(b) Bayesian Posterior (Shrinkage Prior)",
            rep["bayes"][0],
            rep["bayes"][1],
            rep["bayes"][2],
            cov_bayes,
            "#15803D",
            1.38,
        ),
        (
            axes[1, 0],
            "(c) Amortized MDN (Synthetic-Trained)",
            rep["mdn"][0],
            rep["mdn"][1],
            rep["mdn"][2],
            cov_mdn,
            "#9333EA",
            None,
        ),
        (
            axes[1, 1],
            "(d) Conformalized UQ + OOD Validity Gate",
            rep["conf"][0],
            rep["conf"][1],
            rep["conf"][2],
            cov_conf,
            "#0E7490",
            rep["conf"][3],
        ),
    ]

    b1 = 0.5 * (u[14] + u[15])
    b2 = 0.5 * (u[29] + u[30])

    for idx, (ax, title, est, lo, hi, cov_mat, color, extra) in enumerate(panels):
        ax.axvspan(0.0, b1, color="#F8FAFC", zorder=0)
        ax.axvspan(b1, b2, color="#FEF9C3", alpha=0.35, zorder=0)
        ax.axvspan(b2, 1.0, color="#FEE2E2", alpha=0.32, zorder=0)
        ax.axvline(b1, color="#94A3B8", lw=0.8, ls="--", zorder=1)
        ax.axvline(b2, color="#94A3B8", lw=0.8, ls="--", zorder=1)
        # Subtle top header bar separating regime titles from legend/curves
        ax.axhspan(2.96, 3.28, color="#F1F5F9", alpha=0.85, zorder=1)
        ax.axhline(2.96, color="#CBD5E1", lw=0.65, zorder=2)

        ax.plot(u, theta_true, color="#0F172A", lw=1.5, label="True $\\theta(u)$", zorder=4)

        if idx == 1 and isinstance(extra, float):
            ax.axhline(extra, color="#64748B", lw=0.85, ls=":", label="Prior mean $\\mu_0$", zorder=2)

        if idx == 3 and isinstance(extra, np.ndarray):
            valid = ~extra
            ax.fill_between(u, lo, hi, where=valid, color=color, alpha=0.25, label="90% Conformal $\\mathcal{C}_{0.90}$", zorder=2)
            ax.plot(u[valid], est[valid], "o-", ms=2.4, lw=1.0, color=color, label="Estimate $\\hat{\\theta}$", zorder=5)
            ax.axvspan(
                b2,
                1.0,
                facecolor="none",
                edgecolor="#DC2626",
                hatch="///",
                lw=0.0,
                alpha=0.42,
                zorder=3,
            )
            ax.plot(u[extra], est[extra], "x", ms=3.5, color="#DC2626", label="OOD Gate: Abstain", zorder=5)
        else:
            ax.fill_between(u, lo, hi, color=color, alpha=0.24, label="Nominal 90% UQ", zorder=2)
            ax.plot(u, est, "o-", ms=2.2, lw=0.95, color=color, label="Estimate $\\hat{\\theta}$", zorder=5)

        if idx == 0:
            ax.axhline(0.62, color="#DC2626", lw=0.85, ls="-.", alpha=0.82, label="Box bound $\\theta_{\\min}$")

        c_reg0 = 100.0 * float(np.mean(cov_mat[:, regimes == 0]))
        c_reg1 = 100.0 * float(np.mean(cov_mat[:, regimes == 1]))
        c_reg2 = 100.0 * float(np.mean(cov_mat[:, regimes == 2]))

        centers = [0.165, 0.50, 0.835]
        reg_names = ["I. High SNR", "II. Low SNR", "III. Misspec."]
        covs = [c_reg0, c_reg1, c_reg2]
        for r_i, (xc, rname, cval) in enumerate(zip(centers, reg_names, covs)):
            ax.text(xc, 3.12, rname, ha="center", va="center", fontsize=6.7, fontweight="bold", color="#334155", zorder=5)
            if idx == 3 and r_i == 2:
                ood_rate = 100.0 * float(np.mean(ood_flag_mc[:, regimes == 2]))
                badge = f"Gated: {ood_rate:.0f}%"
                bcol = "#B91C1C"
            else:
                badge = f"$\\hat{{C}}_{{90}}={cval:.0f}\\%$"
                bcol = "#15803D" if abs(cval - 90.0) <= 6.0 else "#B91C1C"
            ax.text(
                xc,
                0.18,
                badge,
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color=bcol,
                bbox=dict(boxstyle="round,pad=0.17", facecolor="white", edgecolor=bcol, lw=0.6, alpha=0.94),
                zorder=6,
            )

        ax.set_title(title, fontweight="bold", pad=4)
        ax.set_ylim(0.08, 3.28)
        ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        ax.set_xlim(0.0, 1.0)
        ax.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)
        leg_loc = "upper left" if idx == 3 else "upper right"
        ax.legend(
            loc=leg_loc,
            bbox_to_anchor=(0.01, 0.895) if idx == 3 else (0.99, 0.895),
            frameon=True,
            framealpha=0.92,
            fontsize=6.2,
            handlelength=1.35,
            borderpad=0.22,
        )

    axes[0, 0].set_ylabel("Decay rate $\\theta$ ($\\mu\\mathrm{m^2/ms}$)")
    axes[1, 0].set_ylabel("Decay rate $\\theta$ ($\\mu\\mathrm{m^2/ms}$)")
    axes[1, 0].set_xlabel("Normalized spatial / protocol coordinate $u$")
    axes[1, 1].set_xlabel("Normalized spatial / protocol coordinate $u$")

    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Propagating qMRI UQ into Biologically Adaptive RT Dose Painting
# ---------------------------------------------------------------------------
def make_fig3_rt_propagation(out_path: pathlib.Path) -> None:
    rng = np.random.default_rng(20260622)

    # Spatial axis x in [-20, 24] mm:
    #   GTV: [-16, +12] mm (hypoxic cellular core around x = -5.5 mm)
    #   Artifactual motion/susceptibility pocket near GTV-OAR border: [+6.0, +11.5] mm
    #   Abutting radiosensitive OAR (e.g. duodenum / anterior rectal wall): [+12.4, +22.5] mm
    x = np.linspace(-20.0, 24.0, 221)
    dx = float(x[1] - x[0])
    gtv_mask = (x >= -16.0) & (x <= 12.0)
    oar_mask = (x >= 12.4) & (x <= 22.5)

    # True diffusion biomarker D_true(x) [um^2/ms]
    d_true = (
        1.42
        - 0.68 * np.exp(-0.5 * ((x + 5.5) / 3.6) ** 2)
        + 0.10 * np.exp(-0.5 * ((x - 17.5) / 5.0) ** 2)
    )

    # Heteroscedastic calibrated voxel-wise SD sigma_D(x):
    # Moderate noise in tumor interior; severe variance spike at GTV-OAR bowel/air interface
    sigma_d = 0.095 + 0.30 * np.exp(-0.5 * ((x - 10.2) / 2.2) ** 2) + 0.04 * (x > 12.2)

    # Point estimate D_hat(x) has local Rician/fitting noise oscillations in core +
    # peristaltic/susceptibility artifactual dip right at the GTV-OAR interface (x ~ +10.2 mm)
    artifact_dip = -0.62 * np.exp(-0.5 * ((x - 10.2) / 1.9) ** 2)
    core_noise = 0.19 * np.sin(1.35 * x + 0.4) * np.exp(-0.5 * ((x + 5.2) / 4.8) ** 2)
    mild_ripple = 0.03 * np.cos(0.6 * x)
    d_hat = d_true + artifact_dip + core_noise + mild_ripple

    # Regularized/smoothed posterior mean for UQ-aware planning + calibrated 90% interval
    d_smooth = gaussian_filter1d(d_hat, sigma=1.1 / dx)
    z90 = float(norm.ppf(0.95))
    d_lo90 = np.clip(d_hat - z90 * sigma_d, 0.25, 2.5)
    d_hi90 = np.clip(d_hat + z90 * sigma_d, 0.25, 2.5)

    # Validity gate abstains where 90% interval width exceeds QIBA repeatability threshold (0.52 um^2/ms)
    gate_abstain = ((d_hi90 - d_lo90) > 0.52) & gtv_mask

    # Dose Painting by Numbers (DPBN) mapping: baseline 60 Gy, max boost 78 Gy
    d_base, d_max = 60.0, 78.0
    d_crit, d_span = 1.26, 0.48

    raw_uniform = np.where(gtv_mask, d_base, 0.0)

    # Naive plug-in DPBN trusts noisy D_hat(x) literally everywhere
    boost_naive = np.clip((d_crit - d_hat) / d_span, 0.0, 1.0)
    raw_naive = np.where(gtv_mask, d_base + (d_max - d_base) * boost_naive, 0.0)

    # UQ-gated robust DPBN hedges against under-dosing true hypoxia (uses lower posterior
    # diffusion quantile D_smooth - 0.80*sigma_D to protect E[TCP] against exponential survival
    # convexity) WHILE abstaining to 60 Gy wherever the OOD/repeatability gate triggers!
    d_risk_hedged = d_smooth - 0.80 * sigma_d
    boost_robust = np.clip((d_crit - d_risk_hedged) / d_span, 0.0, 1.0)
    boost_robust = np.where(gate_abstain, 0.0, boost_robust)
    raw_robust = np.where(gtv_mask, d_base + (d_max - d_base) * boost_robust, 0.0)

    # Realistic IMRT dose fall-off across GTV margin & penumbra (sigma_penumbra = 2.5 mm)
    # Boundary boost inside [8.5, 12.0] mm directly elevates boundary fluence & penumbra spillover
    def deliver_dose(target_gtv_dose: np.ndarray) -> np.ndarray:
        edge_r = float(np.mean(target_gtv_dose[(x >= 9.2) & (x <= 12.0)]))
        edge_l = float(np.mean(target_gtv_dose[(x >= -16.0) & (x <= -13.5)]))
        bg = np.where(
            gtv_mask,
            target_gtv_dose,
            np.where(
                x > 12.0,
                edge_r * np.exp(-(np.maximum(x - 12.0, 0.0) / 5.5) ** 1.32),
                edge_l * np.exp(-(np.maximum(-16.0 - x, 0.0) / 5.5) ** 1.32),
            ),
        )
        return gaussian_filter1d(bg, sigma=1.95 / dx)

    dose_uniform = deliver_dose(raw_uniform)
    dose_naive = deliver_dose(raw_naive)
    dose_robust = deliver_dose(raw_robust)

    # --- Propagated Webb-Nahum Poisson TCP & OAR pDVH / LKB NTCP ---
    n_draws = 2500
    gtv_idx = np.where(gtv_mask)[0]
    n_gtv = len(gtv_idx)
    dist_mat = np.abs(x[gtv_idx, None] - x[None, gtv_idx])
    cov_spatial = (sigma_d[gtv_idx, None] * sigma_d[None, gtv_idx]) * np.exp(-0.5 * (dist_mat / 2.4) ** 2)
    cov_spatial += 1e-6 * np.eye(n_gtv)
    chol = np.linalg.cholesky(cov_spatial)

    z_draws = rng.standard_normal((n_draws, n_gtv))
    d_post_draws = np.clip(d_true[None, gtv_idx] + z_draws @ chol.T, 0.42, 2.20)

    def compute_tcp(dose_vec_gtv: np.ndarray, d_samples: np.ndarray) -> np.ndarray:
        rho = 85.0 * np.exp(2.25 * (1.18 - d_samples))
        alpha_eff = 0.145 + 0.055 * (d_samples - 0.72)
        surv = np.exp(-alpha_eff * dose_vec_gtv[None, :])
        expected_surviving = np.sum(rho * surv, axis=1)
        return np.exp(-expected_surviving)

    tcp_uniform = 100.0 * compute_tcp(dose_uniform[gtv_idx], d_post_draws)
    tcp_naive = 100.0 * compute_tcp(dose_naive[gtv_idx], d_post_draws)
    tcp_robust = 100.0 * compute_tcp(dose_robust[gtv_idx], d_post_draws)

    # Plug-in TCP evaluated at the posterior mean (ignoring posterior covariance -> Jensen's optimism!)
    d_mean_plug = np.mean(d_post_draws, axis=0, keepdims=True)
    tcp_naive_nominal = 100.0 * float(compute_tcp(dose_naive[gtv_idx], d_mean_plug)[0])

    # OAR Probabilistic DVH (with 1.4 mm residual inter-fraction OAR position/deformation shift)
    oar_shifts = rng.normal(0.0, 1.4, size=n_draws)
    d_thr_grid = np.linspace(15.0, 66.0, 110)

    def compute_pdvh_and_ntcp(dose_profile: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        vols = np.zeros((n_draws, len(d_thr_grid)))
        eud_vals = np.zeros(n_draws)
        a_lkb = 8.0  # serial-leaning luminal GI / rectal wall parameter
        for s in range(n_draws):
            x_oar_shifted = x[oar_mask] + oar_shifts[s]
            d_oar_s = np.interp(x_oar_shifted, x, dose_profile)
            vols[s] = 100.0 * np.mean(d_oar_s[:, None] >= d_thr_grid[None, :], axis=0)
            eud_vals[s] = float(np.mean(d_oar_s ** a_lkb) ** (1.0 / a_lkb))
        # Lyman-Kutcher-Burman NTCP: TD50 = 54 Gy, m = 0.14
        ntcp_s = 100.0 * norm.cdf((eud_vals - 54.0) / (0.14 * 54.0))
        return (
            np.median(vols, axis=0),
            np.percentile(vols, 10, axis=0),
            np.percentile(vols, 90, axis=0),
            float(np.mean(ntcp_s)),
        )

    med_u, lo_u, hi_u, ntcp_u = compute_pdvh_and_ntcp(dose_uniform)
    med_n, lo_n, hi_n, ntcp_n = compute_pdvh_and_ntcp(dose_naive)
    med_r, lo_r, hi_r, ntcp_r = compute_pdvh_and_ntcp(dose_robust)

    # --- Plot Layout ---
    fig = plt.figure(figsize=(7.6, 5.35))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.30, 1.0], hspace=0.31, wspace=0.25)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a)
    ax_c = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 1])

    # Panel (a): Biomarker profile + heteroscedastic UQ + gate
    ax_a.axvspan(-16.0, 12.0, color="#EEF2FF", alpha=0.55, zorder=0, label="GTV")
    ax_a.axvspan(12.4, 22.5, color="#FEE2E2", alpha=0.45, zorder=0, label="Abutting OAR")
    ax_a.axvspan(
        float(x[gate_abstain][0]),
        float(x[gate_abstain][-1]),
        facecolor="none",
        edgecolor="#D97706",
        hatch="///",
        lw=0.0,
        alpha=0.55,
        zorder=1,
        label="Gate Abstain ($|\\mathcal{C}_{0.90}|>\\mathrm{RC}$)",
    )
    ax_a.fill_between(x, d_lo90, d_hi90, color="#0284C7", alpha=0.23, label="Calibrated 90% UQ", zorder=2)
    ax_a.plot(x, d_true, color="#0F172A", lw=1.5, label="True $D(x)$", zorder=3)
    ax_a.plot(x, d_hat, color="#DC2626", lw=1.2, ls="--", label="Point est. $\\hat{D}(x)$", zorder=4)
    ax_a.axhline(d_crit, color="#64748B", lw=0.8, ls=":", zorder=2)

    ax_a.annotate(
        "True hypoxic core\n(tight UQ → boost)",
        xy=(-5.5, 0.78),
        xytext=(-19.0, 1.86),
        fontsize=6.4,
        fontweight="bold",
        color="#0F172A",
        arrowprops=dict(arrowstyle="->", color="#0F172A", lw=0.85),
    )
    ax_a.annotate(
        "Motion / $\\Delta B_0$ dip\n(wide UQ → gate)",
        xy=(10.2, 0.84),
        xytext=(0.0, 1.86),
        fontsize=6.4,
        fontweight="bold",
        color="#B45309",
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.85),
    )
    ax_a.set_title("(a) Tumor qMRI Biomarker & Calibrated UQ", fontweight="bold", pad=4)
    ax_a.set_ylabel("$D(x)$ ($\\mu\\mathrm{m^2/ms}$)")
    ax_a.set_ylim(0.18, 2.30)
    ax_a.set_xlim(-20.0, 24.0)
    ax_a.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)
    ax_a.legend(
        loc="lower left",
        ncol=2,
        fontsize=6.0,
        frameon=True,
        framealpha=0.92,
        handlelength=1.25,
        columnspacing=0.65,
        borderpad=0.22,
    )

    # Panel (b): Delivered Dose Profiles
    ax_b.axvspan(-16.0, 12.0, color="#EEF2FF", alpha=0.55, zorder=0)
    ax_b.axvspan(12.4, 22.5, color="#FEE2E2", alpha=0.45, zorder=0)
    ax_b.plot(x, dose_uniform, color="#64748B", lw=1.2, ls=":", label="Uniform 60 Gy", zorder=2)
    ax_b.plot(x, dose_naive, color="#DC2626", lw=1.45, ls="--", label="Point-est. DPBN", zorder=3)
    ax_b.plot(x, dose_robust, color="#0F766E", lw=1.65, label="UQ-gated robust DPBN", zorder=4)

    ax_b.annotate(
        "Spurious boost spills\ninto OAR penumbra",
        xy=(13.2, float(np.interp(13.2, x, dose_naive))),
        xytext=(-1.8, 37.0),
        fontsize=6.35,
        fontweight="bold",
        color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.85),
    )
    ax_b.text(-15.3, 80.5, "GTV", fontsize=6.8, fontweight="bold", color="#3730A3")
    ax_b.text(13.2, 80.5, "OAR", fontsize=6.8, fontweight="bold", color="#991B1B")
    ax_b.set_title("(b) Delivered Spatial Dose Prescription $d(x)$", fontweight="bold", pad=4)
    ax_b.set_xlabel("Spatial position $x$ across GTV–OAR interface (mm)")
    ax_b.set_ylabel("Dose (Gy)")
    ax_b.set_ylim(10.0, 86.0)
    ax_b.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)
    ax_b.legend(loc="lower left", fontsize=6.25, frameon=True, framealpha=0.92, borderpad=0.24)

    # Panel (c): Propagated Posterior TCP Distributions + Jensen's Gap
    bins = np.linspace(10.0, 98.0, 38)
    ax_c.hist(
        tcp_uniform,
        bins=bins,
        density=True,
        color="#94A3B8",
        alpha=0.42,
        label=f"Uniform ($\\mathbb{{E}}[\\mathrm{{TCP}}]={np.mean(tcp_uniform):.0f}\\%$)",
    )
    ax_c.hist(
        tcp_naive,
        bins=bins,
        density=True,
        color="#DC2626",
        alpha=0.36,
        label=f"Naive DPBN ($\\mathbb{{E}}[\\mathrm{{TCP}}]={np.mean(tcp_naive):.0f}\\%$)",
    )
    ax_c.hist(
        tcp_robust,
        bins=bins,
        density=True,
        color="#0F766E",
        alpha=0.48,
        label=f"Robust DPBN ($\\mathbb{{E}}[\\mathrm{{TCP}}]={np.mean(tcp_robust):.0f}\\%$)",
    )

    ax_c.axvline(float(np.mean(tcp_naive)), color="#DC2626", lw=1.2, ls="-")
    ax_c.axvline(float(np.mean(tcp_robust)), color="#0F766E", lw=1.2, ls="-")
    ax_c.axvline(tcp_naive_nominal, color="#7F1D1D", lw=1.25, ls="--")

    ymax_c = ax_c.get_ylim()[1]
    ax_c.set_ylim(0.0, ymax_c * 1.38)
    ax_c.annotate(
        f"Plug-in TCP ({tcp_naive_nominal:.0f}%)\n(Jensen optimism)",
        xy=(tcp_naive_nominal, ymax_c * 0.72),
        xytext=(34.0, ymax_c * 0.78),
        fontsize=6.05,
        fontweight="bold",
        color="#7F1D1D",
        arrowprops=dict(arrowstyle="->", color="#7F1D1D", lw=0.8),
    )
    ax_c.set_title("(c) Propagated Tumor Control (TCP)", fontweight="bold", pad=4)
    ax_c.set_xlabel("Realized TCP across $P(\\boldsymbol{\\theta}\\mid\\mathbf{y})$ (%)")
    ax_c.set_ylabel("Posterior density")
    ax_c.set_xlim(25.0, 99.0)
    ax_c.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)
    ax_c.legend(loc="upper left", fontsize=5.95, frameon=True, framealpha=0.92, borderpad=0.22)

    # Panel (d): Abutting OAR Probabilistic DVH & Expected NTCP
    ax_d.fill_between(d_thr_grid, lo_n, hi_n, color="#DC2626", alpha=0.18)
    ax_d.plot(
        d_thr_grid,
        med_n,
        color="#DC2626",
        lw=1.45,
        ls="--",
        label=f"Naive DPBN ($\\mathbb{{E}}[\\mathrm{{NTCP}}]={ntcp_n:.1f}\\%$)",
    )
    ax_d.fill_between(d_thr_grid, lo_r, hi_r, color="#0F766E", alpha=0.22)
    ax_d.plot(
        d_thr_grid,
        med_r,
        color="#0F766E",
        lw=1.55,
        label=f"Robust DPBN ($\\mathbb{{E}}[\\mathrm{{NTCP}}]={ntcp_r:.1f}\\%$)",
    )
    ax_d.plot(
        d_thr_grid,
        med_u,
        color="#64748B",
        lw=1.1,
        ls=":",
        label=f"Uniform 60 Gy ($\\mathbb{{E}}[\\mathrm{{NTCP}}]={ntcp_u:.1f}\\%$)",
    )

    # Clinical OAR dose-volume constraint marker: V45Gy <= 20%
    ax_d.plot([45.0], [20.0], marker="v", ms=5.5, color="#B91C1C", zorder=6)
    ax_d.axhline(20.0, xmin=0.52, xmax=0.72, color="#B91C1C", lw=0.75, ls=":")
    ax_d.text(46.2, 22.5, "$V_{45\\,\\mathrm{Gy}}\\leq 20\\%$", fontsize=6.25, fontweight="bold", color="#B91C1C")

    ax_d.set_title("(d) OAR Probabilistic DVH & NTCP", fontweight="bold", pad=4)
    ax_d.set_xlabel("OAR dose threshold $d$ (Gy)")
    ax_d.set_ylabel("OAR volume $\\geq d$ (%)")
    ax_d.set_xlim(15.0, 66.0)
    ax_d.set_ylim(0.0, 102.0)
    ax_d.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)
    ax_d.legend(loc="upper right", fontsize=5.95, frameon=True, framealpha=0.92, borderpad=0.22)

    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    _configure_matplotlib()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    f1 = FIG_DIR / "fig1_uq_taxonomy_pipeline.pdf"
    f2 = FIG_DIR / "fig2_paradigm_comparison.pdf"
    f3 = FIG_DIR / "fig3_rt_propagation.pdf"

    print(f"Generating {f1.relative_to(ROOT)} ...")
    make_fig1_pipeline(f1)
    print(f"Generating {f2.relative_to(ROOT)} ...")
    make_fig2_paradigm_comparison(f2)
    print(f"Generating {f3.relative_to(ROOT)} ...")
    make_fig3_rt_propagation(f3)
    print("All 3 review figures generated cleanly.")


if __name__ == "__main__":
    main()
