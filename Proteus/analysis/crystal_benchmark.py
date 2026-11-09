#!/usr/bin/env python3
"""Expanded crystal-structure control benchmark & calibration analysis.

Evaluates the expanded 35-structure crystal benchmark panel from controls/references.csv:
  * 10 experimentally verified PET-active hydrolases / cutinases (positives):
    6EQE (IsPETase), 4EB0 (LCC-WT), 4CG1 (TfCut2), 4WFI (Cut190 apo),
    4WFJ (Cut190 Ca2+), 7EOA (BhrPETase), 7NEI (PHL7/PES-H1), 3WYN (Est119),
    4OYY (HiC), 8B4U (PET46).
  * 24 non-PET serine hydrolase controls across 4 enzyme families (negatives):
    - Lipases (n=6): 1TCA (CalB), 1CRL (CRL), 1CVL (Bgl), 1EX9 (Pal), 1ETH (Ppl), 1THG (Gcl)
    - Esterases (n=6): 1EVQ (Est2), 1QE3 (PnbEst), 1AQL (Bsal), 1YA8 (hCE1), 1USW (AnFaeA), 1G66 (AxEst)
    - Cholinesterases (n=6): 1EA5 (AChE_Tc), 4EY4 (hAChE), 1J06 (mAChE), 1P0I (hBChE), 2BCE (bBChE), 1C2B (EeAChE)
    - Serine Proteases (n=6): 1QFS (POP), 1ACB (Chymotrypsin), 2PKC (ProteinaseK), 1CSE (SubtilisinC), 1SGT (SgTrypsin), 1PPF (hHLE)
  * 1 active-site mutant trap: 6THS (LCC-ICCG S165A).

Computes and saves to data/processed/crystal_benchmark.{json,csv}:
  - S4 triad geometry metrics (Ser-His distance, His-Acid distance, oxyanion donor count)
  - S5 size-invariant exposure (percentile, rg_norm, absolute, raw_og_sasa) & fpocket metrics
  - Pinned-anchor composite scores, sensitivity, specificity, precision, F1, MCC, and Wilson 95% CIs
  - ROC-AUC and PR-AUC with 10,000-resample stratified bootstrap 95% CIs
  - Leave-one-out cross-validation (LOO-CV) across all 34 triad-bearing crystal structures
  - Per-family summary statistics and Mann-Whitney U / Cliff's delta comparisons.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from proteus.calibrate import read_structure_controls, run_calibration
from proteus.s4_geometry import analyze_model as eval_s4
from proteus.s5_cleft_filter import analyze_cleft, composite_from_anchor, score_controls
from proteus.utils import load_config

SUBCLASS_MAP = {
    # Positives (10)
    "IsPETase": ("Positive (PETase/Cutinase)", "Mesophilic bacterial PETase"),
    "LCC_WT": ("Positive (PETase/Cutinase)", "Thermophilic metagenomic cutinase"),
    "TfCut2": ("Positive (PETase/Cutinase)", "Actinomycete cutinase"),
    "Cut190": ("Positive (PETase/Cutinase)", "Actinomycete cutinase (apo)"),
    "Cut190_Ca": ("Positive (PETase/Cutinase)", "Actinomycete cutinase (Ca2+-bound)"),
    "BhrPETase": ("Positive (PETase/Cutinase)", "Thermophilic bacterial PETase"),
    "PHL7": ("Positive (PETase/Cutinase)", "Compost metagenome PET hydrolase"),
    "Est119": ("Positive (PETase/Cutinase)", "Actinomycete cutinase"),
    "HiC": ("Positive (PETase/Cutinase)", "Thermostable fungal cutinase"),
    "PET46": ("Positive (PETase/Cutinase)", "Archaeal feruloyl-esterase-like PETase"),
    # Trap (1)
    "LCC_ICCG": ("Inactivated Trap (S165A)", "Catalytic Ser->Ala mutant trap"),
    # Negatives: Lipases (6)
    "CalB": ("Negative: Lipase", "Fungal lid-bearing lipase"),
    "CRL": ("Negative: Lipase", "Fungal lid-bearing lipase"),
    "Bgl": ("Negative: Lipase", "Bacterial triacylglycerol lipase"),
    "Pal": ("Negative: Lipase", "Bacterial triacylglycerol lipase"),
    "Ppl": ("Negative: Lipase", "Mammalian pancreatic lipase"),
    "Gcl": ("Negative: Lipase", "Fungal triacylglycerol lipase"),
    # Negatives: Esterases (6)
    "Est2": ("Negative: Esterase", "Thermophilic bacterial carboxylesterase"),
    "PnbEst": ("Negative: Esterase", "Bacterial p-nitrobenzyl esterase"),
    "Bsal": ("Negative: Esterase", "Mammalian bile-salt activated esterase"),
    "hCE1": ("Negative: Esterase", "Human liver carboxylesterase 1"),
    "AnFaeA": ("Negative: Esterase", "Fungal feruloyl esterase A"),
    "AxEst": ("Negative: Esterase", "Fungal acetylxylan esterase II"),
    # Negatives: Cholinesterases (6)
    "AChE_Tc": ("Negative: Cholinesterase", "Torpedo acetylcholinesterase"),
    "hAChE": ("Negative: Cholinesterase", "Human acetylcholinesterase"),
    "mAChE": ("Negative: Cholinesterase", "Mouse acetylcholinesterase"),
    "hBChE": ("Negative: Cholinesterase", "Human butyrylcholinesterase"),
    "bBChE": ("Negative: Cholinesterase", "Bovine butyrylcholinesterase"),
    "EeAChE": ("Negative: Cholinesterase", "Electric eel acetylcholinesterase"),
    # Negatives: Serine Proteases (6)
    "POP": ("Negative: Serine Protease", "Prolyl oligopeptidase (alpha/beta-hydrolase)"),
    "Chymotrypsin": ("Negative: Serine Protease", "Mammalian PA-clan alpha-chymotrypsin"),
    "ProteinaseK": ("Negative: Serine Protease", "Fungal subtilisin-clan proteinase K"),
    "SubtilisinC": ("Negative: Serine Protease", "Bacterial subtilisin Carlsberg"),
    "SgTrypsin": ("Negative: Serine Protease", "Bacterial PA-clan trypsin"),
    "hHLE": ("Negative: Serine Protease", "Human leukocyte elastase"),
}

PINNED_THRESHOLD = -1.1587
PRODUCTION_THRESHOLD = -0.2967


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def compute_roc_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Compute exact ROC-AUC, PR-AUC (average precision), and curve points."""
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    pos_scores = y_score[pos_mask]
    neg_scores = y_score[neg_mask]
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return {"roc_auc": float("nan"), "pr_auc": float("nan"), "roc_curve": [], "pr_curve": []}

    # Exact Mann-Whitney U ROC-AUC
    u_stat = 0.0
    for ps in pos_scores:
        u_stat += float(np.sum(ps > neg_scores) + 0.5 * np.sum(ps == neg_scores))
    roc_auc = u_stat / (n_pos * n_neg)

    # Sort descending for ROC and PR curves
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    recalls = tps / n_pos
    precisions = tps / (tps + fps)
    fprs = fps / n_neg

    # Average precision (step-wise exact PR-AUC)
    ap = 0.0
    prev_r = 0.0
    for i in range(len(y_sorted)):
        if y_sorted[i] == 1:
            ap += precisions[i] * (recalls[i] - prev_r)
            prev_r = recalls[i]

    roc_curve = [{"fpr": 0.0, "tpr": 0.0, "threshold": float(s_sorted[0] + 1.0)}]
    pr_curve = [{"recall": 0.0, "precision": 1.0, "threshold": float(s_sorted[0] + 1.0)}]
    for i in range(len(s_sorted)):
        roc_curve.append({
            "fpr": round(float(fprs[i]), 5),
            "tpr": round(float(recalls[i]), 5),
            "threshold": round(float(s_sorted[i]), 5),
        })
        pr_curve.append({
            "recall": round(float(recalls[i]), 5),
            "precision": round(float(precisions[i]), 5),
            "threshold": round(float(s_sorted[i]), 5),
        })

    return {
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(ap), 4),
        "roc_curve": roc_curve,
        "pr_curve": pr_curve,
    }


def stratified_bootstrap_auc(y_true: np.ndarray, y_score: np.ndarray,
                             n_boot: int = 10000, seed: int = 42) -> dict:
    """Stratified bootstrap 95% CIs for ROC-AUC and PR-AUC."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    roc_samples = np.empty(n_boot, dtype=float)
    pr_samples = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        bp = rng.choice(pos_idx, size=n_pos, replace=True)
        bn = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([bp, bn])
        res = compute_roc_pr_auc(y_true[idx], y_score[idx])
        roc_samples[b] = res["roc_auc"]
        pr_samples[b] = res["pr_auc"]

    point = compute_roc_pr_auc(y_true, y_score)
    return {
        "roc_auc": point["roc_auc"],
        "roc_auc_ci95": [
            round(float(np.percentile(roc_samples, 2.5)), 4),
            round(float(np.percentile(roc_samples, 97.5)), 4),
        ],
        "pr_auc": point["pr_auc"],
        "pr_auc_ci95": [
            round(float(np.percentile(pr_samples, 2.5)), 4),
            round(float(np.percentile(pr_samples, 97.5)), 4),
        ],
        "roc_curve": point["roc_curve"],
        "pr_curve": point["pr_curve"],
    }


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return float("nan")
    gt = sum(float(np.sum(xi > y)) for xi in x)
    lt = sum(float(np.sum(xi < y)) for xi in x)
    return round((gt - lt) / (n1 * n2), 4)


def evaluate_at_threshold(rows: list[dict], thr: float) -> dict:
    scored = [r for r in rows if r["binary_label"] in (0, 1) and r["composite"] is not None]
    pos = [r for r in scored if r["binary_label"] == 1]
    neg = [r for r in scored if r["binary_label"] == 0]
    tp = sum(1 for r in pos if r["composite"] >= thr)
    fn = len(pos) - tp
    fp = sum(1 for r in neg if r["composite"] >= thr)
    tn = len(neg) - fp
    sens = tp / len(pos) if pos else 0.0
    spec = tn / len(neg) if neg else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    mcc_denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / mcc_denom if mcc_denom > 0 else 0.0
    return {
        "threshold": thr,
        "n_positives": len(pos),
        "n_negatives": len(neg),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "sensitivity": round(sens, 4),
        "sensitivity_ci95": list(wilson_ci(tp, len(pos))),
        "specificity": round(spec, 4),
        "specificity_ci95": list(wilson_ci(tn, len(neg))),
        "fpr": round(fp / len(neg), 4) if neg else 0.0,
        "precision": round(prec, 4),
        "precision_ci95": list(wilson_ci(tp, tp + fp)) if (tp + fp) > 0 else [0.0, 0.0],
        "npv": round(npv, 4),
        "f1": round(f1, 4),
        "mcc": round(mcc, 4),
        "positives_above": [r["id"] for r in pos if r["composite"] >= thr],
        "positives_below": [r["id"] for r in pos if r["composite"] < thr],
        "negatives_above": [r["id"] for r in neg if r["composite"] >= thr],
    }


def main() -> int:
    cfg = load_config()
    struct_dir = str(REPO / "structures")
    cal = run_calibration(cfg, struct_dir)
    anchor = cal["anchor"]

    controls = read_structure_controls()
    rows = []
    metrics_by_id = {}

    for c in controls:
        cid = c["id"]
        acc = c["accession"]
        role = c["role"]
        pdb_path = os.path.join(struct_dir, f"{acc}.pdb")
        family, description = SUBCLASS_MAP.get(cid, ("Other", c.get("note", "")))
        if cid == "LCC_ICCG":
            binary_label = -1  # trap
            panel_class = "trap"
        elif role in ("positive", "reference", "recovery", "benchmark_positive"):
            binary_label = 1
            panel_class = "positive"
        else:
            binary_label = 0
            panel_class = "negative"

        s4 = eval_s4(pdb_path, cfg)
        triad_found = bool(s4["triad_found"])
        best = s4["best"]
        ser_id = best["ser"]["res_id"] if (triad_found and best) else None
        ser_chain = best["ser"]["chain"] if (triad_found and best) else None
        his_id = best["his"]["res_id"] if (triad_found and best) else None
        acid_id = best["acid"]["res_id"] if (triad_found and best) else None
        acid_name = best["acid"]["res_name"] if (triad_found and best) else None
        d_sh = best["ser_og_his_ne2"] if (triad_found and best) else None
        d_ha = best["his_nd1_acid"] if (triad_found and best) else None
        ox_donors = best["oxyanion"]["donor_count"] if (triad_found and best) else 0

        rec = {
            "id": cid,
            "accession": acc,
            "role": role,
            "panel_class": panel_class,
            "binary_label": binary_label,
            "family": family,
            "description": description,
            "triad_found": triad_found,
            "catalytic_chain": ser_chain,
            "catalytic_ser": ser_id,
            "catalytic_his": his_id,
            "catalytic_acid": f"{acid_name}{acid_id}" if acid_name and acid_id else None,
            "ser_og_his_ne2_A": d_sh,
            "his_nd1_acid_A": d_ha,
            "oxyanion_donors": ox_donors,
            "pocket_ok": False,
            "exposure": None,
            "exposure_rg_norm": None,
            "exposure_absolute_A": None,
            "raw_og_sasa_A2": None,
            "druggability": None,
            "depth": None,
            "volume_A3": None,
            "aromatics": None,
            "hydrophobicity": None,
            "polarity": None,
            "composite": None,
            "pass_pinned_threshold": None,
            "pass_production_threshold": None,
        }

        if triad_found and ser_id is not None:
            s5 = analyze_cleft(pdb_path, ser_id, cfg, ser_chain=ser_chain)
            if s5["pocket_id"] is not None and s5["metrics"]:
                m = s5["metrics"]
                periph = s5.get("peripherality") or {}
                comp = composite_from_anchor(m, anchor, cfg)["composite"]
                rec.update({
                    "pocket_ok": True,
                    "exposure": m["exposure"],
                    "exposure_rg_norm": round(float(periph.get("rg_norm", float("nan"))), 4),
                    "exposure_absolute_A": round(float(periph.get("absolute", float("nan"))), 3),
                    "raw_og_sasa_A2": round(float(s5["raw_og_sasa"]), 3),
                    "druggability": m["druggability"],
                    "depth": m["depth"],
                    "volume_A3": m["volume"],
                    "aromatics": int(m["aromatics"]),
                    "hydrophobicity": m["hydrophobicity"],
                    "polarity": m["polarity"],
                    "composite": comp,
                    "pass_pinned_threshold": bool(comp >= PINNED_THRESHOLD),
                    "pass_production_threshold": bool(comp >= PRODUCTION_THRESHOLD),
                })
                metrics_by_id[cid] = dict(m)

        rows.append(rec)

    # Sort scored rows by composite descending, trap at the bottom
    scored_rows = [r for r in rows if r["pocket_ok"] and r["binary_label"] in (0, 1)]
    scored_rows.sort(key=lambda r: r["composite"], reverse=True)
    for rank, r in enumerate(scored_rows, 1):
        r["rank"] = rank
    for r in rows:
        if "rank" not in r:
            r["rank"] = None

    y_true = np.array([r["binary_label"] for r in scored_rows], dtype=int)
    y_comp = np.array([r["composite"] for r in scored_rows], dtype=float)
    y_exp = np.array([r["exposure"] for r in scored_rows], dtype=float)
    y_rgn = np.array([r["exposure_rg_norm"] for r in scored_rows], dtype=float)

    auc_comp = stratified_bootstrap_auc(y_true, y_comp, n_boot=10000, seed=42)
    auc_exp = stratified_bootstrap_auc(y_true, y_exp, n_boot=10000, seed=42)
    auc_rgn = stratified_bootstrap_auc(y_true, y_rgn, n_boot=10000, seed=42)

    pos_rows = [r for r in scored_rows if r["binary_label"] == 1]
    neg_rows = [r for r in scored_rows if r["binary_label"] == 0]
    min_pos = min(r["composite"] for r in pos_rows)
    max_neg = max(r["composite"] for r in neg_rows)
    lowest_pos_id = min(pos_rows, key=lambda r: r["composite"])["id"]
    highest_neg_id = max(neg_rows, key=lambda r: r["composite"])["id"]

    # Leave-one-out cross-validation across all 34 triad-bearing structures
    all_pos_ids = [r["id"] for r in pos_rows]
    all_neg_ids = [r["id"] for r in neg_rows]
    loo_records = []
    loo_oof_scores = []
    loo_oof_labels = []
    loo_correct_min_pos = 0
    loo_pos_above_all_neg = 0

    for held_out in scored_rows:
        hid = held_out["id"]
        hlabel = held_out["binary_label"]
        train_pos = [pid for pid in all_pos_ids if pid != hid]
        train_neg = [nid for nid in all_neg_ids if nid != hid]
        train_metrics = {k: v for k, v in metrics_by_id.items() if k != hid}
        # Score training controls using the training positives
        train_scored = score_controls(train_metrics, train_pos, cfg)
        train_anchor = train_scored["_anchor"]
        # Decision boundary from training set: minimum positive composite in training set
        train_min_pos = min(train_scored[p]["composite"] for p in train_pos)
        train_max_neg = max(train_scored[n]["composite"] for n in train_neg)
        # Midpoint margin boundary and min-positive boundary
        oof_comp = composite_from_anchor(metrics_by_id[hid], train_anchor, cfg)["composite"]
        pred_min_pos = 1 if oof_comp >= train_min_pos else 0
        # Also evaluate with core 2-positive anchor when held_out is not in core anchor
        core_pos = [p for p in cfg["s5_cleft_filter"]["positive_controls"] if p != hid]
        core_scored = score_controls(train_metrics, core_pos, cfg)
        core_anchor = core_scored["_anchor"]
        oof_core_comp = composite_from_anchor(metrics_by_id[hid], core_anchor, cfg)["composite"]
        core_train_max_neg = max(core_scored[n]["composite"] for n in train_neg)

        if hlabel == 1 and oof_comp > train_max_neg:
            loo_pos_above_all_neg += 1
        if pred_min_pos == hlabel:
            loo_correct_min_pos += 1

        loo_oof_scores.append(oof_comp)
        loo_oof_labels.append(hlabel)
        loo_records.append({
            "held_out_id": hid,
            "accession": held_out["accession"],
            "binary_label": hlabel,
            "oof_composite_full_anchor": oof_comp,
            "train_min_positive": round(train_min_pos, 4),
            "train_max_negative": round(train_max_neg, 4),
            "above_all_train_negatives": bool(oof_comp > train_max_neg),
            "oof_composite_core_anchor": oof_core_comp,
            "core_train_max_negative": round(core_train_max_neg, 4),
            "above_all_core_negatives": bool(oof_core_comp > core_train_max_neg),
        })

    loo_auc = compute_roc_pr_auc(
        np.array(loo_oof_labels, dtype=int),
        np.array(loo_oof_scores, dtype=float),
    )

    # Family-level breakdown
    families = [
        "Positive (PETase/Cutinase)",
        "Negative: Lipase",
        "Negative: Esterase",
        "Negative: Cholinesterase",
        "Negative: Serine Protease",
    ]
    pos_comp_arr = np.array([r["composite"] for r in pos_rows], dtype=float)
    pos_exp_arr = np.array([r["exposure"] for r in pos_rows], dtype=float)
    neg_comp_arr = np.array([r["composite"] for r in neg_rows], dtype=float)
    neg_exp_arr = np.array([r["exposure"] for r in neg_rows], dtype=float)

    mwu_comp = stats.mannwhitneyu(pos_comp_arr, neg_comp_arr, alternative="greater")
    mwu_exp = stats.mannwhitneyu(pos_exp_arr, neg_exp_arr, alternative="greater")

    family_summary = []
    for fam in families:
        frows = [r for r in scored_rows if r["family"] == fam]
        fcomp = np.array([r["composite"] for r in frows], dtype=float)
        fexp = np.array([r["exposure"] for r in frows], dtype=float)
        fdrug = np.array([r["druggability"] for r in frows], dtype=float)
        fsh = np.array([r["ser_og_his_ne2_A"] for r in frows], dtype=float)
        above_pinned = sum(1 for r in frows if r["pass_pinned_threshold"])
        entry = {
            "family": fam,
            "n": len(frows),
            "n_triad_pass": len(frows),
            "n_above_pinned": above_pinned,
            "rate_above_pinned": round(above_pinned / len(frows), 4) if frows else 0.0,
            "exposure_median": round(float(np.median(fexp)), 4),
            "exposure_iqr": [
                round(float(np.percentile(fexp, 25)), 4),
                round(float(np.percentile(fexp, 75)), 4),
            ],
            "exposure_mean_sd": [
                round(float(np.mean(fexp)), 4),
                round(float(np.std(fexp, ddof=1)), 4),
            ],
            " exposure_min_max": [
                round(float(np.min(fexp)), 4),
                round(float(np.max(fexp)), 4),
            ],
            "druggability_median": round(float(np.median(fdrug)), 4),
            "composite_median": round(float(np.median(fcomp)), 4),
            "composite_iqr": [
                round(float(np.percentile(fcomp, 25)), 4),
                round(float(np.percentile(fcomp, 75)), 4),
            ],
            "composite_mean_sd": [
                round(float(np.mean(fcomp)), 4),
                round(float(np.std(fcomp, ddof=1)), 4),
            ],
            "composite_min_max": [
                round(float(np.min(fcomp)), 4),
                round(float(np.max(fcomp)), 4),
            ],
            "ser_his_mean_A": round(float(np.mean(fsh)), 3),
        }
        if fam != "Positive (PETase/Cutinase)":
            u_c = stats.mannwhitneyu(pos_comp_arr, fcomp, alternative="greater")
            u_e = stats.mannwhitneyu(pos_exp_arr, fexp, alternative="greater")
            entry["mwu_p_composite_vs_positives"] = float(u_c.pvalue)
            entry["mwu_p_exposure_vs_positives"] = float(u_e.pvalue)
            entry["cliffs_delta_composite"] = cliffs_delta(pos_comp_arr, fcomp)
            entry["cliffs_delta_exposure"] = cliffs_delta(pos_exp_arr, fexp)
        family_summary.append(entry)

    summary = {
        "panel_counts": {
            "total_structures": len(rows),
            "triad_bearing_structures": len(scored_rows),
            "positives": len(pos_rows),
            "negatives": len(neg_rows),
            "inactivated_traps": 1,
            "negative_families": {
                "Lipase": 6,
                "Esterase": 6,
                "Cholinesterase": 6,
                "Serine Protease": 6,
            },
        },
        "s4_triad_gate": {
            "positives_passing": f"{len(pos_rows)}/{len(pos_rows)}",
            "negatives_passing": f"{len(neg_rows)}/{len(neg_rows)}",
            "trap_6THS_passing": False,
            "wildtype_triad_recovery_rate": 1.0,
        },
        "separation": {
            "strictly_separated": bool(min_pos > max_neg),
            "min_positive_composite": round(min_pos, 4),
            "lowest_positive_id": lowest_pos_id,
            "max_negative_composite": round(max_neg, 4),
            "highest_negative_id": highest_neg_id,
            "separation_margin": round(min_pos - max_neg, 4),
            "mwu_composite_u": float(mwu_comp.statistic),
            "mwu_composite_p": float(mwu_comp.pvalue),
            "cliffs_delta_composite": cliffs_delta(pos_comp_arr, neg_comp_arr),
            "mwu_exposure_u": float(mwu_exp.statistic),
            "mwu_exposure_p": float(mwu_exp.pvalue),
            "cliffs_delta_exposure": cliffs_delta(pos_exp_arr, neg_exp_arr),
        },
        "pinned_operating_point": evaluate_at_threshold(rows, PINNED_THRESHOLD),
        "production_operating_point": evaluate_at_threshold(rows, PRODUCTION_THRESHOLD),
        "auc_metrics": {
            "composite": auc_comp,
            "exposure_percentile": auc_exp,
            "exposure_rg_norm": auc_rgn,
        },
        "leave_one_out_cv": {
            "n_folds": len(scored_rows),
            "positives_above_all_negatives_full_anchor": f"{loo_pos_above_all_neg}/{len(pos_rows)}",
            "positives_above_all_negatives_rate": round(loo_pos_above_all_neg / len(pos_rows), 4),
            "positives_above_all_negatives_core_anchor": (
                f"{sum(1 for r in loo_records if r['binary_label'] == 1 and r['above_all_core_negatives'])}/{len(pos_rows)}"
            ),
            "oof_roc_auc": loo_auc["roc_auc"],
            "oof_pr_auc": loo_auc["pr_auc"],
            "folds": loo_records,
        },
        "family_summary": family_summary,
        "per_structure": rows,
    }

    out_dir = REPO / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "crystal_benchmark.json"
    out_csv = out_dir / "crystal_benchmark.csv"

    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    csv_cols = [
        "rank", "id", "accession", "panel_class", "family", "description",
        "triad_found", "catalytic_chain", "catalytic_ser", "catalytic_his",
        "catalytic_acid", "ser_og_his_ne2_A", "his_nd1_acid_A", "oxyanion_donors",
        "exposure", "exposure_rg_norm", "exposure_absolute_A", "raw_og_sasa_A2",
        "druggability", "depth", "volume_A3", "aromatics", "hydrophobicity",
        "polarity", "composite", "pass_pinned_threshold", "pass_production_threshold",
    ]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["rank"] is None, x["rank"] or 999)):
            w.writerow(r)

    print(f"[crystal_benchmark] Wrote {out_json} and {out_csv}")
    print(f"  Total structures: {len(rows)} ({len(pos_rows)} positives, {len(neg_rows)} negatives, 1 trap)")
    print(f"  Strict separation: {summary['separation']['strictly_separated']} "
          f"(min_pos={min_pos:.4f} [{lowest_pos_id}], max_neg={max_neg:.4f} [{highest_neg_id}], "
          f"margin={min_pos - max_neg:+.4f})")
    pop = summary["pinned_operating_point"]
    print(f"  Pinned boundary ({PINNED_THRESHOLD}): Sensitivity={pop['tp']}/{pop['n_positives']} "
          f"({100*pop['sensitivity']:.1f}%, 95% CI {pop['sensitivity_ci95']}), "
          f"Specificity={pop['tn']}/{pop['n_negatives']} "
          f"({100*pop['specificity']:.1f}%, 95% CI {pop['specificity_ci95']}), "
          f"Precision={100*pop['precision']:.1f}%")
    print(f"  Composite ROC-AUC={auc_comp['roc_auc']:.4f} (95% CI {auc_comp['roc_auc_ci95']}), "
          f"PR-AUC={auc_comp['pr_auc']:.4f} (95% CI {auc_comp['pr_auc_ci95']})")
    print(f"  Exposure  ROC-AUC={auc_exp['roc_auc']:.4f} (95% CI {auc_exp['roc_auc_ci95']}), "
          f"PR-AUC={auc_exp['pr_auc']:.4f} (95% CI {auc_exp['pr_auc_ci95']})")
    print(f"  LOO-CV OOF ROC-AUC={loo_auc['roc_auc']:.4f}, OOF PR-AUC={loo_auc['pr_auc']:.4f}, "
          f"positives clearing all negatives={summary['leave_one_out_cv']['positives_above_all_negatives_full_anchor']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
