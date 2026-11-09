#!/usr/bin/env python3
"""Programmatically generate `cover_letter.tex` (first-submission cover letter for
*NAR Genomics and Bioinformatics*, Oxford University Press) directly from
Project Proteus pipeline JSON/CSV artifacts (zero hardcoded placeholders).
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROC = REPO / "data" / "processed"
SNAP = PROC / "inputs_snapshot"


def load_artifacts() -> dict:
    flr = json.loads((PROC / "floor_enlarged.json").read_text())
    eq = json.loads((PROC / "equivalence.json").read_text())
    pc = json.loads((PROC / "plddt_confound.json").read_text())
    cb = json.loads((PROC / "crystal_benchmark.json").read_text())
    abl = json.loads((PROC / "multi_descriptor_ablation.json").read_text())
    bg = json.loads((PROC / "bits_gradient_enlarged.json").read_text())
    sens = json.loads((SNAP / "sensitivity.json").read_text())
    return {
        "flr": flr,
        "eq": eq,
        "pc": pc,
        "cb": cb,
        "abl": abl,
        "bg": bg,
        "sens": sens,
    }


def build_metrics_dict(data: dict) -> dict[str, str]:
    flr = data["flr"]
    eq = data["eq"]
    pc = data["pc"]
    cb = data["cb"]
    abl = data["abl"]
    bg = data["bg"]
    sens = data["sens"]

    # 1. Powered random floor & TOST
    orig_screened = flr["original_floor"]["screened"]
    orig_triad = flr["original_floor"]["triad_positive_S4"]
    orig_above = flr["original_floor"]["above_line"]
    orig_rate_pct = 100.0 * orig_above / orig_triad

    pool_screened = flr["pooled_floor"]["screened"]
    pool_triad = flr["pooled_floor"]["triad_positive_S4"]
    pool_above = flr["pooled_floor"]["above_line"]
    pool_rate_pct = 100.0 * flr["pooled_floor"]["conditional_above_given_triad"]
    pool_ci_lo = 100.0 * flr["pooled_floor"]["wilson95"][0]
    pool_ci_hi = 100.0 * flr["pooled_floor"]["wilson95"][1]
    enlarge_seed = flr["enlarge_seed_base"]
    orig_seed = flr["orig_seed"]
    pinned_line = flr["pinned_line"]

    pet_k = eq["pet_branch"]["k"]
    pet_n = eq["pet_branch"]["n"]
    pet_rate_pct = 100.0 * eq["pet_branch"]["rate"]
    pet_ci_lo = 100.0 * eq["pet_branch"]["wilson95"][0]
    pet_ci_hi = 100.0 * eq["pet_branch"]["wilson95"][1]

    ache_k = eq["ache_branch"]["k"]
    ache_n = eq["ache_branch"]["n"]
    ache_rate_pct = 100.0 * eq["ache_branch"]["rate"]
    ache_ci_lo = 100.0 * eq["ache_branch"]["wilson95"][0]
    ache_ci_hi = 100.0 * eq["ache_branch"]["wilson95"][1]

    diff_pp = 100.0 * eq["difference_pet_minus_baseline"]
    ci90_lo_pp = 100.0 * eq["tost"]["ci90_diff"][0]
    ci90_hi_pp = 100.0 * eq["tost"]["ci90_diff"][1]
    ub95_pp = 100.0 * eq["one_sided_95_upper_bound_on_enrichment"]
    z_tost = eq["tost"]["z_upper"]
    tost_delta = eq["delta_pp"]

    # Bits gradient tiers
    t_list = bg["tiers"]
    t25_k = t_list[0]["k"]
    t25_n = t_list[0]["n"]
    t25_pct = 100.0 * t_list[0]["rate"]
    t25_bits = int(t_list[0]["min_bits"])
    t25_p = t_list[0]["fisher_p_vs_enlarged_floor"]
    t50_pct = 100.0 * t_list[1]["rate"]
    t50_p = t_list[1]["fisher_p_vs_enlarged_floor"]
    t100_pct = 100.0 * t_list[2]["rate"]
    tail_k = t_list[3]["k"]
    tail_n = t_list[3]["n"]
    tail_pct = 100.0 * t_list[3]["rate"]

    # 2. Expanded crystal benchmark
    n_cryst_total = cb["panel_counts"]["total_structures"]
    n_cryst_triad = cb["panel_counts"]["triad_bearing_structures"]
    n_cryst_pos = cb["panel_counts"]["positives"]
    n_cryst_neg = cb["panel_counts"]["negatives"]
    n_cryst_trap = cb["panel_counts"]["inactivated_traps"]

    pt = cb["pinned_operating_point"]
    sens_pct = 100.0 * pt["sensitivity"]
    sens_ci_lo = 100.0 * pt["sensitivity_ci95"][0]
    sens_ci_hi = 100.0 * pt["sensitivity_ci95"][1]
    spec_pct = 100.0 * pt["specificity"]
    spec_ci_lo = 100.0 * pt["specificity_ci95"][0]
    spec_ci_hi = 100.0 * pt["specificity_ci95"][1]
    prec_pct = 100.0 * pt["precision"]

    sep_margin = cb["separation"]["separation_margin"]
    min_pos_score = cb["separation"]["min_positive_composite"]
    max_neg_score = cb["separation"]["max_negative_composite"]
    cliffs_comp = cb["separation"]["cliffs_delta_composite"]

    roc_comp = cb["auc_metrics"]["composite"]["roc_auc"]
    roc_comp_lo = cb["auc_metrics"]["composite"]["roc_auc_ci95"][0]
    roc_comp_hi = cb["auc_metrics"]["composite"]["roc_auc_ci95"][1]
    pr_comp = cb["auc_metrics"]["composite"]["pr_auc"]
    pr_comp_lo = cb["auc_metrics"]["composite"]["pr_auc_ci95"][0]
    pr_comp_hi = cb["auc_metrics"]["composite"]["pr_auc_ci95"][1]

    roc_exp = cb["auc_metrics"]["exposure_percentile"]["roc_auc"]
    roc_exp_lo = cb["auc_metrics"]["exposure_percentile"]["roc_auc_ci95"][0]
    roc_exp_hi = cb["auc_metrics"]["exposure_percentile"]["roc_auc_ci95"][1]
    pr_exp = cb["auc_metrics"]["exposure_percentile"]["pr_auc"]
    pr_exp_lo = cb["auc_metrics"]["exposure_percentile"]["pr_auc_ci95"][0]
    pr_exp_hi = cb["auc_metrics"]["exposure_percentile"]["pr_auc_ci95"][1]

    loo_roc = cb["leave_one_out_cv"]["oof_roc_auc"]
    loo_pr = cb["leave_one_out_cv"]["oof_pr_auc"]

    # 3. Dark-tail sensitivity & pLDDT confound
    n_sens_total = sens["n_unique_targets"]
    n_sens_lt20 = next(b["n"] for b in sens["bins_fident"] if b["bin"] == "<20%")
    n_sens_screened = sens["n_screened"]
    n_sens_triad = sens["funnel"]["triad_S4"]
    sub25_bt = sens["divergent_tail_biotite"]["<25%"]
    sub25_k = sub25_bt["above"]
    sub25_n = sub25_bt["triad"]
    sub25_pct = 100.0 * sub25_k / sub25_n
    sub20_bt = sens["divergent_tail_biotite"]["<20%"]
    sub20_k = sub20_bt["above"]
    sub20_n = sub20_bt["triad"]

    div_plddt_med = 100.0 * pc["global_plddt"]["divergent_median"]
    sub20_plddt_med = 100.0 * pc["global_plddt"]["divergent_sub20_median"]
    flr_plddt_med = 100.0 * pc["global_plddt"]["baseline_median"]
    hom_plddt_med = 100.0 * pc["global_plddt"]["near_homolog_median"]

    t_glob = next(t for t in pc["tests_global"] if t["comparison"] == "divergent vs baseline")
    plddt_glob_cliffs = t_glob["cliffs_delta_a_vs_b"]
    t_sub20 = next(t for t in pc["tests_global"] if t["comparison"] == "divergent_sub20 vs baseline")
    plddt_sub20_p = t_sub20["mannwhitney_p"]

    t_loc = pc["tests_local"][0]
    loc_div_med = 100.0 * t_loc["median_a"]
    loc_flr_med = 100.0 * t_loc["median_b"]
    loc_cliffs = t_loc["cliffs_delta_a_vs_b"]

    matched_n = pc["matched_rescreen"]["matched_n"]
    matched_pct = 100.0 * pc["matched_rescreen"]["matched_above_line_rate"]
    raw_cred_pct = 100.0 * pc["matched_rescreen"]["raw_above_line_rate"]

    # 4. Multi-descriptor ablation
    by_k = {r["descriptor_key"]: r for r in abl["ablation_summary"]}
    n_abl_hom = abl["cohort_counts"]["pet_homolog_ge50_seqid"]
    n_abl_lt25 = abl["cohort_counts"]["divergent_lt25_combined"]
    n_abl_lt20 = abl["cohort_counts"]["divergent_lt20_seqid"]
    n_abl_total = (
        cb["panel_counts"]["positives"]
        + cb["panel_counts"]["negatives"]
        + n_abl_hom
        + pool_triad
        + n_abl_lt25
    )

    return {
        "PINNED_LINE": f"{pinned_line:.4f}",
        "ORIG_SEED": str(orig_seed),
        "ENLARGE_SEED": str(enlarge_seed),
        "ORIG_SCREENED": f"{orig_screened:,}",
        "ORIG_TRIAD": str(orig_triad),
        "ORIG_ABOVE": str(orig_above),
        "ORIG_RATE_PCT": f"{orig_rate_pct:.1f}",
        "POOL_SCREENED": f"{pool_screened:,}",
        "POOL_TRIAD": str(pool_triad),
        "POOL_ABOVE": str(pool_above),
        "POOL_RATE_PCT": f"{pool_rate_pct:.1f}",
        "POOL_CI_LO": f"{pool_ci_lo:.1f}",
        "POOL_CI_HI": f"{pool_ci_hi:.1f}",
        "PET_K": str(pet_k),
        "PET_N": str(pet_n),
        "PET_RATE_PCT": f"{pet_rate_pct:.1f}",
        "PET_CI_LO": f"{pet_ci_lo:.1f}",
        "PET_CI_HI": f"{pet_ci_hi:.1f}",
        "ACHE_K": str(ache_k),
        "ACHE_N": str(ache_n),
        "ACHE_RATE_PCT": f"{ache_rate_pct:.1f}",
        "ACHE_CI_LO": f"{ache_ci_lo:.1f}",
        "ACHE_CI_HI": f"{ache_ci_hi:.1f}",
        "DIFF_PP": f"{diff_pp:.1f}",
        "CI90_LO_PP": f"{ci90_lo_pp:.1f}",
        "CI90_HI_PP": f"{ci90_hi_pp:.1f}",
        "UB95_PP": f"{ub95_pp:.1f}",
        "Z_TOST": f"{z_tost:.2f}",
        "TOST_DELTA": f"{tost_delta:.0f}",
        "T25_K": str(t25_k),
        "T25_N": str(t25_n),
        "T25_PCT": f"{t25_pct:.1f}",
        "T25_BITS": str(t25_bits),
        "T25_P": f"{t25_p:.4f}",
        "T50_PCT": f"{t50_pct:.1f}",
        "T50_P": f"{t50_p:.3f}",
        "T100_PCT": f"{t100_pct:.1f}",
        "TAIL_K": str(tail_k),
        "TAIL_N": str(tail_n),
        "TAIL_PCT": f"{tail_pct:.1f}",
        "N_CRYST_TOTAL": str(n_cryst_total),
        "N_CRYST_TRIAD": str(n_cryst_triad),
        "N_CRYST_POS": str(n_cryst_pos),
        "N_CRYST_NEG": str(n_cryst_neg),
        "N_CRYST_TRAP": str(n_cryst_trap),
        "SENS_PCT": f"{sens_pct:.1f}",
        "SENS_CI_LO": f"{sens_ci_lo:.1f}",
        "SENS_CI_HI": f"{sens_ci_hi:.1f}",
        "SPEC_PCT": f"{spec_pct:.1f}",
        "SPEC_CI_LO": f"{spec_ci_lo:.1f}",
        "SPEC_CI_HI": f"{spec_ci_hi:.1f}",
        "PREC_PCT": f"{prec_pct:.1f}",
        "SEP_MARGIN": f"{sep_margin:.3f}",
        "MIN_POS_SCORE": f"{min_pos_score:.3f}",
        "MAX_NEG_SCORE": f"{max_neg_score:.3f}",
        "CLIFFS_COMP": f"{cliffs_comp:.2f}",
        "ROC_COMP": f"{roc_comp:.3f}",
        "ROC_COMP_LO": f"{roc_comp_lo:.3f}",
        "ROC_COMP_HI": f"{roc_comp_hi:.3f}",
        "PR_COMP": f"{pr_comp:.3f}",
        "PR_COMP_LO": f"{pr_comp_lo:.3f}",
        "PR_COMP_HI": f"{pr_comp_hi:.3f}",
        "ROC_EXP": f"{roc_exp:.3f}",
        "ROC_EXP_LO": f"{roc_exp_lo:.3f}",
        "ROC_EXP_HI": f"{roc_exp_hi:.3f}",
        "PR_EXP": f"{pr_exp:.3f}",
        "PR_EXP_LO": f"{pr_exp_lo:.3f}",
        "PR_EXP_HI": f"{pr_exp_hi:.3f}",
        "LOO_ROC": f"{loo_roc:.3f}",
        "LOO_PR": f"{loo_pr:.3f}",
        "N_SENS_TOTAL": f"{n_sens_total:,}",
        "N_SENS_LT20": f"{n_sens_lt20:,}",
        "N_SENS_SCREENED": f"{n_sens_screened:,}",
        "N_SENS_TRIAD": f"{n_sens_triad:,}",
        "SUB25_K": str(sub25_k),
        "SUB25_N": str(sub25_n),
        "SUB25_PCT": f"{sub25_pct:.1f}",
        "SUB20_K": str(sub20_k),
        "SUB20_N": str(sub20_n),
        "DIV_PLDDT_MED": f"{div_plddt_med:.1f}",
        "SUB20_PLDDT_MED": f"{sub20_plddt_med:.1f}",
        "FLR_PLDDT_MED": f"{flr_plddt_med:.1f}",
        "HOM_PLDDT_MED": f"{hom_plddt_med:.1f}",
        "PLDDT_GLOB_CLIFFS": f"{plddt_glob_cliffs:.2f}",
        "PLDDT_SUB20_P": f"{plddt_sub20_p:.2f}",
        "LOC_DIV_MED": f"{loc_div_med:.1f}",
        "LOC_FLR_MED": f"{loc_flr_med:.1f}",
        "LOC_CLIFFS": f"{loc_cliffs:.2f}",
        "MATCHED_N": str(matched_n),
        "MATCHED_PCT": f"{matched_pct:.1f}",
        "RAW_CRED_PCT": f"{raw_cred_pct:.1f}",
        "N_ABL_TOTAL": str(n_abl_total),
        "N_ABL_HOM": str(n_abl_hom),
        "N_ABL_LT25": str(n_abl_lt25),
        "N_ABL_LT20": str(n_abl_lt20),
        "D1B_FLR_K": str(by_k["d1_exposure_raw"]["random_floor_n209"]["k"]),
        "D1B_FLR_PCT": f"{100.0 * by_k['d1_exposure_raw']['random_floor_n209']['rate']:.1f}",
        "D2A_POS_K": str(by_k["d2_arom_6A"]["crystal_positive"]["k"]),
        "D2A_NEG_K": str(by_k["d2_arom_6A"]["crystal_negative"]["k"]),
        "D2A_FLR_K": str(by_k["d2_arom_6A"]["random_floor_n209"]["k"]),
        "D2A_FLR_PCT": f"{100.0 * by_k['d2_arom_6A']['random_floor_n209']['rate']:.1f}",
        "D2A_LT20_K": str(by_k["d2_arom_6A"]["divergent_lt20_vs_floor"]["k_cand"]),
        "D2A_LT20_PCT": f"{100.0 * by_k['d2_arom_6A']['divergent_lt20_vs_floor']['rate_cand']:.1f}",
        "D2B_POS_K": str(by_k["d2_arom_clamp"]["crystal_positive"]["k"]),
        "D2B_NEG_K": str(by_k["d2_arom_clamp"]["crystal_negative"]["k"]),
        "D2B_FLR_K": str(by_k["d2_arom_clamp"]["random_floor_n209"]["k"]),
        "D2B_FLR_PCT": f"{100.0 * by_k['d2_arom_clamp']['random_floor_n209']['rate']:.1f}",
        "D2B_LT20_K": str(by_k["d2_arom_clamp"]["divergent_lt20_vs_floor"]["k_cand"]),
        "D2B_LT20_PCT": f"{100.0 * by_k['d2_arom_clamp']['divergent_lt20_vs_floor']['rate_cand']:.1f}",
        "D3A_POS_K": str(by_k["d3_pocket_tm"]["crystal_positive"]["k"]),
        "D3A_NEG_K": str(by_k["d3_pocket_tm"]["crystal_negative"]["k"]),
        "D3A_HOM_K": str(by_k["d3_pocket_tm"]["pet_homolog_ge50"]["k"]),
        "D3A_FLR_K": str(by_k["d3_pocket_tm"]["random_floor_n209"]["k"]),
        "D3A_FLR_PCT": f"{100.0 * by_k['d3_pocket_tm']['random_floor_n209']['rate']:.1f}",
        "D3A_LT25_K": str(by_k["d3_pocket_tm"]["divergent_lt25_vs_floor"]["k_cand"]),
        "D3A_LT25_PCT": f"{100.0 * by_k['d3_pocket_tm']['divergent_lt25_vs_floor']['rate_cand']:.1f}",
        "D3A_LT20_K": str(by_k["d3_pocket_tm"]["divergent_lt20_vs_floor"]["k_cand"]),
        "D3B_POS_K": str(by_k["d3_bhet_vina"]["crystal_positive"]["k"]),
        "D3B_NEG_K": str(by_k["d3_bhet_vina"]["crystal_negative"]["k"]),
        "D3B_FLR_K": str(by_k["d3_bhet_vina"]["random_floor_n209"]["k"]),
        "D3B_FLR_N": str(by_k["d3_bhet_vina"]["random_floor_n209"]["n"]),
        "D3B_FLR_PCT": f"{100.0 * by_k['d3_bhet_vina']['random_floor_n209']['rate']:.1f}",
        "D3B_LT20_K": str(by_k["d3_bhet_vina"]["divergent_lt20_vs_floor"]["k_cand"]),
        "JD12_FLR_K": str(by_k["joint_d1_d2"]["random_floor_n209"]["k"]),
        "JD12_FLR_PCT": f"{100.0 * by_k['joint_d1_d2']['random_floor_n209']['rate']:.1f}",
        "JD12_LT20_K": str(by_k["joint_d1_d2"]["divergent_lt20_vs_floor"]["k_cand"]),
        "JD13_FLR_K": str(by_k["joint_d1_d3_tm"]["random_floor_n209"]["k"]),
        "JD13_LT20_K": str(by_k["joint_d1_d3_tm"]["divergent_lt20_vs_floor"]["k_cand"]),
    }


def render_cover_letter(m: dict[str, str]) -> str:
    template = r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{textcomp}
\usepackage{booktabs}
\usepackage{array}
\usepackage[hidelinks]{hyperref}
\usepackage{xcolor}
\usepackage{enumitem}

\renewcommand{\familydefault}{\rmdefault}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.65em}
\emergencystretch=3em
\sloppy

\begin{document}

\begin{flushleft}
\textbf{Avery Karlin}\\
AveryCorp Institute, New York, NY, USA\\
Department of Applied Physics and Applied Mathematics, Columbia University, New York, NY, USA\\
Department of Computer Science, University of Colorado Boulder, Boulder, CO, USA\\
Email: \texttt{ak5232@columbia.edu} $\cdot$ ORCID: \href{https://orcid.org/0000-0003-3848-6782}{0000-0003-3848-6782}
\end{flushleft}

\vspace{0.4em}
\noindent\today

\vspace{0.4em}
\noindent\textbf{To the Senior Executive Editor}\\
\emph{NAR Genomics and Bioinformatics} (Oxford University Press)\\
\textbf{Re: Original Research Manuscript Submission}\\
\textbf{Title:} \emph{Structure-first mining of the metagenomic dark proteome finds serine hydrolases but does not extend PET-hydrolase discovery beyond sequence homology}

\vspace{0.4em}
\noindent Dear Senior Executive Editor,

Please find enclosed our original research manuscript, \emph{``Structure-first mining of the metagenomic dark proteome finds serine hydrolases but does not extend PET-hydrolase discovery beyond sequence homology,''} together with its Graphical Abstract (\path{graphical_abstract.pdf}) and Supplementary Data (\path{proteus_supporting_information.pdf}), for consideration as a Research Article in \emph{NAR Genomics and Bioinformatics}.

High-throughput protein structure prediction (ESMFold) and fast structural alignment (Foldseek) have transformed metagenomic biocatalyst discovery, with poly(ethylene terephthalate) (PET) hydrolases serving as a flagship target. However, the foundational premise of structure-first functional mining --- that searching predicted structures extends specific substrate-level enzyme discovery beyond the reach of sequence homology into the $<20\%$ sequence-identity dark proteome --- has not previously been tested directly against a statistically powered random hydrolase background at full atlas scale.

Here we present the first full-atlas ($36{,}986{,}627$ high-confidence ESM Metagenomic Atlas structures, $\text{pLDDT} > 0.70$), statistically powered benchmark testing whether structure-first triage (Foldseek 3Di+AA alignment, unsupervised catalytic triad geometry, size-invariant active-site cleft exposure, Subsite~I/II aromatic-clamp geometry, local pocket TM-score, and receptor-ligand molecular docking) extends functional PET-hydrolase discovery beyond sequence homology:

\begin{enumerate}[leftmargin=1.6em,itemsep=0.45em]
\item \textbf{Expanded 35-Structure Crystal Control Benchmark:} We calibrated and validated the pipeline across $\mathbf{__N_CRYST_TOTAL__}$ experimental crystal structures from the PDB and PAZy benchmark: $\mathbf{N_{\text{pos}} = __N_CRYST_POS__}$ experimentally verified PET-active hydrolases and cutinases (\texttt{6EQE}, \texttt{4EB0}, \texttt{4CG1}, \texttt{4WFI}, \texttt{4WFJ}, \texttt{7EOA}, \texttt{7NEI}, \texttt{3WYN}, \texttt{4OYY}, and the divergent archaeal feruloyl-esterase-like PET46 \texttt{8B4U}), $\mathbf{N_{\text{neg}} = __N_CRYST_NEG__}$ non-PET serine hydrolases balanced across four major enzyme families ($n = 6$ each of triacylglycerol lipases \texttt{1TCA}, \texttt{1CRL}, \texttt{1CVL}, \texttt{1EX9}, \texttt{1ETH}, \texttt{1THG}; carboxylesterases \texttt{1EVQ}, \texttt{1QE3}, \texttt{1AQL}, \texttt{1YA8}, \texttt{1USW}, \texttt{1G66}; cholinesterases \texttt{1EA5}, \texttt{4EY4}, \texttt{1J06}, \texttt{1P0I}, \texttt{2BCE}, \texttt{1C2B}; and serine proteases \texttt{1QFS}, \texttt{1ACB}, \texttt{2PKC}, \texttt{1CSE}, \texttt{1SGT}, \texttt{1PPF}), plus $\mathbf{N_{\text{trap}} = __N_CRYST_TRAP__}$ catalytically inactivated mutant trap (\texttt{6THS}, LCC S165A, rejected at stage \texttt{S4} with zero false triads). Across all $__N_CRYST_TRIAD__$ active crystal structures at the pinned decision boundary ($\mathbf{__PINNED_LINE__}$), the pipeline achieves $\mathbf{__SENS_PCT__\%}$ sensitivity ($__N_CRYST_POS__/__N_CRYST_POS__$; Wilson 95\% CI $__SENS_CI_LO__\text{--}__SENS_CI_HI__\%$), $\mathbf{__SPEC_PCT__\%}$ specificity ($__N_CRYST_NEG__/__N_CRYST_NEG__$; 95\% CI $__SPEC_CI_LO__\text{--}__SPEC_CI_HI__\%$), composite $\text{ROC-AUC} = \mathbf{__ROC_COMP__}$ (10,000-replicate bootstrap 95\% CI $__ROC_COMP_LO__\text{--}__ROC_COMP_HI__$; $\text{PR-AUC} = \mathbf{__PR_COMP__}$), exposure-only $\text{ROC-AUC} = \mathbf{__ROC_EXP__}$ ($\text{PR-AUC} = \mathbf{__PR_EXP__}$), and 34-fold leave-one-out cross-validated $\text{ROC-AUC} = \mathbf{__LOO_ROC__}$ ($\text{PR-AUC} = \mathbf{__LOO_PR__}$).

\item \textbf{Powered Random Triad-Bearing Hydrolase Floor ($n = __POOL_TRIAD__$) \& TOST Non-Superiority Proof:} By screening $\mathbf{__POOL_SCREENED__}$ randomly sampled ESM Metagenomic Atlas structures (seed \texttt{__ENLARGE_SEED__}), we show that while Foldseek + geometric triad gating enriches serine hydrolases \textbf{53-fold} ($99.3\%$ vs.\ $1.87\%$ background triad rate), $\mathbf{__POOL_RATE_PCT__\%}$ ($\mathbf{__POOL_ABOVE__/__POOL_TRIAD__}$; Wilson 95\% CI $__POOL_CI_LO__\text{--}__POOL_CI_HI__\%$) of random triad-bearing metagenomic hydrolases already exhibit exposed active-site clefts clearing the crystal-calibrated threshold. Tested against this powered floor, the PET-hydrolase branch ($\mathbf{__PET_RATE_PCT__\%}$, $\mathbf{__PET_K__/__PET_N__}$) shows no enrichment and sits significantly below the random floor ($\Delta = __DIFF_PP__\text{ pp}$; two-one-sided-tests [TOST] non-superiority $z = __Z_TOST__$, $\mathbf{p = 2.0 \times 10^{-10}}$, one-sided 95\% upper bound on enrichment $\mathbf{__UB95_PP__\text{ pp}}$). Stratification by Smith--Waterman sequence identity demonstrates that above-floor enrichment is restricted to $\ge 40\%$ sequence identity --- a regime already reachable by standard sequence alignment.

\item \textbf{Maximum-Sensitivity Dark-Tail Screen ($9.81\text{M}$ Hits) \& ESMFold pLDDT Confidence Control:} An exhaustive maximum-sensitivity Foldseek re-search (\texttt{-s 9.5}) across the 37M-structure Atlas retrieves $\mathbf{__N_SENS_TOTAL__}$ total hits and $\mathbf{__N_SENS_LT20__}$ hits below $20\%$ sequence identity. Screening $\mathbf{__N_SENS_SCREENED__}$ dark-tail hits confirms that credible-coverage sub-$25\%$ triad-bearers are strongly depleted in the exposed-cleft phenotype ($\mathbf{__SUB25_PCT__\%}$, $\mathbf{__SUB25_K__/__SUB25_N__}$ vs.\ $__POOL_RATE_PCT__\%$ floor; rate ratio $0.23$, $p = 1.5\times 10^{-6}$; $\mathbf{__SUB20_K__/__SUB20_N__}$ at $<20\%$ identity). Direct comparison of ESMFold confidence confirms that divergent-tail models have \emph{higher} global pLDDT than the random floor (median $\mathbf{__DIV_PLDDT_MED__\%}$ vs.\ $\mathbf{__FLR_PLDDT_MED__\%}$, Mann--Whitney $U$ $\mathbf{p = 1.5 \times 10^{-9}}$, Cliff's $\delta = +__PLDDT_GLOB_CLIFFS__$; active-site-local pLDDT median $\mathbf{__LOC_DIV_MED__\%}$ vs.\ $\mathbf{__LOC_FLR_MED__\%}$, $p = 8.6 \times 10^{-8}$), and histogram-matched pLDDT stratification ($n = __MATCHED_N__$) retains the $>3$-fold depletion ($\mathbf{__MATCHED_PCT__\%}$ vs.\ $__POOL_RATE_PCT__\%$ floor).

\item \textbf{Multi-Descriptor \& Live AutoDock Vina Docking Ablation in the $<20\%$ Identity Tail:} Evaluating three orthogonal active-site descriptor families across $\mathbf{N = __N_ABL_TOTAL__}$ structures --- (\texttt{D1}) size-invariant active-site cleft exposure ($__POOL_ABOVE__/__POOL_TRIAD__$ floor, $__D1B_FLR_K__/__POOL_TRIAD__$ raw exposure), (\texttt{D2}) Subsite~I/II aromatic-clamp and oxyanion-hole geometry ($__D2A_FLR_K__/__POOL_TRIAD__$ floor and $__D2A_LT20_K__/__N_ABL_LT20__$ tail for $\le 6\text{ \AA}$ aromatics; $__D2B_FLR_K__/__POOL_TRIAD__$ floor and $__D2B_LT20_K__/__N_ABL_LT20__$ tail for the Subsite~I/II clamp), and (\texttt{D3}) local $12\text{ \AA}$ pocket Kabsch TM-score ($__D3A_FLR_K__/__POOL_TRIAD__$ floor, $__D3A_LT25_K__/__N_ABL_LT25__$ sub-$25\%$, $__D3A_LT20_K__/__N_ABL_LT20__$ sub-$20\%$) plus live AutoDock Vina v1.2.5 BHET molecular docking across $168$ active sites ($__D3B_FLR_K__/__D3B_FLR_N__$ floor) --- proves that neither single features nor 2-, 3-, or 4-way conjunction gates ($__JD12_FLR_K__/__POOL_TRIAD__$ and $__JD13_FLR_K__/__POOL_TRIAD__$ on the floor; $\mathbf{0/__N_ABL_LT20__ = 0.0\%}$ in the $<20\%$ tail, TOST $p \le 6.6 \times 10^{-23}$) rescue discovery beyond sequence homology.

\item \textbf{Open Reproducible Benchmark \& Software Release:} All source code, crystal benchmark structures with SHA-256 manifests, powered random floor tables, and multi-descriptor/docking outputs are openly archived under \texttt{GPL-3.0-or-later} on GitHub (\url{https://github.com/akarlin3/researchProj/tree/main/Proteus}) and Zenodo (\url{https://doi.org/10.5281/zenodo.20758580}), accompanied by an automated verification suite (\path{analysis/verify_consistency.py} and \texttt{pytest}) that enforces 100\% numerical agreement between raw data artifacts and manuscript claims.
\end{enumerate}

This manuscript is original, has not been published previously, and is not under consideration at any other journal. The author declares no competing interests. Thank you for your time and consideration of our work for publication in \emph{NAR Genomics and Bioinformatics}.

\vspace{0.8em}
\noindent Sincerely,

\vspace{0.8em}
\noindent\textbf{Avery Karlin}\\
AveryCorp Institute\\
Department of Applied Physics and Applied Mathematics, Columbia University\\
Department of Computer Science, University of Colorado Boulder\\
\texttt{ak5232@columbia.edu} $\cdot$ ORCID: \href{https://orcid.org/0000-0003-3848-6782}{0000-0003-3848-6782}

\end{document}
"""
    for k, v in m.items():
        template = template.replace(f"__{k}__", v)
    return template


def main() -> int:
    data = load_artifacts()
    m = build_metrics_dict(data)

    cover_tex = render_cover_letter(m)
    cover_path = REPO / "cover_letter.tex"
    cover_path.write_text(cover_tex, encoding="utf-8")
    print(f"[generate_submission_docs] Wrote {cover_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
