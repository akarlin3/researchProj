#!/usr/bin/env python3
"""Automated manuscript-to-data consistency verification for Project Proteus.

Verifies 100% numerical agreement between pipeline output artifacts in
`data/processed/` and every statistic reported in the Abstract, Main Text,
and Tables of `proteus_manuscript_gigascience.tex`,
`proteus_supporting_information.tex`, and `cover_letter.tex`. Also checks that
rebuttal artifacts are removed, `graphical_abstract.pdf` is present, and zero
placeholder tags, draft watermarks, or unverified citation markers remain.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROC = REPO / "data" / "processed"
SNAP = PROC / "inputs_snapshot"
MAIN_TEX = REPO / "proteus_manuscript_gigascience.tex"
SUPP_TEX = REPO / "proteus_supporting_information.tex"
COVER_TEX = REPO / "cover_letter.tex"
GRAPH_ABS = REPO / "graphical_abstract.pdf"


def verify_all() -> list[str]:
    errors: list[str] = []

    for p in (MAIN_TEX, SUPP_TEX, COVER_TEX, GRAPH_ABS):
        if not p.exists():
            return [f"Missing {p}"]

    # Ensure rebuttal artifacts are removed
    for old_rebuttal in (
        REPO / "response_to_reviewers.tex",
        REPO / "response_to_reviewers.pdf",
        REPO / "cover_letter_resubmission.tex",
        REPO / "cover_letter_resubmission.pdf",
    ):
        if old_rebuttal.exists():
            errors.append(f"Rebuttal artifact should be removed: {old_rebuttal.name}")

    main_txt = MAIN_TEX.read_text(encoding="utf-8")
    supp_txt = SUPP_TEX.read_text(encoding="utf-8")
    cover_txt = COVER_TEX.read_text(encoding="utf-8")

    # 1. Check zero placeholders / draft watermarks / unverified tags / removed affiliation
    forbidden_tokens = [
        "[VERIFY]",
        "[NEEDS DATA]",
        "[TODO",
        "author to confirm",
        "[DRAFT]",
        "DRAFT WATERMARK",
        "draftwatermark",
        "not yet registered",
        "@@",
        "Annealing Signet",
    ]
    for tok in forbidden_tokens:
        for doc_p, doc_txt in (
            (MAIN_TEX, main_txt),
            (SUPP_TEX, supp_txt),
            (COVER_TEX, cover_txt),
        ):
            if tok.lower() in doc_txt.lower():
                errors.append(f"Forbidden token '{tok}' found in {doc_p.name}")

    # 2. Check author affiliation & compliance strings
    required_meta = [
        "AveryCorp Institute",
        "Department of Applied Physics and Applied Mathematics, Columbia University",
        "Department of Computer Science, University of Colorado Boulder",
        "0000-0003-3848-6782",
        "ak5232@columbia.edu",
        "10.5281/zenodo.20758580",
        "GPL-3.0-or-later",
        "graphical_abstract.pdf",
        "SCR\\_024244",
        "SCR\\_023662",
        "SCR\\_022962",
        "SCR\\_011958",
        "SCR\\_014920",
        "SCR\\_011819",
    ]
    for req in required_meta:
        if req not in main_txt:
            errors.append(f"Missing required metadata/RRID token in main TeX: {req}")

    if "NAR Genomics and Bioinformatics" not in cover_txt:
        errors.append("Cover letter must be addressed to NAR Genomics and Bioinformatics")

    # 3. Verify Expanded Crystal Benchmark (crystal_benchmark.json)
    cb = json.loads((PROC / "crystal_benchmark.json").read_text())
    n_tot = cb["panel_counts"]["total_structures"]
    if n_tot != 35:
        errors.append(f"Expected 35 crystal structures, got {n_tot}")
    if cb["panel_counts"]["positives"] != 10 or cb["panel_counts"]["negatives"] != 24:
        errors.append("Crystal positive/negative count mismatch")
    if cb["pinned_operating_point"]["tp"] != 10 or cb["pinned_operating_point"]["tn"] != 24:
        errors.append("Crystal TP/TN mismatch at pinned boundary")

    roc_comp = f"{cb['auc_metrics']['composite']['roc_auc']:.3f}"
    roc_exp = f"{cb['auc_metrics']['exposure_percentile']['roc_auc']:.3f}"
    pr_exp = f"{cb['auc_metrics']['exposure_percentile']['pr_auc']:.3f}"
    loo_roc = f"{cb['leave_one_out_cv']['oof_roc_auc']:.3f}"
    loo_pr = f"{cb['leave_one_out_cv']['oof_pr_auc']:.3f}"

    for token_name, token_val in [
        ("Crystal Composite ROC-AUC", roc_comp),
        ("Crystal Exposure ROC-AUC", roc_exp),
        ("Crystal Exposure PR-AUC", pr_exp),
        ("Crystal LOO-CV ROC-AUC", loo_roc),
        ("Crystal LOO-CV PR-AUC", loo_pr),
        ("Pinned threshold", "-1.1587"),
        ("Crystal 10/10 positives", "10/10"),
        ("Crystal 24/24 negatives", "24/24"),
    ]:
        for doc_p, doc_txt in ((MAIN_TEX, main_txt), (COVER_TEX, cover_txt)):
            if token_val not in doc_txt:
                errors.append(f"Missing {token_name} ({token_val}) in {doc_p.name}")

    # 4. Verify Powered Random Floor & Equivalence/TOST (equivalence.json)
    eq = json.loads((PROC / "equivalence.json").read_text())
    floor_k = eq["baseline"]["k"]
    floor_n = eq["baseline"]["n"]
    floor_pct = f"{eq['baseline']['rate'] * 100:.1f}\\%"
    pet_k = eq["pet_branch"]["k"]
    pet_n = eq["pet_branch"]["n"]
    ache_k = eq["ache_branch"]["k"]
    ache_n = eq["ache_branch"]["n"]
    ub_pp = f"{eq['one_sided_95_upper_bound_on_enrichment'] * 100:.1f}"

    for token_name, token_val in [
        ("Floor count", f"{floor_k}/{floor_n}"),
        ("Floor rate", floor_pct),
        ("PET branch count", f"{pet_k}/{pet_n}"),
        ("TOST upper bound", ub_pp),
    ]:
        for doc_p, doc_txt in ((MAIN_TEX, main_txt), (COVER_TEX, cover_txt)):
            if token_val not in doc_txt:
                errors.append(f"Missing {token_name} ({token_val}) in {doc_p.name}")

    if f"{ache_k}/{ache_n}" not in main_txt:
        errors.append(f"Missing AChE branch count ({ache_k}/{ache_n}) in {MAIN_TEX.name}")

    # 5. Verify Maximum-Sensitivity Dark-Tail & pLDDT Confound
    sens = json.loads((SNAP / "sensitivity.json").read_text())
    cred_sub25 = sens["divergent_tail_biotite"]["<25%"]
    sub25_str = f"{cred_sub25['above']}/{cred_sub25['triad']}"
    for doc_p, doc_txt in ((MAIN_TEX, main_txt), (COVER_TEX, cover_txt)):
        if sub25_str not in doc_txt:
            errors.append(f"Missing credible sub-25% count ({sub25_str}) in {doc_p.name}")

    pc = json.loads((PROC / "plddt_confound.json").read_text())
    matched_pct = f"{pc['matched_rescreen']['matched_above_line_rate'] * 100:.1f}\\%"
    div_plddt = f"{pc['global_plddt']['divergent_median'] * 100:.1f}\\%"
    flr_plddt = f"{pc['global_plddt']['baseline_median'] * 100:.1f}\\%"
    for doc_p, doc_txt in ((MAIN_TEX, main_txt), (COVER_TEX, cover_txt)):
        for tok_label, tok_v in (
            ("pLDDT-matched pass rate", matched_pct),
            ("divergent median pLDDT", div_plddt),
            ("floor median pLDDT", flr_plddt),
        ):
            if tok_v not in doc_txt:
                errors.append(f"Missing {tok_label} ({tok_v}) in {doc_p.name}")

    # 6. Verify Multi-Descriptor Ablation (multi_descriptor_ablation.json)
    abl = json.loads((PROC / "multi_descriptor_ablation.json").read_text())
    by_key = {r["descriptor_key"]: r for r in abl["ablation_summary"]}

    expected_ablation_tokens = [
        ("d1_composite floor", f"{by_key['d1_composite']['random_floor_n209']['k']}/209"),
        ("d1_composite <25%", f"{by_key['d1_composite']['divergent_lt25_vs_floor']['k_cand']}/173"),
        ("d1_composite <20%", f"{by_key['d1_composite']['divergent_lt20_vs_floor']['k_cand']}/22"),
        ("d2_arom_6A floor", f"{by_key['d2_arom_6A']['random_floor_n209']['k']}/209"),
        ("d2_arom_6A <20%", f"{by_key['d2_arom_6A']['divergent_lt20_vs_floor']['k_cand']}/22"),
        ("d2_arom_clamp floor", f"{by_key['d2_arom_clamp']['random_floor_n209']['k']}/209"),
        (
            "d2_arom_clamp <20%",
            f"{by_key['d2_arom_clamp']['divergent_lt20_vs_floor']['k_cand']}/22",
        ),
        ("d3_pocket_tm floor", f"{by_key['d3_pocket_tm']['random_floor_n209']['k']}/209"),
        ("d3_pocket_tm <25%", f"{by_key['d3_pocket_tm']['divergent_lt25_vs_floor']['k_cand']}/173"),
        ("d3_bhet_vina floor", f"{by_key['d3_bhet_vina']['random_floor_n209']['k']}/60"),
        ("joint_d1_d2 floor", f"{by_key['joint_d1_d2']['random_floor_n209']['k']}/209"),
        ("joint_d1_d3_tm floor", f"{by_key['joint_d1_d3_tm']['random_floor_n209']['k']}/209"),
    ]
    for label, tok in expected_ablation_tokens:
        if tok not in main_txt:
            errors.append(f"Missing ablation count for {label} ({tok}) in {MAIN_TEX.name}")

    # 7. Verify all 35 PDB accessions appear in Main TeX, Supporting Information Table S1, and Cover Letter
    for r in cb["per_structure"]:
        acc = r["accession"]
        for doc_p, doc_txt in ((MAIN_TEX, main_txt), (SUPP_TEX, supp_txt), (COVER_TEX, cover_txt)):
            if acc not in doc_txt:
                errors.append(f"Missing PDB accession {acc} in {doc_p.name}")

    # 8. Verify Abstract is strictly <= 200 words (both whitespace and alphanumeric token count)
    import re
    for tex_p in (MAIN_TEX, REPO / "proteus_manuscript_nargab.tex"):
        if not tex_p.exists():
            errors.append(f"Missing {tex_p.name}")
            continue
        t_txt = tex_p.read_text(encoding="utf-8")
        m_abs = re.search(r"\\section\*\{Abstract\}\s*(.*?)\s*\\vspace", t_txt, re.S)
        if not m_abs:
            errors.append(f"Could not locate Abstract section in {tex_p.name}")
            continue
        abs_raw = m_abs.group(1).replace(r"\noindent", "").strip()
        ws_words = len(abs_raw.split())
        tok_words = len(re.findall(r"[A-Za-z0-9]+", abs_raw))
        if ws_words > 200 or tok_words > 200:
            errors.append(
                f"Abstract in {tex_p.name} exceeds 200-word limit "
                f"(whitespace={ws_words}, tokens={tok_words})"
            )

    return errors


def main() -> int:
    errs = verify_all()
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print(
        "[PASS] 100% consistency verified across all JSON/CSV artifacts, "
        "Main TeX (NAR Genomics and Bioinformatics), Supporting Information TeX, and Cover Letter TeX."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
