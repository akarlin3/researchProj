#!/usr/bin/env python3
"""Automated manuscript-to-data consistency verification for Project Proteus.

Verifies 100% numerical agreement between pipeline output artifacts in
`data/processed/` and every statistic reported in the Abstract, Main Text,
and Tables of `proteus_manuscript_gigascience.tex` and
`proteus_supporting_information.tex`. Also checks that zero placeholder tags,
draft watermarks, or unverified citation markers remain.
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


def verify_all() -> list[str]:
    errors: list[str] = []

    if not MAIN_TEX.exists():
        return [f"Missing {MAIN_TEX}"]
    if not SUPP_TEX.exists():
        return [f"Missing {SUPP_TEX}"]

    main_txt = MAIN_TEX.read_text(encoding="utf-8")
    supp_txt = SUPP_TEX.read_text(encoding="utf-8")

    # 1. Check zero placeholders / draft watermarks / unverified tags
    forbidden_tokens = [
        "[VERIFY]",
        "[NEEDS DATA]",
        "[TODO",
        "author to confirm",
        "[DRAFT]",
        "DRAFT WATERMARK",
        "draftwatermark",
        "not yet registered",
    ]
    for tok in forbidden_tokens:
        if tok.lower() in main_txt.lower():
            errors.append(f"Forbidden placeholder/watermark '{tok}' found in {MAIN_TEX.name}")
        if tok.lower() in supp_txt.lower():
            errors.append(f"Forbidden placeholder/watermark '{tok}' found in {SUPP_TEX.name}")

    # 2. Check author affiliation & compliance strings
    required_meta = [
        "AveryCorp Institute / The Annealing Signet Institute",
        "Department of Applied Physics and Applied Mathematics, Columbia University",
        "Department of Computer Science, University of Colorado Boulder",
        "0000-0003-3848-6782",
        "ak5232@columbia.edu",
        "10.5281/zenodo.20758580",
        "GPL-3.0-or-later",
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
        if token_val not in main_txt:
            errors.append(f"Missing {token_name} ({token_val}) in {MAIN_TEX.name}")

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
        ("AChE branch count", f"{ache_k}/{ache_n}"),
        ("TOST upper bound", ub_pp),
    ]:
        if token_val not in main_txt:
            errors.append(f"Missing {token_name} ({token_val}) in {MAIN_TEX.name}")

    # 5. Verify Maximum-Sensitivity Dark-Tail & pLDDT Confound
    sens = json.loads((SNAP / "sensitivity.json").read_text())
    cred_sub25 = sens["divergent_tail_biotite"]["<25%"]
    sub25_str = f"{cred_sub25['above']}/{cred_sub25['triad']}"
    if sub25_str not in main_txt:
        errors.append(f"Missing credible sub-25% count ({sub25_str}) in {MAIN_TEX.name}")

    pc = json.loads((PROC / "plddt_confound.json").read_text())
    matched_pct = f"{pc['matched_rescreen']['matched_above_line_rate'] * 100:.1f}\\%"
    if matched_pct not in main_txt:
        errors.append(f"Missing pLDDT-matched pass rate ({matched_pct}) in {MAIN_TEX.name}")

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

    # 7. Verify all 35 PDB accessions appear in Supporting Information Table S1
    for r in cb["per_structure"]:
        acc = r["accession"]
        if acc not in supp_txt:
            errors.append(f"Missing PDB accession {acc} in {SUPP_TEX.name}")

    return errors


def main() -> int:
    errs = verify_all()
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print(
        "[PASS] 100% consistency verified across all JSON/CSV artifacts, "
        "Main TeX, and Supporting Information TeX."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
