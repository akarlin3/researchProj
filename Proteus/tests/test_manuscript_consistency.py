"""Automated tests for crystal benchmark, multi-descriptor ablation, and manuscript consistency."""
from __future__ import annotations

import json
from pathlib import Path

from analysis.verify_consistency import verify_all

REPO = Path(__file__).resolve().parent.parent
PROC = REPO / "data" / "processed"


def test_expanded_crystal_benchmark_artifacts() -> None:
    cb_path = PROC / "crystal_benchmark.json"
    assert cb_path.exists(), "crystal_benchmark.json must exist"
    cb = json.loads(cb_path.read_text())

    assert cb["panel_counts"]["total_structures"] == 35
    assert cb["panel_counts"]["positives"] == 10
    assert cb["panel_counts"]["negatives"] == 24
    assert cb["panel_counts"]["inactivated_traps"] == 1

    assert cb["s4_triad_gate"]["positives_passing"] == "10/10"
    assert cb["s4_triad_gate"]["negatives_passing"] == "24/24"
    assert cb["s4_triad_gate"]["trap_6THS_passing"] is False

    pt = cb["pinned_operating_point"]
    assert pt["tp"] == 10
    assert pt["fn"] == 0
    assert pt["tn"] == 24
    assert pt["fp"] == 0
    assert pt["sensitivity"] == 1.0
    assert pt["specificity"] == 1.0
    assert cb["auc_metrics"]["composite"]["roc_auc"] == 1.0
    assert cb["leave_one_out_cv"]["oof_roc_auc"] > 0.95


def test_multi_descriptor_ablation_artifacts() -> None:
    abl_path = PROC / "multi_descriptor_ablation.json"
    assert abl_path.exists(), "multi_descriptor_ablation.json must exist"
    abl = json.loads(abl_path.read_text())

    assert abl["cohort_counts"]["random_floor_n209"] == 209
    assert abl["cohort_counts"]["divergent_lt20_seqid"] == 22
    assert abl["cohort_counts"]["crystal_positive"] == 10
    assert abl["cohort_counts"]["crystal_negative"] == 24

    by_key = {r["descriptor_key"]: r for r in abl["ablation_summary"]}
    # Verify <20% sequence-identity tail is 0/22 on primary exposure and all conjunction gates
    for gate_key in (
        "d1_composite",
        "d1_exposure_raw",
        "d3_pocket_tm",
        "joint_d1_d2",
        "joint_d1_d3_tm",
        "joint_d1_d2_d3_tm",
        "joint_all_with_vina",
    ):
        assert by_key[gate_key]["divergent_lt20_vs_floor"]["k_cand"] == 0


def test_manuscript_and_supporting_info_consistency() -> None:
    errors = verify_all()
    assert errors == [], f"Manuscript consistency errors: {errors}"
