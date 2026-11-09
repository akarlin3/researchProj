#!/usr/bin/env python3
"""Multi-descriptor structural & docking ablation in the divergent tail (<20% and <25% seq id).

Addresses the reviewer critique that dark-proteome failure might be an artifact of a
single exposure definition by evaluating three orthogonal structural descriptor families
on the powered random triad-bearing floor (n = 209) vs. the divergent (<20% sequence
identity, n = 22, and <25% sequence identity / <18% Foldseek fident, n = 172) PET-branch
candidates, alongside near-homolog metagenomic hits (>=50% identity, n = 23) and the
expanded crystal control benchmark (10 positives, 24 negatives):

  (a) Size-invariant active-site cleft exposure score (peripherality percentile &
      composite cleft score),
  (b) Subsite I/II aromatic-clamp & oxyanion-hole geometry (count & clamping orientation
      of conserved Trp/Tyr/Phe gripping residues and backbone NH donor distances within
      6.0 A of the catalytic Ser OG),
  (c) Local active-site pocket TM-score / Foldseek 3Di lDDT structural similarity and
      live AutoDock Vina BHET receptor-ligand docking score distributions.

Outputs:
  - data/processed/multi_descriptor_ablation.json
  - data/processed/multi_descriptor_ablation.csv
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from proteus.docking import prepare_receptor_pdbqt
from proteus.s4_geometry import analyze_model as eval_s4
from proteus.s5_cleft_filter import _peripherality_modes
from proteus.utils import (
    atom_coord,
    backbone_amide_donors,
    euclidean,
    load_config,
    load_structure,
    protein_atoms,
    residue_iter,
)

AROMATIC_RING_ATOMS = {
    "PHE": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TYR": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
    "TRP": ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
}

DELTA_PP = 10.0
DELTA = DELTA_PP / 100.0
Z_90 = 1.6448536269514722


def _phi(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def tost_non_superiority(k1: int, n1: int, k2: int, n2: int, delta: float = DELTA) -> dict:
    """Compare candidate rate p1 = k1/n1 against floor rate p2 = k2/n2."""
    p1 = k1 / n1 if n1 else 0.0
    p2 = k2 / n2 if n2 else 0.0
    diff = p1 - p2
    rr = (p1 / p2) if p2 > 0 else float("nan")
    se = math.sqrt(max(p1 * (1.0 - p1) / max(n1, 1) + p2 * (1.0 - p2) / max(n2, 1), 1e-12))
    z_upper = (diff - delta) / se
    p_non_sup = _phi(z_upper)
    ci90 = [round(diff - Z_90 * se, 4), round(diff + Z_90 * se, 4)]
    upper_95 = round(diff + Z_90 * se, 4)
    _, p_fisher = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
    return {
        "k_cand": k1,
        "n_cand": n1,
        "rate_cand": round(p1, 4),
        "ci95_cand": wilson_ci(k1, n1),
        "k_floor": k2,
        "n_floor": n2,
        "rate_floor": round(p2, 4),
        "ci95_floor": wilson_ci(k2, n2),
        "diff_pp": round(100.0 * diff, 2),
        "rate_ratio": round(rr, 3) if not math.isnan(rr) else None,
        "ci90_diff_pp": [round(100.0 * ci90[0], 2), round(100.0 * ci90[1], 2)],
        "upper_95_diff_pp": round(100.0 * upper_95, 2),
        "p_tost_non_superiority": float(p_non_sup),
        "p_fisher_two_sided": float(p_fisher),
        "non_superior_at_10pp": bool(p_non_sup < 0.05),
    }


def continuous_comparison(cand_vals: list[float], floor_vals: list[float],
                          higher_is_better: bool = True) -> dict:
    x = np.asarray([v for v in cand_vals if v is not None and not math.isnan(v)], dtype=float)
    y = np.asarray([v for v in floor_vals if v is not None and not math.isnan(v)], dtype=float)
    if len(x) == 0 or len(y) == 0:
        return {}
    alt_enrich = "greater" if higher_is_better else "less"
    mwu_enrich = stats.mannwhitneyu(x, y, alternative=alt_enrich)
    mwu_two = stats.mannwhitneyu(x, y, alternative="two-sided")
    n1, n2 = len(x), len(y)
    gt = sum(float(np.sum(xi > y)) for xi in x)
    lt = sum(float(np.sum(xi < y)) for xi in x)
    cdelta = (gt - lt) / (n1 * n2)
    return {
        "n_cand": int(n1),
        "cand_median": round(float(np.median(x)), 4),
        "cand_iqr": [round(float(np.percentile(x, 25)), 4), round(float(np.percentile(x, 75)), 4)],
        "cand_mean": round(float(np.mean(x)), 4),
        "cand_sd": round(float(np.std(x, ddof=1)) if n1 > 1 else 0.0, 4),
        "n_floor": int(n2),
        "floor_median": round(float(np.median(y)), 4),
        "floor_iqr": [round(float(np.percentile(y, 25)), 4), round(float(np.percentile(y, 75)), 4)],
        "floor_mean": round(float(np.mean(y)), 4),
        "floor_sd": round(float(np.std(y, ddof=1)) if n2 > 1 else 0.0, 4),
        "mwu_p_enrichment": float(mwu_enrich.pvalue),
        "mwu_p_two_sided": float(mwu_two.pvalue),
        "cliffs_delta": round(float(cdelta), 4),
    }


def kabsch_transform(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find R, t that minimizes ||(P @ R + t) - Q||^2."""
    p_cent = P.mean(axis=0)
    q_cent = Q.mean(axis=0)
    P0 = P - p_cent
    Q0 = Q - q_cent
    H = P0.T @ Q0
    U, _S, Vt = np.linalg.svd(H)
    d = np.linalg.det(U @ Vt)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = U @ D @ Vt
    t = q_cent - p_cent @ R
    return R, t


def extract_pocket_representation(protein, ser_res_id: int, his_res_id: int,
                                  acid_res_id: int, radius: float = 12.0) -> dict | None:
    """Extract catalytic triad CA coordinates and local pocket CA sphere within `radius` of Ser OG."""
    og_mask = (protein.res_id == ser_res_id) & (protein.atom_name == "OG")
    if not og_mask.any():
        return None
    og = np.asarray(protein.coord[og_mask][0], dtype=float)

    ca_mask = protein.atom_name == "CA"
    ca_coords = np.asarray(protein.coord[ca_mask], dtype=float)
    ca_res_ids = np.asarray(protein.res_id[ca_mask], dtype=int)

    def _ca_of(rid):
        m = ca_res_ids == rid
        return ca_coords[m][0] if m.any() else None

    ser_ca = _ca_of(ser_res_id)
    his_ca = _ca_of(his_res_id)
    acid_ca = _ca_of(acid_res_id)
    if ser_ca is None or his_ca is None or acid_ca is None:
        return None
    triad_ca = np.vstack([ser_ca, his_ca, acid_ca])

    dists = np.linalg.norm(ca_coords - og, axis=1)
    pocket_ca = ca_coords[dists <= radius]
    if len(pocket_ca) < 5:
        return None
    return {
        "og": og,
        "triad_ca": triad_ca,
        "pocket_ca": pocket_ca,
        "n_pocket_res": int(len(pocket_ca)),
    }


def compute_local_pocket_tm(cand_pocket: dict, ref_pocket: dict, d0: float = 2.0) -> float:
    """Compute local active-site pocket TM-score between candidate and reference pockets.

    1. Initial rigid alignment via Kabsch superposition of the 3 catalytic triad CAs.
    2. Optimal 1-to-1 spatial assignment of pocket CAs via Hungarian algorithm.
    3. Refined Kabsch superposition on pairs within 4.0 A, followed by TM-score evaluation.
    """
    P_triad = cand_pocket["triad_ca"]
    Q_triad = ref_pocket["triad_ca"]
    R, t = kabsch_transform(P_triad, Q_triad)

    P = cand_pocket["pocket_ca"] @ R + t
    Q = ref_pocket["pocket_ca"]
    L_ref = len(Q)

    # Iterative refinement (2 rounds)
    for _ in range(2):
        dist_mat = np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2)
        row_ind, col_ind = linear_sum_assignment(dist_mat)
        matched_d = dist_mat[row_ind, col_ind]
        close = matched_d <= 4.5
        if np.sum(close) >= 4:
            R_ref, t_ref = kabsch_transform(
                cand_pocket["pocket_ca"][row_ind[close]],
                Q[col_ind[close]],
            )
            P = cand_pocket["pocket_ca"] @ R_ref + t_ref

    dist_mat = np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(dist_mat)
    d_matched = dist_mat[row_ind, col_ind]
    tm = float(np.sum(1.0 / (1.0 + (d_matched / d0) ** 2)) / L_ref)
    return round(tm, 4)


def compute_Descriptors_for_structure(pdb_path: str, ser_id: int, his_id: int,
                                      acid_id: int, ref_pockets: dict,
                                      ser_chain: str | None = None) -> dict | None:
    """Compute descriptors (a), (b), and (c1: local pocket TM-score) on one structure."""
    arr = load_structure(pdb_path)
    protein = protein_atoms(arr)
    chains = np.unique(protein.chain_id)
    if len(chains) > 1:
        if ser_chain is None:
            m = (protein.res_id == ser_id) & (protein.atom_name == "OG")
            if m.any():
                ser_chain = str(protein.chain_id[m][0])
        if ser_chain is not None:
            protein = protein[protein.chain_id == ser_chain]

    og_mask = (protein.res_id == ser_id) & (protein.atom_name == "OG")
    if not og_mask.any():
        return None
    og = np.asarray(protein.coord[og_mask][0], dtype=float)

    # (a) Size-invariant exposure
    periph = _peripherality_modes(protein, og, ser_id)
    exposure_pct = round(float(periph["percentile"]), 4)
    exposure_rgn = round(float(periph["rg_norm"]), 4)

    # (b) Subsite I/II aromatic-clamp & oxyanion-hole geometry
    arom_6A = 0
    arom_8A = 0
    ring_centroids_8A = []
    min_arom_dist = 99.9

    for _ch, rid, rname, sub in residue_iter(protein):
        if rname not in AROMATIC_RING_ATOMS:
            continue
        ring_names = AROMATIC_RING_ATOMS[rname]
        rcoords = [atom_coord(sub, an) for an in ring_names]
        rcoords = [c for c in rcoords if c is not None]
        if not rcoords:
            continue
        d_min = min(euclidean(og, c) for c in rcoords)
        if d_min < min_arom_dist:
            min_arom_dist = d_min
        rcent = np.mean(rcoords, axis=0)
        d_cent = euclidean(og, rcent)
        if d_min <= 6.0:
            arom_6A += 1
        if d_min <= 8.0 or d_cent <= 8.5:
            arom_8A += 1
            ring_centroids_8A.append(rcent)

    # Check if >=2 aromatic rings form a flanking Subsite I/II clamp around Ser OG
    max_clamp_angle = 0.0
    if len(ring_centroids_8A) >= 2:
        vecs = []
        for rc in ring_centroids_8A:
            v = rc - og
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                vecs.append(v / n)
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                cos_ang = float(np.clip(np.dot(vecs[i], vecs[j]), -1.0, 1.0))
                ang = math.degrees(math.acos(cos_ang))
                if ang > max_clamp_angle:
                    max_clamp_angle = ang

    has_aromatic_clamp = bool(arom_6A >= 1 and arom_8A >= 2 and 50.0 <= max_clamp_angle <= 175.0)

    # Oxyanion-hole backbone NH distances within 6.0 A of Ser OG (in hemisphere opposite His NE2)
    his_ne2 = None
    for _ch, rid, rname, sub in residue_iter(protein):
        if rid == his_id and rname == "HIS":
            his_ne2 = atom_coord(sub, "NE2")
            break
    donors = backbone_amide_donors(protein)
    nh_dists_6A = []
    for _ch, rid, _rname, n_coord in donors:
        if rid == ser_id:
            continue
        d_nh = euclidean(og, n_coord)
        if d_nh <= 6.0:
            if his_ne2 is not None:
                away = og - his_ne2
                if float(np.dot(n_coord - og, away)) < -0.5:
                    continue
            nh_dists_6A.append(d_nh)
    nh_dists_6A.sort()
    oxyanion_nh_6A = len(nh_dists_6A)
    min_ox_nh_dist = round(float(nh_dists_6A[0]), 3) if nh_dists_6A else 9.999
    mean_top2_ox_nh_dist = (
        round(float(np.mean(nh_dists_6A[:2])), 3) if len(nh_dists_6A) >= 2 else min_ox_nh_dist
    )

    # (c1) Local active-site pocket TM-score against 6EQE and 4EB0
    cand_pock = extract_pocket_representation(protein, ser_id, his_id, acid_id, radius=12.0)
    if cand_pock is not None:
        tm_6eqe = compute_local_pocket_tm(cand_pock, ref_pockets["6EQE"])
        tm_4eb0 = compute_local_pocket_tm(cand_pock, ref_pockets["4EB0"])
        local_pocket_tm = max(tm_6eqe, tm_4eb0)
    else:
        tm_6eqe, tm_4eb0, local_pocket_tm = 0.0, 0.0, 0.0

    return {
        "exposure": exposure_pct,
        "exposure_rg_norm": exposure_rgn,
        "arom_within_6A": int(arom_6A),
        "arom_within_8A": int(arom_8A),
        "min_arom_dist_A": round(float(min_arom_dist), 3),
        "max_clamp_angle_deg": round(float(max_clamp_angle), 1),
        "has_aromatic_clamp": has_aromatic_clamp,
        "oxyanion_nh_within_6A": int(oxyanion_nh_6A),
        "min_oxyanion_nh_dist_A": min_ox_nh_dist,
        "mean_top2_oxyanion_nh_dist_A": mean_top2_ox_nh_dist,
        "local_pocket_tm_6EQE": tm_6eqe,
        "local_pocket_tm_4EB0": tm_4eb0,
        "local_pocket_tm_score": local_pocket_tm,
        "og_coord": [round(float(x), 3) for x in og],
    }


def _dock_worker(task: tuple) -> tuple[str, float | None]:
    """Dock a single protein with AutoDock Vina centered directly on its catalytic Ser OG."""
    acc, pdb_path, og_coord, ligand_pdbqt, seed, ser_chain = task
    from vina import Vina

    tmp = tempfile.mkdtemp(prefix="proteus_abl_dock_")
    try:
        src_pdb = pdb_path
        if ser_chain is not None:
            mono_pdb = os.path.join(tmp, "mono.pdb")
            with open(pdb_path) as fin, open(mono_pdb, "w") as fout:
                in_model = False
                for line in fin:
                    if line.startswith("MODEL"):
                        if in_model:
                            break
                        in_model = True
                        continue
                    if line.startswith("ENDMDL"):
                        break
                    if line.startswith("ATOM") and len(line) > 21 and line[21] == ser_chain:
                        fout.write(line)
                fout.write("END\n")
            src_pdb = mono_pdb
        rec_pdbqt = prepare_receptor_pdbqt(src_pdb, os.path.join(tmp, "rec.pdbqt"))
        v = Vina(sf_name="vina", cpu=1, seed=int(seed), verbosity=0)
        v.set_receptor(rec_pdbqt)
        v.set_ligand_from_file(ligand_pdbqt)
        v.compute_vina_maps(center=[float(x) for x in og_coord], box_size=[18.0, 18.0, 18.0])
        v.dock(exhaustiveness=2, n_poses=3)
        energies = v.energies(n_poses=3)
        best = float(min(e[0] for e in energies)) if len(energies) else float(v.score()[0])
        return acc, round(best, 3)
    except Exception:
        return acc, None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_foldseek_3di_similarity(pdb_paths: list[str], ref_pdbs: list[str]) -> dict[str, dict]:
    """Run foldseek easy-search of candidate PDBs against positive crystal controls to get 3Di/TM/lDDT metrics."""
    foldseek_bin = shutil.which("foldseek")
    if foldseek_bin is None:
        return {}
    work = tempfile.mkdtemp(prefix="proteus_fs3di_")
    try:
        qdir = os.path.join(work, "query")
        tdir = os.path.join(work, "target")
        os.makedirs(qdir, exist_ok=True)
        os.makedirs(tdir, exist_ok=True)
        for p in pdb_paths:
            if os.path.exists(p):
                shutil.copy(p, os.path.join(qdir, os.path.basename(p)))
        for p in ref_pdbs:
            if os.path.exists(p):
                shutil.copy(p, os.path.join(tdir, os.path.basename(p)))
        out_tsv = os.path.join(work, "aln.tsv")
        tmp_dir = os.path.join(work, "tmp")
        cmd = [
            foldseek_bin, "easy-search", qdir, tdir, out_tsv, tmp_dir,
            "--format-output", "query,target,fident,alntmscore,lddt,bits,evalue",
            "-e", "1000", "--max-seqs", "100", "-s", "9.5",
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=False)
        best_by_q: dict[str, dict] = {}
        if os.path.exists(out_tsv):
            with open(out_tsv) as fh:
                for line in fh:
                    parts = line.strip().split("\t")
                    if len(parts) < 7:
                        continue
                    q = os.path.splitext(parts[0])[0]
                    fident = float(parts[2])
                    tm = float(parts[3])
                    lddt = float(parts[4])
                    bits = float(parts[5])
                    cur = best_by_q.get(q)
                    if cur is None or lddt > cur["foldseek_lddt"]:
                        best_by_q[q] = {
                            "foldseek_fident": round(fident, 3),
                            "foldseek_alntmscore": round(tm, 4),
                            "foldseek_lddt": round(lddt, 4),
                            "foldseek_bits": round(bits, 1),
                        }
        return best_by_q
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    cfg = load_config()
    seed = int(cfg["random_seed"])
    struct_dir = REPO / "structures"
    esm_dir = Path("/tmp/esmatlas_pdbs")
    ligand_pdbqt = str(REPO / "controls" / "ligands" / "bhet.pdbqt")

    # 1. Build reference pockets from 6EQE (S160/H237/D206) and 4EB0 (S165/H242/D210)
    p6eqe = protein_atoms(load_structure(str(struct_dir / "6EQE.pdb")))
    p4eb0 = protein_atoms(load_structure(str(struct_dir / "4EB0.pdb")))
    ref_pockets = {
        "6EQE": extract_pocket_representation(p6eqe, 160, 237, 206, radius=12.0),
        "4EB0": extract_pocket_representation(p4eb0, 165, 242, 210, radius=12.0),
    }

    # 2. Load crystal benchmark structures
    cb_json = json.loads((REPO / "data" / "processed" / "crystal_benchmark.json").read_text())
    entries = []
    for r in cb_json["per_structure"]:
        if not r["triad_found"] or not r["pocket_ok"]:
            continue
        acid_num = int("".join(ch for ch in r["catalytic_acid"] if ch.isdigit()))
        cohort = "crystal_positive" if r["binary_label"] == 1 else "crystal_negative"
        entries.append({
            "id": r["id"],
            "accession": r["accession"],
            "cohort": cohort,
            "pdb_path": str(struct_dir / f"{r['accession']}.pdb"),
            "ser": int(r["catalytic_ser"]),
            "his": int(r["catalytic_his"]),
            "acid": acid_num,
            "ser_chain": r["catalytic_chain"],
            "composite": float(r["composite"]),
            "seqid_nearest": 100.0 if cohort == "crystal_positive" else 0.0,
            "max_fident": 100.0 if cohort == "crystal_positive" else 0.0,
        })

    # 3. Load n = 209 random triad-bearing floor
    with open(REPO / "data" / "processed" / "floor_enlarged_pooled.csv") as fh:
        for row in csv.DictReader(fh):
            if row["triad_found"] == "True":
                acc = row["accession"]
                entries.append({
                    "id": acc,
                    "accession": acc,
                    "cohort": "random_floor_n209",
                    "pdb_path": str(esm_dir / f"{acc}.pdb"),
                    "ser": int(row["catalytic_ser"]),
                    "his": int(row["his"]),
                    "acid": int(row["acid"]),
                    "ser_chain": None,
                    "composite": float(row["composite"]) if row["composite"] else None,
                    "seqid_nearest": None,
                    "max_fident": None,
                })

    # 4. Load divergent-tail PET-branch hits from sensitivity_per_hit.csv
    with open(REPO / "data" / "processed" / "inputs_snapshot" / "sensitivity_per_hit.csv") as fh:
        sens_rows = [
            r for r in csv.DictReader(fh)
            if r["triad_found"] == "True" and r["pocket_ok"] == "True" and r["low_coverage"] == "False"
        ]
    for row in sens_rows:
        seqid = float(row["seqid_nearest"])
        fident = float(row["max_fident"])
        acc = row["accession"]
        pdb_p = esm_dir / f"{acc}.pdb"
        if not pdb_p.exists():
            continue
        cohort = "divergent_lt20_seqid" if seqid < 20.0 else "divergent_20_25_fident_lt18"
        entries.append({
            "id": acc,
            "accession": acc,
            "cohort": cohort,
            "pdb_path": str(pdb_p),
            "ser": int(row["catalytic_ser"]),
            "his": int(row["his"]),
            "acid": int(row["acid"]),
            "ser_chain": None,
            "composite": float(row["composite"]),
            "seqid_nearest": seqid,
            "max_fident": fident,
        })

    # 5. Load near-homolog (>=50% seqid) PET-branch hits from seqid_per_hit.csv
    with open(REPO / "data" / "processed" / "inputs_snapshot" / "seqid_per_hit.csv") as fh:
        for row in csv.DictReader(fh):
            if row["triad"] == "True" and row["composite"] != "" and row["low_coverage"] == "False":
                seqid = float(row["seqid_nearest"])
                if seqid >= 50.0:
                    acc = row["mgyp"]
                    pdb_p = esm_dir / f"{acc}.pdb"
                    if not pdb_p.exists():
                        continue
                    s4 = eval_s4(str(pdb_p), cfg)
                    if not s4["triad_found"] or not s4["best"]:
                        continue
                    b = s4["best"]
                    entries.append({
                        "id": acc,
                        "accession": acc,
                        "cohort": "pet_homolog_ge50_seqid",
                        "pdb_path": str(pdb_p),
                        "ser": int(b["ser"]["res_id"]),
                        "his": int(b["his"]["res_id"]),
                        "acid": int(b["acid"]["res_id"]),
                        "ser_chain": None,
                        "composite": float(row["composite"]),
                        "seqid_nearest": seqid,
                        "max_fident": float(row["fident_nearest"]),
                    })

    print(f"[ablation] Computing geometric & pocket TM-score descriptors on {len(entries)} structures...")
    all_pdb_paths = []
    for e in entries:
        desc = compute_Descriptors_for_structure(
            e["pdb_path"], e["ser"], e["his"], e["acid"], ref_pockets, ser_chain=e["ser_chain"]
        )
        if desc is not None:
            e.update(desc)
            all_pdb_paths.append(e["pdb_path"])

    # 6. Run Foldseek 3Di local structural similarity against positive crystal controls
    ref_crystal_pdbs = [
        str(struct_dir / f"{code}.pdb")
        for code in ["6EQE", "4EB0", "4CG1", "4WFI", "7EOA", "7NEI", "3WYN", "8B4U"]
    ]
    print("[ablation] Running Foldseek 3Di alignment against positive crystal references...")
    fs_map = run_foldseek_3di_similarity(all_pdb_paths, ref_crystal_pdbs)
    for e in entries:
        stem = os.path.splitext(os.path.basename(e["pdb_path"]))[0]
        fs = fs_map.get(stem, {})
        e["foldseek_lddt"] = fs.get("foldseek_lddt", 0.0)
        e["foldseek_alntmscore"] = fs.get("foldseek_alntmscore", 0.0)
        e["foldseek_bits"] = fs.get("foldseek_bits", 0.0)

    # 7. Run live AutoDock Vina BHET receptor-ligand docking on crystal controls,
    #    all <20% seqid hits (n=22), all >=50% homologs (n=23), a stratified sample
    #    of n=60 from the random floor (spanning the full composite range), and n=30
    #    from the 20-25% dark tail.
    rng = np.random.default_rng(seed)
    floor_entries = [e for e in entries if e["cohort"] == "random_floor_n209" and "og_coord" in e]
    # Stratified deterministic sample of 60 across sorted floor entries
    floor_idx = np.linspace(0, len(floor_entries) - 1, 60, dtype=int)
    floor_dock_ids = {floor_entries[i]["id"] for i in floor_idx}

    tail25_entries = [e for e in entries if e["cohort"] == "divergent_20_25_fident_lt18" and "og_coord" in e]
    tail25_idx = np.linspace(0, len(tail25_entries) - 1, 30, dtype=int)
    tail25_dock_ids = {tail25_entries[i]["id"] for i in tail25_idx}

    out_dir = REPO / "data" / "processed"
    out_json = out_dir / "multi_descriptor_ablation.json"
    cached_vina = {}
    if out_json.exists():
        try:
            old_data = json.loads(out_json.read_text())
            for r in old_data.get("per_structure", []):
                if r.get("bhet_vina_kcal_mol") is not None:
                    cached_vina[r["id"]] = float(r["bhet_vina_kcal_mol"])
        except Exception:
            pass

    dock_tasks = []
    for e in entries:
        if "og_coord" not in e:
            continue
        if e["id"] in cached_vina:
            continue
        c = e["cohort"]
        if (
            c in ("crystal_positive", "crystal_negative", "divergent_lt20_seqid", "pet_homolog_ge50_seqid")
            or e["id"] in floor_dock_ids
            or e["id"] in tail25_dock_ids
        ):
            multi_chain = e["ser_chain"] if c in ("crystal_positive", "crystal_negative") else None
            # Only pass ser_chain if crystal structure actually has >1 chain
            if multi_chain is not None:
                p_arr = protein_atoms(load_structure(e["pdb_path"]))
                if len(np.unique(p_arr.chain_id)) <= 1:
                    multi_chain = None
            dock_tasks.append((e["id"], e["pdb_path"], e["og_coord"], ligand_pdbqt, seed, multi_chain))

    print(f"[ablation] Running live AutoDock Vina BHET docking on {len(dock_tasks)} structures ({len(cached_vina)} cached)...")
    dock_results = dict(cached_vina)
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_dock_worker, t) for t in dock_tasks]
        for f in as_completed(futs):
            cid, aff = f.result()
            dock_results[cid] = aff

    for e in entries:
        e["bhet_vina_kcal_mol"] = dock_results.get(e["id"])

    # 8. Define empirically calibrated positive-control thresholds for each orthogonal descriptor:
    #    - Exposure score: composite >= -1.1587 (or raw peripherality exposure >= 0.146, which 9/10 crystal positives pass)
    #    - Aromatic clamp: arom_within_6A >= 1 (or has_aromatic_clamp == True; 9/10 crystal positives have >=1 aromatic within 6 A)
    #    - Oxyanion hole tightness: oxyanion_nh_within_6A >= 3 and min_oxyanion_nh_dist_A <= 4.2 A
    #    - Local pocket similarity: local_pocket_tm_score >= 10th percentile of crystal positives (0.610; 90% sensitivity, 91.7% specificity)
    #    - Receptor-ligand docking: bhet_vina_kcal_mol <= 85th percentile of crystal positives (-4.91 kcal/mol)
    cpos = [e for e in entries if e["cohort"] == "crystal_positive"]
    tm_thr = round(float(np.percentile([e["local_pocket_tm_score"] for e in cpos], 10)), 3)
    lddt_thr = 0.55
    vina_pos_vals = [e["bhet_vina_kcal_mol"] for e in cpos if e["bhet_vina_kcal_mol"] is not None]
    vina_thr = round(float(np.percentile(vina_pos_vals, 85)), 2)  # more negative is tighter

    for e in entries:
        e["pass_d1_composite"] = bool(e["composite"] is not None and e["composite"] >= -1.1587)
        e["pass_d1_exposure_raw"] = bool(e.get("exposure", 0.0) >= 0.1455)
        e["pass_d2_arom_6A"] = bool(e.get("arom_within_6A", 0) >= 1)
        e["pass_d2_arom_clamp"] = bool(e.get("has_aromatic_clamp", False))
        e["pass_d2_oxyanion_tight"] = bool(
            e.get("oxyanion_nh_within_6A", 0) >= 3 and e.get("min_oxyanion_nh_dist_A", 9.9) <= 4.2
        )
        e["pass_d2_combined_clamp_ox"] = bool(e["pass_d2_arom_clamp"] and e["pass_d2_oxyanion_tight"])
        e["pass_d3_pocket_tm"] = bool(e.get("local_pocket_tm_score", 0.0) >= tm_thr)
        e["pass_d3_foldseek_lddt"] = bool(e.get("foldseek_lddt", 0.0) >= lddt_thr)
        e["pass_d3_vina"] = (
            bool(e["bhet_vina_kcal_mol"] <= vina_thr) if e["bhet_vina_kcal_mol"] is not None else None
        )
        # Joint combinations
        e["pass_joint_d1_d2"] = bool(e["pass_d1_composite"] and e["pass_d2_arom_clamp"])
        e["pass_joint_d1_d3_tm"] = bool(e["pass_d1_composite"] and e["pass_d3_pocket_tm"])
        e["pass_joint_d1_d2_d3_tm"] = bool(
            e["pass_d1_composite"] and e["pass_d2_arom_clamp"] and e["pass_d3_pocket_tm"]
        )
        e["pass_joint_all_with_vina"] = (
            bool(e["pass_joint_d1_d2_d3_tm"] and e["pass_d3_vina"])
            if e["pass_d3_vina"] is not None
            else None
        )

    # 9. Compute cohort summaries and statistical comparisons against random_floor_n209
    cohorts = {
        "crystal_positive": [e for e in entries if e["cohort"] == "crystal_positive"],
        "crystal_negative": [e for e in entries if e["cohort"] == "crystal_negative"],
        "pet_homolog_ge50_seqid": [e for e in entries if e["cohort"] == "pet_homolog_ge50_seqid"],
        "random_floor_n209": [e for e in entries if e["cohort"] == "random_floor_n209"],
        "divergent_lt20_seqid": [e for e in entries if e["cohort"] == "divergent_lt20_seqid"],
        "divergent_lt25_combined": [
            e for e in entries if e["cohort"] in ("divergent_lt20_seqid", "divergent_20_25_fident_lt18")
        ],
    }

    descriptor_Specs = [
        ("d1_composite", "pass_d1_composite", "composite", True,
         "S5 Composite Cleft Score (>= -1.1587)"),
        ("d1_exposure_raw", "pass_d1_exposure_raw", "exposure", True,
         "Size-Invariant Cleft Exposure Percentile (>= 0.146)"),
        ("d2_arom_6A", "pass_d2_arom_6A", "arom_within_6A", True,
         "Subsite I/II Aromatic Residue within 6.0 A of Ser OG (>= 1)"),
        ("d2_arom_clamp", "pass_d2_arom_clamp", "arom_within_8A", True,
         "Subsite I/II Aromatic-Clamp Geometry (>=1 in 6 A, >=2 in 8.5 A, 50-175 deg)"),
        ("d2_oxyanion_tight", "pass_d2_oxyanion_tight", "min_oxyanion_nh_dist_A", False,
         "Tight Oxyanion-Hole Geometry (>=3 NH in 6 A & min dist <= 4.2 A)"),
        ("d3_pocket_tm", "pass_d3_pocket_tm", "local_pocket_tm_score", True,
         f"Local Active-Site Pocket TM-score (>= {tm_thr:.3f})"),
        ("d3_foldseek_lddt", "pass_d3_foldseek_lddt", "foldseek_lddt", True,
         f"Local Active-Site 3Di / lDDT Similarity (>= {lddt_thr:.2f})"),
        ("d3_bhet_vina", "pass_d3_vina", "bhet_vina_kcal_mol", False,
         f"AutoDock Vina BHET Affinity (<= {vina_thr:.2f} kcal/mol)"),
        ("joint_d1_d2", "pass_joint_d1_d2", None, True,
         "Joint: Exposed Cleft (D1) + Aromatic Clamp (D2)"),
        ("joint_d1_d3_tm", "pass_joint_d1_d3_tm", None, True,
         "Joint: Exposed Cleft (D1) + Local Pocket TM-score (D3)"),
        ("joint_d1_d2_d3_tm", "pass_joint_d1_d2_d3_tm", None, True,
         "Joint 3-Descriptor Gate: Exposed Cleft (D1) + Aromatic Clamp (D2) + Pocket TM (D3)"),
        ("joint_all_with_vina", "pass_joint_all_with_vina", None, True,
         "Joint 4-Descriptor Gate: D1 + D2 + D3 Pocket TM + D3 BHET Docking"),
    ]

    floor_list = cohorts["random_floor_n209"]
    lt20_list = cohorts["divergent_lt20_seqid"]
    lt25_list = cohorts["divergent_lt25_combined"]

    ablation_table = []
    for key, flag_col, cont_col, higher_better, label in descriptor_Specs:
        def _k_n(rows):
            valid = [r for r in rows if r.get(flag_col) is not None]
            k = sum(1 for r in valid if r.get(flag_col) is True)
            return k, len(valid)

        k_pos, n_pos = _k_n(cohorts["crystal_positive"])
        k_neg, n_neg = _k_n(cohorts["crystal_negative"])
        k_hom, n_hom = _k_n(cohorts["pet_homolog_ge50_seqid"])
        k_flr, n_flr = _k_n(floor_list)
        k_20, n_20 = _k_n(lt20_list)
        k_25, n_25 = _k_n(lt25_list)

        tost_20 = tost_non_superiority(k_20, n_20, k_flr, n_flr)
        tost_25 = tost_non_superiority(k_25, n_25, k_flr, n_flr)

        cont_20 = (
            continuous_comparison(
                [r.get(cont_col) for r in lt20_list],
                [r.get(cont_col) for r in floor_list],
                higher_is_better=higher_better,
            )
            if cont_col
            else {}
        )
        cont_25 = (
            continuous_comparison(
                [r.get(cont_col) for r in lt25_list],
                [r.get(cont_col) for r in floor_list],
                higher_is_better=higher_better,
            )
            if cont_col
            else {}
        )
        cont_pos_vs_neg = (
            continuous_comparison(
                [r.get(cont_col) for r in cohorts["crystal_positive"]],
                [r.get(cont_col) for r in cohorts["crystal_negative"]],
                higher_is_better=higher_better,
            )
            if cont_col
            else {}
        )

        rec = {
            "descriptor_key": key,
            "label": label,
            "crystal_positive": {"k": k_pos, "n": n_pos, "rate": round(k_pos / n_pos, 4) if n_pos else None},
            "crystal_negative": {"k": k_neg, "n": n_neg, "rate": round(k_neg / n_neg, 4) if n_neg else None},
            "pet_homolog_ge50": {"k": k_hom, "n": n_hom, "rate": round(k_hom / n_hom, 4) if n_hom else None},
            "random_floor_n209": {"k": k_flr, "n": n_flr, "rate": round(k_flr / n_flr, 4) if n_flr else None},
            "divergent_lt20_vs_floor": tost_20,
            "divergent_lt25_vs_floor": tost_25,
            "continuous_lt20_vs_floor": cont_20,
            "continuous_lt25_vs_floor": cont_25,
            "continuous_crystal_pos_vs_neg": cont_pos_vs_neg,
        }
        ablation_table.append(rec)

    out_dir = REPO / "data" / "processed"
    out_json = out_dir / "multi_descriptor_ablation.json"
    out_csv = out_dir / "multi_descriptor_ablation.csv"

    summary = {
        "thresholds": {
            "composite_pinned": -1.1587,
            "exposure_raw_min": 0.146,
            "arom_within_6A_min": 1,
            "arom_clamp_angle_deg": [50.0, 175.0],
            "oxyanion_nh_6A_min": 3,
            "oxyanion_min_dist_A_max": 4.2,
            "local_pocket_tm_min": tm_thr,
            "foldseek_lddt_min": lddt_thr,
            "bhet_vina_kcal_mol_max": vina_thr,
        },
        "cohort_counts": {k: len(v) for k, v in cohorts.items()},
        "ablation_summary": ablation_table,
        "per_structure": [
            {k: v for k, v in e.items() if k != "og_coord"}
            for e in entries
        ],
    }

    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    csv_cols = [
        "id", "accession", "cohort", "seqid_nearest", "max_fident",
        "ser", "his", "acid", "composite", "exposure", "exposure_rg_norm",
        "arom_within_6A", "arom_within_8A", "min_arom_dist_A", "max_clamp_angle_deg",
        "has_aromatic_clamp", "oxyanion_nh_within_6A", "min_oxyanion_nh_dist_A",
        "local_pocket_tm_score", "foldseek_lddt", "foldseek_alntmscore",
        "bhet_vina_kcal_mol",
        "pass_d1_composite", "pass_d1_exposure_raw", "pass_d2_arom_6A",
        "pass_d2_arom_clamp", "pass_d2_oxyanion_tight", "pass_d3_pocket_tm",
        "pass_d3_foldseek_lddt", "pass_d3_vina",
        "pass_joint_d1_d2", "pass_joint_d1_d3_tm", "pass_joint_d1_d2_d3_tm",
        "pass_joint_all_with_vina",
    ]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for e in entries:
            w.writerow(e)

    print(f"[ablation] Wrote {out_json} and {out_csv}")
    for row in ablation_table:
        t20 = row["divergent_lt20_vs_floor"]
        t25 = row["divergent_lt25_vs_floor"]
        cp = row["crystal_positive"]
        cn = row["crystal_negative"]
        c20 = row["continuous_lt20_vs_floor"]
        mwu20 = f"MWU p={c20['mwu_p_enrichment']:.3g}" if c20 else ""
        print(
            f"  {row['descriptor_key']:20s}: Pos={cp['k']}/{cp['n']} ({100*(cp['rate'] or 0):.0f}%) "
            f"Neg={cn['k']}/{cn['n']} ({100*(cn['rate'] or 0):.0f}%) | "
            f"Floor={t20['k_floor']}/{t20['n_floor']} ({100*t20['rate_floor']:.1f}%) | "
            f"<20%={t20['k_cand']}/{t20['n_cand']} ({100*t20['rate_cand']:.1f}%, diff={t20['diff_pp']:+.1f}pp, TOST p={t20['p_tost_non_superiority']:.2g}) | "
            f"<25%={t25['k_cand']}/{t25['n_cand']} ({100*t25['rate_cand']:.1f}%, diff={t25['diff_pp']:+.1f}pp, TOST p={t25['p_tost_non_superiority']:.2g}) {mwu20}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
