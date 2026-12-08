# Proteus

Structure-first mining of the **dark proteome** for **divergent PET-hydrolase
candidates**. Rather than starting from sequence homology to known PETases — which
by construction can only re-find close relatives — Proteus structurally triages
uncharacterized proteins, folds the survivors, then gates on the *catalytic
architecture* of a serine hydrolase (α/β-hydrolase fold, Ser-His-Asp triad,
oxyanion hole, a suitable substrate cleft). Sequence clustering is used only to
**dereplicate** the input corpus, never to homology-gate it: **dereplicate ≠
homology-gate**, so the divergent tail we actually care about stays in play.

## Archive & Verification

- **Code & Data Archive:** Zenodo DOI [`10.5281/zenodo.20758580`](https://doi.org/10.5281/zenodo.20758580)
- Run unit tests: `PYTHONPATH=src pytest -q`

## Compute split: LOCAL (M4 Air) vs GCE burst

The pipeline narrows the corpus **locally and cheaply** before spending any GPU
time, so only the S2 shortlist is ever folded.

- **LOCAL — M4 MacBook Air (Apple Silicon, arm64, MPS/CPU, no CUDA):** the cheap
  triage + analysis half. MMseqs2 dereplication (S0), ProstT5 seq→3Di (S1),
  Foldseek fold-class triage (S2), catalytic-geometry and cleft analysis (S4–S5),
  fpocket, and small AutoDock Vina runs.
- **GCE burst (scaffolded in [`gce/`](gce/), NOT installed here):** the heavy fold
  half. ESMFold batch folding (S3). This project has **no GPU quota**, so the fold
  runs on **CPU** (a C4 VM) — slow + RAM-heavy, but the narrowed shortlist is small;
  flip `compute.gce_burst.accelerator` to move to GPU once quota is granted. Only the
  **S2 shortlist FASTA** is shipped up; folded structures are pulled back for S4–S5.
  See [`gce/sync.md`](gce/sync.md).

Folding is offloaded, so there is **no hard local compute blocker**.

## Pipeline stages (S0–S5)

| Stage | File | Where | What it does |
|---|---|---|---|
| **S0** | `src/proteus/s0_dereplicate.py` | LOCAL | MMseqs2 clustering to **dereplicate** (collapse near-identical seqs). NOT a homology gate. |
| **S1** | `src/proteus/s1_tokenize.py` | LOCAL | ProstT5 translates sequence → Foldseek 3Di alphabet (cheap structural proxy; MPS, cpu fallback). |
| **S2** | `src/proteus/s2_foldclass_triage.py` | LOCAL | Foldseek triage vs the **α/β-hydrolase fold CLASS** (unseeded — fold, not template). Emits the shortlist FASTA. |
| **S3** | `src/proteus/s3_fold.py` (local dry-run) + `gce/run_fold.py` (on-box) | **GCE** | ESMFold batch fold; mean-pLDDT filter; length-chunk long seqs. **Local = dry-run only** (validate FASTA + emit job manifest; never fold on MPS). The on-box runner folds on **CPU** (no GPU quota), resumable + pLDDT-gated. |
| **S4** | `src/proteus/s4_geometry.py` | LOCAL | Catalytic geometry gate on returned models: Ser-His-Asp triad + oxyanion hole. |
| **S5** | `src/proteus/s5_cleft_filter.py` | LOCAL | Cleft metrics A–E (fpocket), scored **anchored to the positive controls**. |
| P4 | `src/proteus/docking/` | LOCAL (small) | AutoDock Vina docking of the PET-mimic BHET into the catalytic cleft (box on the S4 Ser OG). Large/GPU docking bursts to GCE. |

### Ingestion & orchestration

| Module | What it does |
|---|---|
| `proteus.fetch_corpus` | Resolve `corpus.sources` (UniProt queries / URLs) into `data/raw` shards + a provenance manifest. |
| `proteus.corpus` | Assemble + length-filter the raw shards into one corpus FASTA (the S0 input); sanitises ids so MMseqs2/Foldseek and the parsers agree. |
| `proteus.pipeline` | One command: corpus → S0 → S1 → S2 → S3 manifest, with the narrowing-funnel report. |
| `proteus.launch` | Drive the GCE burst (validate manifest → stage-up → create → fold → stage-down → delete). **Dry-run by default.** |
| `proteus.screen` | Resume after folding: S4 geometry → S5 cleft → control-anchored score → ranked PETase-like hits. |
| `proteus.calibrate` | Calibrate S4+S5 on the controls (separation verdict, operating point) + held-out divergent-positive recovery. |
| `proteus.atlas` | **Inverted discovery:** Foldseek the α/β-hydrolase fold-class query against the pre-folded ESM Metagenomic Atlas, fetch hit structures, biome-tag them (`data/interim/atlas_hits.json`). Pluggable backend (`api` \| `local_db`); endpoints + provenance in `envlog/atlas-endpoints.md`. |
| `proteus.atlas_screen` | Feed the Atlas hits into `proteus.screen` (S4→S5) at the **widened** operating point → `data/processed/atlas_candidates.csv` (accession, composite, above/below line, biome, marine, pLDDT, triad). |

## Atlas discovery (inverted pipeline)

The Atlas is **pre-folded**, so discovery inverts the pipeline (S0/S1/S3 sit out):
search the broad fold-class query against the Atlas, pull the hit structures, and
screen them at the widened operating point. The `api` backend submits the fold-class
reference structures to the hosted Atlas Foldseek search (server-side 3Di — no local
Foldseek); on a hosted-search outage it logs and surfaces the `local_db` fallback.
See `envlog/atlas-pilot.md` for the bounded pilot run.

```
PYTHONPATH=src python -m proteus.atlas        --out data/interim/atlas_hits.json --hits-dir structures/atlas_hits
PYTHONPATH=src python -m proteus.atlas_screen --hits data/interim/atlas_hits.json --out data/processed/atlas_candidates
```

## Run the local narrowing pipeline

The front door (`proteus.corpus`) assembles + length-filters the raw FASTA shards
in `data/raw` into one corpus; `proteus.pipeline` then chains **corpus → S0 → S1 →
S2 → S3 job manifest** in one command and prints the narrowing funnel:

```bash
# (optional) fetch the configured corpus.sources (UniProt queries / URLs) into data/raw:
PYTHONPATH=src python -m proteus.fetch_corpus
# ...or drop dark-proteome FASTA(.gz) shards in data/raw/ (corpus.fasta_glob) directly, then:
PYTHONPATH=src python -m proteus.pipeline --out data/interim
#   corpus N (length-filtered) → S0 reps → S2 shortlist → S3 manifest
# ship data/interim/s2_shortlist.fasta + s3_job_manifest.json to GCE (gce/sync.md)
```

S3 folds on the GCE burst box. When the models come back, **resume locally**:

```bash
PYTHONPATH=src python -m proteus.screen \
  --folded structures/folded --struct-dir structures \
  --out data/processed/s4s5_candidates        # S4 geometry + S5 cleft, control-anchored
PYTHONPATH=src python -m proteus.docking \
  --candidates data/processed/s4s5_candidates.json --models structures/folded \
  --out data/processed/docking                # Vina dock BHET into the PETase-like hits
```

(S2 needs pre-built reference DBs — set `s2_foldclass_triage.references[].db`.)

## Controls & Expanded 35-Structure Crystal Benchmark

`controls/references.csv` defines the locked **35-crystal-structure benchmark panel** (`controls/MANIFEST.json` stores SHA-256 checksums for all 35 experimental PDB structures):

- **Core Positive Anchor (`n = 2`) & Expanded PET-Active Positives (`n = 10` total):**
  - Core anchors: *Ideonella sakaiensis* IsPETase (`6EQE`), leaf-branch compost cutinase LCC_WT (`4EB0`).
  - Held-out recovery & expanded benchmark positives: *Thermobifida fusca* TfCut2 (`4CG1`), *Saccharomonospora viridis* Cut190 apo (`4WFI`) and $\text{Ca}^{2+}$-bound (`4WFJ`), *Bhr*PETase (`7EOA`), compost metagenome PHL7 / PES-H1 (`7NEI`), *Thermobifida alba* Est119 (`3WYN`), *Humicola insolens* cutinase HiC (`4OYY`), and *Candidatus* Bathyarchaeota archaeal PET46 (`8B4U`).
- **Catalytic-Triad Inactivation Trap (`n = 1`):** LCC_ICCG S165A (`6THS`; 0 triads at `S4`).
- **Expanded Non-PET Serine Hydrolase Negatives (`n = 24` across 4 enzyme families, `n = 6` per family):**
  - *Triacylglycerol Lipases (`n = 6`):* `1TCA`, `1CRL`, `1CVL`, `1EX9`, `1ETH`, `1THG`.
  - *Carboxylesterases (`n = 6`):* `1EVQ`, `1QE3`, `1AQL`, `1YA8`, `1USW`, `1G66`.
  - *Cholinesterases (`n = 6`):* `1EA5`, `4EY4`, `1J06`, `1P0I`, `2BCE`, `1C2B`.
  - *Serine Proteases (`n = 6`):* `1QFS`, `1ACB`, `2PKC`, `1CSE`, `1SGT`, `1PPF`.

```bash
python3 controls/fetch_controls.py            # downloads all 35 PDBs -> structures/, writes MANIFEST.json (+sha256)
PYTHONPATH=src python3 analysis/crystal_benchmark.py   # runs S4+S5, ROC/PR-AUC, 10k bootstrap, 34-fold LOO-CV
PYTHONPATH=src python3 analysis/multi_descriptor_ablation.py  # runs D1-D3 + AutoDock Vina BHET ablation (N=439)
python3 analysis/make_figures.py              # generates publication vector PDF/SVG/PNG figures (figs/ & figures/)
python3 analysis/verify_consistency.py        # verifies 100% agreement between JSON/CSV artifacts and manuscript TeX
```

Structure rows are pulled from RCSB with a sha256 manifest. The PET-mimic docking
ligand is committed at `controls/ligands/bhet.pdbqt` (BHET, prepared with Open Babel).

## Validation & Manuscript Reproducibility

- **Expanded Crystal Benchmark (`data/processed/crystal_benchmark.json`):** At the pinned decision boundary (`-1.1587`), the pipeline recovers `10/10` (`100.0%` sensitivity, Wilson 95% CI `72.2–100.0%`) verified PETases/cutinases and rejects `24/24` (`100.0%` specificity, Wilson 95% CI `86.2–100.0%`) non-PET serine hydrolases, with composite ROC-AUC = `1.000`, PR-AUC = `1.000`, exposure-only ROC-AUC = `0.975`, and 34-fold LOO-CV ROC-AUC = `0.971` (PR-AUC = `0.959`).
- **Multi-Descriptor & Docking Ablation (`data/processed/multi_descriptor_ablation.json`):** Evaluates cleft exposure (`D1`), Subsite I/II aromatic-clamp & oxyanion-hole geometry (`D2`), and local 12 Å pocket Kabsch TM-score + live AutoDock Vina BHET docking (`D3`) across `N = 439` structures (`168` docked), confirming `0/22` (`0.0%`) pass rates in the `<20%` sequence-identity dark tail across all selective single-feature and conjunction gates.
- **Manuscript Compilation:** `proteus_manuscript_gigascience.tex` (main manuscript) and `proteus_supporting_information.tex` (Supporting Information: Fig S1, Tables S1–S2).

## Reproduce the environment (on the M4)

The local env targets **osx-arm64 (Apple Silicon), MPS/CPU, no CUDA**, built with
Miniforge:

```bash
CONDA_SUBDIR=osx-arm64 mamba env create -f environment.yml
conda activate proteus
python -c "import torch; print('mps', torch.backends.mps.is_available())"   # expect True
python controls/fetch_controls.py
pytest tests/test_smoke.py -v          # every LOCAL tool must show positive output → GREEN
# then capture the real locks:
pip freeze        > requirements-lock.txt
conda env export  > envlog/conda-env-resolved.yml
```

Resolution order per tool: native osx-arm64 conda → Homebrew (arm64) → x86 via
`CONDA_SUBDIR=osx-64` under Rosetta 2 (last resort).

Pinned/resolved versions live in the lockfiles — treat them as **generated, not
hand-edited**:

- `requirements-lock.txt` — `pip freeze` of the resolved env.
- `envlog/conda-env-resolved.yml` — `conda env export` of the resolved env.
- `envlog/recon-report.md` — host recon (OS/arch/RAM/MPS) + GO/WARNING verdict.
- `envlog/env-failures.md` — per-tool resolution source + any deviations.

> ⚠️ **This scaffold was generated in a Linux x86_64 cloud container, not on the
> M4.** MPS and the osx-arm64 conda solve therefore could not be exercised here, so
> the committed lockfiles are **placeholders pending generation on the Mac** — run
> the commands above to produce the real freeze and a GREEN env. The host-agnostic
> piece that *was* validated: `s3_fold.py --dry-run` emits a valid job manifest, and
> the smoke suite collects/skips cleanly. Details in `envlog/env-failures.md`.

## Reproducibility / random seed

The global `random_seed` lives in [`config/proteus.yaml`](config/proteus.yaml)
(`random_seed: 1729`) alongside paths, device (`mps|cpu`), corpus selection, and
per-stage thresholds. **Every stochastic step** (S0 MMseqs2, S3 ESMFold/torch on
GCE, docking search) must read the seed from there — do not hardcode seeds in
stage code.

## Tests & CI

The suite is **positive-output** (asserts real artifacts, not just "no exception") and
**tool-gated** (a test skips cleanly if its tool/weights/structures are absent, so it
never falsely fails). Install the local toolchain — the **same script** CI and the web
SessionStart hook use — then run ruff + pytest:

```bash
bash scripts/setup_tools.sh                 # MMseqs2, Foldseek, fpocket, Open Babel,
                                            # Python deps + ruff + vina, control structures.
PROTEUS_FETCH_WEIGHTS=1 bash scripts/setup_tools.sh   # also fetch the ~2.4 GB ProstT5 weights
export PATH="$HOME/.proteus-tools/bin:$PATH"
ruff check src/ tests/
python -m pytest -q
```

- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs ruff + pytest on
  every PR/push, reusing `scripts/setup_tools.sh` (no weights → S1/S2/pipeline skip).
- **Claude Code on the web**: a `SessionStart` hook (`.claude/`) auto-installs the full
  toolchain (incl. weights) so tool-gated tests run in-session.

## Layout

```
config/proteus.yaml      paths, corpus (+ sources), thresholds, device (mps|cpu), RANDOM SEED
controls/                locked control set + fetch script + MANIFEST (+sha256); ligands/bhet.pdbqt
src/proteus/             stages s0–s5; corpus, fetch_corpus, pipeline, screen, launch, calibrate; docking/, utils/
gce/                    burst fold image (Dockerfile.fold), on-box run_fold.py, sync notes (sync.md)
tests/                   positive-output tests per stage + smoke (per-tool) + end-to-end funnel
scripts/setup_tools.sh   shared toolchain installer (CI + SessionStart hook)
.github/workflows/ci.yml ruff + pytest on PRs
.claude/                 Claude-Code-on-the-web SessionStart hook
envlog/                  recon report, env-failures, resolved-version snapshots
data/{raw,interim,processed}/   gitignored corpora/artifacts
```

## Manual steps left to the operator

1. **GuaPA / MG8 sequences (unresolved)** — GuaPA (archaeal PETase, Acosta et al.
   2025) repo `marcottelab/GuaPA` is unreachable; MG8 (saliva-metagenome PETase,
   Eiamthong et al., *Angew. Chem.* 2022) has no PDB and its SI accession is not
   located. If you obtain either sequence, drop the FASTA in `data/raw/`, fold it on
   GCE, and add the structure to calibration. Until then the divergent-positive
   structures PET46/Cut190/TfCut2 stand in (see Controls).
2. **ADFRsuite** — x86-only; install separately (Scripps) under Rosetta 2 if needed
   for receptor prep, or prefer Open Babel / Meeko. Not pip/conda installable on arm64.
3. **Provision a GCE box for S3** — build/push `gce/Dockerfile.fold` (pin the
   ESMFold toolchain on the first build — CPU torch, no CUDA), then drive the burst with
   `proteus.launch` (or the manual steps in `gce/sync.md`).
4. Run install + `pytest` **on the M4** to reach a GREEN env and generate the real
   lockfiles (`requirements-lock.txt`, `envlog/conda-env-resolved.yml`).
