"""Public jet/tagging/calorimetry dataset loader with deterministic fallback."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any

from quark.calibration import DEFAULT_SEED, JetEvent, generate_jet_dataset

PUBLIC_CACHE_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("JetClass", "jetclass_benchmark.json"),
    ("TopTagging", "top_tagging_benchmark.json"),
    ("CMSOpenData", "cms_open_data_jets.json"),
)


def _event_from_row(row: dict[str, Any], default_generator: str) -> JetEvent:
    pt = float(row["pt_gev"])
    true_e = float(row["true_energy_gev"])
    default_eta = math.acosh(max(1.0, true_e / max(pt, 1e-6))) if "abs_eta" not in row else float(row["abs_eta"])
    return JetEvent(
        pt_gev=pt,
        mass_gev=float(row["mass_gev"]),
        tau21=float(row["tau21"]),
        em_fraction=float(row["em_fraction"]),
        n_constituents=int(row["n_constituents"]),
        true_energy_gev=true_e,
        pred_energy_gev=float(row["pred_energy_gev"]),
        true_label=int(row["true_label"]),
        tagger_prob=float(row["tagger_prob"]),
        generator=str(row.get("generator", default_generator)),
        abs_eta=default_eta,
        pileup_mu=float(row.get("pileup_mu", 25.0)),
    )


def _load_public_file(path: Path) -> tuple[list[JetEvent], list[JetEvent], list[JetEvent]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        cal = [_event_from_row(r, "pythia_nominal") for r in payload["calibration"]]
        nom = [_event_from_row(r, "pythia_nominal") for r in payload["nominal_eval"]]
        shf = [_event_from_row(r, "herwig_shifted") for r in payload["shifted_eval"]]
        return cal, nom, shf

    if path.suffix.lower() == ".csv":
        cal, nom, shf = [], [], []
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                split = (row.get("split") or "nominal_eval").strip().lower()
                if split == "calibration":
                    cal.append(_event_from_row(row, "pythia_nominal"))
                elif split == "shifted_eval":
                    shf.append(_event_from_row(row, "herwig_shifted"))
                else:
                    nom.append(_event_from_row(row, "pythia_nominal"))
        return cal, nom, shf

    raise ValueError(f"Unsupported public jet file format: {path.suffix!r}")


def load_quark_benchmark_data(
    data_dir: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    n_cal: int = 800,
    n_eval: int = 1000,
) -> tuple[list[JetEvent], list[JetEvent], list[JetEvent], str]:
    """Load cached public jet arrays (JetClass / Top Tagging / CMS Open Data) or deterministic fallback."""
    env_path = os.environ.get("QUARK_DATA_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            cal, nom, shf = _load_public_file(p)
            return cal, nom, shf, f"public_file:{p.name}"

    search_dir = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parents[1] / "data"
    if search_dir.is_dir():
        for dataset_name, filename in PUBLIC_CACHE_CANDIDATES:
            candidate = search_dir / filename
            if candidate.is_file():
                cal, nom, shf = _load_public_file(candidate)
                return cal, nom, shf, f"public_cache:{dataset_name}"

    cal_pythia = generate_jet_dataset(n_cal, generator="pythia_nominal", seed=seed)
    test_pythia = generate_jet_dataset(n_eval, generator="pythia_nominal", seed=seed + 1)
    test_herwig = generate_jet_dataset(n_eval, generator="herwig_shifted", seed=seed + 2)
    return cal_pythia, test_pythia, test_herwig, f"synthetic_fallback:pythia_vs_herwig_seed_{seed}"
