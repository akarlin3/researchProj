"""CLI entry point for Compass v1.0 (`compass-design`)."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any
import numpy as np

from compass.benchmark import DEFAULT_SEED, run_compass_benchmark, write_results
from compass.data_loader import load_ivim_protocols
from compass.designer import AdaptiveMeasurementDesigner


def _load_history_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    b_vals: list[float] = []
    y_vals: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Empty history CSV: {path}")
        norm_fields = {f.strip().lower(): f for f in reader.fieldnames if f is not None}
        b_col = norm_fields.get("b") or norm_fields.get("b_value") or norm_fields.get("bvalue")
        y_col = norm_fields.get("y") or norm_fields.get("signal") or norm_fields.get("measurement")
        if b_col is None or y_col is None:
            raise ValueError(f"History CSV must contain 'b' and 'y' columns (got {reader.fieldnames})")
        for row in reader:
            b_raw = (row.get(b_col) or "").strip()
            y_raw = (row.get(y_col) or "").strip()
            if not b_raw and not y_raw:
                continue
            b_vals.append(float(b_raw))
            y_vals.append(float(y_raw))
    if not b_vals:
        raise ValueError(f"No measurement rows found in {path}")
    return np.asarray(b_vals, dtype=np.float64), np.asarray(y_vals, dtype=np.float64)


def _load_history_json(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        if not data:
            raise ValueError(f"Empty history list in {path}")
        b_vals = [float(item["b"]) for item in data]
        y_vals = [float(item["y"]) for item in data]
        return np.asarray(b_vals, dtype=np.float64), np.asarray(y_vals, dtype=np.float64)
    if isinstance(data, dict):
        b_key = "b" if "b" in data else ("b_values" if "b_values" in data else None)
        y_key = "y" if "y" in data else ("measurements" if "measurements" in data else None)
        if b_key is None or y_key is None:
            raise ValueError(f"History JSON object must contain 'b' and 'y' keys (got {list(data.keys())})")
        b_arr = np.asarray(data[b_key], dtype=np.float64)
        y_arr = np.asarray(data[y_key], dtype=np.float64)
        if b_arr.size == 0 or b_arr.size != y_arr.size:
            raise ValueError(f"History JSON arrays must be non-empty and equal length in {path}")
        return b_arr, y_arr
    raise ValueError(f"Unsupported history JSON structure in {path}")


def _load_candidates(
    candidates_str: str | None,
    candidates_json: str | None,
    default_pool: list[float],
) -> np.ndarray:
    if candidates_str and candidates_json:
        raise ValueError("Specify at most one of --candidates or --candidates-json")
    if candidates_str:
        vals = [float(tok.strip()) for tok in candidates_str.split(",") if tok.strip()]
        if not vals:
            raise ValueError("--candidates must contain at least one numeric b-value")
        return np.asarray(vals, dtype=np.float64)
    if candidates_json:
        raw = json.loads(Path(candidates_json).read_text(encoding="utf-8"))
        if isinstance(raw, list):
            vals = [float(x) for x in raw]
        elif isinstance(raw, dict):
            arr = raw.get("candidates") or raw.get("candidate_pool") or raw.get("b_values")
            if arr is None:
                raise ValueError("candidates JSON dict must contain 'candidates', 'candidate_pool', or 'b_values'")
            vals = [float(x) for x in arr]
        else:
            raise ValueError("Unsupported --candidates-json format")
        if not vals:
            raise ValueError("--candidates-json must contain at least one numeric b-value")
        return np.asarray(vals, dtype=np.float64)
    return np.asarray(default_pool, dtype=np.float64)


def _format_next_b_csv(payload: dict[str, Any]) -> str:
    pm = payload["posterior_mean"]
    ps = payload["posterior_std"]
    fieldnames = [
        "next_b",
        "n_observations",
        "snr",
        "sigma_est",
        "rician_aware",
        "barrier_weight",
        "S0_mean",
        "f_mean",
        "D_mean",
        "D_star_mean",
        "S0_std",
        "f_std",
        "D_std",
        "D_star_std",
        "current_dstar_rel_crlb",
        "expected_dstar_rel_crlb",
        "next_b_rician_efficiency",
    ]
    row = {
        "next_b": payload["next_b"],
        "n_observations": payload["n_observations"],
        "snr": payload["snr"],
        "sigma_est": payload["sigma_est"],
        "rician_aware": payload["rician_aware"],
        "barrier_weight": payload["barrier_weight"],
        "S0_mean": pm["S0"],
        "f_mean": pm["f"],
        "D_mean": pm["D"],
        "D_star_mean": pm["D_star"],
        "S0_std": ps["S0"],
        "f_std": ps["f"],
        "D_std": ps["D"],
        "D_star_std": ps["D_star"],
        "current_dstar_rel_crlb": payload["current_dstar_rel_crlb"],
        "expected_dstar_rel_crlb": payload["expected_dstar_rel_crlb"],
        "next_b_rician_efficiency": payload["next_b_rician_efficiency"],
    }
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerow(row)
    return buf.getvalue()


def _emit_output(text: str, out_path: str | None) -> None:
    if out_path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    else:
        print(text, end="" if text.endswith("\n") else "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compass-design",
        description="Compass v1.0: Rician-aware adaptive IVIM diffusion-MRI acquisition designer.",
    )
    parser.add_argument("--tissue", choices=("liver", "pancreas", "kidney", "tumor"), default="tumor")
    parser.add_argument("--budget", type=int, default=8, help="Total b-value measurement budget K (>=4)")
    parser.add_argument("--snr", type=float, default=40.0, help="Nominal b=0 SNR")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--benchmark", action="store_true", help="Run full 2D benchmark + Rician ablation and write results/")

    # Online step-by-step scanner/simulator interface
    parser.add_argument(
        "--next-b",
        action="store_true",
        help="Recommend next optimal b-value from sequential history (--history-csv or --history-json)",
    )
    parser.add_argument("--history-csv", type=str, default=None, help="Path to CSV measurement history (columns: b,y)")
    parser.add_argument("--history-json", type=str, default=None, help="Path to JSON measurement history (keys: b,y)")
    parser.add_argument(
        "--candidates",
        type=str,
        default=None,
        help="Comma-separated candidate b-value grid in s/mm^2 (e.g. '0,10,20,40,80,200,500,800')",
    )
    parser.add_argument("--candidates-json", type=str, default=None, help="Path to JSON file with candidate b-value grid")
    parser.add_argument(
        "--prior-bounds-json",
        type=str,
        default=None,
        help="Path to JSON file with custom f, D, D* prior ranges",
    )
    parser.add_argument("--barrier-weight", type=float, default=0.35, help="Boundary-railing barrier weight (default: 0.35)")

    ric_group = parser.add_mutually_exclusive_group()
    ric_group.add_argument(
        "--rician-aware",
        dest="rician_aware",
        action="store_true",
        default=True,
        help="Enable Rician noise-floor Fisher attenuation and debiasing (default)",
    )
    ric_group.add_argument(
        "--gaussian-only",
        dest="rician_aware",
        action="store_false",
        help="Disable Rician noise-floor correction (naive Gaussian Fisher ablation mode)",
    )

    parser.add_argument("--format", choices=("json", "csv"), default="json", help="Output serialization format")
    parser.add_argument("--out", type=str, default=None, help="Write output to file path instead of stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.benchmark:
        root = Path(__file__).resolve().parent.parent
        metrics = run_compass_benchmark(seed=args.seed)
        jpath, mpath, digest = write_results(metrics, root / "results")
        payload = {"metrics": str(jpath), "summary": str(mpath), "sha256": digest}
        _emit_output(json.dumps(payload, indent=2), args.out)
        return 0

    protocols = load_ivim_protocols()
    candidates = _load_candidates(args.candidates, args.candidates_json, protocols["schedules"]["candidate_pool"])
    prior_bounds = (
        json.loads(Path(args.prior_bounds_json).read_text(encoding="utf-8"))
        if args.prior_bounds_json
        else None
    )

    if args.next_b:
        if bool(args.history_csv) == bool(args.history_json):
            parser.error("--next-b requires exactly one of --history-csv or --history-json")
        if args.history_csv:
            b_obs, y_obs = _load_history_csv(Path(args.history_csv))
        else:
            b_obs, y_obs = _load_history_json(Path(args.history_json))

        designer = AdaptiveMeasurementDesigner(
            total_budget=max(args.budget, int(b_obs.size) + 1),
            candidate_bvalues=candidates,
            barrier_weight=args.barrier_weight,
            rician_aware=args.rician_aware,
            prior_bounds=prior_bounds,
        )
        rec = designer.recommend_next_b(b_obs, y_obs, snr=args.snr)
        out_payload: dict[str, Any] = {
            "next_b": round(float(rec.next_b), 4),
            "n_observations": int(b_obs.size),
            "snr": round(float(args.snr), 4),
            "sigma_est": round(float(rec.sigma_est), 6),
            "rician_aware": bool(args.rician_aware),
            "barrier_weight": round(float(args.barrier_weight), 4),
            "posterior_mean": {
                "S0": round(float(rec.posterior_mean[0]), 6),
                "f": round(float(rec.posterior_mean[1]), 6),
                "D": round(float(rec.posterior_mean[2]), 6),
                "D_star": round(float(rec.posterior_mean[3]), 6),
            },
            "posterior_std": {
                "S0": round(float(rec.posterior_std[0]), 6),
                "f": round(float(rec.posterior_std[1]), 6),
                "D": round(float(rec.posterior_std[2]), 6),
                "D_star": round(float(rec.posterior_std[3]), 6),
            },
            "current_dstar_rel_crlb": round(float(rec.current_dstar_rel_crlb), 6),
            "expected_dstar_rel_crlb": round(float(rec.expected_dstar_rel_crlb), 6),
            "next_b_rician_efficiency": round(float(rec.next_b_rician_efficiency), 6),
        }
        if args.format == "csv":
            _emit_output(_format_next_b_csv(out_payload), args.out)
        else:
            _emit_output(json.dumps(out_payload, indent=2), args.out)
        return 0

    prior = protocols["tissue_priors"][args.tissue]
    theta = np.array(
        [
            1.0,
            0.5 * (prior["f_range"][0] + prior["f_range"][1]),
            0.5 * (prior["d_range"][0] + prior["d_range"][1]),
            0.5 * (prior["d_star_range"][0] + prior["d_star_range"][1]),
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(np.random.PCG64(args.seed))
    designer = AdaptiveMeasurementDesigner(
        total_budget=args.budget,
        candidate_bvalues=candidates,
        barrier_weight=args.barrier_weight,
        rician_aware=args.rician_aware,
        prior_bounds=prior_bounds,
    )
    res = designer.run_adaptive_voxel(theta, snr=args.snr, rng=rng)
    out = {
        "tissue": args.tissue,
        "budget": args.budget,
        "snr": args.snr,
        "rician_aware": bool(args.rician_aware),
        "barrier_weight": round(float(args.barrier_weight), 4),
        "b_values": [round(float(x), 1) for x in res.b_values],
        "theta_true": [round(float(x), 6) for x in theta],
        "theta_hat": [round(float(x), 6) for x in res.theta_hat],
        "dstar_railed": res.dstar_railed,
        "final_rel_crlb_dstar": round(res.final_rel_crlb_dstar, 4),
    }
    if args.format == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["step", "b", "y"])
        writer.writeheader()
        for idx, (bv, yv) in enumerate(zip(res.b_values, res.measurements), start=1):
            writer.writerow({"step": idx, "b": round(float(bv), 4), "y": round(float(yv), 6)})
        _emit_output(buf.getvalue(), args.out)
    else:
        _emit_output(json.dumps(out, indent=2), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
