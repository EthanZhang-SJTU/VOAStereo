"""Resumable pilot calibration for VGCI barrier strength and gamma.

Pass A is evaluated once per frame.  Every registered VGCI configuration then
reuses the same frozen compact-VAS validity map in a clean Pass B.  The pilot
selects a boundary-safe setting; the selected setting must still pass the
separate full causal audit before it becomes the paper-facing configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.eval_msc_cost_leakage as formal  # noqa: E402
import tools.train_msc as tm  # noqa: E402
from tools.eval_msc_audit import atomic_csv, validation_split_fingerprint  # noqa: E402


SCHEMA_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate compact-VAS-guided cost isolation on a stratified pilot."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--uw-ckpt", type=Path, default=tm.DEFAULT_UW_CKPT)
    parser.add_argument("--pvis-ckpt", type=Path, default=tm.DEFAULT_PVIS_CKPT)
    parser.add_argument("--vas-ckpt", type=Path, default=formal.DEFAULT_COMPACT_VAS_CKPT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-frames", type=int, default=40)
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--gammas", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    parser.add_argument("--boundary-tolerance", type=float, default=0.0)
    parser.add_argument("--save-interval", type=int, default=5)
    parser.add_argument("--progress-interval", type=float, default=30.0)
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--encoder", choices=["vits", "vitb", "vitl"], default="vitl")
    parser.add_argument("--max-disp", type=int, default=192)
    parser.add_argument("--iters", type=int, default=22)
    parser.add_argument("--uw-mode", dest="uw_mode", action="store_true", default=True)
    parser.add_argument("--no-uw-mode", dest="uw_mode", action="store_false")
    parser.add_argument("--W-a", type=float, default=0.95)
    parser.add_argument("--uw-tau", type=float, default=4.0)
    parser.add_argument("--uw-huber-delta", type=float, default=0.1)
    parser.add_argument("--uw-irls-iters", type=int, default=2)
    parser.add_argument("--vas-variant", choices=["VAS"], default="VAS")
    parser.add_argument("--vas-hidden-channels", type=int, default=32)
    parser.add_argument("--vas-num-blocks", type=int, default=3)
    parser.add_argument("--vas-prior-valid", type=float, default=0.9)
    parser.add_argument("--min-disp", type=float, default=1e-3)
    parser.add_argument("--max-depth-m", type=float, default=50.0)
    parser.add_argument("--bad-depth-m", type=float, default=0.3)
    parser.add_argument("--boundary-radius", type=int, default=3)
    parser.add_argument("--acoustic-residual-scale-m", type=float, default=0.25)
    parser.add_argument("--stereo-residual-quantile", type=float, default=0.95)
    parser.add_argument("--expand-membership-by", type=float, default=0.0)
    return parser.parse_args()


def token(strength: float, gamma: float) -> str:
    return f"s{float(strength):g}_g{float(gamma):g}".replace(".", "p")


def fingerprint(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {"name": path.name, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def signature(args, items, selected_indices, configurations) -> Dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "uw": fingerprint(args.uw_ckpt),
        "visual_cue": fingerprint(args.pvis_ckpt),
        "compact_vas": fingerprint(args.vas_ckpt),
        "validation_split": validation_split_fingerprint(items),
        "selected_indices": [int(value) for value in selected_indices],
        "configurations": configurations,
        "boundary_tolerance": float(args.boundary_tolerance),
        "boundary_radius": int(args.boundary_radius),
        "min_disp": float(args.min_disp),
        "max_depth_m": float(args.max_depth_m),
        "bad_depth_m": float(args.bad_depth_m),
        "seed": int(args.seed),
        "model": {
            "encoder": args.encoder,
            "max_disp": int(args.max_disp),
            "iters": int(args.iters),
            "W_a": float(args.W_a),
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["id"] = hashlib.sha256(encoded).hexdigest()[:16]
    return payload


def selection_rows(accumulators, configurations, args) -> List[Dict[str, Any]]:
    raw = accumulators["raw"].compute()
    bad_key = f"valid_bad{float(args.bad_depth_m):g}m"
    boundary_bad_key = f"boundary_valid_bad{float(args.bad_depth_m):g}m"
    rows: List[Dict[str, Any]] = []
    for config in configurations:
        name = config["name"]
        metrics = accumulators[name].compute()
        boundary_safe = bool(
            metrics["boundary_valid_RMSE_m"]
            <= raw["boundary_valid_RMSE_m"] * (1.0 + float(args.boundary_tolerance))
        )
        bad_safe = bool(metrics[boundary_bad_key] <= raw[boundary_bad_key])
        valid_better = bool(metrics["valid_RMSE_m"] < raw["valid_RMSE_m"])
        rows.append(
            {
                **config,
                "frames": metrics["frames"],
                "valid_MAE_m": metrics["valid_MAE_m"],
                "valid_RMSE_m": metrics["valid_RMSE_m"],
                "valid_AbsRel": metrics["valid_AbsRel"],
                bad_key: metrics[bad_key],
                "valid_interior_RMSE_m": metrics["valid_interior_RMSE_m"],
                "boundary_valid_MAE_m": metrics["boundary_valid_MAE_m"],
                "boundary_valid_RMSE_m": metrics["boundary_valid_RMSE_m"],
                "boundary_valid_AbsRel": metrics["boundary_valid_AbsRel"],
                boundary_bad_key: metrics[boundary_bad_key],
                "delta_valid_RMSE_m": metrics["valid_RMSE_m"] - raw["valid_RMSE_m"],
                "delta_boundary_valid_RMSE_m": metrics["boundary_valid_RMSE_m"]
                - raw["boundary_valid_RMSE_m"],
                "delta_valid_interior_RMSE_m": metrics["valid_interior_RMSE_m"]
                - raw["valid_interior_RMSE_m"],
                "boundary_safe": boundary_safe,
                "boundary_bad_safe": bad_safe,
                "valid_better": valid_better,
                "eligible": bool(boundary_safe and bad_safe and valid_better),
            }
        )
    return rows


def choose(rows, accumulators, args) -> Dict[str, Any]:
    raw = accumulators["raw"].compute()
    eligible = [row for row in rows if row["eligible"]]
    if eligible:
        selected = min(
            eligible,
            key=lambda row: (
                float(row["valid_RMSE_m"]),
                float(row["boundary_valid_RMSE_m"]),
                -float(row["strength"]),
            ),
        )
        status = "BOUNDARY_SAFE_CONFIGURATION_SELECTED"
    else:
        selected = min(
            rows,
            key=lambda row: (
                max(float(row["delta_boundary_valid_RMSE_m"]), 0.0),
                float(row["valid_RMSE_m"]),
            ),
        )
        status = "NO_BOUNDARY_SAFE_CONFIGURATION"
    return {
        "status": status,
        "selection_policy": (
            "Require boundary RMSE within tolerance, boundary Bad-depth not worse, "
            "and valid RMSE better; then minimize valid RMSE."
        ),
        "boundary_tolerance": float(args.boundary_tolerance),
        "raw": {
            "valid_RMSE_m": raw["valid_RMSE_m"],
            "boundary_valid_RMSE_m": raw["boundary_valid_RMSE_m"],
            f"boundary_valid_bad{float(args.bad_depth_m):g}m": raw[
                f"boundary_valid_bad{float(args.bad_depth_m):g}m"
            ],
        },
        "selected": selected,
        "full_audit_required": True,
    }


def save_progress(path, sig, next_index, accumulators, runtime) -> None:
    tm.atomic_json_save(
        {
            "signature": sig,
            "next_index": int(next_index),
            "accumulators": {name: acc.state_dict() for name, acc in accumulators.items()},
            "runtime": runtime,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    import torch
    from torch.utils.data import DataLoader, Subset
    from core.dataset.oceansim_uw import uw_collate_fn

    for field in ("dataset_root", "uw_ckpt", "pvis_ckpt", "vas_ckpt", "out_dir"):
        setattr(args, field, tm.resolve(getattr(args, field)))
    for field in ("dataset_root", "uw_ckpt", "pvis_ckpt", "vas_ckpt"):
        if not getattr(args, field).exists():
            raise FileNotFoundError(f"{field}: {getattr(args, field)}")
    if any(float(value) <= 0 or float(value) > 1 for value in args.strengths):
        raise ValueError("all strengths must lie in (0,1]")
    if any(float(value) <= 0 for value in args.gammas):
        raise ValueError("all gammas must be positive")
    if float(args.boundary_tolerance) < 0:
        raise ValueError("--boundary-tolerance must be non-negative")
    configurations = [
        {"name": token(strength, gamma), "strength": float(strength), "gamma": float(gamma)}
        for strength in sorted(set(args.strengths))
        for gamma in sorted(set(args.gammas))
    ]
    args.diagnostic_iters = [int(args.iters)]
    args.train_crop_hw = None
    args.batch_size = 1
    args.val_batch_size = 1
    args.max_train_batches = None
    args.max_val_batches = None
    tm.set_seed(args.seed)
    device = tm.require_cuda(torch)
    model = formal.build_model(args, device)
    _train_ds, val_ds = tm.make_datasets(args)
    selected_indices = tm.stratified_monitor_indices(
        val_ds.items, int(args.sample_frames), int(args.seed) + 4103
    )
    items = [val_ds.items[index] for index in selected_indices]
    sig = signature(args, items, selected_indices, configurations)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "vgci_calibration_progress.json"
    accumulators = {
        "raw": formal.new_depth_accumulator(args),
        **{config["name"]: formal.new_depth_accumulator(args) for config in configurations},
    }
    runtime = {
        name: {"total_ms": 0.0, "peak_memory_gib": 0.0, "frames": 0}
        for name in accumulators
    }
    start_index = 0
    if args.resume and progress_path.exists():
        state = json.loads(progress_path.read_text(encoding="utf-8"))
        if state.get("signature") != sig:
            raise RuntimeError("calibration signature mismatch; use a new --out-dir")
        start_index = int(state.get("next_index", 0))
        for name, value in state.get("accumulators", {}).items():
            accumulators[name].load_state_dict(value)
        runtime = state.get("runtime", runtime)
        tm.log(f"resumed VGCI calibration {sig['id']} at {start_index}/{len(selected_indices)}")

    loader = DataLoader(
        Subset(val_ds, selected_indices[start_index:]),
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=uw_collate_fn,
    )
    started = last_log = time.time()
    for offset, batch_cpu in enumerate(loader, start=start_index):
        batch = formal.move_batch(batch_cpu, device)
        batch["_boundary_radius"] = int(args.boundary_radius)
        prepared = formal.depth_region_masks(batch)
        raw_captured, _raw_info, validity_padded, raw_ms, raw_peak = formal.forward_pass_a(
            model, batch, args
        )
        raw_depth, raw_covered = formal.disparity_to_eval_depth(
            raw_captured["final_post_remp"],
            batch["K_left"],
            batch["baseline_m"],
            args.min_disp,
            args.max_depth_m,
        )
        accumulators["raw"].update(raw_depth, raw_covered, prepared)
        runtime["raw"]["total_ms"] += float(raw_ms)
        runtime["raw"]["peak_memory_gib"] = max(
            float(runtime["raw"]["peak_memory_gib"]), float(raw_peak)
        )
        runtime["raw"]["frames"] += 1

        frame_seed = int(args.seed) + offset * 8191
        for config in configurations:
            control = {
                "guide": "vas",
                "perturbation": "none",
                "seed": frame_seed,
                "gamma": config["gamma"],
                "strength": config["strength"],
                "max_valid_fraction": 0.1,
            }
            captured, _info, elapsed_ms, peak_gib = formal.forward_control(
                model, batch, args, control, validity_padded
            )
            depth, covered = formal.disparity_to_eval_depth(
                captured["final_post_remp"],
                batch["K_left"],
                batch["baseline_m"],
                args.min_disp,
                args.max_depth_m,
            )
            name = config["name"]
            accumulators[name].update(depth, covered, prepared)
            runtime[name]["total_ms"] += float(elapsed_ms)
            runtime[name]["peak_memory_gib"] = max(
                float(runtime[name]["peak_memory_gib"]), float(peak_gib)
            )
            runtime[name]["frames"] += 1

        next_index = offset + 1
        if next_index % int(args.save_interval) == 0 or next_index == len(selected_indices):
            save_progress(progress_path, sig, next_index, accumulators, runtime)
            rows = selection_rows(accumulators, configurations, args)
            atomic_csv(rows, args.out_dir / "vgci_calibration_metrics.partial.csv")
        now = time.time()
        if now - last_log >= float(args.progress_interval) or next_index == len(selected_indices):
            rows = selection_rows(accumulators, configurations, args)
            best = min(rows, key=lambda row: float(row["valid_RMSE_m"]))
            tm.log(
                f"VGCI calibration {next_index}/{len(selected_indices)} "
                f"best={best['name']} validRMSE={best['valid_RMSE_m']:.4f}m "
                f"boundaryDelta={best['delta_boundary_valid_RMSE_m']:+.4f}m "
                f"elapsed={(now-started)/60.0:.1f}m"
            )
            last_log = now

    rows = selection_rows(accumulators, configurations, args)
    decision = choose(rows, accumulators, args)
    runtime_rows = []
    for name, values in runtime.items():
        count = max(int(values["frames"]), 1)
        runtime_rows.append(
            {
                "name": name,
                "frames": int(values["frames"]),
                "mean_runtime_ms": float(values["total_ms"]) / count,
                "peak_memory_gib": float(values["peak_memory_gib"]),
            }
        )
    atomic_csv(rows, args.out_dir / "vgci_calibration_metrics.csv")
    atomic_csv(runtime_rows, args.out_dir / "vgci_calibration_runtime.csv")
    tm.atomic_json_save(
        {"signature": sig, "decision": decision, "rows": rows},
        args.out_dir / "vgci_calibration_selection.json",
    )
    save_progress(progress_path, sig, len(selected_indices), accumulators, runtime)
    tm.log(
        f"VGCI calibration complete: {decision['status']} "
        f"selected={decision['selected']['name']} "
        f"strength={decision['selected']['strength']:g} "
        f"gamma={decision['selected']['gamma']:g}"
    )


if __name__ == "__main__":
    main()
