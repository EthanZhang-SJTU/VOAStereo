"""Evaluate independent UnderwaterStereo iteration budgets at their final post-REMP output.

Capturing iteration 16 from a 22-iteration forward pass is not equivalent to
running ``iters=16``: UnderwaterStereo schedules its mono/stereo mixed updates relative
to the requested total and invokes REMP only at the final iteration.  This
resumable audit therefore performs one complete forward pass per budget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.train_msc as tm  # noqa: E402
from tools.eval_msc_audit import (  # noqa: E402
    MacroRegionalAccumulator,
    atomic_csv,
    metric_rows,
    validation_split_fingerprint,
)


SCHEMA_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit independently executed final post-REMP iteration budgets."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--uw-ckpt", type=Path, default=tm.DEFAULT_UW_CKPT)
    parser.add_argument("--pvis-ckpt", type=Path, default=tm.DEFAULT_PVIS_CKPT)
    parser.add_argument("--vas-ckpt", type=Path, default=tm.DEFAULT_VAS_CKPT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--iteration-budgets", type=int, nargs="+", default=[12, 16, 18, 20, 22]
    )
    parser.add_argument("--reference-budget", type=int, default=22)
    parser.add_argument("--boundary-radius", type=int, default=3)
    parser.add_argument("--sample-frames", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--save-interval", type=int, default=10)
    parser.add_argument("--progress-interval", type=float, default=30.0)
    parser.add_argument("--resume", dest="resume_audit", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume_audit", action="store_false")

    parser.add_argument("--encoder", choices=["vits", "vitb", "vitl"], default="vitl")
    parser.add_argument("--max-disp", type=int, default=192)
    parser.add_argument("--uw-mode", dest="uw_mode", action="store_true", default=True)
    parser.add_argument("--no-uw-mode", dest="uw_mode", action="store_false")
    parser.add_argument("--W-a", type=float, default=0.95)
    parser.add_argument("--uw-tau", type=float, default=4.0)
    parser.add_argument("--uw-huber-delta", type=float, default=0.1)
    parser.add_argument("--uw-irls-iters", type=int, default=2)
    parser.add_argument("--vas-hidden-channels", type=int, default=32)
    parser.add_argument("--vas-num-blocks", type=int, default=3)
    parser.add_argument("--vas-prior-valid", type=float, default=0.9)
    parser.add_argument("--msc-hidden-channels", type=int, default=32)
    parser.add_argument("--msc-num-blocks", type=int, default=3)
    parser.add_argument("--min-disp", type=float, default=1e-3)
    parser.add_argument("--cue-max-depth-m", type=float, default=50.0)
    parser.add_argument("--depth-grad-scale-m", type=float, default=0.25)
    parser.add_argument("--pvis-boundary-scale", type=float, default=0.25)
    parser.add_argument("--acoustic-residual-scale-m", type=float, default=0.25)
    parser.add_argument("--expand-membership-by", type=float, default=0.0)
    return parser.parse_args()


def budget_name(value: int) -> str:
    return f"iters_{int(value):02d}_post_remp"


def fingerprint(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {"name": path.name, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def new_regional(radius: int):
    from core.uw.msc import RegionalDisparityAccumulator

    return RegionalDisparityAccumulator(boundary_radius=radius)


def accumulator_state(values: Dict[str, Any]) -> Dict[str, Any]:
    return {name: accumulator.state_dict() for name, accumulator in values.items()}


def restore_regional(state: Dict[str, Any], radius: int) -> Dict[str, Any]:
    result = {}
    for name, value in state.items():
        accumulator = new_regional(radius)
        accumulator.load_state_dict(value)
        result[name] = accumulator
    return result


def restore_macro(state: Dict[str, Any]) -> Dict[str, MacroRegionalAccumulator]:
    result = {}
    for name, value in state.items():
        accumulator = MacroRegionalAccumulator()
        accumulator.load_state_dict(value)
        result[name] = accumulator
    return result


def selected_validation_indices(args, val_ds) -> List[int]:
    if args.sample_frames is not None and args.max_frames is not None:
        raise ValueError("--sample-frames and --max-frames are mutually exclusive")
    if args.sample_frames is not None:
        return tm.stratified_monitor_indices(
            val_ds.items, int(args.sample_frames), int(args.seed) + 5527
        )
    count = len(val_ds)
    if args.max_frames is not None:
        count = min(count, int(args.max_frames))
    return list(range(count))


def make_signature(args, items, selected_indices: Sequence[int]) -> Dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "uw": fingerprint(args.uw_ckpt),
        "pvis": fingerprint(args.pvis_ckpt),
        "vas": fingerprint(args.vas_ckpt),
        "validation_split": validation_split_fingerprint(items),
        "selected_indices": list(int(value) for value in selected_indices),
        "iteration_budgets": list(args.iteration_budgets),
        "reference_budget": int(args.reference_budget),
        "boundary_radius": int(args.boundary_radius),
        "seed": int(args.seed),
        "val_ratio": float(args.val_ratio),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["id"] = hashlib.sha256(encoded).hexdigest()[:16]
    return payload


def serialize_progress(
    signature,
    next_position,
    global_metrics,
    macro_metrics,
    scene_metrics,
    runtime_seconds,
    runtime_calls,
):
    return {
        "signature": signature,
        "next_position": int(next_position),
        "global": accumulator_state(global_metrics),
        "macro": {name: value.state_dict() for name, value in macro_metrics.items()},
        "scenes": {
            scene: accumulator_state(values) for scene, values in scene_metrics.items()
        },
        "runtime_seconds": {str(key): float(value) for key, value in runtime_seconds.items()},
        "runtime_calls": {str(key): int(value) for key, value in runtime_calls.items()},
    }


def forward_budgets(model, batch, budgets: Sequence[int]):
    import torch

    from core.utils.utils import InputPadder

    padder = InputPadder(batch["image1"].shape, divis_by=32)
    image1, image2 = padder.pad(batch["image1"], batch["image2"])
    K_padded = batch["K_left"].clone()
    K_padded[:, 0, 2] += float(padder._pad[0])
    K_padded[:, 1, 2] += float(padder._pad[2])
    predictions = {}
    durations = {}
    with torch.no_grad():
        for budget in budgets:
            torch.cuda.synchronize()
            started = time.perf_counter()
            output = model(
                image1,
                image2,
                iters=int(budget),
                test_mode=True,
                ultrasonic=batch["ultrasonic"],
                K_left=K_padded,
                baseline_m=batch["baseline_m"],
                apply_msc=False,
            )
            torch.cuda.synchronize()
            durations[int(budget)] = time.perf_counter() - started
            prediction = padder.unpad(output["disp_preds"][-1]).float()
            predictions[budget_name(budget)] = prediction
    return predictions, durations


def pareto_budgets(pixel: Dict[str, Dict[str, float]], names: Sequence[str]) -> List[str]:
    objectives = ("all_EPE", "valid_EPE", "water_EPE", "boundary_valid_EPE")
    frontier = []
    for candidate in names:
        dominated = False
        for other in names:
            if other == candidate:
                continue
            no_worse = all(pixel[other][key] <= pixel[candidate][key] for key in objectives)
            strictly_better = any(
                pixel[other][key] < pixel[candidate][key] for key in objectives
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return frontier


def add_reference_deltas(rows, reference_name: str):
    reference = next(row for row in rows if row["method"] == reference_name)
    keys = (
        "all_EPE",
        "valid_EPE",
        "water_EPE",
        "boundary_valid_EPE",
        "valid_interior_EPE",
        "all_bad3",
        "valid_bad3",
        "water_bad3",
    )
    for row in rows:
        for key in keys:
            row[f"delta_{key}_vs_reference"] = float(row[key]) - float(reference[key])
    return rows


def main() -> None:
    args = parse_args()

    import torch
    from torch.utils.data import DataLoader, Subset

    from core.dataset.oceansim_uw import uw_collate_fn
    from core.uw.msc import prepare_regional_evaluation

    for field in ("dataset_root", "uw_ckpt", "pvis_ckpt", "vas_ckpt", "out_dir"):
        setattr(args, field, tm.resolve(getattr(args, field)))
    for field in ("dataset_root", "uw_ckpt", "pvis_ckpt", "vas_ckpt"):
        path = getattr(args, field)
        if path is None or not path.exists():
            raise FileNotFoundError(f"{field}: {path}")
    args.iteration_budgets = sorted({int(value) for value in args.iteration_budgets})
    if any(value < 8 for value in args.iteration_budgets):
        raise ValueError("iteration budgets below 8 are outside this audit contract")
    if int(args.reference_budget) not in args.iteration_budgets:
        raise ValueError("reference budget must be included in iteration budgets")
    if args.save_interval <= 0:
        raise ValueError("save interval must be positive")

    # Shared model construction expects these fields; MSC itself stays disabled.
    args.iters = max(args.iteration_budgets)
    args.msc_variant = "legacy"
    args.safe_invalid_power = 2.0
    args.safe_max_suppression = 1.0
    args.phi_max_logit_delta = 6.0
    args.train_crop_hw = None
    args.batch_size = 1
    args.val_batch_size = 1
    args.max_train_batches = None
    args.max_val_batches = None

    tm.set_seed(args.seed)
    device = tm.require_cuda(torch)
    model = tm.build_model(args, device)
    model.eval()
    _train_ds, val_ds = tm.make_datasets(args)
    selected = selected_validation_indices(args, val_ds)
    if not selected:
        raise ValueError("validation selection is empty")
    items = [val_ds.items[index] for index in selected]
    signature = make_signature(args, items, selected)
    names = [budget_name(value) for value in args.iteration_budgets]
    reference_name = budget_name(args.reference_budget)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "msc_iteration_budget_progress.json"
    global_metrics = {name: new_regional(args.boundary_radius) for name in names}
    macro_metrics = {name: MacroRegionalAccumulator() for name in names}
    scene_metrics: Dict[str, Dict[str, Any]] = {}
    runtime_seconds = {int(value): 0.0 for value in args.iteration_budgets}
    runtime_calls = {int(value): 0 for value in args.iteration_budgets}
    start_position = 0
    if args.resume_audit and progress_path.exists():
        state = json.loads(progress_path.read_text(encoding="utf-8"))
        if state.get("signature") != signature:
            raise RuntimeError(
                "iteration-budget signature mismatch; use a new --out-dir or --no-resume"
            )
        start_position = int(state.get("next_position", 0))
        global_metrics = restore_regional(state.get("global", {}), args.boundary_radius)
        macro_metrics = restore_macro(state.get("macro", {}))
        scene_metrics = {
            scene: restore_regional(values, args.boundary_radius)
            for scene, values in state.get("scenes", {}).items()
        }
        runtime_seconds = {
            int(key): float(value) for key, value in state.get("runtime_seconds", {}).items()
        }
        runtime_calls = {
            int(key): int(value) for key, value in state.get("runtime_calls", {}).items()
        }
        if set(global_metrics) != set(names) or set(macro_metrics) != set(names):
            raise RuntimeError("iteration-budget progress has an incomplete method set")
        tm.log(
            f"resumed iteration-budget audit {signature['id']} at "
            f"{start_position}/{len(selected)}"
        )

    loader = DataLoader(
        Subset(val_ds, selected[start_position:]),
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=uw_collate_fn,
    )
    started = last_log = time.time()
    for offset, batch in enumerate(loader):
        position = start_position + offset
        batch = tm.move_batch(batch, device)
        predictions, durations = forward_budgets(model, batch, args.iteration_budgets)
        prepared = prepare_regional_evaluation(
            batch["disp_gt"],
            batch["valid_gt"],
            batch["valid_disp"],
            boundary_radius=args.boundary_radius,
        )
        scene = str(batch["scene"][0])
        if scene not in scene_metrics:
            scene_metrics[scene] = {
                name: new_regional(args.boundary_radius) for name in names
            }
        for budget in args.iteration_budgets:
            runtime_seconds[budget] = runtime_seconds.get(budget, 0.0) + durations[budget]
            runtime_calls[budget] = runtime_calls.get(budget, 0) + 1
        for name, prediction in predictions.items():
            for accumulator in (global_metrics[name], scene_metrics[scene][name]):
                accumulator.update(
                    prediction,
                    batch["disp_gt"],
                    batch["valid_gt"],
                    batch["valid_disp"],
                    prepared,
                )
            frame = new_regional(args.boundary_radius)
            frame.update(
                prediction,
                batch["disp_gt"],
                batch["valid_gt"],
                batch["valid_disp"],
                prepared,
            )
            macro_metrics[name].update(frame.compute())

        completed = position + 1
        now = time.time()
        if completed == 1 or completed == len(selected) or completed % args.save_interval == 0:
            tm.atomic_json_save(
                serialize_progress(
                    signature,
                    completed,
                    global_metrics,
                    macro_metrics,
                    scene_metrics,
                    runtime_seconds,
                    runtime_calls,
                ),
                progress_path,
            )
        if completed == 1 or completed == len(selected) or now - last_log >= args.progress_interval:
            current = {
                name: global_metrics[name].compute()["all_EPE"] for name in names
            }
            best_name = min(current, key=current.get)
            rate = max(completed - start_position, 1) / max(now - started, 1e-6)
            eta = (len(selected) - completed) / max(rate, 1e-6) / 60.0
            tm.log(
                f"budget audit {completed}/{len(selected)} scene={scene} "
                f"best={best_name}:{current[best_name]:.3f}px eta={eta:.1f}m"
            )
            last_log = now

    global_rows = add_reference_deltas(
        metric_rows(global_metrics, raw_name="__none__"), reference_name
    )
    macro_rows = add_reference_deltas(
        metric_rows(macro_metrics, raw_name="__none__"), reference_name
    )
    per_scene_rows: List[Dict[str, Any]] = []
    for scene in sorted(scene_metrics):
        rows = add_reference_deltas(
            metric_rows(scene_metrics[scene], raw_name="__none__"), reference_name
        )
        per_scene_rows.extend({"scene": scene, **row} for row in rows)
    pixel = {
        row["method"]: {key: value for key, value in row.items() if key != "method"}
        for row in global_rows
    }
    best_all = min(names, key=lambda name: pixel[name]["all_EPE"])
    best_valid = min(names, key=lambda name: pixel[name]["valid_EPE"])
    best_water = min(names, key=lambda name: pixel[name]["water_EPE"])
    runtime = {
        budget_name(budget): {
            "total_seconds": runtime_seconds.get(budget, 0.0),
            "calls": runtime_calls.get(budget, 0),
            "mean_seconds_per_frame": runtime_seconds.get(budget, 0.0)
            / max(runtime_calls.get(budget, 0), 1),
        }
        for budget in args.iteration_budgets
    }
    decision = {
        "reference_method": reference_name,
        "best_all_EPE_method": best_all,
        "best_valid_EPE_method": best_valid,
        "best_water_EPE_method": best_water,
        "pareto_methods": pareto_budgets(pixel, names),
        "selected_budget_is_reference": best_all == reference_name,
        "warning": (
            "This audit compares complete post-REMP forwards. It does not infer a "
            "runtime budget from an intermediate tensor captured inside a longer run."
        ),
    }
    payload = {
        "signature": signature,
        "pixel_weighted": pixel,
        "frame_macro": {
            row["method"]: {key: value for key, value in row.items() if key != "method"}
            for row in macro_rows
        },
        "per_scene": per_scene_rows,
        "runtime": runtime,
        "decision": decision,
    }
    tm.atomic_json_save(payload, args.out_dir / "msc_iteration_budget_metrics.json")
    atomic_csv(global_rows, args.out_dir / "msc_iteration_budget_global.csv")
    atomic_csv(macro_rows, args.out_dir / "msc_iteration_budget_frame_macro.csv")
    atomic_csv(per_scene_rows, args.out_dir / "msc_iteration_budget_per_scene.csv")
    runtime_rows = [
        {"method": name, **values} for name, values in runtime.items()
    ]
    atomic_csv(runtime_rows, args.out_dir / "msc_iteration_budget_runtime.csv")
    complete = serialize_progress(
        signature,
        len(selected),
        global_metrics,
        macro_metrics,
        scene_metrics,
        runtime_seconds,
        runtime_calls,
    )
    complete["complete"] = True
    tm.atomic_json_save(complete, progress_path)
    tm.log(
        f"iteration-budget audit complete: best={best_all} "
        f"all={pixel[best_all]['all_EPE']:.4f}px; "
        f"saved {args.out_dir / 'msc_iteration_budget_metrics.json'}"
    )


if __name__ == "__main__":
    main()
