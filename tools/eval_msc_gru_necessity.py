"""Resumable iteration-wise audit for deciding whether MSC belongs in the GRU.

This script does not train or alter UnderwaterStereo. It captures selected recurrent
stereo estimates before REMP and separates three effects: whole-surface drift,
boundary-specific drift, and the final REMP correction. Signed disparity bias
is reported alongside EPE so a spatially broad shift toward zero is not hidden
by boundary-only statistics. These temporal diagnostics guide placement but do
not, by themselves, prove that water pixels caused the recurrent drift.

The GT-validity output oracle retains final disparity on known surfaces and
sets known water to zero; it measures output-stage headroom, not deployable
performance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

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


SCHEMA_VERSION = 4


FRAME_DRIFT_ENDPOINT_METRICS = (
    "all_EPE",
    "valid_EPE",
    "valid_bias",
    "water_EPE",
    "boundary_valid_EPE",
    "boundary_valid_bias",
    "valid_interior_EPE",
    "valid_interior_bias",
)
FRAME_DRIFT_PHASES = ("late_gru", "remp", "net")
FRAME_DRIFT_CORRELATION_METRICS = tuple(
    f"{phase}_{metric}"
    for phase in FRAME_DRIFT_PHASES
    for metric in (
        "valid_EPE_delta_px",
        "valid_interior_EPE_delta_px",
        "valid_bias_delta_px",
        "valid_interior_bias_delta_px",
        "valid_abs_bias_delta_px",
        "valid_interior_abs_bias_delta_px",
    )
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit recurrent disparity by validity-boundary distance."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--uw-ckpt", type=Path, default=tm.DEFAULT_UW_CKPT)
    parser.add_argument("--pvis-ckpt", type=Path, default=tm.DEFAULT_PVIS_CKPT)
    parser.add_argument("--vas-ckpt", type=Path, default=tm.DEFAULT_VAS_CKPT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--diagnostic-iters",
        type=int,
        nargs="+",
        default=[1, 4, 8, 12, 15, 16, 17, 18, 19, 20, 21, 22],
    )
    parser.add_argument("--boundary-radius", type=int, default=3)
    parser.add_argument("--trigger-abs-px", type=float, default=0.5)
    parser.add_argument("--trigger-rel", type=float, default=0.05)
    parser.add_argument("--trigger-min-scenes", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--sample-frames",
        type=int,
        default=None,
        help="Deterministic scene-stratified subset; mutually exclusive with --max-frames.",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--progress-interval", type=float, default=30.0)
    parser.add_argument("--resume", dest="resume_audit", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume_audit", action="store_false")

    parser.add_argument("--encoder", choices=["vits", "vitb", "vitl"], default="vitl")
    parser.add_argument("--max-disp", type=int, default=192)
    parser.add_argument("--iters", type=int, default=22)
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


def fingerprint(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {"name": path.name, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def diagnostic_labels(iterations: Iterable[int]) -> List[str]:
    return [f"iter_{int(value):02d}_pre_remp" for value in iterations]


def make_signature(
    args: argparse.Namespace,
    items: Iterable[Any],
    selected_indices: Optional[Iterable[int]] = None,
) -> Dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "uw": fingerprint(args.uw_ckpt),
        "pvis": fingerprint(args.pvis_ckpt),
        "vas": fingerprint(args.vas_ckpt),
        "validation_split": validation_split_fingerprint(items),
        "selected_indices": (
            [int(value) for value in selected_indices]
            if selected_indices is not None
            else None
        ),
        "diagnostic_iters": list(args.diagnostic_iters),
        "iters": int(args.iters),
        "boundary_radius": int(args.boundary_radius),
        "trigger_abs_px": float(args.trigger_abs_px),
        "trigger_rel": float(args.trigger_rel),
        "trigger_min_scenes": int(args.trigger_min_scenes),
        "seed": int(args.seed),
        "val_ratio": float(args.val_ratio),
        "model": {
            "encoder": args.encoder,
            "max_disp": int(args.max_disp),
            "uw_mode": bool(args.uw_mode),
            "W_a": float(args.W_a),
            "uw_tau": float(args.uw_tau),
            "uw_huber_delta": float(args.uw_huber_delta),
            "uw_irls_iters": int(args.uw_irls_iters),
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["id"] = hashlib.sha256(encoded).hexdigest()[:16]
    return payload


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


def serialize_progress(
    signature: Dict[str, Any],
    next_index: int,
    global_metrics: Dict[str, Any],
    macro_metrics: Dict[str, MacroRegionalAccumulator],
    scene_metrics: Dict[str, Dict[str, Any]],
    frame_drift_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "signature": signature,
        "next_index": int(next_index),
        "global": accumulator_state(global_metrics),
        "macro": accumulator_state(macro_metrics),
        "scenes": {
            scene: accumulator_state(methods) for scene, methods in scene_metrics.items()
        },
        "frame_drift": frame_drift_rows,
    }


def forward_iterations(model, batch: Dict[str, Any], args: argparse.Namespace):
    import torch

    from core.utils.utils import InputPadder

    padder = InputPadder(batch["image1"].shape, divis_by=32)
    image1, image2 = padder.pad(batch["image1"], batch["image2"])
    K_padded = batch["K_left"].clone()
    K_padded[:, 0, 2] += float(padder._pad[0])
    K_padded[:, 1, 2] += float(padder._pad[2])
    with torch.no_grad():
        output = model(
            image1,
            image2,
            iters=args.iters,
            test_mode=True,
            ultrasonic=batch["ultrasonic"],
            K_left=K_padded,
            baseline_m=batch["baseline_m"],
            apply_msc=False,
            diagnostic_iters=args.diagnostic_iters,
        )
    captured = {
        name: padder.unpad(prediction).float()
        for name, prediction in output.get("iter_disp_preds", {}).items()
    }
    expected = set(diagnostic_labels(args.diagnostic_iters) + ["final_post_remp"])
    if set(captured) != expected:
        raise RuntimeError(
            f"iteration capture mismatch: expected={sorted(expected)}, got={sorted(captured)}"
        )
    final_regular = padder.unpad(output["disp_preds"][-1]).float()
    max_difference = float((captured["final_post_remp"] - final_regular).abs().max())
    if max_difference > 1e-5:
        raise RuntimeError(f"diagnostic final output mismatch: max diff={max_difference}")
    return captured


def _trigger(delta: float, relative: float, args: argparse.Namespace) -> bool:
    return bool(delta > float(args.trigger_abs_px) or relative > float(args.trigger_rel))


def recurrent_anchor_label(args: argparse.Namespace) -> Tuple[str, str]:
    """Choose a fixed, pre-registered recurrent anchor without metric peeking."""
    earlier = sorted(
        int(value) for value in args.diagnostic_iters if int(value) < int(args.iters)
    )
    if not earlier:
        raise ValueError("at least one diagnostic iteration must precede --iters")
    preferred = max(int(args.iters) - 7, 1)
    if preferred in earlier:
        return f"iter_{preferred:02d}_pre_remp", "last_pure_stereo_iteration"
    fallback = earlier[-1]
    return f"iter_{fallback:02d}_pre_remp", "latest_available_iteration_fallback"


def _phase_deltas(
    prefix: str,
    source: Dict[str, float],
    target: Dict[str, float],
) -> Dict[str, float]:
    result = {
        f"{prefix}_{metric}_delta_px": float(target[metric]) - float(source[metric])
        for metric in FRAME_DRIFT_ENDPOINT_METRICS
    }
    for region in ("valid", "valid_interior", "boundary_valid"):
        bias_key = f"{region}_bias"
        result[f"{prefix}_{region}_abs_bias_delta_px"] = abs(
            float(target[bias_key])
        ) - abs(float(source[bias_key]))
    return result


def build_frame_drift_row(
    args: argparse.Namespace,
    dataset_position: int,
    validation_index: int,
    scene: str,
    frame_id: str,
    frame_metrics: Dict[str, Dict[str, float]],
) -> Dict[str, Any]:
    """Build one resumable row for broad surface-drift/water-fraction analysis."""
    anchor_name, anchor_policy = recurrent_anchor_label(args)
    last_pre = f"iter_{int(args.iters):02d}_pre_remp"
    final_name = "final_post_remp"
    required = {anchor_name, last_pre, final_name}
    missing = required.difference(frame_metrics)
    if missing:
        raise RuntimeError(f"frame drift metrics missing endpoints: {sorted(missing)}")

    anchor = frame_metrics[anchor_name]
    late = frame_metrics[last_pre]
    final = frame_metrics[final_name]
    eval_pixels = int(anchor["all_pixels"])
    unknown_pixels = int(anchor["unknown_pixels"])
    image_pixels = eval_pixels + unknown_pixels
    water_pixels = int(anchor["water_pixels"])
    row: Dict[str, Any] = {
        "dataset_position": int(dataset_position),
        "validation_index": int(validation_index),
        "scene": str(scene),
        "frame_id": str(frame_id),
        "recurrent_anchor": anchor_name,
        "anchor_policy": anchor_policy,
        "eval_pixels": eval_pixels,
        "image_pixels": image_pixels,
        "valid_pixels": int(anchor["valid_pixels"]),
        "valid_interior_pixels": int(anchor["valid_interior_pixels"]),
        "water_pixels": water_pixels,
        "unknown_pixels": unknown_pixels,
        "water_fraction_image": water_pixels / max(image_pixels, 1),
        "water_fraction_eval": water_pixels / max(eval_pixels, 1),
    }
    for endpoint, metrics in (("anchor", anchor), ("last_pre", late), ("final", final)):
        row.update(
            {
                f"{endpoint}_{metric}": float(metrics[metric])
                for metric in FRAME_DRIFT_ENDPOINT_METRICS
            }
        )
    row.update(_phase_deltas("late_gru", anchor, late))
    row.update(_phase_deltas("remp", late, final))
    row.update(_phase_deltas("net", anchor, final))
    return row


def _pearson_stats(pairs: List[Tuple[float, float]]) -> Dict[str, Any]:
    finite = [(x, y) for x, y in pairs if math.isfinite(x) and math.isfinite(y)]
    if len(finite) < 3:
        return {"frames": len(finite), "pearson_r": None, "slope_per_10pp_water": None}
    x_mean = sum(x for x, _y in finite) / len(finite)
    y_mean = sum(y for _x, y in finite) / len(finite)
    sxx = sum((x - x_mean) ** 2 for x, _y in finite)
    syy = sum((y - y_mean) ** 2 for _x, y in finite)
    sxy = sum((x - x_mean) * (y - y_mean) for x, y in finite)
    if sxx <= 0.0 or syy <= 0.0:
        return {"frames": len(finite), "pearson_r": None, "slope_per_10pp_water": None}
    correlation = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    return {
        "frames": len(finite),
        "pearson_r": correlation,
        "slope_per_10pp_water": 0.1 * sxy / sxx,
    }


def water_drift_correlations(frame_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Report raw and scene-centered associations; neither establishes causality."""
    x_key = "water_fraction_image"
    by_scene: Dict[str, List[Dict[str, Any]]] = {}
    for row in frame_rows:
        by_scene.setdefault(str(row["scene"]), []).append(row)

    summaries: List[Dict[str, Any]] = []
    for metric in FRAME_DRIFT_CORRELATION_METRICS:
        raw_pairs = [(float(row[x_key]), float(row[metric])) for row in frame_rows]
        summaries.append(
            {
                "scope": "all_frames",
                "x": x_key,
                "metric": metric,
                **_pearson_stats(raw_pairs),
            }
        )

        centered_pairs: List[Tuple[float, float]] = []
        contributing_scenes = 0
        for rows in by_scene.values():
            pairs = [
                (float(row[x_key]), float(row[metric]))
                for row in rows
                if math.isfinite(float(row[x_key])) and math.isfinite(float(row[metric]))
            ]
            if len(pairs) < 2:
                continue
            x_mean = sum(x for x, _y in pairs) / len(pairs)
            y_mean = sum(y for _x, y in pairs) / len(pairs)
            centered_pairs.extend((x - x_mean, y - y_mean) for x, y in pairs)
            contributing_scenes += 1
        summaries.append(
            {
                "scope": "within_scene_centered",
                "x": x_key,
                "metric": metric,
                "scenes": contributing_scenes,
                **_pearson_stats(centered_pairs),
            }
        )
    return summaries


def boundary_contrast(metrics: Dict[str, float]) -> Dict[str, float]:
    """Measure valid-side boundary error relative to valid-region interior."""
    boundary_epe = float(metrics["boundary_valid_EPE"])
    interior_epe = float(metrics["valid_interior_EPE"])
    boundary_bad3 = float(metrics["boundary_valid_bad3"])
    interior_bad3 = float(metrics["valid_interior_bad3"])
    return {
        "boundary_excess_EPE": boundary_epe - interior_epe,
        "boundary_to_interior_EPE_ratio": boundary_epe / max(interior_epe, 1e-6),
        "boundary_excess_bad3": boundary_bad3 - interior_bad3,
    }


def phase_change(
    source: Dict[str, float],
    target: Dict[str, float],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Measure boundary-specific and whole-surface temporal degradation."""
    source_contrast = boundary_contrast(source)
    target_contrast = boundary_contrast(target)
    boundary_delta = float(target["boundary_valid_EPE"]) - float(
        source["boundary_valid_EPE"]
    )
    boundary_relative = boundary_delta / max(
        float(source["boundary_valid_EPE"]), 1e-6
    )
    excess_delta = (
        target_contrast["boundary_excess_EPE"]
        - source_contrast["boundary_excess_EPE"]
    )
    # Normalize the contrast change by the source boundary error. Unlike the
    # signed excess itself, this denominator remains meaningful around zero.
    excess_relative = excess_delta / max(
        float(source["boundary_valid_EPE"]), 1e-6
    )
    valid_delta = float(target["valid_EPE"]) - float(source["valid_EPE"])
    valid_relative = valid_delta / max(float(source["valid_EPE"]), 1e-6)
    interior_delta = float(target["valid_interior_EPE"]) - float(
        source["valid_interior_EPE"]
    )
    interior_relative = interior_delta / max(
        float(source["valid_interior_EPE"]), 1e-6
    )
    source_valid_bias = float(source.get("valid_bias", 0.0))
    target_valid_bias = float(target.get("valid_bias", 0.0))
    source_interior_bias = float(source.get("valid_interior_bias", 0.0))
    target_interior_bias = float(target.get("valid_interior_bias", 0.0))
    water_delta = float(target["water_EPE"]) - float(source["water_EPE"])
    all_delta = float(target["all_EPE"]) - float(source["all_EPE"])
    boundary_trigger = _trigger(boundary_delta, boundary_relative, args)
    excess_trigger = _trigger(excess_delta, excess_relative, args)
    valid_trigger = _trigger(valid_delta, valid_relative, args)
    interior_trigger = _trigger(interior_delta, interior_relative, args)
    boundary_contamination = bool(boundary_trigger and excess_trigger)
    global_surface_drift = bool(valid_trigger and interior_trigger)
    return {
        "source_all_EPE": float(source["all_EPE"]),
        "target_all_EPE": float(target["all_EPE"]),
        "all_EPE_delta_px": all_delta,
        "source_valid_EPE": float(source["valid_EPE"]),
        "target_valid_EPE": float(target["valid_EPE"]),
        "valid_EPE_delta_px": valid_delta,
        "valid_EPE_relative_change": valid_relative,
        "valid_error_triggered": valid_trigger,
        "source_valid_bias": source_valid_bias,
        "target_valid_bias": target_valid_bias,
        "valid_bias_delta_px": target_valid_bias - source_valid_bias,
        "source_water_EPE": float(source["water_EPE"]),
        "target_water_EPE": float(target["water_EPE"]),
        "water_EPE_delta_px": water_delta,
        "source_boundary_valid_EPE": float(source["boundary_valid_EPE"]),
        "target_boundary_valid_EPE": float(target["boundary_valid_EPE"]),
        "boundary_delta_px": boundary_delta,
        "boundary_relative_change": boundary_relative,
        "source_valid_interior_EPE": float(source["valid_interior_EPE"]),
        "target_valid_interior_EPE": float(target["valid_interior_EPE"]),
        "valid_interior_EPE_delta_px": interior_delta,
        "valid_interior_EPE_relative_change": interior_relative,
        "valid_interior_error_triggered": interior_trigger,
        "source_valid_interior_bias": source_interior_bias,
        "target_valid_interior_bias": target_interior_bias,
        "valid_interior_bias_delta_px": target_interior_bias - source_interior_bias,
        "global_surface_drift_triggered": global_surface_drift,
        "source_boundary_excess_EPE": source_contrast["boundary_excess_EPE"],
        "target_boundary_excess_EPE": target_contrast["boundary_excess_EPE"],
        "boundary_excess_delta_px": excess_delta,
        "boundary_excess_relative_change": excess_relative,
        "boundary_error_triggered": boundary_trigger,
        "boundary_specific_triggered": excess_trigger,
        "boundary_contamination_triggered": boundary_contamination,
        # Retain the legacy key for readers of the v2 result format.
        "triggered": boundary_contamination,
    }


def build_decision(
    args: argparse.Namespace,
    pixel: Dict[str, Dict[str, float]],
    per_scene: Dict[str, Dict[str, Dict[str, float]]],
) -> Dict[str, Any]:
    pre_remp = [name for name in diagnostic_labels(args.diagnostic_iters) if name in pixel]
    final_name = "final_post_remp"
    last_pre = f"iter_{int(args.iters):02d}_pre_remp"
    earlier = [name for name in pre_remp if name != last_pre]
    if last_pre not in pixel or not earlier:
        raise ValueError(
            "Diagnostic A requires the final pre-REMP iteration and at least "
            "one earlier recurrent iteration"
        )
    anchor_name, anchor_policy = recurrent_anchor_label(args)
    if anchor_name not in earlier:
        raise ValueError(f"recurrent anchor {anchor_name} is absent from captured metrics")
    best_valid_name = min(earlier, key=lambda name: pixel[name]["valid_EPE"])
    best_boundary_name = min(
        earlier, key=lambda name: pixel[name]["boundary_valid_EPE"]
    )

    gru_global = phase_change(pixel[anchor_name], pixel[last_pre], args)
    remp_global = phase_change(pixel[last_pre], pixel[final_name], args)
    net_global = phase_change(pixel[anchor_name], pixel[final_name], args)

    scene_rows = []
    for scene in sorted(per_scene):
        methods = per_scene[scene]
        scene_gru = phase_change(methods[anchor_name], methods[last_pre], args)
        scene_remp = phase_change(methods[last_pre], methods[final_name], args)
        scene_net = phase_change(methods[anchor_name], methods[final_name], args)
        scene_rows.append(
            {
                "scene": scene,
                "recurrent_anchor": anchor_name,
                **{f"gru_{key}": value for key, value in scene_gru.items()},
                **{f"remp_{key}": value for key, value in scene_remp.items()},
                **{f"net_{key}": value for key, value in scene_net.items()},
            }
        )
    gru_boundary_scenes = sum(
        bool(row["gru_boundary_contamination_triggered"]) for row in scene_rows
    )
    gru_surface_scenes = sum(
        bool(row["gru_global_surface_drift_triggered"]) for row in scene_rows
    )
    remp_boundary_scenes = sum(
        bool(row["remp_boundary_contamination_triggered"]) for row in scene_rows
    )
    remp_surface_scenes = sum(
        bool(row["remp_global_surface_drift_triggered"]) for row in scene_rows
    )
    net_boundary_scenes = sum(
        bool(row["net_boundary_contamination_triggered"]) for row in scene_rows
    )
    net_surface_scenes = sum(
        bool(row["net_global_surface_drift_triggered"]) for row in scene_rows
    )
    scene_count = len(scene_rows)
    coverage_sufficient = scene_count >= int(args.trigger_min_scenes)
    minimum = int(args.trigger_min_scenes)
    recurrent_boundary_evidence = bool(
        gru_global["boundary_contamination_triggered"]
        and gru_boundary_scenes >= minimum
    )
    recurrent_surface_evidence = bool(
        gru_global["global_surface_drift_triggered"]
        and gru_surface_scenes >= minimum
    )
    remp_boundary_evidence = bool(
        remp_global["boundary_contamination_triggered"]
        and remp_boundary_scenes >= minimum
    )
    remp_surface_evidence = bool(
        remp_global["global_surface_drift_triggered"]
        and remp_surface_scenes >= minimum
    )
    net_boundary_damage = bool(
        net_global["boundary_contamination_triggered"]
        and net_boundary_scenes >= minimum
    )
    net_surface_damage = bool(
        net_global["global_surface_drift_triggered"]
        and net_surface_scenes >= minimum
    )
    oracle = pixel["gt_validity_output_oracle"]
    final = pixel[final_name]
    if not coverage_sufficient:
        status = "INSUFFICIENT_SCENE_COVERAGE"
        placement = "run_full_audit_before_placement_decision"
        policy = (
            f"Only {scene_count} scene(s) were evaluated, below the registered "
            f"minimum of {int(args.trigger_min_scenes)}. Treat this run as wiring "
            "evidence only and run the full audit."
        )
    elif (
        recurrent_surface_evidence
        and net_surface_damage
        and recurrent_boundary_evidence
        and net_boundary_damage
    ):
        status = "IN_GRU_GLOBAL_AND_BOUNDARY_DRIFT_DETECTED"
        placement = "evaluate_validity_guidance_inside_the_late_GRU"
        policy = (
            "Whole-surface drift and additional boundary-specific degradation both "
            "accumulate during late recurrence and remain after REMP. Test a "
            "zero-initialized late-GRU validity adapter; temporal and correlation "
            "evidence still do not prove water causality."
        )
    elif recurrent_boundary_evidence and net_boundary_damage:
        status = "IN_GRU_BOUNDARY_CONTAMINATION_DETECTED"
        placement = "evaluate_validity_guidance_inside_the_late_GRU"
        policy = (
            "Boundary-specific degradation accumulates during the late recurrent "
            "phase and remains in the final output. An in-GRU candidate is justified."
        )
    elif recurrent_surface_evidence and net_surface_damage:
        status = "IN_GRU_GLOBAL_SURFACE_DRIFT_DETECTED"
        placement = "evaluate_validity_guidance_inside_the_late_GRU"
        policy = (
            "Whole-surface error, including valid-region interior error, accumulates "
            "during late recurrence and survives REMP. Test a zero-initialized late-GRU "
            "validity adapter; temporal evidence alone does not prove water causality."
        )
    elif (recurrent_boundary_evidence or recurrent_surface_evidence) and not (
        net_boundary_damage or net_surface_damage
    ):
        status = "LATE_GRU_DRIFT_REPAIRED_BY_REMP"
        placement = "keep_GRU_unchanged_and_target_post_REMP_validity"
        policy = (
            "Late recurrent drift is measurable, but REMP removes it from the final "
            "surface prediction. Keep the recurrent core unchanged and address the "
            "remaining water disparity after REMP."
        )
    elif remp_boundary_evidence and net_boundary_damage:
        status = "REMP_BOUNDARY_DEGRADATION_ONLY"
        placement = "keep_GRU_unchanged_and_target_REMP_or_output_stage"
        policy = (
            "The recurrent trajectory is not the source; degradation appears in REMP. "
            "Do not insert MSC into the GRU."
        )
    elif remp_surface_evidence and net_surface_damage:
        status = "REMP_GLOBAL_SURFACE_DEGRADATION_ONLY"
        placement = "keep_GRU_unchanged_and_target_REMP_or_output_stage"
        policy = (
            "Whole-surface degradation is introduced by REMP rather than recurrence. "
            "Do not insert MSC into the GRU."
        )
    else:
        status = "NO_END_TO_END_RECURRENT_CONTAMINATION"
        placement = "keep_MSC_post_GRU"
        policy = (
            "No scene-consistent recurrent degradation survives into the final output. "
            "Prefer a calibrated post-REMP validity mapping."
        )
    return {
        "status": status,
        "recommended_placement": placement,
        "scene_coverage_sufficient": coverage_sufficient,
        "evaluated_scenes": scene_count,
        "recurrent_degradation_detected": bool(
            recurrent_boundary_evidence or recurrent_surface_evidence
        ),
        "recurrent_boundary_degradation_detected": recurrent_boundary_evidence,
        "generic_recurrent_degradation_detected": recurrent_surface_evidence,
        "remp_degradation_detected": bool(
            remp_boundary_evidence or remp_surface_evidence
        ),
        "net_boundary_damage_detected": net_boundary_damage,
        "net_surface_damage_detected": net_surface_damage,
        "gru_global": gru_global,
        "remp_global": remp_global,
        "net_global": net_global,
        "gru_triggered_scenes": gru_boundary_scenes,
        "gru_boundary_triggered_scenes": gru_boundary_scenes,
        "gru_valid_triggered_scenes": gru_surface_scenes,
        "gru_global_surface_triggered_scenes": gru_surface_scenes,
        "remp_triggered_scenes": remp_boundary_scenes,
        "remp_boundary_triggered_scenes": remp_boundary_scenes,
        "remp_global_surface_triggered_scenes": remp_surface_scenes,
        "net_boundary_triggered_scenes": net_boundary_scenes,
        "net_global_surface_triggered_scenes": net_surface_scenes,
        "required_scenes": minimum,
        "recurrent_anchor_iteration": anchor_name,
        "recurrent_anchor_policy": anchor_policy,
        "best_earlier_iteration": best_valid_name,
        "best_boundary_iteration": best_boundary_name,
        "causal_water_attribution": False,
        "output_oracle_headroom": {
            "all_EPE_reduction": final["all_EPE"] - oracle["all_EPE"],
            "water_EPE_reduction": final["water_EPE"] - oracle["water_EPE"],
            "boundary_EPE_reduction": final["boundary_EPE"] - oracle["boundary_EPE"],
            "boundary_valid_EPE_reduction": (
                final["boundary_valid_EPE"] - oracle["boundary_valid_EPE"]
            ),
        },
        "policy": policy,
        "scene_triggers": scene_rows,
    }


def main() -> None:
    args = parse_args()

    import torch
    from torch.utils.data import DataLoader, Subset

    from core.dataset.oceansim_uw import uw_collate_fn
    from core.uw.msc import global_disparity_target, prepare_regional_evaluation

    for field in ("dataset_root", "uw_ckpt", "pvis_ckpt", "vas_ckpt", "out_dir"):
        setattr(args, field, tm.resolve(getattr(args, field)))
    for field in ("dataset_root", "uw_ckpt", "pvis_ckpt", "vas_ckpt"):
        path = getattr(args, field)
        if path is None or not path.exists():
            raise FileNotFoundError(f"{field}: {path}")
    args.diagnostic_iters = sorted({int(value) for value in args.diagnostic_iters})
    if not args.diagnostic_iters or any(
        value < 1 or value > int(args.iters) for value in args.diagnostic_iters
    ):
        raise ValueError("--diagnostic-iters must be non-empty and lie within --iters")
    if int(args.iters) not in args.diagnostic_iters or not any(
        value < int(args.iters) for value in args.diagnostic_iters
    ):
        raise ValueError(
            "Diagnostic A requires --iters itself and at least one earlier "
            "value in --diagnostic-iters"
        )
    if args.save_interval <= 0 or args.trigger_min_scenes <= 0:
        raise ValueError("save interval and trigger scene count must be positive")

    # Attributes consumed by the shared frozen-model and dataset builders.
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
    if args.sample_frames is not None and args.max_frames is not None:
        raise ValueError("--sample-frames and --max-frames are mutually exclusive")
    if args.sample_frames is not None:
        selected_indices = tm.stratified_monitor_indices(
            val_ds.items, int(args.sample_frames), int(args.seed) + 3301
        )
    else:
        total = len(val_ds)
        if args.max_frames is not None:
            total = min(total, int(args.max_frames))
        selected_indices = list(range(total))
    total_frames = len(selected_indices)
    if total_frames == 0:
        raise ValueError("validation selection is empty")
    items = [val_ds.items[index] for index in selected_indices]
    signature = make_signature(args, items, selected_indices)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "msc_gru_necessity_progress.json"

    names = diagnostic_labels(args.diagnostic_iters) + [
        "final_post_remp",
        "gt_validity_output_oracle",
    ]
    global_metrics = {name: new_regional(args.boundary_radius) for name in names}
    macro_metrics = {name: MacroRegionalAccumulator() for name in names}
    scene_metrics: Dict[str, Dict[str, Any]] = {}
    frame_drift_rows: List[Dict[str, Any]] = []
    start_index = 0
    if args.resume_audit and progress_path.exists():
        state = json.loads(progress_path.read_text(encoding="utf-8"))
        if state.get("signature") != signature:
            raise RuntimeError(
                "GRU audit signature mismatch; use a new --out-dir or --no-resume"
            )
        start_index = int(state.get("next_index", 0))
        global_metrics = restore_regional(state.get("global", {}), args.boundary_radius)
        macro_metrics = restore_macro(state.get("macro", {}))
        scene_metrics = {
            scene: restore_regional(methods, args.boundary_radius)
            for scene, methods in state.get("scenes", {}).items()
        }
        frame_drift_rows = list(state.get("frame_drift", []))
        if set(global_metrics) != set(names) or set(macro_metrics) != set(names):
            raise RuntimeError("GRU audit progress has an incomplete method set")
        if len(frame_drift_rows) != start_index:
            raise RuntimeError(
                "GRU audit progress has incomplete frame-drift rows; use a new "
                "--out-dir or --no-resume"
            )
        tm.log(f"resumed GRU audit {signature['id']} at {start_index}/{total_frames}")
    if not 0 <= start_index <= total_frames:
        raise RuntimeError(f"invalid resume index {start_index}/{total_frames}")

    loader = DataLoader(
        Subset(val_ds, selected_indices[start_index:]),
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=uw_collate_fn,
    )
    started = last_log = time.time()
    for offset, batch in enumerate(loader):
        dataset_index = start_index + offset
        batch = tm.move_batch(batch, device)
        predictions = forward_iterations(model, batch, args)
        regions = global_disparity_target(
            batch["disp_gt"], batch["valid_gt"], batch["valid_disp"]
        )
        final = predictions["final_post_remp"]
        predictions["gt_validity_output_oracle"] = torch.where(
            regions["water"].to(final.device), torch.zeros_like(final), final
        )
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
        frame_metrics: Dict[str, Dict[str, float]] = {}
        for name in names:
            prediction = predictions[name]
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
            computed_frame = frame.compute()
            macro_metrics[name].update(computed_frame)
            frame_metrics[name] = computed_frame

        frame_drift_rows.append(
            build_frame_drift_row(
                args,
                dataset_position=dataset_index,
                validation_index=selected_indices[dataset_index],
                scene=scene,
                frame_id=str(batch["frame_id"][0]),
                frame_metrics=frame_metrics,
            )
        )

        completed = dataset_index + 1
        now = time.time()
        if completed == 1 or completed == total_frames or completed % args.save_interval == 0:
            tm.atomic_json_save(
                serialize_progress(
                    signature,
                    completed,
                    global_metrics,
                    macro_metrics,
                    scene_metrics,
                    frame_drift_rows,
                ),
                progress_path,
            )
            atomic_csv(frame_drift_rows, args.out_dir / "msc_gru_frame_drift.csv")
        if completed == 1 or completed == total_frames or now - last_log >= args.progress_interval:
            final_now = global_metrics["final_post_remp"].compute()
            first_now = global_metrics[names[0]].compute()
            final_contrast = boundary_contrast(final_now)
            first_contrast = boundary_contrast(first_now)
            rate = max(completed - start_index, 1) / max(now - started, 1e-6)
            eta = (total_frames - completed) / max(rate, 1e-6) / 60.0
            tm.log(
                f"GRU audit {completed}/{total_frames} scene={scene} "
                f"boundary-valid(first/final)={first_now['boundary_valid_EPE']:.3f}/"
                f"{final_now['boundary_valid_EPE']:.3f} "
                f"boundary-excess(first/final)={first_contrast['boundary_excess_EPE']:.3f}/"
                f"{final_contrast['boundary_excess_EPE']:.3f} "
                f"valid/interior(final)={final_now['valid_EPE']:.3f}/"
                f"{final_now['valid_interior_EPE']:.3f} "
                f"valid-bias(final)={final_now['valid_bias']:+.3f} eta={eta:.1f}m"
            )
            last_log = now

    global_rows = metric_rows(global_metrics, raw_name="final_post_remp")
    macro_rows = metric_rows(macro_metrics, raw_name="final_post_remp")
    scene_rows: List[Dict[str, Any]] = []
    scene_computed: Dict[str, Dict[str, Dict[str, float]]] = {}
    for scene in sorted(scene_metrics):
        rows = metric_rows(scene_metrics[scene], raw_name="final_post_remp")
        scene_computed[scene] = {
            row["method"]: {key: value for key, value in row.items() if key != "method"}
            for row in rows
        }
        scene_rows.extend({"scene": scene, **row} for row in rows)
    pixel = {
        row["method"]: {key: value for key, value in row.items() if key != "method"}
        for row in global_rows
    }
    macro = {
        row["method"]: {key: value for key, value in row.items() if key != "method"}
        for row in macro_rows
    }
    decision = build_decision(args, pixel, scene_computed)
    drift_correlations = water_drift_correlations(frame_drift_rows)
    trajectory_keys = (
        "all_EPE",
        "valid_EPE",
        "valid_bias",
        "water_EPE",
        "boundary_valid_EPE",
        "boundary_valid_bias",
        "boundary_water_EPE",
        "valid_interior_EPE",
        "valid_interior_bias",
        "water_interior_EPE",
        "valid_d1_2_EPE",
        "valid_d3_4_EPE",
        "valid_d5_8_EPE",
        "all_bad3",
    )
    trajectory = []
    previous = None
    for name in names:
        contrast = boundary_contrast(pixel[name])
        row = {
            "method": name,
            **{key: pixel[name][key] for key in trajectory_keys},
            **contrast,
        }
        if previous is None:
            row.update(
                {
                    "delta_boundary_valid_EPE_vs_previous": 0.0,
                    "delta_valid_EPE_vs_previous": 0.0,
                    "delta_valid_interior_EPE_vs_previous": 0.0,
                    "delta_valid_bias_vs_previous": 0.0,
                    "delta_valid_interior_bias_vs_previous": 0.0,
                    "delta_boundary_excess_EPE_vs_previous": 0.0,
                }
            )
        else:
            previous_contrast = boundary_contrast(pixel[previous])
            row.update(
                {
                    "delta_boundary_valid_EPE_vs_previous": (
                        pixel[name]["boundary_valid_EPE"]
                        - pixel[previous]["boundary_valid_EPE"]
                    ),
                    "delta_valid_EPE_vs_previous": (
                        pixel[name]["valid_EPE"] - pixel[previous]["valid_EPE"]
                    ),
                    "delta_valid_interior_EPE_vs_previous": (
                        pixel[name]["valid_interior_EPE"]
                        - pixel[previous]["valid_interior_EPE"]
                    ),
                    "delta_valid_bias_vs_previous": (
                        pixel[name]["valid_bias"] - pixel[previous]["valid_bias"]
                    ),
                    "delta_valid_interior_bias_vs_previous": (
                        pixel[name]["valid_interior_bias"]
                        - pixel[previous]["valid_interior_bias"]
                    ),
                    "delta_boundary_excess_EPE_vs_previous": (
                        contrast["boundary_excess_EPE"]
                        - previous_contrast["boundary_excess_EPE"]
                    ),
                }
            )
        trajectory.append(row)
        previous = name
    payload = {
        "signature": signature,
        "note": (
            "GT-validity output oracle is diagnostic and not deployable. "
            "Temporal drift supports placement triage but is not causal proof of "
            "water-to-surface contamination."
        ),
        "pixel_weighted": pixel,
        "frame_macro": macro,
        "per_scene": scene_rows,
        "frame_drift": frame_drift_rows,
        "water_drift_correlations": drift_correlations,
        "trajectory": trajectory,
        "decision": decision,
    }
    tm.atomic_json_save(payload, args.out_dir / "msc_gru_necessity_metrics.json")
    atomic_csv(global_rows, args.out_dir / "msc_gru_necessity_global.csv")
    atomic_csv(macro_rows, args.out_dir / "msc_gru_necessity_frame_macro.csv")
    atomic_csv(scene_rows, args.out_dir / "msc_gru_necessity_per_scene.csv")
    atomic_csv(frame_drift_rows, args.out_dir / "msc_gru_frame_drift.csv")
    atomic_csv(
        drift_correlations, args.out_dir / "msc_gru_water_drift_correlations.csv"
    )
    atomic_csv(trajectory, args.out_dir / "msc_gru_trajectory.csv")
    atomic_csv(decision["scene_triggers"], args.out_dir / "msc_gru_scene_triggers.csv")
    complete_state = serialize_progress(
        signature,
        total_frames,
        global_metrics,
        macro_metrics,
        scene_metrics,
        frame_drift_rows,
    )
    complete_state["complete"] = True
    tm.atomic_json_save(complete_state, progress_path)
    tm.log(
        f"GRU necessity audit complete: {decision['status']} "
        f"GRU-boundary/surface-scenes={decision['gru_boundary_triggered_scenes']}/"
        f"{decision['gru_global_surface_triggered_scenes']}/{len(scene_computed)} "
        f"net-boundary/surface-scenes={decision['net_boundary_triggered_scenes']}/"
        f"{decision['net_global_surface_triggered_scenes']}/{len(scene_computed)}; "
        f"saved {args.out_dir / 'msc_gru_necessity_metrics.json'}"
    )


if __name__ == "__main__":
    main()
