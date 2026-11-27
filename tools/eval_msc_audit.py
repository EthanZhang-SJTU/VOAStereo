"""Resumable full-validation audit for post-GRU VAS-guided MSC variants.

The audit evaluates Raw, a continuous ``d_raw * V`` baseline, diagnostic hard
VAS gates, and one learned variant in the same model pass. Hard gates are
controls, not the proposed method. Results include pixel-weighted, frame-macro,
per-scene, valid/water boundary-side, and VAS threshold metrics. A VAS-only
mode performs the same resumable compatibility audit before a checkpoint exists.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.train_msc as tm  # noqa: E402


AUDIT_SCHEMA_VERSION = 4
MODEL_CONFIG_FIELDS = (
    "encoder",
    "max_disp",
    "iters",
    "uw_mode",
    "W_a",
    "uw_tau",
    "uw_huber_delta",
    "uw_irls_iters",
    "vas_hidden_channels",
    "vas_num_blocks",
    "vas_prior_valid",
    "msc_hidden_channels",
    "msc_num_blocks",
    "msc_variant",
    "safe_invalid_power",
    "safe_max_suppression",
    "phi_max_logit_delta",
    "min_disp",
    "cue_max_depth_m",
    "depth_grad_scale_m",
    "pvis_boundary_scale",
    "acoustic_residual_scale_m",
    "expand_membership_by",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit learned MSC against soft and diagnostic hard VAS gates."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--uw-ckpt", type=Path, default=tm.DEFAULT_UW_CKPT)
    parser.add_argument("--pvis-ckpt", type=Path, default=tm.DEFAULT_PVIS_CKPT)
    parser.add_argument("--vas-ckpt", type=Path, default=tm.DEFAULT_VAS_CKPT)
    parser.add_argument("--msc-ckpt", type=Path, default=None)
    parser.add_argument(
        "--vas-only",
        action="store_true",
        help="Audit VAS and diagnostic controls before MSC training; no MSC checkpoint is loaded.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
    parser.add_argument("--main-threshold", type=float, default=0.5)
    parser.add_argument("--boundary-radius", type=int, default=3)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--progress-interval", type=float, default=30.0)
    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--qual-per-scene", type=int, default=2)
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
    parser.add_argument(
        "--msc-variant",
        choices=["legacy", "safe_v1", "learned_phi_v1"],
        default="legacy",
    )
    parser.add_argument("--safe-invalid-power", type=float, default=2.0)
    parser.add_argument("--safe-max-suppression", type=float, default=1.0)
    parser.add_argument("--phi-max-logit-delta", type=float, default=6.0)
    parser.add_argument("--min-disp", type=float, default=1e-3)
    parser.add_argument("--cue-max-depth-m", type=float, default=50.0)
    parser.add_argument("--depth-grad-scale-m", type=float, default=0.25)
    parser.add_argument("--pvis-boundary-scale", type=float, default=0.25)
    parser.add_argument("--acoustic-residual-scale-m", type=float, default=0.25)
    parser.add_argument("--expand-membership-by", type=float, default=0.0)
    parser.add_argument("--gate-valid-epe-rel", type=float, default=0.01)
    parser.add_argument("--gate-valid-bad3-abs", type=float, default=0.005)
    parser.add_argument("--gate-boundary-valid-epe-rel", type=float, default=0.10)
    parser.add_argument("--gate-water-epe", type=float, default=1.0)
    parser.add_argument("--gate-global-hard-rel", type=float, default=0.01)
    return parser.parse_args()


def threshold_token(value: float) -> str:
    return f"{float(value):.3g}".replace("-", "m").replace(".", "p")


def method_names(thresholds: Iterable[float], include_msc: bool = True) -> List[str]:
    names = ["raw", "soft_v", *[f"hard_v_{threshold_token(t)}" for t in thresholds]]
    if include_msc:
        names.append("msc")
    return names


def build_audit_predictions(
    raw, validity, msc, thresholds: Iterable[float]
) -> Dict[str, Any]:
    import torch

    clean_raw = torch.nan_to_num(raw.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    probability = torch.nan_to_num(
        validity.float(), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    predictions: Dict[str, Any] = {
        "raw": clean_raw,
        "soft_v": clean_raw * probability,
    }
    for threshold in thresholds:
        predictions[f"hard_v_{threshold_token(threshold)}"] = torch.where(
            probability >= float(threshold), clean_raw, torch.zeros_like(clean_raw)
        )
    if msc is not None:
        predictions["msc"] = torch.nan_to_num(
            msc.float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
    return predictions


class MacroRegionalAccumulator:
    """Frame-macro companion to the primary pixel-weighted accumulator."""

    def __init__(self) -> None:
        self.totals: Dict[str, float] = defaultdict(float)
        self.counts: Dict[str, int] = defaultdict(int)

    def update(self, metrics: Dict[str, Any]) -> None:
        for region in metrics_region_names():
            if int(metrics.get(f"{region}_pixels", 0)) <= 0:
                continue
            for suffix in ("EPE", "bias", "bad1", "bad3"):
                key = f"{region}_{suffix}"
                value = float(metrics[key])
                if math.isfinite(value):
                    self.totals[key] += value
                    self.counts[key] += 1

    def compute(self) -> Dict[str, float]:
        result: Dict[str, float] = {}
        for key in sorted(self.totals):
            result[key] = self.totals[key] / max(self.counts[key], 1)
            result[f"{key}_frames"] = int(self.counts[key])
        return result

    def state_dict(self) -> Dict[str, Any]:
        return {"totals": dict(self.totals), "counts": dict(self.counts)}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.totals = defaultdict(
            float, {str(key): float(value) for key, value in state.get("totals", {}).items()}
        )
        self.counts = defaultdict(
            int, {str(key): int(value) for key, value in state.get("counts", {}).items()}
        )


def metrics_region_names() -> Iterable[str]:
    from core.uw.msc import RegionalDisparityAccumulator

    return RegionalDisparityAccumulator.REGION_NAMES


def new_regional(boundary_radius: int):
    from core.uw.msc import RegionalDisparityAccumulator

    return RegionalDisparityAccumulator(boundary_radius=boundary_radius)


def new_validity(threshold: float):
    from core.uw.msc import ValidityAccumulator

    return ValidityAccumulator(threshold=threshold)


def checkpoint_config(torch, path: Path) -> Dict[str, Any]:
    checkpoint = tm.torch_load(torch, path)
    if not isinstance(checkpoint, dict) or "msc_refiner" not in checkpoint:
        raise RuntimeError(f"invalid MSC checkpoint: {path}")
    config = checkpoint.get("args", {})
    return config if isinstance(config, dict) else {}


def apply_checkpoint_model_config(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    for field in MODEL_CONFIG_FIELDS:
        if field in config:
            setattr(args, field, config[field])


def fingerprint(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {
        "name": path.name,
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def validation_split_fingerprint(items: Iterable[Any]) -> Dict[str, Any]:
    """Identify the ordered validation split without hashing image payloads."""
    digest = hashlib.sha256()
    count = 0
    scenes = set()
    for item in items:
        scene = str(item.scene if hasattr(item, "scene") else item["scene"])
        frame_id = str(
            item.frame_id if hasattr(item, "frame_id") else item["frame_id"]
        )
        digest.update(scene.encode("utf-8"))
        digest.update(b"\0")
        digest.update(frame_id.encode("utf-8"))
        digest.update(b"\n")
        count += 1
        scenes.add(scene)
    return {
        "frames": count,
        "scenes": len(scenes),
        "sha256": digest.hexdigest(),
    }


def audit_signature(args: argparse.Namespace, items: Iterable[Any]) -> Dict[str, Any]:
    split = validation_split_fingerprint(items)
    payload = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "uw": fingerprint(args.uw_ckpt),
        "pvis": fingerprint(args.pvis_ckpt),
        "vas": fingerprint(args.vas_ckpt),
        "msc": fingerprint(args.msc_ckpt) if args.msc_ckpt is not None else None,
        "mode": "vas_only" if args.vas_only else "msc",
        "seed": int(args.seed),
        "val_ratio": float(args.val_ratio),
        "thresholds": [float(value) for value in args.thresholds],
        "main_threshold": float(args.main_threshold),
        "boundary_radius": int(args.boundary_radius),
        "qual_per_scene": int(args.qual_per_scene),
        "acceptance_config": {
            "valid_epe_rel": float(args.gate_valid_epe_rel),
            "valid_bad3_abs": float(args.gate_valid_bad3_abs),
            "boundary_valid_epe_rel": float(args.gate_boundary_valid_epe_rel),
            "water_epe": float(args.gate_water_epe),
            "global_hard_rel": float(args.gate_global_hard_rel),
        },
        "model_config": {
            field: getattr(args, field)
            for field in MODEL_CONFIG_FIELDS
        },
        "validation_split": split,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["id"] = hashlib.sha256(encoded).hexdigest()[:16]
    return payload


def accumulator_state(accumulators: Dict[str, Any]) -> Dict[str, Any]:
    return {name: accumulator.state_dict() for name, accumulator in accumulators.items()}


def restore_regional_map(state: Dict[str, Any], radius: int) -> Dict[str, Any]:
    result = {}
    for name, value in state.items():
        accumulator = new_regional(radius)
        accumulator.load_state_dict(value)
        result[name] = accumulator
    return result


def restore_macro_map(state: Dict[str, Any]) -> Dict[str, MacroRegionalAccumulator]:
    result = {}
    for name, value in state.items():
        accumulator = MacroRegionalAccumulator()
        accumulator.load_state_dict(value)
        result[name] = accumulator
    return result


def validate_restored_state(
    names: Iterable[str],
    thresholds: Iterable[float],
    global_metrics: Dict[str, Any],
    macro_metrics: Dict[str, Any],
    scene_metrics: Dict[str, Dict[str, Any]],
    validity_metrics: Dict[str, Any],
) -> None:
    expected_methods = set(names)
    if set(global_metrics) != expected_methods or set(macro_metrics) != expected_methods:
        raise RuntimeError("audit progress has an incomplete method set")
    for scene, method_map in scene_metrics.items():
        if set(method_map) != expected_methods:
            raise RuntimeError(f"audit progress has incomplete methods for scene {scene}")
    expected_thresholds = {str(float(value)) for value in thresholds}
    if set(validity_metrics) != expected_thresholds:
        raise RuntimeError("audit progress has an incomplete threshold set")


def serialize_progress(
    signature: Dict[str, Any],
    next_index: int,
    global_metrics: Dict[str, Any],
    macro_metrics: Dict[str, MacroRegionalAccumulator],
    scene_metrics: Dict[str, Dict[str, Any]],
    validity_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "signature": signature,
        "next_index": int(next_index),
        "global": accumulator_state(global_metrics),
        "macro": accumulator_state(macro_metrics),
        "scenes": {
            scene: accumulator_state(method_map)
            for scene, method_map in scene_metrics.items()
        },
        "validity": accumulator_state(validity_metrics),
    }


def atomic_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    preferred = ["scene", "method", "threshold"]
    keys = sorted({key for row in rows for key in row})
    fields = [key for key in preferred if key in keys] + [
        key for key in keys if key not in preferred
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def metric_rows(method_map: Dict[str, Any], raw_name: str = "raw") -> List[Dict[str, Any]]:
    computed = {name: accumulator.compute() for name, accumulator in method_map.items()}
    raw = computed.get(raw_name, {})
    rows = []
    for name, metrics in computed.items():
        row = {"method": name, **metrics}
        if name != raw_name:
            for key, value in metrics.items():
                if key.endswith(("EPE", "bad1", "bad3")) and key in raw:
                    row[f"delta_{key}_vs_raw"] = float(value) - float(raw[key])
        rows.append(row)
    return rows


def save_qualitative(
    args: argparse.Namespace,
    batch: Dict[str, Any],
    result: Dict[str, Any],
    predictions: Dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from core.uw.msc import boundary_band, global_disparity_target

    scene = str(batch["scene"][0])
    frame_id = str(batch["frame_id"][0])
    output_dir = args.out_dir / "qualitative" / scene
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / f"{frame_id}_audit.png"
    profile_path = output_dir / f"{frame_id}_profile.png"
    if figure_path.exists() and profile_path.exists():
        return

    regions = global_disparity_target(
        batch["disp_gt"], batch["valid_gt"], batch["valid_disp"]
    )
    target = regions["target"][0, 0].detach().cpu().numpy()
    semantic_valid = regions["semantic_valid"]
    band = boundary_band(semantic_valid, args.boundary_radius)[0, 0]
    image = (
        batch["image1"][0].detach().cpu().permute(1, 2, 0).numpy().clip(0, 255).astype(np.uint8)
    )
    raw = predictions["raw"][0, 0].detach().cpu().numpy()
    soft = predictions["soft_v"][0, 0].detach().cpu().numpy()
    msc = predictions["msc"][0, 0].detach().cpu().numpy()
    validity = result["validity_prob"][0, 0].detach().cpu().numpy()
    boundary = result["validity_boundary"][0, 0].detach().cpu().numpy()
    raw_error = np.abs(raw - target)
    msc_error = np.abs(msc - target)
    vmax = max(float(np.percentile(np.concatenate([raw.ravel(), target.ravel()]), 99)), 1.0)
    error_vmax = max(float(np.percentile(raw_error, 95)), 1.0)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    panels = [
        (image, "Left image", None, None),
        (target, "Global disparity target", "turbo", (0.0, vmax)),
        (raw, "Raw post-GRU disparity", "turbo", (0.0, vmax)),
        (msc, f"MSC ({args.msc_variant}) disparity", "turbo", (0.0, vmax)),
        (validity, "VAS validity V", "viridis", (0.0, 1.0)),
        (boundary, "Predicted boundary B", "magma", (0.0, 1.0)),
        (raw_error, "Raw absolute error", "inferno", (0.0, error_vmax)),
        (msc_error, "MSC absolute error", "inferno", (0.0, error_vmax)),
    ]
    for axis, (array, title, cmap, limits) in zip(axes.flat, panels):
        if cmap is None:
            axis.imshow(array)
        else:
            axis.imshow(array, cmap=cmap, vmin=limits[0], vmax=limits[1])
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(f"{scene} / {frame_id}")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    band_np = band.detach().cpu().numpy()
    row = int(np.argmax(band_np.sum(axis=1))) if bool(band_np.any()) else target.shape[0] // 2
    x = np.arange(target.shape[1])
    hard_key = f"hard_v_{threshold_token(args.main_threshold)}"
    hard = predictions[hard_key][0, 0].detach().cpu().numpy()
    fig, axis = plt.subplots(figsize=(13, 4.2))
    axis.plot(x, target[row], color="black", linewidth=1.5, label="target")
    axis.plot(x, raw[row], color="#777777", alpha=0.8, label="raw")
    axis.plot(x, soft[row], color="#2b8cbe", alpha=0.9, label="raw*V")
    axis.plot(x, hard[row], color="#fdae6b", alpha=0.8, label="hard diagnostic")
    axis.plot(x, msc[row], color="#cb181d", linewidth=1.2, label="MSC")
    axis.set_xlabel("x pixel")
    axis.set_ylabel("disparity (px)")
    axis.grid(alpha=0.2)
    validity_axis = axis.twinx()
    validity_axis.plot(x, validity[row], color="#238b45", alpha=0.35, label="V")
    validity_axis.set_ylim(0.0, 1.0)
    validity_axis.set_ylabel("validity probability")
    handles, labels = axis.get_legend_handles_labels()
    v_handles, v_labels = validity_axis.get_legend_handles_labels()
    axis.legend(handles + v_handles, labels + v_labels, ncol=3, fontsize=8)
    axis.set_title(f"Boundary-row profile y={row}: {scene}/{frame_id}")
    fig.tight_layout()
    fig.savefig(profile_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    del regions, band
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compute_acceptance_gate(
    args: argparse.Namespace, pixel: Dict[str, Dict[str, float]]
) -> Optional[Dict[str, Any]]:
    """Apply the preregistered surface-safe MSC acceptance criteria."""
    if "msc" not in pixel:
        return None
    raw = pixel["raw"]
    msc = pixel["msc"]
    valid_epe_rel = float(getattr(args, "gate_valid_epe_rel", 0.01))
    valid_bad3_abs = float(getattr(args, "gate_valid_bad3_abs", 0.005))
    boundary_valid_epe_rel = float(
        getattr(args, "gate_boundary_valid_epe_rel", 0.10)
    )
    water_epe_limit = float(getattr(args, "gate_water_epe", 1.0))
    global_hard_rel = float(getattr(args, "gate_global_hard_rel", 0.01))
    preferred_hard = [
        name for name in ("hard_v_0p5", "hard_v_0p7") if name in pixel
    ]
    hard_candidates = preferred_hard or [
        name for name in pixel if name.startswith("hard_v_")
    ]
    if not hard_candidates:
        raise RuntimeError("acceptance gate requires at least one hard-V diagnostic")
    best_hard_name = min(hard_candidates, key=lambda name: pixel[name]["all_EPE"])
    best_hard = pixel[best_hard_name]

    checks = {
        "valid_EPE_preserved": bool(
            msc["valid_EPE"]
            <= raw["valid_EPE"] * (1.0 + valid_epe_rel)
        ),
        "valid_bad3_preserved": bool(
            msc["valid_bad3"]
            <= raw["valid_bad3"] + valid_bad3_abs
        ),
        "boundary_valid_EPE_preserved": bool(
            msc["boundary_valid_EPE"]
            <= raw["boundary_valid_EPE"]
            * (1.0 + boundary_valid_epe_rel)
        ),
        "water_EPE_target_met": bool(
            msc["water_EPE"] <= water_epe_limit
        ),
    }
    beats_hard = msc["all_EPE"] <= best_hard["all_EPE"]
    near_hard = msc["all_EPE"] <= best_hard["all_EPE"] * (
        1.0 + global_hard_rel
    )
    boundary_advantage = (
        msc["boundary_valid_EPE"] < best_hard["boundary_valid_EPE"]
    )
    checks["global_hard_competitive"] = bool(
        beats_hard or (near_hard and boundary_advantage)
    )
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "all_pass": bool(all(checks.values())),
        "checks": checks,
        "reference_hard_method": best_hard_name,
        "limits": {
            "valid_EPE": raw["valid_EPE"]
            * (1.0 + valid_epe_rel),
            "valid_bad3": raw["valid_bad3"] + valid_bad3_abs,
            "boundary_valid_EPE": raw["boundary_valid_EPE"]
            * (1.0 + boundary_valid_epe_rel),
            "water_EPE": water_epe_limit,
            "all_EPE_near_hard": best_hard["all_EPE"]
            * (1.0 + global_hard_rel),
        },
        "observed": {
            "valid_EPE": msc["valid_EPE"],
            "valid_bad3": msc["valid_bad3"],
            "boundary_valid_EPE": msc["boundary_valid_EPE"],
            "water_EPE": msc["water_EPE"],
            "all_EPE": msc["all_EPE"],
            "reference_hard_all_EPE": best_hard["all_EPE"],
            "reference_hard_boundary_valid_EPE": best_hard["boundary_valid_EPE"],
        },
    }


def finalize_outputs(
    args: argparse.Namespace,
    signature: Dict[str, Any],
    global_metrics: Dict[str, Any],
    macro_metrics: Dict[str, MacroRegionalAccumulator],
    scene_metrics: Dict[str, Dict[str, Any]],
    validity_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    global_rows = metric_rows(global_metrics)
    macro_rows = metric_rows(macro_metrics)
    scene_rows: List[Dict[str, Any]] = []
    for scene in sorted(scene_metrics):
        for row in metric_rows(scene_metrics[scene]):
            scene_rows.append({"scene": scene, **row})
    validity_rows = [
        {"threshold": float(threshold), **validity_metrics[str(threshold)].compute()}
        for threshold in args.thresholds
    ]

    pixel = {row["method"]: {key: value for key, value in row.items() if key != "method"} for row in global_rows}
    macro = {row["method"]: {key: value for key, value in row.items() if key != "method"} for row in macro_rows}
    hard_methods = [name for name in pixel if name.startswith("hard_v_")]
    best_hard = min(hard_methods, key=lambda name: pixel[name]["all_EPE"])
    comparison = {
        "best_hard_method": best_hard,
        "best_hard_all_EPE": pixel[best_hard]["all_EPE"],
        "soft_minus_raw_all_EPE": pixel["soft_v"]["all_EPE"] - pixel["raw"]["all_EPE"],
    }
    if "msc" in pixel:
        comparison.update(
            {
                "msc_minus_soft_all_EPE": (
                    pixel["msc"]["all_EPE"] - pixel["soft_v"]["all_EPE"]
                ),
                "msc_minus_best_hard_all_EPE": (
                    pixel["msc"]["all_EPE"] - pixel[best_hard]["all_EPE"]
                ),
                "msc_minus_raw_valid_EPE": (
                    pixel["msc"]["valid_EPE"] - pixel["raw"]["valid_EPE"]
                ),
                "msc_minus_raw_boundary_valid_EPE": (
                    pixel["msc"]["boundary_valid_EPE"]
                    - pixel["raw"]["boundary_valid_EPE"]
                ),
            }
        )
    acceptance = compute_acceptance_gate(args, pixel)
    payload = {
        "signature": signature,
        "note": "hard_v methods are diagnostic controls, not the proposed MSC method",
        "pixel_weighted": pixel,
        "frame_macro": macro,
        "per_scene": scene_rows,
        "vas_threshold_sweep": validity_rows,
        "comparison": comparison,
        "acceptance_gate": acceptance,
    }
    tm.atomic_json_save(payload, args.out_dir / "msc_audit_metrics.json")
    atomic_csv(global_rows, args.out_dir / "msc_audit_global.csv")
    atomic_csv(macro_rows, args.out_dir / "msc_audit_frame_macro.csv")
    atomic_csv(scene_rows, args.out_dir / "msc_audit_per_scene.csv")
    atomic_csv(validity_rows, args.out_dir / "msc_audit_vas_sweep.csv")
    if acceptance is not None:
        acceptance_row = {
            "status": acceptance["status"],
            "all_pass": acceptance["all_pass"],
            "reference_hard_method": acceptance["reference_hard_method"],
            **{f"check_{key}": value for key, value in acceptance["checks"].items()},
            **{f"limit_{key}": value for key, value in acceptance["limits"].items()},
            **{f"observed_{key}": value for key, value in acceptance["observed"].items()},
        }
        atomic_csv([acceptance_row], args.out_dir / "msc_audit_acceptance.csv")
    return payload


def main() -> None:
    import torch
    from torch.utils.data import DataLoader, Subset

    from core.dataset.oceansim_uw import uw_collate_fn
    from core.uw.msc import prepare_regional_evaluation

    args = parse_args()
    for field in ("dataset_root", "uw_ckpt", "pvis_ckpt", "vas_ckpt", "msc_ckpt", "out_dir"):
        setattr(args, field, tm.resolve(getattr(args, field)))
    for field in ("dataset_root", "uw_ckpt", "pvis_ckpt", "vas_ckpt"):
        path = getattr(args, field)
        if path is None or not path.exists():
            raise FileNotFoundError(f"{field}: {path}")
    if not args.vas_only and (args.msc_ckpt is None or not args.msc_ckpt.exists()):
        raise FileNotFoundError(f"msc_ckpt: {args.msc_ckpt}")
    if args.vas_only and args.msc_ckpt is not None:
        raise ValueError("--vas-only and --msc-ckpt are mutually exclusive")
    args.thresholds = sorted({float(value) for value in args.thresholds})
    if float(args.main_threshold) not in args.thresholds:
        args.thresholds.append(float(args.main_threshold))
        args.thresholds.sort()
    if args.save_interval <= 0:
        raise ValueError("--save-interval must be positive")

    if args.msc_ckpt is not None:
        checkpoint_args = checkpoint_config(torch, args.msc_ckpt)
        apply_checkpoint_model_config(args, checkpoint_args)
    args.train_crop_hw = None
    args.batch_size = 1
    args.val_batch_size = 1
    args.max_train_batches = None
    args.max_val_batches = None

    tm.set_seed(args.seed)
    device = tm.require_cuda(torch)
    model = tm.build_model(args, device)
    if args.msc_ckpt is not None:
        tm.load_msc_checkpoint(
            torch, model, optimizer=None, path=args.msc_ckpt, device=device, args=args
        )
    _train_ds, val_ds = tm.make_datasets(args)
    total_frames = len(val_ds)
    if args.max_frames is not None:
        total_frames = min(total_frames, int(args.max_frames))
    audit_items = val_ds.items[:total_frames]
    signature = audit_signature(args, audit_items)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "msc_audit_progress.json"

    include_msc = not args.vas_only
    names = method_names(args.thresholds, include_msc=include_msc)
    global_metrics = {name: new_regional(args.boundary_radius) for name in names}
    macro_metrics = {name: MacroRegionalAccumulator() for name in names}
    scene_metrics: Dict[str, Dict[str, Any]] = {}
    validity_metrics = {str(value): new_validity(value) for value in args.thresholds}
    start_index = 0

    if args.resume_audit and progress_path.exists():
        state = json.loads(progress_path.read_text(encoding="utf-8"))
        if state.get("signature") != signature:
            raise RuntimeError(
                "audit progress signature mismatch; use a new --out-dir or --no-resume"
            )
        start_index = int(state.get("next_index", 0))
        global_metrics = restore_regional_map(state.get("global", {}), args.boundary_radius)
        macro_metrics = restore_macro_map(state.get("macro", {}))
        scene_metrics = {
            scene: restore_regional_map(method_map, args.boundary_radius)
            for scene, method_map in state.get("scenes", {}).items()
        }
        validity_metrics = {}
        for threshold, value in state.get("validity", {}).items():
            accumulator = new_validity(float(threshold))
            accumulator.load_state_dict(value)
            validity_metrics[str(threshold)] = accumulator
        validate_restored_state(
            names,
            args.thresholds,
            global_metrics,
            macro_metrics,
            scene_metrics,
            validity_metrics,
        )
        tm.log(f"resumed audit {signature['id']} at frame {start_index}/{total_frames}")

    if not (0 <= start_index <= total_frames):
        raise RuntimeError(f"invalid audit resume index {start_index}/{total_frames}")

    scene_count = len({item.scene for item in audit_items})
    qual_total = max(int(args.qual_per_scene), 0) * scene_count if include_msc else 0
    qual_indices = set(
        tm.stratified_monitor_indices(
            audit_items, qual_total, args.seed + 2903
        )
    )
    indices = list(range(start_index, total_frames))
    loader = DataLoader(
        Subset(val_ds, indices),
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
        raw, result = tm.forward_raw_and_msc(model, batch, args, train_refiner=False)
        predictions = build_audit_predictions(
            raw,
            result["validity_prob"],
            result["disp_msc"] if include_msc else None,
            args.thresholds,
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
        for name, prediction in predictions.items():
            global_metrics[name].update(
                prediction,
                batch["disp_gt"],
                batch["valid_gt"],
                batch["valid_disp"],
                prepared,
            )
            scene_metrics[scene][name].update(
                prediction,
                batch["disp_gt"],
                batch["valid_gt"],
                batch["valid_disp"],
                prepared,
            )
            frame_metrics = new_regional(args.boundary_radius)
            frame_metrics.update(
                prediction,
                batch["disp_gt"],
                batch["valid_gt"],
                batch["valid_disp"],
                prepared,
            )
            macro_metrics[name].update(frame_metrics.compute())
        for accumulator in validity_metrics.values():
            accumulator.update(result["validity_prob"], batch["valid_gt"])
        if dataset_index in qual_indices:
            save_qualitative(args, batch, result, predictions)

        completed = dataset_index + 1
        now = time.time()
        should_save = (
            completed == 1
            or completed == total_frames
            or completed % int(args.save_interval) == 0
        )
        if should_save:
            state = serialize_progress(
                signature,
                completed,
                global_metrics,
                macro_metrics,
                scene_metrics,
                validity_metrics,
            )
            tm.atomic_json_save(state, progress_path)
        if completed == 1 or completed == total_frames or now - last_log >= args.progress_interval:
            raw_now = global_metrics["raw"].compute()
            refined_now = global_metrics["msc"].compute() if include_msc else None
            elapsed = max(now - started, 1e-6)
            rate = max(completed - start_index, 1) / elapsed
            eta = (total_frames - completed) / max(rate, 1e-6) / 60.0
            tm.log(
                f"audit {completed}/{total_frames} scene={scene} "
                f"raw(all/valid/water)={raw_now['all_EPE']:.3f}/"
                f"{raw_now['valid_EPE']:.3f}/{raw_now['water_EPE']:.3f} "
                + (
                    f"msc={refined_now['all_EPE']:.3f}/{refined_now['valid_EPE']:.3f}/"
                    f"{refined_now['water_EPE']:.3f} "
                    if refined_now is not None
                    else "vas-only "
                )
                + f"eta={eta:.1f}m"
            )
            last_log = now

    payload = finalize_outputs(
        args,
        signature,
        global_metrics,
        macro_metrics,
        scene_metrics,
        validity_metrics,
    )
    completed_state = serialize_progress(
        signature,
        total_frames,
        global_metrics,
        macro_metrics,
        scene_metrics,
        validity_metrics,
    )
    completed_state["complete"] = True
    tm.atomic_json_save(completed_state, progress_path)
    comparison = payload["comparison"]
    if include_msc:
        gate = payload["acceptance_gate"]
        tm.log(
            f"audit complete: MSC-soft delta={comparison['msc_minus_soft_all_EPE']:+.4f}px; "
            f"MSC-best-hard delta={comparison['msc_minus_best_hard_all_EPE']:+.4f}px; "
            f"surface-safe gate={gate['status']}; "
            f"saved {args.out_dir / 'msc_audit_metrics.json'}"
        )
    else:
        tm.log(f"VAS compatibility audit complete: saved {args.out_dir / 'msc_audit_metrics.json'}")


if __name__ == "__main__":
    main()
