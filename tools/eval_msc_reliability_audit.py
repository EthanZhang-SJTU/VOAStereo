"""Diagnostic B: can stereo reliability rescue VAS false-invalid surfaces?

The audit runs the frozen Full-BCA UnderwaterStereo and VAS head once per validation
frame. It reports two deliberately separate metric contracts:

* complete output metrics score every bounded GT surface pixel, including a
  valid pixel that an MSC gate incorrectly sends to disparity zero;
* conditional surface metrics use the original fixed surface-mask protocol
  by scoring only predictions in ``(min_disp, max_disp)`` and reporting
  coverage separately.

For pixels with VAS validity below ``low_v_threshold``, the script samples
true water and false-invalid valid surfaces. A grouped, scene-held-out linear
probe then tests whether compact stereo reliability cues add information over
VAS alone. Normal inference is unchanged; UnderwaterStereo reliability maps are only
requested through ``return_reliability=True``.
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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.train_msc as tm  # noqa: E402
from tools.eval_msc_audit import atomic_csv, new_validity, threshold_token  # noqa: E402
from tools.eval_msc_calibration_sweep import (  # noqa: E402
    SupplementalMetricAccumulator,
    boundary_protected_name,
    calibration_name,
    candidate_predictions,
    fingerprint,
    method_names,
    new_regional,
    restore_regional,
    restore_supplemental,
)


SCHEMA_VERSION = 2
RELIABILITY_FEATURE_NAMES = (
    "validity",
    "boundary",
    "cost_entropy",
    "cost_peak",
    "cost_bimodality",
    "feature_residual_l1",
    "feature_residual_l2",
    "mono_stereo_gap",
    "remp_abs",
    "gru_abs_mean",
    "gru_channel_std",
    "raw_disp",
)
STEREO_RELIABILITY_FEATURE_NAMES = tuple(
    name
    for name in RELIABILITY_FEATURE_NAMES
    if name not in {"validity", "boundary", "raw_disp"}
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit VAS false-invalid pixels against stereo reliability cues."
    )
    parser.add_argument("--mode", choices=("audit", "probe-only"), default="audit")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--uw-ckpt", type=Path, default=tm.DEFAULT_UW_CKPT)
    parser.add_argument("--pvis-ckpt", type=Path, default=tm.DEFAULT_PVIS_CKPT)
    parser.add_argument("--vas-ckpt", type=Path, default=tm.DEFAULT_VAS_CKPT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--low-v-threshold", type=float, default=0.6)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--boundary-etas", type=float, nargs="+", default=[1.0, 8.0])
    parser.add_argument("--validity-thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.6, 0.7, 0.9])
    parser.add_argument("--boundary-radius", type=int, default=3)
    parser.add_argument("--min-disp", type=float, default=1e-3)
    parser.add_argument("--max-disp", type=int, default=192)
    parser.add_argument("--depth-min-m", type=float, default=0.05)
    parser.add_argument("--depth-far-m", type=float, default=50.0)
    parser.add_argument("--depth-bad-m", type=float, default=0.3)
    parser.add_argument("--surface-valid-rel", type=float, default=0.01)
    parser.add_argument("--surface-boundary-rel", type=float, default=0.10)
    parser.add_argument("--conditional-coverage-drop", type=float, default=0.01)
    parser.add_argument("--global-hard-rel", type=float, default=0.005)
    parser.add_argument("--water-hard-rel", type=float, default=0.10)
    parser.add_argument("--samples-per-class-frame", type=int, default=512)
    parser.add_argument("--probe-max-per-class", type=int, default=150000)
    parser.add_argument("--probe-folds", type=int, default=5)
    parser.add_argument("--qual-per-scene", type=int, default=1)
    parser.add_argument("--cache-guidance", action="store_true", default=True)
    parser.add_argument("--no-cache-guidance", dest="cache_guidance", action="store_false")
    parser.add_argument("--sample-frames", type=int)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--save-interval", type=int, default=10)
    parser.add_argument("--progress-interval", type=float, default=30.0)
    parser.add_argument("--resume", dest="resume_audit", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume_audit", action="store_false")

    parser.add_argument("--encoder", choices=["vits", "vitb", "vitl"], default="vitl")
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
    parser.add_argument("--cue-max-depth-m", type=float, default=50.0)
    parser.add_argument("--depth-grad-scale-m", type=float, default=0.25)
    parser.add_argument("--pvis-boundary-scale", type=float, default=0.25)
    parser.add_argument("--acoustic-residual-scale-m", type=float, default=0.25)
    parser.add_argument("--expand-membership-by", type=float, default=0.0)
    return parser.parse_args()


class ConditionalSurfaceAccumulator:
    """Compare-compatible valid-surface disparity/depth metrics and coverage."""

    def __init__(
        self,
        min_disp: float,
        max_disp: float,
        depth_min_m: float,
        depth_far_m: float,
        depth_bad_m: float,
        boundary_radius: int,
    ) -> None:
        self.min_disp = float(min_disp)
        self.max_disp = float(max_disp)
        self.depth_min_m = float(depth_min_m)
        self.depth_far_m = float(depth_far_m)
        self.depth_bad_m = float(depth_bad_m)
        self.boundary_radius = int(boundary_radius)
        self.totals: Dict[str, float] = defaultdict(float)
        self.frames = 0

    @staticmethod
    def _update_error(
        totals: Dict[str, float], prefix: str, error, mask, bad_threshold: float
    ) -> None:
        count = int(mask.sum().item())
        totals[f"{prefix}_scored"] += count
        if count == 0:
            return
        selected = error[mask]
        totals[f"{prefix}_abs"] += float(selected.abs().sum().item())
        totals[f"{prefix}_sq"] += float(selected.square().sum().item())
        totals[f"{prefix}_signed"] += float(selected.sum().item())
        totals[f"{prefix}_bad"] += float((selected.abs() > bad_threshold).sum().item())

    def update(self, prediction, batch, bounded_prepared) -> None:
        import torch

        pred = prediction.detach().float()
        disp_gt = batch["disp_gt"].to(pred.device).float()
        semantic_valid = batch["valid_gt"].to(pred.device) > 0
        valid_disp = batch["valid_disp"].to(pred.device) > 0
        gt_surface = (
            semantic_valid
            & valid_disp
            & torch.isfinite(disp_gt)
            & (disp_gt > self.min_disp)
            & (disp_gt < self.max_disp)
        )
        pred_ok = (
            torch.isfinite(pred)
            & (pred > self.min_disp)
            & (pred < self.max_disp)
        )
        boundary_valid = bounded_prepared["masks"]["boundary_valid"].to(pred.device)
        for name, base in (
            ("valid", gt_surface),
            ("boundary_valid", gt_surface & boundary_valid),
        ):
            self.totals[f"disp_{name}_surface"] += int(base.sum().item())
            self._update_error(
                self.totals,
                f"disp_{name}",
                pred - disp_gt,
                base & pred_ok,
                3.0,
            )

        fx = batch["K_left"][:, 0, 0].to(pred.device).float().view(-1, 1, 1, 1)
        baseline = batch["baseline_m"].to(pred.device).float().view(-1, 1, 1, 1)
        depth_raw = fx * baseline / pred.clamp_min(self.min_disp)
        depth_pred_ok = (
            torch.isfinite(pred)
            & (pred > self.min_disp)
            & torch.isfinite(depth_raw)
            & (depth_raw > self.depth_min_m)
            & (depth_raw < self.depth_far_m)
        )
        depth_gt = batch["depth_gt"].to(pred.device).float()
        depth_base = (
            semantic_valid
            & torch.isfinite(depth_gt)
            & (depth_gt > self.depth_min_m)
            & (depth_gt < self.depth_far_m)
        )
        self.totals["depth_valid_surface"] += int(depth_base.sum().item())
        depth_mask = depth_base & depth_pred_ok
        self._update_error(
            self.totals,
            "depth_valid",
            depth_raw - depth_gt,
            depth_mask,
            self.depth_bad_m,
        )
        if bool(depth_mask.any()):
            ratio = torch.maximum(
                depth_raw / depth_gt.clamp_min(1e-6),
                depth_gt / depth_raw.clamp_min(1e-6),
            )
            for index, threshold in enumerate((1.25, 1.25**2, 1.25**3), start=1):
                self.totals[f"depth_valid_delta{index}"] += float(
                    (ratio[depth_mask] < threshold).sum().item()
                )
        self.frames += int(pred.shape[0])

    def compute(self) -> Dict[str, float]:
        result: Dict[str, float] = {"conditional_frames": int(self.frames)}
        for domain, name in (
            ("disp", "valid"),
            ("disp", "boundary_valid"),
            ("depth", "valid"),
        ):
            prefix = f"{domain}_{name}"
            surface = int(self.totals[f"{prefix}_surface"])
            scored = int(self.totals[f"{prefix}_scored"])
            out = f"conditional_{prefix}"
            result[f"{out}_surface_pixels"] = surface
            result[f"{out}_scored_pixels"] = scored
            result[f"{out}_coverage"] = scored / max(surface, 1)
            bad_key = "bad03m" if domain == "depth" else "bad3"
            if scored == 0:
                result[f"{out}_EPE"] = float("nan")
                result[f"{out}_RMSE"] = float("nan")
                result[f"{out}_mean_signed"] = float("nan")
                result[f"{out}_{bad_key}"] = float("nan")
            else:
                result[f"{out}_EPE"] = self.totals[f"{prefix}_abs"] / scored
                result[f"{out}_RMSE"] = math.sqrt(
                    self.totals[f"{prefix}_sq"] / scored
                )
                result[f"{out}_mean_signed"] = (
                    self.totals[f"{prefix}_signed"] / scored
                )
                result[f"{out}_{bad_key}"] = self.totals[f"{prefix}_bad"] / scored
            if domain == "depth":
                for index in range(1, 4):
                    result[f"{out}_delta{index}"] = (
                        self.totals[f"{prefix}_delta{index}"] / scored
                        if scored
                        else float("nan")
                    )
        return result

    def state_dict(self) -> Dict[str, Any]:
        return {
            "config": {
                "min_disp": self.min_disp,
                "max_disp": self.max_disp,
                "depth_min_m": self.depth_min_m,
                "depth_far_m": self.depth_far_m,
                "depth_bad_m": self.depth_bad_m,
                "boundary_radius": self.boundary_radius,
            },
            "totals": dict(self.totals),
            "frames": int(self.frames),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if state.get("config") != self.state_dict()["config"]:
            raise ValueError("conditional metric configuration mismatch")
        self.totals = defaultdict(
            float,
            {str(key): float(value) for key, value in state.get("totals", {}).items()},
        )
        self.frames = int(state.get("frames", 0))


def new_conditional(args) -> ConditionalSurfaceAccumulator:
    return ConditionalSurfaceAccumulator(
        min_disp=args.min_disp,
        max_disp=args.max_disp,
        depth_min_m=args.depth_min_m,
        depth_far_m=args.depth_far_m,
        depth_bad_m=args.depth_bad_m,
        boundary_radius=args.boundary_radius,
    )


def state_map(values: Dict[str, Any]) -> Dict[str, Any]:
    return {name: value.state_dict() for name, value in values.items()}


def restore_conditional(state: Dict[str, Any], args) -> Dict[str, ConditionalSurfaceAccumulator]:
    restored = {}
    for name, value in state.items():
        accumulator = new_conditional(args)
        accumulator.load_state_dict(value)
        restored[name] = accumulator
    return restored


def selected_indices(args, val_ds) -> List[int]:
    if args.sample_frames is not None and args.max_frames is not None:
        raise ValueError("--sample-frames and --max-frames are mutually exclusive")
    if args.sample_frames is not None:
        return tm.stratified_monitor_indices(
            val_ds.items, int(args.sample_frames), int(args.seed) + 7013
        )
    count = len(val_ds)
    if args.max_frames is not None:
        count = min(count, int(args.max_frames))
    return list(range(count))


def qualitative_positions(items: Sequence[Any], per_scene: int) -> set[int]:
    by_scene: Dict[str, List[int]] = defaultdict(list)
    for position, item in enumerate(items):
        by_scene[str(item.scene)].append(position)
    chosen: set[int] = set()
    for positions in by_scene.values():
        if per_scene <= 0:
            continue
        if len(positions) <= per_scene:
            chosen.update(positions)
            continue
        for slot in range(per_scene):
            index = round(slot * (len(positions) - 1) / max(per_scene - 1, 1))
            chosen.add(positions[index])
    return chosen


def make_signature(args, items, indices: Sequence[int]) -> Dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "feature_names": list(RELIABILITY_FEATURE_NAMES),
        "uw": fingerprint(args.uw_ckpt),
        "pvis": fingerprint(args.pvis_ckpt),
        "vas": fingerprint(args.vas_ckpt),
        "items": [(str(item.scene), str(item.frame_id)) for item in items],
        "indices": list(map(int, indices)),
        "threshold": float(args.low_v_threshold),
        "temperature": float(args.temperature),
        "etas": list(args.boundary_etas),
        "validity_thresholds": list(args.validity_thresholds),
        "boundary_radius": int(args.boundary_radius),
        "min_disp": float(args.min_disp),
        "max_disp": int(args.max_disp),
        "depth_min_m": float(args.depth_min_m),
        "depth_far_m": float(args.depth_far_m),
        "depth_bad_m": float(args.depth_bad_m),
        "samples_per_class_frame": int(args.samples_per_class_frame),
        "iters": int(args.iters),
        "seed": int(args.seed),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["id"] = hashlib.sha256(encoded).hexdigest()[:16]
    return payload


def atomic_npz(path: Path, **arrays) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def validate_reliability_maps(raw, reliability: Dict[str, Any]) -> None:
    missing = [
        name for name in STEREO_RELIABILITY_FEATURE_NAMES if name not in reliability
    ]
    unexpected = sorted(set(reliability) - set(STEREO_RELIABILITY_FEATURE_NAMES))
    if missing or unexpected:
        raise RuntimeError(
            f"reliability feature mismatch: missing={missing}, unexpected={unexpected}"
        )
    expected_shape = tuple(raw.shape)
    invalid = {
        name: tuple(value.shape)
        for name, value in reliability.items()
        if tuple(value.shape) != expected_shape
    }
    if invalid:
        raise RuntimeError(
            f"reliability maps must match raw disparity {expected_shape}; got {invalid}"
        )


def forward_with_reliability(model, batch, args):
    import torch

    from core.utils.utils import InputPadder

    padder = InputPadder(batch["image1"].shape, divis_by=32)
    image1_p, image2_p = padder.pad(batch["image1"], batch["image2"])
    K_padded = batch["K_left"].clone()
    K_padded[:, 0, 2] += float(padder._pad[0])
    K_padded[:, 1, 2] += float(padder._pad[2])
    with torch.no_grad():
        output = model(
            image1_p,
            image2_p,
            iters=args.iters,
            test_mode=True,
            ultrasonic=batch["ultrasonic"],
            K_left=K_padded,
            baseline_m=batch["baseline_m"],
            apply_msc=False,
            return_reliability=True,
        )
        raw = padder.unpad(output["disp_preds"][-1]).float()
        semantic = padder.unpad(output["semantic_logits"]).float()
        reliability = {
            name: padder.unpad(value).float()
            for name, value in output["reliability_outputs"].items()
        }
        validate_reliability_maps(raw, reliability)
        vas = model.refine_with_vas_msc(
            raw,
            semantic,
            batch["K_left"],
            batch["baseline_m"],
            ultrasonic=batch["ultrasonic"],
            return_debug=False,
        )
    return raw, vas, reliability


def guidance_cache(args, batch, raw, vas, reliability) -> None:
    if not args.cache_guidance:
        return
    import numpy as np
    import torch.nn.functional as F

    scene = str(batch["scene"][0])
    frame_id = str(batch["frame_id"][0])
    path = args.out_dir / "frame_cache" / scene / f"{frame_id}.npz"
    if path.exists():
        with np.load(path) as cached:
            required = {"schema_version", "reliability_names"}
            missing = sorted(required - set(cached.files))
            cached_names = (
                tuple(cached["reliability_names"].tolist()) if not missing else ()
            )
            cached_schema = (
                int(cached["schema_version"].item()) if not missing else -1
            )
        if (
            missing
            or cached_schema != SCHEMA_VERSION
            or cached_names != STEREO_RELIABILITY_FEATURE_NAMES
        ):
            raise RuntimeError(
                f"stale guidance cache: {path}; use a new output directory"
            )
        return
    payload = {
        "raw": raw[0, 0].detach().cpu().numpy().astype(np.float16),
        "validity": vas["validity_prob"][0, 0].detach().cpu().numpy().astype(np.float16),
        "boundary": vas["validity_boundary"][0, 0].detach().cpu().numpy().astype(np.float16),
        "schema_version": np.asarray(SCHEMA_VERSION, dtype=np.int32),
        "reliability_names": np.asarray(STEREO_RELIABILITY_FEATURE_NAMES),
    }
    quarter = (max(raw.shape[-2] // 4, 1), max(raw.shape[-1] // 4, 1))
    for name, value in reliability.items():
        reduced = F.interpolate(value, size=quarter, mode="bilinear", align_corners=False)
        payload[f"rel_{name}_4x"] = reduced[0, 0].detach().cpu().numpy().astype(np.float16)
    atomic_npz(path, **payload)


def feature_tensor(raw, vas, reliability):
    import torch

    maps = {
        "validity": vas["validity_prob"].float(),
        "boundary": vas["validity_boundary"].float(),
        "raw_disp": raw.float(),
        **{name: value.float() for name, value in reliability.items()},
    }
    missing = [name for name in RELIABILITY_FEATURE_NAMES if name not in maps]
    if missing:
        raise RuntimeError(f"missing reliability maps: {missing}")
    return torch.cat([maps[name] for name in RELIABILITY_FEATURE_NAMES], dim=1)


def deterministic_indices(mask, limit: int, token: str):
    import torch

    indices = torch.nonzero(mask.reshape(-1), as_tuple=False).flatten()
    if indices.numel() <= limit:
        return indices
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    offset = int.from_bytes(digest, "little") % int(indices.numel())
    positions = torch.linspace(
        0, indices.numel() - 1, steps=limit, device=indices.device
    ).round().long()
    return indices[(positions + offset) % indices.numel()]


def save_reliability_samples(args, batch, raw, vas, reliability, bounded_prepared) -> Dict[str, int]:
    import numpy as np
    import torch

    scene = str(batch["scene"][0])
    frame_id = str(batch["frame_id"][0])
    path = args.out_dir / "sample_cache" / scene / f"{frame_id}.npz"
    validity = vas["validity_prob"]
    low_v = validity < float(args.low_v_threshold)
    surface = bounded_prepared["masks"]["valid"].to(validity.device)
    water = bounded_prepared["masks"]["water"].to(validity.device)
    false_invalid = surface & low_v
    true_water = water & low_v
    counts = {
        "surface_total": int(surface.sum().item()),
        "water_total": int(water.sum().item()),
        "false_invalid_valid": int(false_invalid.sum().item()),
        "low_v_water": int(true_water.sum().item()),
    }
    if path.exists():
        with np.load(path) as payload:
            required = {"feature_names", "schema_version", "low_v_threshold"}
            missing_metadata = sorted(required - set(payload.files))
            if missing_metadata:
                raise RuntimeError(
                    f"stale reliability sample cache missing {missing_metadata}: {path}"
                )
            cached_names = tuple(payload["feature_names"].tolist())
            cached_schema = int(payload["schema_version"].item())
            cached_threshold = float(payload["low_v_threshold"].item())
        if (
            cached_names != RELIABILITY_FEATURE_NAMES
            or cached_schema != SCHEMA_VERSION
            or not math.isclose(cached_threshold, float(args.low_v_threshold))
        ):
            raise RuntimeError(
                f"stale reliability sample cache: {path}; use a new output directory"
            )
        return counts
    features = feature_tensor(raw, vas, reliability)[0].permute(1, 2, 0).reshape(-1, len(RELIABILITY_FEATURE_NAMES))
    valid_idx = deterministic_indices(
        false_invalid[0, 0], args.samples_per_class_frame, f"{scene}/{frame_id}/valid"
    )
    water_idx = deterministic_indices(
        true_water[0, 0], args.samples_per_class_frame, f"{scene}/{frame_id}/water"
    )
    rows = []
    labels = []
    if valid_idx.numel():
        rows.append(features[valid_idx])
        labels.append(torch.ones(valid_idx.numel(), device=features.device, dtype=torch.uint8))
    if water_idx.numel():
        rows.append(features[water_idx])
        labels.append(torch.zeros(water_idx.numel(), device=features.device, dtype=torch.uint8))
    if rows:
        sampled = torch.cat(rows).detach().cpu().numpy().astype(np.float32)
        target = torch.cat(labels).detach().cpu().numpy().astype(np.uint8)
    else:
        sampled = np.empty((0, len(RELIABILITY_FEATURE_NAMES)), dtype=np.float32)
        target = np.empty((0,), dtype=np.uint8)
    atomic_npz(
        path,
        features=sampled,
        labels=target,
        feature_names=np.asarray(RELIABILITY_FEATURE_NAMES),
        schema_version=np.asarray(SCHEMA_VERSION, dtype=np.int32),
        low_v_threshold=np.asarray(args.low_v_threshold, dtype=np.float32),
    )
    return counts


def save_reliability_figure(args, batch, raw, vas, reliability, bounded_prepared) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    scene = str(batch["scene"][0])
    frame_id = str(batch["frame_id"][0])
    path = args.out_dir / "reliability_qualitative" / scene / f"{frame_id}.png"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    image = batch["image1"][0].detach().cpu().permute(1, 2, 0).numpy().clip(0, 255).astype(np.uint8)
    valid = bounded_prepared["masks"]["valid"][0, 0].detach().cpu().numpy()
    validity = vas["validity_prob"][0, 0].detach().cpu().numpy()
    false_invalid = valid & (validity < float(args.low_v_threshold))
    maps = [
        (image, "Left image", None, None),
        (valid, "Bounded GT valid", "gray", (0.0, 1.0)),
        (validity, "VAS validity", "viridis", (0.0, 1.0)),
        (false_invalid, "Low-V valid (false invalid)", "Reds", (0.0, 1.0)),
        (raw[0, 0].detach().cpu().numpy(), "Raw disparity", "turbo", None),
        (1.0 - reliability["cost_entropy"][0, 0].detach().cpu().numpy(), "1 - cost entropy", "viridis", (0.0, 1.0)),
        (reliability["cost_peak"][0, 0].detach().cpu().numpy(), "Cost peak", "viridis", (0.0, 1.0)),
        (reliability["cost_bimodality"][0, 0].detach().cpu().numpy(), "Cost bimodality", "magma", None),
        (reliability["feature_residual_l1"][0, 0].detach().cpu().numpy(), "Feature residual L1", "magma", None),
        (reliability["mono_stereo_gap"][0, 0].detach().cpu().numpy(), "Mono-stereo gap", "magma", None),
        (reliability["remp_abs"][0, 0].detach().cpu().numpy(), "REMP |residual|", "magma", None),
        (reliability["gru_channel_std"][0, 0].detach().cpu().numpy(), "GRU channel std", "magma", None),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(18, 11))
    for axis, (array, title, cmap, limits) in zip(axes.flat, maps):
        if cmap is None:
            axis.imshow(array)
        else:
            if limits is None:
                finite = array[np.isfinite(array)]
                vmax = max(float(np.percentile(finite, 99.0)), 1e-6) if finite.size else 1.0
                limits = (0.0, vmax)
            axis.imshow(array, cmap=cmap, vmin=limits[0], vmax=limits[1])
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    fig.suptitle(f"Diagnostic B: {scene}/{frame_id}")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def combine_rows(
    complete: Dict[str, Any],
    supplemental: Dict[str, SupplementalMetricAccumulator],
    conditional: Dict[str, ConditionalSurfaceAccumulator],
) -> List[Dict[str, Any]]:
    rows = []
    for method in complete:
        complete_metrics = complete[method].compute()
        supplemental_metrics = supplemental[method].compute()
        row = {"method": method}
        row.update({f"complete_{key}": value for key, value in complete_metrics.items()})
        row.update({f"complete_{key}": value for key, value in supplemental_metrics.items()})
        row.update(conditional[method].compute())
        rows.append(row)
    return rows


def build_msc_decision(args, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = {row["method"]: row for row in rows}
    raw = metrics["raw"]
    hard_name = f"hard_v_{threshold_token(args.low_v_threshold)}"
    hard = metrics[hard_name]
    candidates = [
        name
        for name in metrics
        if name.startswith(("sigmoid_", "bp_"))
    ]
    valid_limit = raw["complete_valid_EPE"] * (1.0 + args.surface_valid_rel)
    boundary_limit = raw["complete_boundary_valid_EPE"] * (
        1.0 + args.surface_boundary_rel
    )
    coverage_limit = raw["conditional_disp_valid_coverage"] - args.conditional_coverage_drop
    all_limit = hard["complete_all_EPE"] * (1.0 + args.global_hard_rel)
    water_limit = hard["complete_water_EPE"] * (1.0 + args.water_hard_rel)
    accepted = [
        name
        for name in candidates
        if metrics[name]["complete_valid_EPE"] <= valid_limit
        and metrics[name]["complete_boundary_valid_EPE"] <= boundary_limit
        and metrics[name]["conditional_disp_valid_coverage"] >= coverage_limit
        and metrics[name]["complete_all_EPE"] <= all_limit
        and metrics[name]["complete_water_EPE"] <= water_limit
    ]
    return {
        "hard_control": hard_name,
        "accepted_methods": accepted,
        "recommended_method": (
            min(accepted, key=lambda name: metrics[name]["complete_all_EPE"])
            if accepted
            else None
        ),
        "limits": {
            "complete_valid_EPE": valid_limit,
            "complete_boundary_valid_EPE": boundary_limit,
            "conditional_disp_valid_coverage": coverage_limit,
            "complete_all_EPE": all_limit,
            "complete_water_EPE": water_limit,
        },
    }


def capped_probe_samples(args):
    import numpy as np

    feature_parts = []
    label_parts = []
    group_parts = []
    for path in sorted((args.out_dir / "sample_cache").glob("*/*.npz")):
        with np.load(path) as payload:
            required = {
                "features", "labels", "feature_names", "schema_version",
                "low_v_threshold",
            }
            missing = sorted(required - set(payload.files))
            if missing:
                raise RuntimeError(f"sample cache missing {missing}: {path}")
            if tuple(payload["feature_names"].tolist()) != RELIABILITY_FEATURE_NAMES:
                raise RuntimeError(f"feature contract mismatch: {path}")
            if int(payload["schema_version"].item()) != SCHEMA_VERSION:
                raise RuntimeError(f"sample schema mismatch: {path}")
            if not math.isclose(
                float(payload["low_v_threshold"].item()),
                float(args.low_v_threshold),
                rel_tol=0.0,
                abs_tol=1e-6,
            ):
                raise RuntimeError(f"low-V threshold mismatch: {path}")
            x = np.asarray(payload["features"], dtype=np.float32)
            y = np.asarray(payload["labels"], dtype=np.uint8)
        if not len(y):
            continue
        feature_parts.append(x)
        label_parts.append(y)
        group_parts.append(np.full(len(y), path.parent.name, dtype=object))
    if not feature_parts:
        raise RuntimeError("no reliability samples found")
    X = np.concatenate(feature_parts)
    y = np.concatenate(label_parts)
    groups = np.concatenate(group_parts)
    rng = np.random.default_rng(args.seed + 9901)
    keep = []
    for label in (0, 1):
        indices = np.flatnonzero(y == label)
        if len(indices) > args.probe_max_per_class:
            indices = rng.choice(indices, size=args.probe_max_per_class, replace=False)
        keep.append(indices)
    selected = np.concatenate(keep)
    rng.shuffle(selected)
    return X[selected], y[selected], groups[selected]


def binary_metrics(y, score) -> Dict[str, float]:
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

    if len(np.unique(y)) < 2:
        return {
            "auc": float("nan"),
            "auprc": float("nan"),
            "low_v_surface_recall_at_water95": float("nan"),
            "low_v_surface_recall_at_water97": float("nan"),
        }
    fpr, tpr, _thresholds = roc_curve(y, score)

    def recall_at(water_recall: float) -> float:
        eligible = tpr[fpr <= 1.0 - water_recall + 1e-12]
        return float(eligible.max()) if len(eligible) else 0.0

    return {
        "auc": float(roc_auc_score(y, score)),
        "auprc": float(average_precision_score(y, score)),
        "low_v_surface_recall_at_water95": recall_at(0.95),
        "low_v_surface_recall_at_water97": recall_at(0.97),
    }


def incomplete_probe_payload(reason: str, samples: int = 0) -> Dict[str, Any]:
    return {
        "feature_names": list(RELIABILITY_FEATURE_NAMES),
        "feature_sets": {},
        "probe": [],
        "individual_cues": [],
        "per_scene": [],
        "decision": {
            "status": "DIAGNOSTIC_B_INCOMPLETE",
            "reason": str(reason),
            "samples": int(samples),
            "policy": "Fix the audit coverage or class balance before deciding MSC placement.",
        },
    }


def run_probe(args) -> Dict[str, Any]:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    try:
        X, y, groups = capped_probe_samples(args)
    except (RuntimeError, KeyError, ValueError) as error:
        payload = incomplete_probe_payload(str(error))
        tm.atomic_json_save(payload, args.out_dir / "msc_reliability_probe.json")
        return payload
    if len(np.unique(y)) < 2:
        payload = incomplete_probe_payload(
            "low-V sample cache does not contain both valid-surface and water pixels",
            samples=len(y),
        )
        tm.atomic_json_save(payload, args.out_dir / "msc_reliability_probe.json")
        return payload
    feature_index = {name: index for index, name in enumerate(RELIABILITY_FEATURE_NAMES)}
    stereo_names = ["raw_disp", *STEREO_RELIABILITY_FEATURE_NAMES]
    feature_sets = {
        "vas_only": ["validity", "boundary"],
        "stereo_only": stereo_names,
        "vas_plus_stereo": list(RELIABILITY_FEATURE_NAMES),
    }
    unique_groups = np.unique(groups)
    folds = min(int(args.probe_folds), len(unique_groups))
    if folds < 2:
        payload = incomplete_probe_payload(
            "Diagnostic B requires at least two sampled scenes", samples=len(y)
        )
        tm.atomic_json_save(payload, args.out_dir / "msc_reliability_probe.json")
        return payload
    splitter = GroupKFold(n_splits=folds)
    splits = list(splitter.split(X, y, groups))
    bad_train_folds = [
        index
        for index, (train_idx, _test_idx) in enumerate(splits)
        if len(np.unique(y[train_idx])) < 2
    ]
    if bad_train_folds:
        payload = incomplete_probe_payload(
            f"grouped folds with a single training class: {bad_train_folds}",
            samples=len(y),
        )
        tm.atomic_json_save(payload, args.out_dir / "msc_reliability_probe.json")
        return payload
    probe_rows = []
    oof_by_name = {}
    for set_name, names in feature_sets.items():
        columns = [feature_index[name] for name in names]
        oof = np.full(len(y), np.nan, dtype=np.float64)
        for train_idx, test_idx in splits:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=args.seed,
                ),
            )
            model.fit(X[train_idx][:, columns], y[train_idx])
            oof[test_idx] = model.predict_proba(X[test_idx][:, columns])[:, 1]
        if not np.isfinite(oof).all():
            raise RuntimeError(f"incomplete OOF predictions for {set_name}")
        metrics = binary_metrics(y, oof)
        probe_rows.append({"feature_set": set_name, **metrics, "features": "+".join(names)})
        oof_by_name[set_name] = oof

    cue_rows = []
    for index, name in enumerate(RELIABILITY_FEATURE_NAMES):
        raw_metrics = binary_metrics(y, X[:, index])
        inverse_metrics = binary_metrics(y, -X[:, index])
        if inverse_metrics["auc"] > raw_metrics["auc"]:
            cue_rows.append({"cue": name, "direction": "lower_is_valid", **inverse_metrics})
        else:
            cue_rows.append({"cue": name, "direction": "higher_is_valid", **raw_metrics})

    combined = next(row for row in probe_rows if row["feature_set"] == "vas_plus_stereo")
    baseline = next(row for row in probe_rows if row["feature_set"] == "vas_only")
    promising = (
        combined["auc"] >= 0.80
        and combined["low_v_surface_recall_at_water95"] >= 0.80
        and (
            combined["auc"] - baseline["auc"] >= 0.02
            or combined["low_v_surface_recall_at_water95"]
            - baseline["low_v_surface_recall_at_water95"] >= 0.05
        )
    )
    decision = {
        "status": (
            "STEREO_RELIABILITY_PROMISING" if promising
            else "STEREO_RELIABILITY_INSUFFICIENT"
        ),
        "vas_only": baseline,
        "vas_plus_stereo": combined,
        "auc_gain": combined["auc"] - baseline["auc"],
        "low_v_surface_recall_at_water95_gain": (
            combined["low_v_surface_recall_at_water95"]
            - baseline["low_v_surface_recall_at_water95"]
        ),
        "samples": int(len(y)),
        "valid_samples": int((y == 1).sum()),
        "water_samples": int((y == 0).sum()),
        "scenes": int(len(unique_groups)),
        "folds": int(folds),
        "policy": (
            "Proceed to a frozen-backbone reliability-conditioned post-REMP MSC head."
            if promising
            else "Do not train MSC-1; improve VAS false-invalid recall or retain dual output."
        ),
    }

    scene_rows = []
    combined_oof = oof_by_name["vas_plus_stereo"]
    for scene in unique_groups:
        mask = groups == scene
        metrics = binary_metrics(y[mask], combined_oof[mask])
        scene_rows.append({"scene": str(scene), "samples": int(mask.sum()), **metrics})
    atomic_csv(probe_rows, args.out_dir / "msc_reliability_probe.csv")
    atomic_csv(cue_rows, args.out_dir / "msc_reliability_cues.csv")
    atomic_csv(scene_rows, args.out_dir / "msc_reliability_per_scene.csv")
    payload = {
        "feature_names": list(RELIABILITY_FEATURE_NAMES),
        "feature_sets": feature_sets,
        "probe": probe_rows,
        "individual_cues": cue_rows,
        "per_scene": scene_rows,
        "decision": decision,
    }
    tm.atomic_json_save(payload, args.out_dir / "msc_reliability_probe.json")
    return payload


def serialize_progress(
    signature,
    next_position,
    complete,
    supplemental,
    conditional,
    scene_complete,
    scene_supplemental,
    scene_conditional,
    validity,
    low_v_counts,
    scene_low_v_counts,
):
    return {
        "signature": signature,
        "next_position": int(next_position),
        "complete_metrics": state_map(complete),
        "supplemental": state_map(supplemental),
        "conditional": state_map(conditional),
        "scene_complete": {scene: state_map(values) for scene, values in scene_complete.items()},
        "scene_supplemental": {scene: state_map(values) for scene, values in scene_supplemental.items()},
        "scene_conditional": {scene: state_map(values) for scene, values in scene_conditional.items()},
        "validity": state_map(validity),
        "low_v_counts": dict(low_v_counts),
        "scene_low_v_counts": {scene: dict(values) for scene, values in scene_low_v_counts.items()},
    }


def main() -> None:
    args = parse_args()
    args.out_dir = tm.resolve(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "probe-only":
        payload = run_probe(args)
        tm.log(json.dumps(payload["decision"], indent=2))
        return

    import torch
    from torch.utils.data import DataLoader, Subset

    from core.dataset.oceansim_uw import uw_collate_fn
    from core.uw.msc import prepare_regional_evaluation

    for field in ("dataset_root", "uw_ckpt", "pvis_ckpt", "vas_ckpt"):
        value = tm.resolve(getattr(args, field))
        setattr(args, field, value)
        if value is None or not value.exists():
            raise FileNotFoundError(f"{field}: {value}")
    if not 0.0 < args.low_v_threshold < 1.0:
        raise ValueError("low-v-threshold must lie in (0,1)")
    if args.max_disp <= args.min_disp:
        raise ValueError("max-disp must exceed min-disp")
    args.boundary_etas = sorted({float(value) for value in args.boundary_etas if value > 0.0})
    args.validity_thresholds = sorted({float(value) for value in args.validity_thresholds})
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
    indices = selected_indices(args, val_ds)
    items = [val_ds.items[index] for index in indices]
    signature = make_signature(args, items, indices)
    names = method_names(
        [args.low_v_threshold], [args.temperature], [0.0, *args.boundary_etas]
    )
    qualitative_set = qualitative_positions(items, args.qual_per_scene)

    complete = {name: new_regional(args.boundary_radius) for name in names}
    supplemental = {
        name: SupplementalMetricAccumulator(
            args.depth_far_m, args.depth_min_m, args.depth_bad_m
        )
        for name in names
    }
    conditional = {name: new_conditional(args) for name in names}
    scene_complete: Dict[str, Dict[str, Any]] = {}
    scene_supplemental: Dict[str, Dict[str, Any]] = {}
    scene_conditional: Dict[str, Dict[str, Any]] = {}
    validity = {str(value): new_validity(value) for value in args.validity_thresholds}
    low_v_counts: Dict[str, int] = defaultdict(int)
    scene_low_v_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    progress_path = args.out_dir / "msc_reliability_progress.json"
    start_position = 0
    if args.resume_audit and progress_path.exists():
        state = json.loads(progress_path.read_text(encoding="utf-8"))
        if state.get("signature") != signature:
            raise RuntimeError("reliability audit signature mismatch; use a new output directory")
        start_position = int(state.get("next_position", 0))
        complete = restore_regional(state["complete_metrics"], args.boundary_radius)
        supplemental = restore_supplemental(state["supplemental"], args)
        conditional = restore_conditional(state["conditional"], args)
        scene_complete = {
            scene: restore_regional(values, args.boundary_radius)
            for scene, values in state.get("scene_complete", {}).items()
        }
        scene_supplemental = {
            scene: restore_supplemental(values, args)
            for scene, values in state.get("scene_supplemental", {}).items()
        }
        scene_conditional = {
            scene: restore_conditional(values, args)
            for scene, values in state.get("scene_conditional", {}).items()
        }
        validity = {key: new_validity(float(key)) for key in state["validity"]}
        for key, accumulator in validity.items():
            accumulator.load_state_dict(state["validity"][key])
        low_v_counts.update({key: int(value) for key, value in state.get("low_v_counts", {}).items()})
        for scene, values in state.get("scene_low_v_counts", {}).items():
            scene_low_v_counts[scene].update({key: int(value) for key, value in values.items()})
        tm.log(f"resumed Diagnostic B at {start_position}/{len(indices)}")

    loader = DataLoader(
        Subset(val_ds, indices[start_position:]),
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
        raw, vas, reliability = forward_with_reliability(model, batch, args)
        bounded = prepare_regional_evaluation(
            batch["disp_gt"],
            batch["valid_gt"],
            batch["valid_disp"],
            boundary_radius=args.boundary_radius,
            min_disp=args.min_disp,
            max_disp=args.max_disp,
        )
        regions = {
            "water": bounded["masks"]["water"],
        }
        scene = str(batch["scene"][0])
        if scene not in scene_complete:
            scene_complete[scene] = {name: new_regional(args.boundary_radius) for name in names}
            scene_supplemental[scene] = {
                name: SupplementalMetricAccumulator(args.depth_far_m, args.depth_min_m, args.depth_bad_m)
                for name in names
            }
            scene_conditional[scene] = {name: new_conditional(args) for name in names}

        for name, prediction in candidate_predictions(
            raw,
            vas["validity_prob"],
            vas["validity_boundary"],
            regions,
            [args.low_v_threshold],
            [args.temperature],
            [0.0, *args.boundary_etas],
        ):
            complete[name].update(
                prediction, batch["disp_gt"], batch["valid_gt"], batch["valid_disp"], bounded
            )
            scene_complete[scene][name].update(
                prediction, batch["disp_gt"], batch["valid_gt"], batch["valid_disp"], bounded
            )
            supplemental[name].update(prediction, raw, batch, bounded)
            scene_supplemental[scene][name].update(prediction, raw, batch, bounded)
            conditional[name].update(prediction, batch, bounded)
            scene_conditional[scene][name].update(prediction, batch, bounded)
        for accumulator in validity.values():
            accumulator.update(vas["validity_prob"], batch["valid_gt"])

        counts = save_reliability_samples(args, batch, raw, vas, reliability, bounded)
        for key, value in counts.items():
            low_v_counts[key] += value
            scene_low_v_counts[scene][key] += value
        guidance_cache(args, batch, raw, vas, reliability)
        if position in qualitative_set:
            save_reliability_figure(args, batch, raw, vas, reliability, bounded)

        completed = position + 1
        now = time.time()
        if completed == 1 or completed == len(indices) or completed % args.save_interval == 0:
            tm.atomic_json_save(
                serialize_progress(
                    signature,
                    completed,
                    complete,
                    supplemental,
                    conditional,
                    scene_complete,
                    scene_supplemental,
                    scene_conditional,
                    validity,
                    low_v_counts,
                    scene_low_v_counts,
                ),
                progress_path,
            )
        if completed == 1 or completed == len(indices) or now - last_log >= args.progress_interval:
            raw_metrics = complete["raw"].compute()
            low_valid_rate = low_v_counts["false_invalid_valid"] / max(low_v_counts["surface_total"], 1)
            tm.log(
                f"Diagnostic-B {completed}/{len(indices)} scene={scene} "
                f"raw(all/valid/water)={raw_metrics['all_EPE']:.3f}/"
                f"{raw_metrics['valid_EPE']:.3f}/{raw_metrics['water_EPE']:.3f} "
                f"false-invalid={low_valid_rate*100:.2f}% "
                f"eta={(len(indices)-completed)/max((completed-start_position)/max(now-started,1e-6),1e-6)/60:.1f}m"
            )
            last_log = now

    global_rows = combine_rows(complete, supplemental, conditional)
    per_scene_rows = []
    for scene in sorted(scene_complete):
        per_scene_rows.extend(
            {"scene": scene, **row}
            for row in combine_rows(
                scene_complete[scene],
                scene_supplemental[scene],
                scene_conditional[scene],
            )
        )
    validity_rows = [
        {"threshold": float(key), **accumulator.compute()}
        for key, accumulator in sorted(validity.items(), key=lambda item: float(item[0]))
    ]
    count_rows = [
        {"scene": "ALL", **dict(low_v_counts)},
        *(
            {"scene": scene, **dict(values)}
            for scene, values in sorted(scene_low_v_counts.items())
        ),
    ]
    msc_decision = build_msc_decision(args, global_rows)
    atomic_csv(global_rows, args.out_dir / "msc_reliability_global.csv")
    atomic_csv(per_scene_rows, args.out_dir / "msc_reliability_metrics_per_scene.csv")
    atomic_csv(validity_rows, args.out_dir / "msc_reliability_validity.csv")
    atomic_csv(count_rows, args.out_dir / "msc_reliability_low_v_counts.csv")
    probe_payload = run_probe(args)
    payload = {
        "signature": signature,
        "global": {row["method"]: {key: value for key, value in row.items() if key != "method"} for row in global_rows},
        "per_scene": per_scene_rows,
        "validity": validity_rows,
        "low_v_counts": count_rows,
        "msc_decision": msc_decision,
        "reliability_decision": probe_payload["decision"],
    }
    tm.atomic_json_save(payload, args.out_dir / "msc_reliability_metrics.json")
    complete_state = serialize_progress(
        signature,
        len(indices),
        complete,
        supplemental,
        conditional,
        scene_complete,
        scene_supplemental,
        scene_conditional,
        validity,
        low_v_counts,
        scene_low_v_counts,
    )
    complete_state["complete"] = True
    tm.atomic_json_save(complete_state, progress_path)
    tm.log(
        f"Diagnostic B complete: MSC={msc_decision['recommended_method']} "
        f"reliability={probe_payload['decision']['status']}"
    )


if __name__ == "__main__":
    main()
