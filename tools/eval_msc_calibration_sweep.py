"""Resumable comparison of hard, soft, and boundary-protected MSC gates.

The frozen Full-BCA UnderwaterStereo and VAS-1 head are evaluated once per frame.  Each
candidate maps VAS validity to a continuous retention weight

    g(V; tau, T)      = sigmoid((logit(V) - logit(tau)) / T)
    q_w(V; tau, T)    = 1 - g(V; tau, T)
    g_bp(V, B; eta)   = 1 - q_w(V; tau, T) * (1 - B) ** eta
    d_out             = d_raw * g_bp

where ``tau`` controls the decision point, ``T`` controls sharpness, and
``eta`` protects predicted validity boundaries from excessive suppression.
Hard VAS gates are retained only as diagnostic controls.  The audit reports
pixel-weighted disparity and depth metrics globally, on valid surfaces, on
water, and in boundary bands.  It also saves deterministic per-scene
qualitative panels.  No network parameter is trained or modified.
"""

from __future__ import annotations

import argparse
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
from tools.eval_msc_audit import (  # noqa: E402
    MacroRegionalAccumulator,
    atomic_csv,
    metric_rows,
    new_validity,
    threshold_token,
    validation_split_fingerprint,
)


SCHEMA_VERSION = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit hard, calibrated-soft, and boundary-protected MSC without training."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--uw-ckpt", type=Path, default=tm.DEFAULT_UW_CKPT)
    parser.add_argument("--pvis-ckpt", type=Path, default=tm.DEFAULT_PVIS_CKPT)
    parser.add_argument("--vas-ckpt", type=Path, default=tm.DEFAULT_VAS_CKPT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--taus", type=float, nargs="+", default=[0.4, 0.5, 0.6, 0.7])
    parser.add_argument(
        "--temperatures", type=float, nargs="+", default=[0.1, 0.2, 0.35, 0.5, 1.0]
    )
    parser.add_argument("--etas", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0, 8.0])
    parser.add_argument(
        "--validity-thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.6, 0.7, 0.9]
    )
    parser.add_argument("--boundary-radius", type=int, default=3)
    parser.add_argument("--surface-valid-rel", type=float, default=0.01)
    parser.add_argument("--surface-boundary-rel", type=float, default=0.10)
    parser.add_argument("--global-hard-rel", type=float, default=0.005)
    parser.add_argument("--water-hard-rel", type=float, default=0.10)
    parser.add_argument("--sample-frames", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--progress-interval", type=float, default=30.0)
    parser.add_argument("--qual-per-scene", type=int, default=2)
    parser.add_argument("--depth-far-m", type=float, default=50.0)
    parser.add_argument("--depth-min-m", type=float, default=0.05)
    parser.add_argument("--depth-bad-m", type=float, default=0.3)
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


def calibration_name(tau: float, temperature: float) -> str:
    return f"sigmoid_tau{threshold_token(tau)}_temp{threshold_token(temperature)}"


def boundary_protected_name(tau: float, temperature: float, eta: float) -> str:
    return (
        f"bp_tau{threshold_token(tau)}_temp{threshold_token(temperature)}_"
        f"eta{threshold_token(eta)}"
    )


def hard_boundary_protected_name(tau: float, temperature: float, eta: float) -> str:
    return (
        f"hard_bp_tau{threshold_token(tau)}_temp{threshold_token(temperature)}_"
        f"eta{threshold_token(eta)}"
    )


def calibrated_gate(validity, tau: float, temperature: float, eps: float = 1e-6):
    """Return a continuous, endpoint-preserving calibrated retention gate."""
    import torch

    if not 0.0 < float(tau) < 1.0:
        raise ValueError("tau must lie strictly between zero and one")
    if float(temperature) <= 0.0:
        raise ValueError("temperature must be positive")
    probability = torch.nan_to_num(
        validity.float(), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    clipped = probability.clamp(float(eps), 1.0 - float(eps))
    threshold = torch.as_tensor(
        float(tau), device=probability.device, dtype=probability.dtype
    ).clamp(float(eps), 1.0 - float(eps))
    gate = torch.sigmoid(
        (torch.logit(clipped) - torch.logit(threshold)) / float(temperature)
    )
    gate = torch.where(probability <= 0.0, torch.zeros_like(gate), gate)
    gate = torch.where(probability >= 1.0, torch.ones_like(gate), gate)
    return gate


def boundary_protected_gate(
    validity,
    boundary,
    tau: float,
    temperature: float,
    eta: float,
):
    """Calibrated retention with continuous protection near VAS boundaries."""
    import torch

    if float(eta) < 0.0:
        raise ValueError("eta must be non-negative")
    base = calibrated_gate(validity, tau, temperature)
    boundary_prob = torch.nan_to_num(
        boundary.float(), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    if float(eta) == 0.0:
        return base
    water_suppression = (1.0 - base) * (1.0 - boundary_prob).pow(float(eta))
    return (1.0 - water_suppression).clamp(0.0, 1.0)


def method_names(
    taus: Sequence[float], temperatures: Sequence[float], etas: Sequence[float]
) -> List[str]:
    names = ["raw", "soft_v"]
    names.extend(f"hard_v_{threshold_token(tau)}" for tau in taus)
    names.extend(
        calibration_name(tau, temperature)
        for tau in taus
        for temperature in temperatures
    )
    names.extend(
        boundary_protected_name(tau, temperature, eta)
        for tau in taus
        for temperature in temperatures
        for eta in etas
        if eta > 0.0
    )
    names.extend(
        hard_boundary_protected_name(tau, temperature, eta)
        for tau in taus
        for temperature in temperatures
        for eta in etas
        if eta > 0.0
    )
    names.append("gt_validity_output_oracle")
    if len(names) != len(set(names)):
        raise ValueError("tau/temperature formatting produced duplicate method names")
    return names


def candidate_predictions(raw, validity, boundary, regions, taus, temperatures, etas):
    import torch

    clean_raw = torch.nan_to_num(
        raw.float(), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min(0.0)
    probability = torch.nan_to_num(
        validity.float(), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    yield "raw", clean_raw
    yield "soft_v", clean_raw * probability
    for tau in taus:
        yield f"hard_v_{threshold_token(tau)}", torch.where(
            probability >= float(tau), clean_raw, torch.zeros_like(clean_raw)
        )
    for tau in taus:
        for temperature in temperatures:
            gate = calibrated_gate(probability, tau, temperature)
            yield calibration_name(tau, temperature), clean_raw * gate
            for eta in etas:
                if eta <= 0.0:
                    continue
                protected = boundary_protected_gate(
                    probability, boundary, tau, temperature, eta
                )
                yield (
                    boundary_protected_name(tau, temperature, eta),
                    clean_raw * protected,
                )
                yield (
                    hard_boundary_protected_name(tau, temperature, eta),
                    torch.where(
                        protected >= 0.5,
                        clean_raw,
                        torch.zeros_like(clean_raw),
                    ),
                )
    yield "gt_validity_output_oracle", torch.where(
        regions["water"].to(clean_raw.device), torch.zeros_like(clean_raw), clean_raw
    )


class SupplementalMetricAccumulator:
    """RMSE, depth, and gate-retention statistics for the MSC comparison."""

    DEPTH_REGIONS = (
        "all",
        "valid",
        "water",
        "boundary",
        "boundary_valid",
        "boundary_water",
    )

    def __init__(self, depth_far_m: float, depth_min_m: float, depth_bad_m: float) -> None:
        self.depth_far_m = float(depth_far_m)
        self.depth_min_m = float(depth_min_m)
        self.depth_bad_m = float(depth_bad_m)
        self.totals: Dict[str, float] = defaultdict(float)
        self.frames = 0

    def update(self, prediction, raw, batch, prepared) -> None:
        import torch

        pred_input = prediction.detach().float()
        finite_prediction = torch.isfinite(pred_input) & (pred_input >= 0.0)
        pred = torch.nan_to_num(
            pred_input, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        raw_clean = torch.nan_to_num(
            raw.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        target = prepared["target"].to(pred.device, dtype=pred.dtype)
        error = pred - target

        for name, mask in prepared["masks"].items():
            mask = mask.to(pred.device)
            count = int(prepared["mask_counts"][name])
            if count == 0:
                continue
            self.totals[f"disp_{name}_sq_error"] += float(
                error[mask].square().sum().item()
            )
            self.totals[f"disp_{name}_coverage"] += float(
                finite_prediction[mask].sum().item()
            )
            self.totals[f"disp_{name}_pixels"] += count

            ratio_mask = mask & (raw_clean > 1e-3)
            ratio_count = int(ratio_mask.sum().item())
            if ratio_count:
                retention = (pred[ratio_mask] / raw_clean[ratio_mask].clamp_min(1e-3)).clamp(0.0, 1.0)
                self.totals[f"retention_{name}_sum"] += float(retention.sum().item())
                self.totals[f"retention_{name}_suppressed"] += float(
                    (retention < 0.5).sum().item()
                )
                self.totals[f"retention_{name}_pixels"] += ratio_count

        fx = batch["K_left"][:, 0, 0].to(pred.device, dtype=pred.dtype).view(-1, 1, 1, 1)
        baseline = batch["baseline_m"].to(pred.device, dtype=pred.dtype).view(-1, 1, 1, 1)
        fb = fx * baseline
        depth_pred_raw = fb / pred.clamp_min(1e-6)
        depth_pred_ok = (
            (pred > 1e-3)
            & torch.isfinite(depth_pred_raw)
            & (depth_pred_raw >= self.depth_min_m)
            & (depth_pred_raw < self.depth_far_m)
        )
        depth_pred = torch.where(
            depth_pred_ok,
            depth_pred_raw,
            torch.full_like(depth_pred_raw, self.depth_far_m),
        )
        depth_gt = batch["depth_gt"].to(pred.device, dtype=pred.dtype)
        valid_depth = (
            prepared["masks"]["valid"].to(pred.device)
            & torch.isfinite(depth_gt)
            & (depth_gt >= self.depth_min_m)
            & (depth_gt < self.depth_far_m)
        )
        water = prepared["masks"]["water"].to(pred.device)
        depth_target = torch.where(
            valid_depth,
            depth_gt,
            torch.full_like(depth_gt, self.depth_far_m),
        )
        depth_masks = {
            "all": valid_depth | water,
            "valid": valid_depth,
            "water": water,
            "boundary": (
                prepared["masks"]["boundary_valid"].to(pred.device) & valid_depth
            ) | prepared["masks"]["boundary_water"].to(pred.device),
            "boundary_valid": (
                prepared["masks"]["boundary_valid"].to(pred.device) & valid_depth
            ),
            "boundary_water": prepared["masks"]["boundary_water"].to(pred.device),
        }
        depth_error = depth_pred - depth_target
        depth_abs = depth_error.abs()
        depth_ratio = torch.maximum(
            depth_pred / depth_target.clamp_min(1e-6),
            depth_target / depth_pred.clamp_min(1e-6),
        )
        for name, mask in depth_masks.items():
            count = int(mask.sum().item())
            if count == 0:
                continue
            self.totals[f"depth_{name}_abs_error"] += float(depth_abs[mask].sum().item())
            self.totals[f"depth_{name}_sq_error"] += float(depth_error[mask].square().sum().item())
            self.totals[f"depth_{name}_signed_error"] += float(depth_error[mask].sum().item())
            self.totals[f"depth_{name}_bad_count"] += float(
                (depth_abs[mask] > self.depth_bad_m).sum().item()
            )
            self.totals[f"depth_{name}_coverage_count"] += float(
                depth_pred_ok[mask].sum().item()
            )
            for index, threshold in enumerate((1.25, 1.25**2, 1.25**3), start=1):
                self.totals[f"depth_{name}_delta{index}_count"] += float(
                    (depth_ratio[mask] < threshold).sum().item()
                )
            self.totals[f"depth_{name}_pixels"] += count
        self.frames += int(pred.shape[0])

    def compute(self) -> Dict[str, float]:
        from core.uw.msc import RegionalDisparityAccumulator

        result: Dict[str, float] = {}
        for name in RegionalDisparityAccumulator.REGION_NAMES:
            pixels = int(self.totals[f"disp_{name}_pixels"])
            result[f"{name}_RMSE"] = math.sqrt(
                self.totals[f"disp_{name}_sq_error"] / max(pixels, 1)
            )
            result[f"{name}_coverage"] = (
                self.totals[f"disp_{name}_coverage"] / max(pixels, 1)
            )
            retention_pixels = int(self.totals[f"retention_{name}_pixels"])
            result[f"{name}_retention"] = (
                self.totals[f"retention_{name}_sum"] / max(retention_pixels, 1)
            )
            result[f"{name}_suppressed_frac"] = (
                self.totals[f"retention_{name}_suppressed"] / max(retention_pixels, 1)
            )
        for name in self.DEPTH_REGIONS:
            pixels = int(self.totals[f"depth_{name}_pixels"])
            result[f"depth_{name}_pixels"] = pixels
            result[f"depth_{name}_EPE_m"] = (
                self.totals[f"depth_{name}_abs_error"] / max(pixels, 1)
            )
            result[f"depth_{name}_RMSE_m"] = math.sqrt(
                self.totals[f"depth_{name}_sq_error"] / max(pixels, 1)
            )
            result[f"depth_{name}_bad03m"] = (
                self.totals[f"depth_{name}_bad_count"] / max(pixels, 1)
            )
            result[f"depth_{name}_coverage"] = (
                self.totals[f"depth_{name}_coverage_count"] / max(pixels, 1)
            )
            result[f"depth_{name}_mean_signed_m"] = (
                self.totals[f"depth_{name}_signed_error"] / max(pixels, 1)
            )
            for index in range(1, 4):
                result[f"depth_{name}_delta{index}"] = (
                    self.totals[f"depth_{name}_delta{index}_count"] / max(pixels, 1)
                )
        return result

    def state_dict(self) -> Dict[str, Any]:
        return {
            "depth_far_m": self.depth_far_m,
            "depth_min_m": self.depth_min_m,
            "depth_bad_m": self.depth_bad_m,
            "totals": dict(self.totals),
            "frames": int(self.frames),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        expected = (self.depth_far_m, self.depth_min_m, self.depth_bad_m)
        actual = (
            float(state["depth_far_m"]),
            float(state["depth_min_m"]),
            float(state["depth_bad_m"]),
        )
        if actual != expected:
            raise ValueError("supplemental metric configuration mismatch")
        self.totals = defaultdict(
            float,
            {str(key): float(value) for key, value in state.get("totals", {}).items()},
        )
        self.frames = int(state.get("frames", 0))


def new_regional(radius: int):
    from core.uw.msc import RegionalDisparityAccumulator

    return RegionalDisparityAccumulator(boundary_radius=radius)


def new_supplemental(args) -> SupplementalMetricAccumulator:
    return SupplementalMetricAccumulator(
        depth_far_m=args.depth_far_m,
        depth_min_m=args.depth_min_m,
        depth_bad_m=args.depth_bad_m,
    )


def restore_supplemental(
    state: Dict[str, Any], args
) -> Dict[str, SupplementalMetricAccumulator]:
    restored = {}
    for name, value in state.items():
        accumulator = new_supplemental(args)
        accumulator.load_state_dict(value)
        restored[name] = accumulator
    return restored


def merge_supplemental_rows(
    rows: List[Dict[str, Any]],
    supplemental: Dict[str, SupplementalMetricAccumulator],
) -> List[Dict[str, Any]]:
    merged = []
    for row in rows:
        name = row["method"]
        combined = {**row, **supplemental[name].compute()}
        for key, value in list(combined.items()):
            if key.endswith("_bias"):
                combined[key[: -len("_bias")] + "_mean_signed"] = value
        merged.append(combined)
    return merged


def accumulator_state(values: Dict[str, Any]) -> Dict[str, Any]:
    return {name: accumulator.state_dict() for name, accumulator in values.items()}


def restore_regional(state: Dict[str, Any], radius: int) -> Dict[str, Any]:
    restored = {}
    for name, value in state.items():
        accumulator = new_regional(radius)
        accumulator.load_state_dict(value)
        restored[name] = accumulator
    return restored


def restore_macro(state: Dict[str, Any]) -> Dict[str, MacroRegionalAccumulator]:
    restored = {}
    for name, value in state.items():
        accumulator = MacroRegionalAccumulator()
        accumulator.load_state_dict(value)
        restored[name] = accumulator
    return restored


def make_signature(args, items, selected_indices: Sequence[int]) -> Dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "uw": fingerprint(args.uw_ckpt),
        "pvis": fingerprint(args.pvis_ckpt),
        "vas": fingerprint(args.vas_ckpt),
        "validation_split": validation_split_fingerprint(items),
        "selected_indices": list(int(value) for value in selected_indices),
        "taus": list(args.taus),
        "temperatures": list(args.temperatures),
        "etas": list(args.etas),
        "validity_thresholds": list(args.validity_thresholds),
        "iters": int(args.iters),
        "boundary_radius": int(args.boundary_radius),
        "qual_per_scene": int(args.qual_per_scene),
        "depth_far_m": float(args.depth_far_m),
        "depth_min_m": float(args.depth_min_m),
        "depth_bad_m": float(args.depth_bad_m),
        "acceptance": {
            "surface_valid_rel": float(args.surface_valid_rel),
            "surface_boundary_rel": float(args.surface_boundary_rel),
            "global_hard_rel": float(args.global_hard_rel),
            "water_hard_rel": float(args.water_hard_rel),
        },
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
    scenes,
    supplemental_global,
    supplemental_scenes,
    validity_metrics,
):
    return {
        "signature": signature,
        "next_position": int(next_position),
        "global": accumulator_state(global_metrics),
        "macro": {name: value.state_dict() for name, value in macro_metrics.items()},
        "scenes": {scene: accumulator_state(values) for scene, values in scenes.items()},
        "supplemental_global": accumulator_state(supplemental_global),
        "supplemental_scenes": {
            scene: accumulator_state(values)
            for scene, values in supplemental_scenes.items()
        },
        "validity": accumulator_state(validity_metrics),
    }


def pareto_methods(pixel: Dict[str, Dict[str, float]], candidates: Sequence[str]) -> List[str]:
    objectives = ("all_EPE", "valid_EPE", "water_EPE", "boundary_valid_EPE")
    frontier = []
    for candidate in candidates:
        values = pixel[candidate]
        dominated = False
        for other in candidates:
            if other == candidate:
                continue
            other_values = pixel[other]
            no_worse = all(other_values[key] <= values[key] for key in objectives)
            strictly_better = any(other_values[key] < values[key] for key in objectives)
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return frontier


def build_decision(args, pixel: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    sigmoid = [name for name in pixel if name.startswith("sigmoid_")]
    protected = [name for name in pixel if name.startswith("bp_")]
    continuous = sigmoid + protected
    hard = [name for name in pixel if name.startswith("hard_v_")]
    best = min(continuous, key=lambda name: pixel[name]["all_EPE"])
    best_sigmoid = min(sigmoid, key=lambda name: pixel[name]["all_EPE"])
    best_protected = (
        min(protected, key=lambda name: pixel[name]["all_EPE"])
        if protected
        else None
    )
    best_hard = min(hard, key=lambda name: pixel[name]["all_EPE"])
    raw = pixel["raw"]
    valid_limit = raw["valid_EPE"] * (1.0 + float(args.surface_valid_rel))
    boundary_limit = raw["boundary_valid_EPE"] * (
        1.0 + float(args.surface_boundary_rel)
    )
    safe = [
        name
        for name in continuous
        if pixel[name]["valid_EPE"] <= valid_limit
        and pixel[name]["boundary_valid_EPE"] <= boundary_limit
    ]
    best_safe = min(safe, key=lambda name: pixel[name]["all_EPE"]) if safe else None
    global_hard_limit = pixel[best_hard]["all_EPE"] * (
        1.0 + float(args.global_hard_rel)
    )
    water_hard_limit = pixel[best_hard]["water_EPE"] * (
        1.0 + float(args.water_hard_rel)
    )
    accepted = [
        name
        for name in safe
        if pixel[name]["all_EPE"] <= global_hard_limit
        and pixel[name]["water_EPE"] <= water_hard_limit
    ]
    recommended = (
        min(accepted, key=lambda name: pixel[name]["all_EPE"])
        if accepted
        else None
    )
    oracle = pixel["gt_validity_output_oracle"]
    return {
        "best_calibrated_method": best,
        "best_sigmoid_method": best_sigmoid,
        "best_boundary_protected_method": best_protected,
        "best_hard_control": best_hard,
        "best_surface_safe_method": best_safe,
        "surface_safe_candidate_count": len(safe),
        "recommended_soft_method": recommended,
        "accepted_soft_methods": accepted,
        "accepted_soft_method_count": len(accepted),
        "surface_valid_EPE_limit": valid_limit,
        "surface_boundary_valid_EPE_limit": boundary_limit,
        "global_EPE_limit_vs_hard": global_hard_limit,
        "water_EPE_limit_vs_hard": water_hard_limit,
        "pareto_methods": pareto_methods(pixel, continuous),
        "best_calibrated_all_EPE": pixel[best]["all_EPE"],
        "best_hard_all_EPE": pixel[best_hard]["all_EPE"],
        "best_calibrated_gap_to_hard": (
            pixel[best]["all_EPE"] - pixel[best_hard]["all_EPE"]
        ),
        "best_calibrated_relative_gap_to_hard": (
            pixel[best]["all_EPE"] / max(pixel[best_hard]["all_EPE"], 1e-12) - 1.0
        ),
        "best_calibrated_gap_to_output_oracle": (
            pixel[best]["all_EPE"] - oracle["all_EPE"]
        ),
        "note": (
            "Choose tau, temperature, and eta on validation data only, then freeze "
            "them before reporting held-out test performance. Hard gates are controls."
        ),
    }


def selected_validation_indices(args, val_ds) -> List[int]:
    if args.sample_frames is not None and args.max_frames is not None:
        raise ValueError("--sample-frames and --max-frames are mutually exclusive")
    if args.sample_frames is not None:
        return tm.stratified_monitor_indices(
            val_ds.items, int(args.sample_frames), int(args.seed) + 4409
        )
    count = len(val_ds)
    if args.max_frames is not None:
        count = min(count, int(args.max_frames))
    return list(range(count))


def qualitative_positions(items: Sequence[Any], per_scene: int) -> set[int]:
    """Choose a deterministic, evenly spaced set of frames in every scene."""
    if per_scene <= 0:
        return set()
    by_scene: Dict[str, List[int]] = defaultdict(list)
    for position, item in enumerate(items):
        scene = str(item.scene if hasattr(item, "scene") else item["scene"])
        by_scene[scene].append(position)
    chosen: set[int] = set()
    for positions in by_scene.values():
        if len(positions) <= per_scene:
            chosen.update(positions)
            continue
        for slot in range(per_scene):
            index = round(slot * (len(positions) - 1) / max(per_scene - 1, 1))
            chosen.add(positions[index])
    return chosen


def save_qualitative_cache(args, batch, raw, result, regions) -> None:
    import numpy as np

    scene = str(batch["scene"][0])
    frame_id = str(batch["frame_id"][0])
    path = args.out_dir / "qualitative_cache" / scene / f"{frame_id}.npz"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    image = (
        batch["image1"][0]
        .detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
        .clip(0, 255)
        .astype(np.uint8)
    )
    payload = {
        "image": image,
        "target": regions["target"][0, 0].detach().cpu().numpy().astype(np.float16),
        "raw": raw[0, 0].detach().cpu().numpy().astype(np.float16),
        "validity": result["validity_prob"][0, 0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float16),
        "boundary": result["validity_boundary"][0, 0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float16),
        "semantic_valid": regions["semantic_valid"][0, 0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.uint8),
    }
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(temporary, path)


def numpy_prediction(name: str, payload, parameters: Dict[str, Dict[str, float]]):
    import numpy as np

    raw = np.nan_to_num(payload["raw"].astype(np.float32), nan=0.0).clip(0.0)
    validity = np.nan_to_num(payload["validity"].astype(np.float32), nan=0.0).clip(0.0, 1.0)
    boundary = np.nan_to_num(payload["boundary"].astype(np.float32), nan=0.0).clip(0.0, 1.0)
    if name == "raw":
        return raw
    if name == "soft_v":
        return raw * validity
    if name == "gt_validity_output_oracle":
        return raw * payload["semantic_valid"].astype(np.float32)
    config = parameters[name]
    if config["kind"] == "hard":
        gate = validity >= config["tau"]
    else:
        eps = 1e-6
        clipped = np.clip(validity, eps, 1.0 - eps)
        logit_v = np.log(clipped / (1.0 - clipped))
        tau = np.clip(config["tau"], eps, 1.0 - eps)
        logit_tau = math.log(tau / (1.0 - tau))
        z = np.clip((logit_v - logit_tau) / config["temperature"], -60.0, 60.0)
        base = 1.0 / (1.0 + np.exp(-z))
        base = np.where(validity <= 0.0, 0.0, base)
        base = np.where(validity >= 1.0, 1.0, base)
        if config["kind"] in {"protected", "hard_protected"}:
            gate = 1.0 - (1.0 - base) * np.power(1.0 - boundary, config["eta"])
            if config["kind"] == "hard_protected":
                gate = gate >= 0.5
        else:
            gate = base
    return raw * np.asarray(gate, dtype=np.float32)


def render_qualitative(args, decision, parameters: Dict[str, Dict[str, float]]) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cache_root = args.out_dir / "qualitative_cache"
    if not cache_root.exists():
        return 0
    best_protected = decision.get("best_boundary_protected_method")
    best_surface_safe = (
        decision.get("recommended_soft_method")
        or decision.get("best_surface_safe_method")
    )
    comparison_names = [
        "raw",
        "soft_v",
        decision["best_hard_control"],
        decision["best_sigmoid_method"],
        best_protected or decision["best_calibrated_method"],
        best_surface_safe or decision["best_calibrated_method"],
        "gt_validity_output_oracle",
    ]
    rendered = 0
    for cache_path in sorted(cache_root.glob("*/*.npz")):
        with np.load(cache_path) as cached:
            payload = {key: np.array(cached[key]) for key in cached.files}
        predictions = {
            name: numpy_prediction(name, payload, parameters)
            for name in dict.fromkeys(comparison_names)
        }
        target = payload["target"].astype(np.float32)
        raw = predictions["raw"]
        protected_name = best_protected or decision["best_calibrated_method"]
        surface_safe_name = best_surface_safe or decision["best_calibrated_method"]
        surface_safe_title = (
            f"accepted surface-safe: {surface_safe_name}"
            if best_surface_safe
            else f"NO surface-safe candidate; fallback: {surface_safe_name}"
        )
        protected = predictions[protected_name]
        vmax = max(
            float(np.percentile(np.concatenate([target.ravel(), raw.ravel()]), 99.0)),
            1.0,
        )
        error_vmax = max(float(np.percentile(np.abs(raw - target), 95.0)), 1.0)
        panels = [
            (payload["image"], "Left image", None, None),
            (target, "Full-image target (water=invalid 0)", "turbo", (0.0, vmax)),
            (payload["validity"], "VAS validity V", "viridis", (0.0, 1.0)),
            (payload["boundary"], "VAS boundary B", "magma", (0.0, 1.0)),
            (predictions["raw"], "Raw post-REMP", "turbo", (0.0, vmax)),
            (predictions["soft_v"], "Linear soft: raw x V", "turbo", (0.0, vmax)),
            (
                predictions[decision["best_hard_control"]],
                decision["best_hard_control"],
                "turbo",
                (0.0, vmax),
            ),
            (
                predictions[decision["best_sigmoid_method"]],
                decision["best_sigmoid_method"],
                "turbo",
                (0.0, vmax),
            ),
            (protected, protected_name, "turbo", (0.0, vmax)),
            (
                predictions[surface_safe_name],
                surface_safe_title,
                "turbo",
                (0.0, vmax),
            ),
            (
                predictions["gt_validity_output_oracle"],
                "GT-validity output oracle",
                "turbo",
                (0.0, vmax),
            ),
            (
                np.abs(protected - target),
                "Boundary-protected absolute error",
                "inferno",
                (0.0, error_vmax),
            ),
        ]
        fig, axes = plt.subplots(3, 4, figsize=(18, 11))
        for axis, (array, title, cmap, limits) in zip(axes.flat, panels):
            if cmap is None:
                axis.imshow(array)
            else:
                axis.imshow(array, cmap=cmap, vmin=limits[0], vmax=limits[1])
            axis.set_title(title, fontsize=9)
            axis.axis("off")
        fig.suptitle(f"{cache_path.parent.name} / {cache_path.stem}", fontsize=13)
        fig.tight_layout()
        output = args.out_dir / "qualitative" / cache_path.parent.name / f"{cache_path.stem}_comparison.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")
        plt.close(fig)
        rendered += 1
    return rendered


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
    args.taus = sorted({float(value) for value in args.taus})
    args.temperatures = sorted({float(value) for value in args.temperatures})
    args.etas = sorted({float(value) for value in args.etas})
    args.validity_thresholds = sorted(
        {float(value) for value in args.validity_thresholds}
    )
    if any(not 0.0 < value < 1.0 for value in args.taus):
        raise ValueError("all taus must lie strictly between zero and one")
    if any(value <= 0.0 for value in args.temperatures):
        raise ValueError("all temperatures must be positive")
    if any(value < 0.0 for value in args.etas):
        raise ValueError("all etas must be non-negative")
    if any(not 0.0 < value < 1.0 for value in args.validity_thresholds):
        raise ValueError("all validity thresholds must lie strictly between zero and one")
    if args.qual_per_scene < 0:
        raise ValueError("qual-per-scene must be non-negative")
    if not 0.0 < args.depth_min_m < args.depth_far_m:
        raise ValueError("depth limits must satisfy 0 < depth-min-m < depth-far-m")
    if args.depth_bad_m <= 0.0:
        raise ValueError("depth-bad-m must be positive")
    if any(
        value < 0.0
        for value in (
            args.surface_valid_rel,
            args.surface_boundary_rel,
            args.global_hard_rel,
            args.water_hard_rel,
        )
    ):
        raise ValueError("all relative acceptance tolerances must be non-negative")
    if args.save_interval <= 0:
        raise ValueError("save interval must be positive")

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
    names = method_names(args.taus, args.temperatures, args.etas)
    qualitative_set = qualitative_positions(items, args.qual_per_scene)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "msc_calibration_progress.json"
    global_metrics = {name: new_regional(args.boundary_radius) for name in names}
    macro_metrics = {name: MacroRegionalAccumulator() for name in names}
    scene_metrics: Dict[str, Dict[str, Any]] = {}
    supplemental_global = {name: new_supplemental(args) for name in names}
    supplemental_scenes: Dict[str, Dict[str, SupplementalMetricAccumulator]] = {}
    validity_metrics = {
        str(value): new_validity(value) for value in args.validity_thresholds
    }
    start_position = 0
    if args.resume_audit and progress_path.exists():
        state = json.loads(progress_path.read_text(encoding="utf-8"))
        if state.get("signature") != signature:
            raise RuntimeError(
                "calibration sweep signature mismatch; use a new --out-dir or --no-resume"
            )
        start_position = int(state.get("next_position", 0))
        global_metrics = restore_regional(state.get("global", {}), args.boundary_radius)
        macro_metrics = restore_macro(state.get("macro", {}))
        scene_metrics = {
            scene: restore_regional(values, args.boundary_radius)
            for scene, values in state.get("scenes", {}).items()
        }
        supplemental_global = restore_supplemental(
            state.get("supplemental_global", {}), args
        )
        supplemental_scenes = {
            scene: restore_supplemental(values, args)
            for scene, values in state.get("supplemental_scenes", {}).items()
        }
        validity_metrics = {
            key: new_validity(float(key)) for key in state.get("validity", {})
        }
        for key, accumulator in validity_metrics.items():
            accumulator.load_state_dict(state["validity"][key])
        if (
            set(global_metrics) != set(names)
            or set(macro_metrics) != set(names)
            or set(supplemental_global) != set(names)
        ):
            raise RuntimeError("calibration progress has an incomplete method set")
        if set(validity_metrics) != {str(value) for value in args.validity_thresholds}:
            raise RuntimeError("calibration progress has incomplete validity thresholds")
        tm.log(
            f"resumed calibration sweep {signature['id']} at "
            f"{start_position}/{len(selected)}"
        )

    remaining_indices = selected[start_position:]
    loader = DataLoader(
        Subset(val_ds, remaining_indices),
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
        raw, result = tm.forward_raw_and_msc(model, batch, args, train_refiner=False)
        regions = global_disparity_target(
            batch["disp_gt"], batch["valid_gt"], batch["valid_disp"]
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
            supplemental_scenes[scene] = {
                name: new_supplemental(args) for name in names
            }
        if position in qualitative_set:
            save_qualitative_cache(args, batch, raw, result, regions)
        for accumulator in validity_metrics.values():
            accumulator.update(result["validity_prob"], batch["valid_gt"])
        seen = set()
        for name, prediction in candidate_predictions(
            raw,
            result["validity_prob"],
            result["validity_boundary"],
            regions,
            args.taus,
            args.temperatures,
            args.etas,
        ):
            seen.add(name)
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
            supplemental_global[name].update(prediction, raw, batch, prepared)
            supplemental_scenes[scene][name].update(prediction, raw, batch, prepared)
        if seen != set(names):
            raise RuntimeError("calibration candidate generator returned an incomplete set")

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
                    supplemental_global,
                    supplemental_scenes,
                    validity_metrics,
                ),
                progress_path,
            )
        if completed == 1 or completed == len(selected) or now - last_log >= args.progress_interval:
            current = {
                name: global_metrics[name].compute()["all_EPE"]
                for name in names
                if name.startswith(("sigmoid_", "bp_"))
            }
            best_name = min(current, key=current.get)
            rate = max(completed - start_position, 1) / max(now - started, 1e-6)
            eta = (len(selected) - completed) / max(rate, 1e-6) / 60.0
            tm.log(
                f"calibration {completed}/{len(selected)} scene={scene} "
                f"best={best_name}:{current[best_name]:.3f}px eta={eta:.1f}m"
            )
            last_log = now

    global_rows = merge_supplemental_rows(
        metric_rows(global_metrics, raw_name="raw"), supplemental_global
    )
    macro_rows = metric_rows(macro_metrics, raw_name="raw")
    per_scene_rows: List[Dict[str, Any]] = []
    for scene in sorted(scene_metrics):
        scene_rows = merge_supplemental_rows(
            metric_rows(scene_metrics[scene], raw_name="raw"),
            supplemental_scenes[scene],
        )
        per_scene_rows.extend({"scene": scene, **row} for row in scene_rows)
    pixel = {
        row["method"]: {key: value for key, value in row.items() if key != "method"}
        for row in global_rows
    }
    decision = build_decision(args, pixel)
    pareto = set(decision["pareto_methods"])
    parameters = {
        calibration_name(tau, temperature): {
            "kind": "sigmoid",
            "tau": tau,
            "temperature": temperature,
            "eta": 0.0,
        }
        for tau in args.taus
        for temperature in args.temperatures
    }
    parameters.update(
        {
            boundary_protected_name(tau, temperature, eta): {
                "kind": "protected",
                "tau": tau,
                "temperature": temperature,
                "eta": eta,
            }
            for tau in args.taus
            for temperature in args.temperatures
            for eta in args.etas
            if eta > 0.0
        }
    )
    parameters.update(
        {
            hard_boundary_protected_name(tau, temperature, eta): {
                "kind": "hard_protected",
                "tau": tau,
                "temperature": temperature,
                "eta": eta,
            }
            for tau in args.taus
            for temperature in args.temperatures
            for eta in args.etas
            if eta > 0.0
        }
    )
    parameters.update(
        {
            f"hard_v_{threshold_token(tau)}": {
                "kind": "hard",
                "tau": tau,
                "temperature": 0.0,
                "eta": 0.0,
            }
            for tau in args.taus
        }
    )
    ranked_rows = []
    for row in sorted(
        (
            row
            for row in global_rows
            if row["method"].startswith(("sigmoid_", "bp_"))
        ),
        key=lambda value: value["all_EPE"],
    ):
        config = parameters[row["method"]]
        ranked_rows.append(
            {
                **row,
                **config,
                "pareto": row["method"] in pareto,
                "surface_safe": (
                    row["valid_EPE"] <= decision["surface_valid_EPE_limit"]
                    and row["boundary_valid_EPE"]
                    <= decision["surface_boundary_valid_EPE_limit"]
                ),
                "accepted": row["method"] in set(decision["accepted_soft_methods"]),
            }
        )
    validity_rows = [
        {"threshold": float(key), **accumulator.compute()}
        for key, accumulator in sorted(
            validity_metrics.items(), key=lambda item: float(item[0])
        )
    ]
    rendered = render_qualitative(args, decision, parameters)
    payload = {
        "signature": signature,
        "pixel_weighted": pixel,
        "frame_macro": {
            row["method"]: {key: value for key, value in row.items() if key != "method"}
            for row in macro_rows
        },
        "per_scene": per_scene_rows,
        "validity": validity_rows,
        "parameters": parameters,
        "qualitative_figures": int(rendered),
        "decision": decision,
    }
    tm.atomic_json_save(payload, args.out_dir / "msc_calibration_metrics.json")
    atomic_csv(global_rows, args.out_dir / "msc_calibration_global.csv")
    atomic_csv(macro_rows, args.out_dir / "msc_calibration_frame_macro.csv")
    atomic_csv(per_scene_rows, args.out_dir / "msc_calibration_per_scene.csv")
    atomic_csv(ranked_rows, args.out_dir / "msc_calibration_ranked.csv")
    atomic_csv(validity_rows, args.out_dir / "msc_validity_metrics.csv")
    complete = serialize_progress(
        signature,
        len(selected),
        global_metrics,
        macro_metrics,
        scene_metrics,
        supplemental_global,
        supplemental_scenes,
        validity_metrics,
    )
    complete["complete"] = True
    tm.atomic_json_save(complete, progress_path)
    tm.log(
        f"calibration complete: best={decision['best_calibrated_method']} "
        f"all={decision['best_calibrated_all_EPE']:.4f}px "
        f"gap-to-hard={decision['best_calibrated_gap_to_hard']:+.4f}px; "
        f"qualitative={rendered}; saved {args.out_dir / 'msc_calibration_metrics.json'}"
    )


if __name__ == "__main__":
    main()
