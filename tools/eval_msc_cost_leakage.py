"""Formal compact-VAS-guided cost-space MSC depth audit.

Pass A runs the frozen UnderwaterStereo backbone and the selected compact VAS head.
Pass B reuses that frozen validity map before 3-D cost aggregation.  The audit
never filters output pixels and scores only fixed ground-truth valid surfaces
in metric depth.  Counterfactual water-cost perturbations remain a causal
diagnostic, not an output policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.train_msc as tm  # noqa: E402
import tools.train_vas as tv  # noqa: E402
from tools.eval_msc_audit import atomic_csv, validation_split_fingerprint  # noqa: E402
from tools.eval_msc_gru_necessity import diagnostic_labels  # noqa: E402


SCHEMA_VERSION = 3
DEFAULT_COMPACT_VAS_CKPT = Path(
    "checkpoints/vas_oceansim/compact_vas_v2/variants/VAS/vas_best.pth"
)
CONTROL_NAMES = (
    "raw",
    "perturb",
    "vas_clean",
    "vas_perturb",
    "oracle_clean",
    "oracle_perturb",
)
DEPTH_REGIONS = (
    "valid",
    "boundary_valid",
    "valid_interior",
    "valid_d1_2",
    "valid_d3_4",
    "valid_d5_8",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit compact-VAS-guided cost isolation in valid metric depth."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--uw-ckpt", type=Path, default=tm.DEFAULT_UW_CKPT)
    parser.add_argument("--pvis-ckpt", type=Path, default=tm.DEFAULT_PVIS_CKPT)
    parser.add_argument("--vas-ckpt", type=Path, default=DEFAULT_COMPACT_VAS_CKPT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--diagnostic-iters", type=int, nargs="+", default=[1, 4, 8, 12, 16, 22]
    )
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

    parser.add_argument(
        "--perturbation", choices=["shuffle", "mean", "noise"], default="shuffle"
    )
    parser.add_argument("--barrier-gamma", type=float, default=1.0)
    parser.add_argument("--barrier-strength", type=float, default=1.0)
    parser.add_argument("--max-valid-fraction", type=float, default=0.1)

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
    parser.add_argument("--acoustic-residual-scale-m", type=float, default=0.25)
    parser.add_argument("--stereo-residual-quantile", type=float, default=0.95)
    parser.add_argument("--expand-membership-by", type=float, default=0.0)
    return parser.parse_args()


def fingerprint(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {
        "name": path.name,
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def make_signature(
    args: argparse.Namespace,
    items: Iterable[Any],
    selected_indices: Iterable[int],
) -> Dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "uw": fingerprint(args.uw_ckpt),
        "visual_cue": fingerprint(args.pvis_ckpt),
        "compact_vas": fingerprint(args.vas_ckpt),
        "vas_variant": args.vas_variant,
        "validation_split": validation_split_fingerprint(items),
        "selected_indices": [int(value) for value in selected_indices],
        "diagnostic_iters": list(args.diagnostic_iters),
        "boundary_radius": int(args.boundary_radius),
        "perturbation": args.perturbation,
        "barrier_gamma": float(args.barrier_gamma),
        "barrier_strength": float(args.barrier_strength),
        "max_valid_fraction": float(args.max_valid_fraction),
        "min_disp": float(args.min_disp),
        "max_depth_m": float(args.max_depth_m),
        "bad_depth_m": float(args.bad_depth_m),
        "seed": int(args.seed),
        "val_ratio": float(args.val_ratio),
        "model": {
            "encoder": args.encoder,
            "max_disp": int(args.max_disp),
            "iters": int(args.iters),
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


def model_args(args: argparse.Namespace):
    model_args = tv.model_args(args)
    model_args.vas_hidden_channels = int(args.vas_hidden_channels)
    model_args.vas_num_blocks = int(args.vas_num_blocks)
    model_args.vas_prior_valid = float(args.vas_prior_valid)
    model_args.vas_min_disp = float(args.min_disp)
    model_args.vas_max_depth_m = float(args.max_depth_m)
    model_args.vas_acoustic_residual_scale_m = float(args.acoustic_residual_scale_m)
    model_args.vas_stereo_residual_quantile = float(args.stereo_residual_quantile)
    model_args.vas_expand_membership_by = float(args.expand_membership_by)
    model_args.vas_enabled = False
    model_args.msc_enabled = False
    model_args.msc_apply_in_forward = False
    return model_args


def build_model(args: argparse.Namespace, device):
    import torch
    from core.underwater_stereo import UnderwaterStereo

    model = UnderwaterStereo(model_args(args))
    tv.load_stereo_checkpoint(torch, model, args.uw_ckpt)
    tv.load_pvis_overlay(torch, model, args.pvis_ckpt)
    metadata = model.load_compact_vas_checkpoint(
        args.vas_ckpt, variant=args.vas_variant, strict=True
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.to(device).eval()
    tm.log(
        "loaded compact VAS strictly: "
        f"contract={metadata['feature_contract']} variant={metadata['variant']} "
        f"features={metadata['feature_names']}"
    )
    return model


def move_batch(batch: Dict[str, Any], device) -> Dict[str, Any]:
    return tv.move_batch(batch, device)


def depth_region_masks(batch: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from core.uw.msc import boundary_band

    semantic_valid = batch["valid_gt"] > 0
    depth_gt = batch["depth_gt"].float()
    valid_depth = (
        (batch["valid_depth"] > 0)
        & semantic_valid
        & torch.isfinite(depth_gt)
        & (depth_gt > 0)
    )
    masks: Dict[str, Any] = {"valid": valid_depth}
    masks["boundary_valid"] = valid_depth & boundary_band(
        semantic_valid, int(batch["_boundary_radius"])
    )
    distance_maps: Dict[int, Any] = {}
    grown = boundary_band(semantic_valid, 1)
    distance_maps[1] = grown
    for distance in range(2, 9):
        grown = F.max_pool2d(grown.float(), kernel_size=3, stride=1, padding=1) > 0
        distance_maps[distance] = grown
    masks["valid_interior"] = valid_depth & ~distance_maps[8]
    for low, high in ((1, 2), (3, 4), (5, 8)):
        inner = distance_maps[low - 1] if low > 1 else torch.zeros_like(distance_maps[high])
        masks[f"valid_d{low}_{high}"] = valid_depth & distance_maps[high] & ~inner
    return {
        "target_depth": depth_gt.detach(),
        "masks": masks,
        "mask_counts": {name: int(mask.sum().item()) for name, mask in masks.items()},
        "unknown_depth_pixels": int((semantic_valid & ~valid_depth).sum().item()),
    }


def disparity_to_eval_depth(
    disparity,
    K_left,
    baseline_m,
    min_disp: float,
    max_depth_m: float,
) -> Tuple[Any, Any]:
    import torch

    disp = disparity.detach().float()
    batch_size = int(disp.shape[0])
    K = K_left.to(device=disp.device, dtype=disp.dtype)
    baseline = baseline_m.to(device=disp.device, dtype=disp.dtype).reshape(batch_size, 1, 1, 1)
    fx = K[:, 0, 0].reshape(batch_size, 1, 1, 1)
    covered = torch.isfinite(disp) & (disp > float(min_disp))
    safe_disp = torch.where(covered, disp, torch.full_like(disp, float(min_disp)))
    depth = (fx * baseline) / safe_disp
    depth = torch.nan_to_num(
        depth, nan=float(max_depth_m), posinf=float(max_depth_m), neginf=0.0
    ).clamp(0.0, float(max_depth_m))
    depth = torch.where(covered, depth, torch.full_like(depth, float(max_depth_m)))
    return depth, covered


class ValidDepthAccumulator:
    """Pixel-weighted metric-depth errors on fixed GT-valid surface regions."""

    STATE_VERSION = 1

    def __init__(self, bad_depth_m: float, max_depth_m: float) -> None:
        self.bad_depth_m = float(bad_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.totals: Dict[str, float] = defaultdict(float)
        self.frames = 0

    def update(self, depth_pred, covered, prepared: Dict[str, Any]) -> None:
        target = prepared["target_depth"].to(depth_pred.device, dtype=depth_pred.dtype)
        signed = depth_pred - target
        absolute = signed.abs()
        for region in DEPTH_REGIONS:
            mask = prepared["masks"][region].to(depth_pred.device)
            count = int(prepared["mask_counts"][region])
            self.totals[f"{region}_pixels"] += count
            if count == 0:
                continue
            error = absolute[mask]
            self.totals[f"{region}_abs"] += float(error.sum().item())
            self.totals[f"{region}_sq"] += float(error.square().sum().item())
            self.totals[f"{region}_absrel"] += float(
                (error / target[mask].clamp_min(1e-6)).sum().item()
            )
            self.totals[f"{region}_bad"] += float(
                (error > self.bad_depth_m).sum().item()
            )
            self.totals[f"{region}_bias"] += float(signed[mask].sum().item())
            self.totals[f"{region}_covered"] += float(covered[mask].sum().item())
        self.totals["unknown_depth_pixels"] += int(prepared["unknown_depth_pixels"])
        self.frames += int(depth_pred.shape[0])

    def compute(self) -> Dict[str, float]:
        result: Dict[str, float] = {"frames": int(self.frames)}
        bad_token = f"bad{self.bad_depth_m:g}m"
        for region in DEPTH_REGIONS:
            pixels = int(self.totals[f"{region}_pixels"])
            denominator = max(pixels, 1)
            result[f"{region}_pixels"] = pixels
            result[f"{region}_MAE_m"] = self.totals[f"{region}_abs"] / denominator
            result[f"{region}_RMSE_m"] = math.sqrt(
                self.totals[f"{region}_sq"] / denominator
            )
            result[f"{region}_AbsRel"] = self.totals[f"{region}_absrel"] / denominator
            result[f"{region}_{bad_token}"] = self.totals[f"{region}_bad"] / denominator
            result[f"{region}_bias_m"] = self.totals[f"{region}_bias"] / denominator
            result[f"{region}_coverage"] = self.totals[f"{region}_covered"] / denominator
            result[f"{region}_missing_predictions"] = int(
                pixels - self.totals[f"{region}_covered"]
            )
        result["unknown_depth_pixels"] = int(self.totals["unknown_depth_pixels"])
        return result

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": self.STATE_VERSION,
            "bad_depth_m": self.bad_depth_m,
            "max_depth_m": self.max_depth_m,
            "totals": dict(self.totals),
            "frames": self.frames,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if int(state.get("version", 0)) != self.STATE_VERSION:
            raise ValueError("depth accumulator schema mismatch")
        if (
            float(state["bad_depth_m"]) != self.bad_depth_m
            or float(state["max_depth_m"]) != self.max_depth_m
        ):
            raise ValueError("depth accumulator configuration mismatch")
        self.totals = defaultdict(
            float, {str(key): float(value) for key, value in state.get("totals", {}).items()}
        )
        self.frames = int(state.get("frames", 0))


class FrameMacroAccumulator:
    def __init__(self) -> None:
        self.totals: Dict[str, float] = defaultdict(float)
        self.counts: Dict[str, int] = defaultdict(int)

    def update(self, metrics: Dict[str, Any]) -> None:
        for key, value in metrics.items():
            if key == "frames" or key.endswith(("_pixels", "_missing_predictions")):
                continue
            value = float(value)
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


class DepthChangeAccumulator:
    """Pixel-weighted absolute metric-depth change between two forwards."""

    def __init__(self) -> None:
        self.totals = {region: 0.0 for region in DEPTH_REGIONS}
        self.pixels = {region: 0 for region in DEPTH_REGIONS}
        self.frames = 0

    def update(self, depth, baseline_depth, prepared: Dict[str, Any]) -> Dict[str, float]:
        change = (depth.detach().float() - baseline_depth.detach().float()).abs()
        row: Dict[str, float] = {}
        for region in DEPTH_REGIONS:
            mask = prepared["masks"][region].to(change.device)
            count = int(prepared["mask_counts"][region])
            value = float(change[mask].sum().item()) if count else 0.0
            self.totals[region] += value
            self.pixels[region] += count
            row[f"{region}_depth_change_m"] = value / max(count, 1)
        self.frames += int(depth.shape[0])
        return row

    def compute(self) -> Dict[str, float]:
        result: Dict[str, float] = {"frames": int(self.frames)}
        for region in DEPTH_REGIONS:
            result[f"{region}_pixels"] = int(self.pixels[region])
            result[f"{region}_depth_change_m"] = (
                self.totals[region] / max(self.pixels[region], 1)
            )
        return result

    def state_dict(self) -> Dict[str, Any]:
        return {
            "totals": dict(self.totals),
            "pixels": dict(self.pixels),
            "frames": self.frames,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.totals = {
            region: float(state.get("totals", {}).get(region, 0.0))
            for region in DEPTH_REGIONS
        }
        self.pixels = {
            region: int(state.get("pixels", {}).get(region, 0))
            for region in DEPTH_REGIONS
        }
        self.frames = int(state.get("frames", 0))


def new_depth_accumulator(args: argparse.Namespace) -> ValidDepthAccumulator:
    return ValidDepthAccumulator(args.bad_depth_m, args.max_depth_m)


def control_configs(
    args: argparse.Namespace, frame_seed: int
) -> Dict[str, Optional[Dict[str, object]]]:
    base = {
        "perturbation": args.perturbation,
        "seed": int(frame_seed),
        "max_valid_fraction": float(args.max_valid_fraction),
        "gamma": float(args.barrier_gamma),
        "strength": float(args.barrier_strength),
    }
    return {
        "raw": None,
        "perturb": {**base, "guide": "none"},
        "vas_clean": {**base, "guide": "vas", "perturbation": "none"},
        "vas_perturb": {**base, "guide": "vas"},
        "oracle_clean": {**base, "guide": "oracle", "perturbation": "none"},
        "oracle_perturb": {**base, "guide": "oracle"},
    }


def _timed_forward(torch, callable_forward):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    output = callable_forward()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_gib = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)
    else:
        peak_gib = 0.0
    return output, (time.perf_counter() - started) * 1000.0, peak_gib


def _pad_inputs(batch: Dict[str, Any]):
    from core.utils.utils import InputPadder

    padder = InputPadder(batch["image1"].shape, divis_by=32)
    image1_p, image2_p = padder.pad(batch["image1"], batch["image2"])
    valid_gt_p = padder.pad(batch["valid_gt"].float())[0]
    K_padded = batch["K_left"].clone()
    K_padded[:, 0, 2] += float(padder._pad[0])
    K_padded[:, 1, 2] += float(padder._pad[2])
    return padder, image1_p, image2_p, valid_gt_p, K_padded


def _extract_forward_outputs(torch, output, padder, args):
    captured = {
        name: padder.unpad(prediction).float()
        for name, prediction in output.get("iter_disp_preds", {}).items()
    }
    expected = set(diagnostic_labels(args.diagnostic_iters) + ["final_post_remp"])
    if set(captured) != expected:
        raise RuntimeError(
            f"captured iteration mismatch: {sorted(captured)} vs {sorted(expected)}"
        )
    cost_info = dict(output.get("cost_diagnostics") or {})
    init_low = cost_info.get("init_disp_lowres")
    if init_low is None:
        raise RuntimeError("UnderwaterStereo did not return init_disp_lowres")
    cost_info["init_disp_fullres"] = padder.unpad(
        torch.nn.functional.interpolate(
            init_low.float() * 4.0,
            size=output["disp_preds"][-1].shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    )
    replacement = cost_info.get("replacement_weight_lowres")
    if replacement is not None:
        cost_info["replacement_weight_fullres"] = padder.unpad(
            torch.nn.functional.interpolate(
                replacement.float(),
                size=output["disp_preds"][-1].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
    return captured, cost_info


def forward_pass_a(model, batch: Dict[str, Any], args: argparse.Namespace):
    import torch

    padder, image1_p, image2_p, valid_gt_p, K_padded = _pad_inputs(batch)

    def run_backbone():
        with torch.no_grad():
            return model(
                image1_p,
                image2_p,
                iters=args.iters,
                test_mode=True,
                ultrasonic=batch["ultrasonic"],
                K_left=K_padded,
                baseline_m=batch["baseline_m"],
                return_reliability=True,
                apply_vas=False,
                apply_msc=False,
                diagnostic_iters=args.diagnostic_iters,
                return_cost_diagnostics=True,
            )

    output, runtime_ms, peak_gib = _timed_forward(torch, run_backbone)
    captured, cost_info = _extract_forward_outputs(torch, output, padder, args)
    reliability = output.get("reliability_outputs") or {}
    if "feature_residual_l1" not in reliability:
        raise RuntimeError("Pass A did not return feature_residual_l1")
    semantic = padder.unpad(output["semantic_logits"]).float()
    residual = padder.unpad(reliability["feature_residual_l1"]).float()
    final_disp = captured["final_post_remp"]
    def run_vas():
        with torch.no_grad():
            return model._forward_compact_vas(
                final_disp,
                semantic,
                residual,
                batch["K_left"],
                batch["baseline_m"],
                ultrasonic=batch["ultrasonic"],
            )

    vas, vas_runtime_ms, vas_peak_gib = _timed_forward(torch, run_vas)
    runtime_ms += vas_runtime_ms
    peak_gib = max(peak_gib, vas_peak_gib)
    validity = vas["validity_prob"].detach().float()
    if not torch.isfinite(validity).all() or float(validity.min()) < 0 or float(validity.max()) > 1:
        raise RuntimeError("compact VAS validity must be finite and lie in [0,1]")
    validity_padded = padder.pad(validity)[0]
    cost_info.update(
        {
            "guide": "none",
            "perturbation": "none",
            "eligible_water_cells": 0.0,
            "perturbed_cells": 0.0,
            "perturbed_fraction": 0.0,
            "vas_validity_min": float(validity.min().item()),
            "vas_validity_max": float(validity.max().item()),
            "vas_validity_mean": float(validity.mean().item()),
        }
    )
    return captured, cost_info, validity_padded, runtime_ms, peak_gib


def forward_control(
    model,
    batch: Dict[str, Any],
    args: argparse.Namespace,
    control: Dict[str, object],
    validity_padded,
):
    import torch

    padder, image1_p, image2_p, valid_gt_p, K_padded = _pad_inputs(batch)

    def run_control():
        with torch.no_grad():
            return model(
                image1_p,
                image2_p,
                iters=args.iters,
                test_mode=True,
                ultrasonic=batch["ultrasonic"],
                K_left=K_padded,
                baseline_m=batch["baseline_m"],
                apply_vas=False,
                apply_msc=False,
                diagnostic_iters=args.diagnostic_iters,
                cost_control=control,
                cost_validity_gt=valid_gt_p,
                cost_validity_external=validity_padded,
                return_cost_diagnostics=True,
            )

    output, runtime_ms, peak_gib = _timed_forward(torch, run_control)
    captured, cost_info = _extract_forward_outputs(torch, output, padder, args)
    return captured, cost_info, runtime_ms, peak_gib


def metrics_for_depth(depth, covered, prepared, args) -> Dict[str, float]:
    accumulator = new_depth_accumulator(args)
    accumulator.update(depth, covered, prepared)
    return accumulator.compute()


def metric_rows(method_map: Dict[str, ValidDepthAccumulator], raw_name: str):
    computed = {name: accumulator.compute() for name, accumulator in method_map.items()}
    raw = computed.get(raw_name, {})
    rows = []
    for name, metrics in computed.items():
        row = {"method": name, **metrics}
        if name != raw_name:
            for key, value in metrics.items():
                if key in raw and key.endswith(("_MAE_m", "_RMSE_m", "_AbsRel", "m", "_coverage")):
                    row[f"delta_{key}_vs_raw"] = float(value) - float(raw[key])
        rows.append(row)
    return rows


def serialize_progress(
    signature,
    next_index,
    global_metrics,
    macro_metrics,
    scene_metrics,
    frame_rows,
    control_rows,
    change_metrics,
):
    return {
        "signature": signature,
        "next_index": int(next_index),
        "global": {name: acc.state_dict() for name, acc in global_metrics.items()},
        "macro": {name: acc.state_dict() for name, acc in macro_metrics.items()},
        "scenes": {
            scene: {name: acc.state_dict() for name, acc in methods.items()}
            for scene, methods in scene_metrics.items()
        },
        "frame_rows": frame_rows,
        "control_rows": control_rows,
        "changes": {name: acc.state_dict() for name, acc in change_metrics.items()},
    }


def load_progress(path, signature, names, change_names, args):
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("signature") != signature:
        raise RuntimeError("audit signature mismatch; use a new --out-dir or --no-resume")
    global_metrics = {name: new_depth_accumulator(args) for name in names}
    macro_metrics = {name: FrameMacroAccumulator() for name in names}
    for name, value in state.get("global", {}).items():
        global_metrics[name].load_state_dict(value)
    for name, value in state.get("macro", {}).items():
        macro_metrics[name].load_state_dict(value)
    scene_metrics = {}
    for scene, methods in state.get("scenes", {}).items():
        scene_metrics[scene] = {name: new_depth_accumulator(args) for name in names}
        for name, value in methods.items():
            scene_metrics[scene][name].load_state_dict(value)
    changes = {name: DepthChangeAccumulator() for name in change_names}
    for name, value in state.get("changes", {}).items():
        changes[name].load_state_dict(value)
    return (
        int(state.get("next_index", 0)),
        global_metrics,
        macro_metrics,
        scene_metrics,
        list(state.get("frame_rows", [])),
        list(state.get("control_rows", [])),
        changes,
    )


def build_decision(global_rows, change_rows, control_summary, args):
    by_method = {row["method"]: row for row in global_rows}
    raw = by_method["raw"]
    vas = by_method["vas_clean"]
    oracle = by_method["oracle_clean"]
    raw_change = float(
        change_rows["perturb_vs_raw_final_post_remp"]["valid_depth_change_m"]
    )
    vas_change = float(
        change_rows["vas_perturb_vs_clean_final_post_remp"]["valid_depth_change_m"]
    )
    oracle_change = float(
        change_rows["oracle_perturb_vs_clean_final_post_remp"]["valid_depth_change_m"]
    )
    denominator = max(raw_change, 1e-12)
    vas_reduction = 1.0 - vas_change / denominator
    oracle_reduction = 1.0 - oracle_change / denominator
    bad_key = f"valid_bad{float(args.bad_depth_m):g}m"
    accepted = bool(
        vas["valid_RMSE_m"] < raw["valid_RMSE_m"]
        and vas["valid_MAE_m"] < raw["valid_MAE_m"]
        and vas["boundary_valid_RMSE_m"] <= raw["boundary_valid_RMSE_m"] * 1.01
        and vas["valid_interior_RMSE_m"] <= raw["valid_interior_RMSE_m"] * 1.01
        and vas[bad_key] <= raw[bad_key]
    )
    status = (
        "COMPACT_VAS_COST_MSC_ACCEPTED"
        if accepted
        else "COMPACT_VAS_COST_MSC_REQUIRES_REVISION"
    )
    return {
        "status": status,
        "policy": (
            "Accept only valid-surface metric-depth improvement; output filtering and VAS classification metrics are out of scope."
        ),
        "raw_valid_depth_change_m": raw_change,
        "vas_valid_depth_change_m": vas_change,
        "oracle_valid_depth_change_m": oracle_change,
        "vas_sensitivity_reduction": vas_reduction,
        "oracle_sensitivity_reduction": oracle_reduction,
        "raw_valid_RMSE_m": float(raw["valid_RMSE_m"]),
        "vas_valid_RMSE_m": float(vas["valid_RMSE_m"]),
        "oracle_valid_RMSE_m": float(oracle["valid_RMSE_m"]),
        "raw_boundary_valid_RMSE_m": float(raw["boundary_valid_RMSE_m"]),
        "vas_boundary_valid_RMSE_m": float(vas["boundary_valid_RMSE_m"]),
        "raw_valid_interior_RMSE_m": float(raw["valid_interior_RMSE_m"]),
        "vas_valid_interior_RMSE_m": float(vas["valid_interior_RMSE_m"]),
        "control_summary": control_summary,
    }


def paper_stage_rows(stage_names, global_metrics, change_rows):
    rows = []
    for stage in stage_names:
        raw_change = change_rows[f"perturb_vs_raw_{stage}"]
        vas_change = change_rows[f"vas_perturb_vs_clean_{stage}"]
        oracle_change = change_rows[f"oracle_perturb_vs_clean_{stage}"]
        raw_metrics = global_metrics[f"raw_{stage}"].compute()
        vas_metrics = global_metrics[f"vas_clean_{stage}"].compute()
        oracle_metrics = global_metrics[f"oracle_clean_{stage}"].compute()
        raw_valid_change = float(raw_change["valid_depth_change_m"])
        rows.append(
            {
                "stage": stage,
                "raw_valid_depth_change_m": raw_valid_change,
                "vas_valid_depth_change_m": float(vas_change["valid_depth_change_m"]),
                "vas_valid_leakage_reduction": 1.0
                - float(vas_change["valid_depth_change_m"]) / max(raw_valid_change, 1e-12),
                "oracle_valid_depth_change_m": float(oracle_change["valid_depth_change_m"]),
                "raw_boundary_depth_change_m": float(
                    raw_change["boundary_valid_depth_change_m"]
                ),
                "vas_boundary_depth_change_m": float(
                    vas_change["boundary_valid_depth_change_m"]
                ),
                "raw_interior_depth_change_m": float(
                    raw_change["valid_interior_depth_change_m"]
                ),
                "vas_interior_depth_change_m": float(
                    vas_change["valid_interior_depth_change_m"]
                ),
                "raw_valid_RMSE_m": float(raw_metrics["valid_RMSE_m"]),
                "vas_valid_RMSE_m": float(vas_metrics["valid_RMSE_m"]),
                "oracle_valid_RMSE_m": float(oracle_metrics["valid_RMSE_m"]),
                "raw_boundary_valid_RMSE_m": float(
                    raw_metrics["boundary_valid_RMSE_m"]
                ),
                "vas_boundary_valid_RMSE_m": float(
                    vas_metrics["boundary_valid_RMSE_m"]
                ),
                "raw_valid_interior_RMSE_m": float(
                    raw_metrics["valid_interior_RMSE_m"]
                ),
                "vas_valid_interior_RMSE_m": float(
                    vas_metrics["valid_interior_RMSE_m"]
                ),
            }
        )
    return rows


def main() -> None:
    args = parse_args()

    import torch
    from torch.utils.data import DataLoader, Subset

    from core.dataset.oceansim_uw import uw_collate_fn

    for field in ("dataset_root", "uw_ckpt", "pvis_ckpt", "vas_ckpt", "out_dir"):
        setattr(args, field, tm.resolve(getattr(args, field)))
    for field in ("dataset_root", "uw_ckpt", "pvis_ckpt", "vas_ckpt"):
        path = getattr(args, field)
        if path is None or not path.exists():
            raise FileNotFoundError(f"{field}: {path}")
    args.diagnostic_iters = sorted({int(value) for value in args.diagnostic_iters})
    if not args.diagnostic_iters or int(args.iters) not in args.diagnostic_iters:
        raise ValueError("--diagnostic-iters must be non-empty and include --iters")
    if any(value < 1 or value > int(args.iters) for value in args.diagnostic_iters):
        raise ValueError("--diagnostic-iters must lie within --iters")
    if args.sample_frames is not None and args.max_frames is not None:
        raise ValueError("--sample-frames and --max-frames are mutually exclusive")
    if float(args.max_depth_m) <= 0 or float(args.bad_depth_m) <= 0:
        raise ValueError("depth limits must be positive")
    if not 0.0 <= float(args.barrier_strength) <= 1.0:
        raise ValueError("--barrier-strength must lie in [0,1]")

    args.train_crop_hw = None
    args.batch_size = 1
    args.val_batch_size = 1
    args.max_train_batches = None
    args.max_val_batches = None
    tm.set_seed(args.seed)
    device = tm.require_cuda(torch)
    model = build_model(args, device)
    _train_ds, val_ds = tm.make_datasets(args)
    if args.sample_frames is not None:
        selected_indices = tm.stratified_monitor_indices(
            val_ds.items, int(args.sample_frames), int(args.seed) + 4103
        )
    else:
        total = len(val_ds)
        if args.max_frames is not None:
            total = min(total, int(args.max_frames))
        selected_indices = list(range(total))
    if not selected_indices:
        raise ValueError("validation selection is empty")

    items = [val_ds.items[index] for index in selected_indices]
    signature = make_signature(args, items, selected_indices)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "msc_cost_leakage_progress.json"
    stage_names = ["init"] + diagnostic_labels(args.diagnostic_iters) + ["final_post_remp"]
    names = [f"{control}_{stage}" for control in CONTROL_NAMES for stage in stage_names]
    pair_tokens = (
        "perturb_vs_raw",
        "vas_perturb_vs_clean",
        "oracle_perturb_vs_clean",
    )
    change_names = [f"{pair}_{stage}" for pair in pair_tokens for stage in stage_names]
    global_metrics = {name: new_depth_accumulator(args) for name in names}
    macro_metrics = {name: FrameMacroAccumulator() for name in names}
    scene_metrics: Dict[str, Dict[str, ValidDepthAccumulator]] = {}
    frame_rows: List[Dict[str, Any]] = []
    control_rows: List[Dict[str, Any]] = []
    change_metrics = {name: DepthChangeAccumulator() for name in change_names}
    start_index = 0
    if args.resume_audit and progress_path.exists():
        (
            start_index,
            global_metrics,
            macro_metrics,
            scene_metrics,
            frame_rows,
            control_rows,
            change_metrics,
        ) = load_progress(progress_path, signature, names, change_names, args)
        tm.log(f"resumed compact-VAS MSC audit {signature['id']} at {start_index}/{len(selected_indices)}")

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
        batch = move_batch(batch_cpu, device)
        batch["_boundary_radius"] = int(args.boundary_radius)
        prepared = depth_region_masks(batch)
        scene = str(batch["scene"][0])
        frame_id = str(batch["frame_id"][0])
        if scene not in scene_metrics:
            scene_metrics[scene] = {name: new_depth_accumulator(args) for name in names}

        raw_captured, raw_info, validity_padded, runtime_ms, peak_gib = forward_pass_a(
            model, batch, args
        )
        per_control: Dict[str, Dict[str, Any]] = {
            "raw": {
                "captured": raw_captured,
                "cost_info": raw_info,
                "runtime_ms": runtime_ms,
                "peak_memory_gib": peak_gib,
            }
        }
        controls = control_configs(args, int(args.seed) + offset * 8191)
        for control_name in CONTROL_NAMES[1:]:
            captured, info, control_runtime, control_peak = forward_control(
                model,
                batch,
                args,
                controls[control_name],
                validity_padded,
            )
            per_control[control_name] = {
                "captured": captured,
                "cost_info": info,
                "runtime_ms": control_runtime,
                "peak_memory_gib": control_peak,
            }

        for control_name, result in per_control.items():
            info = result["cost_info"]
            replacement = info.get("replacement_weight_fullres")
            control_rows.append(
                {
                    "scene": scene,
                    "frame_id": frame_id,
                    "control": control_name,
                    "guide": info.get("guide", "none"),
                    "perturbation": info.get("perturbation", "none"),
                    "eligible_water_cells": float(info.get("eligible_water_cells", 0.0)),
                    "perturbed_cells": float(info.get("perturbed_cells", 0.0)),
                    "perturbed_fraction": float(info.get("perturbed_fraction", 0.0)),
                    "replacement_mean": float(replacement.float().mean().item())
                    if torch.is_tensor(replacement)
                    else 0.0,
                    "vas_validity_min": float(raw_info["vas_validity_min"]),
                    "vas_validity_max": float(raw_info["vas_validity_max"]),
                    "vas_validity_mean": float(raw_info["vas_validity_mean"]),
                    "runtime_ms": float(result["runtime_ms"]),
                    "peak_memory_gib": float(result["peak_memory_gib"]),
                }
            )
            predictions = {"init": info["init_disp_fullres"], **result["captured"]}
            result["depths"] = {}
            result["stage_metrics"] = {}
            for stage, disparity in predictions.items():
                depth, covered = disparity_to_eval_depth(
                    disparity,
                    batch["K_left"],
                    batch["baseline_m"],
                    args.min_disp,
                    args.max_depth_m,
                )
                result["depths"][stage] = depth
                one = metrics_for_depth(depth, covered, prepared, args)
                result["stage_metrics"][stage] = one
                name = f"{control_name}_{stage}"
                global_metrics[name].update(depth, covered, prepared)
                macro_metrics[name].update(one)
                scene_metrics[scene][name].update(depth, covered, prepared)

        sensitivity_pairs = {
            "perturb": ("raw", "perturb_vs_raw"),
            "vas_perturb": ("vas_clean", "vas_perturb_vs_clean"),
            "oracle_perturb": ("oracle_clean", "oracle_perturb_vs_clean"),
        }
        for control_name, (baseline_name, pair_token) in sensitivity_pairs.items():
            for stage in stage_names:
                metrics = per_control[control_name]["stage_metrics"][stage]
                baseline_metrics = per_control[baseline_name]["stage_metrics"][stage]
                row = {
                    "scene": scene,
                    "frame_id": frame_id,
                    "method": f"{control_name}_{stage}",
                    "baseline": f"{baseline_name}_{stage}",
                }
                for key in (
                    "valid_MAE_m",
                    "valid_RMSE_m",
                    "valid_AbsRel",
                    f"valid_bad{float(args.bad_depth_m):g}m",
                    "boundary_valid_RMSE_m",
                    "valid_interior_RMSE_m",
                ):
                    row[key] = float(metrics[key])
                    row[f"delta_{key}_vs_baseline"] = float(metrics[key]) - float(
                        baseline_metrics[key]
                    )
                row.update(
                    change_metrics[f"{pair_token}_{stage}"].update(
                        per_control[control_name]["depths"][stage],
                        per_control[baseline_name]["depths"][stage],
                        prepared,
                    )
                )
                frame_rows.append(row)

        next_index = offset + 1
        if next_index % int(args.save_interval) == 0 or next_index == len(selected_indices):
            state = serialize_progress(
                signature,
                next_index,
                global_metrics,
                macro_metrics,
                scene_metrics,
                frame_rows,
                control_rows,
                change_metrics,
            )
            tm.atomic_json_save(state, progress_path)
            atomic_csv(frame_rows, args.out_dir / "msc_cost_leakage_frame_sensitivity.partial.csv")
            atomic_csv(control_rows, args.out_dir / "msc_cost_leakage_controls.partial.csv")
        now = time.time()
        if now - last_log >= float(args.progress_interval) or next_index == len(selected_indices):
            raw_final = global_metrics["raw_final_post_remp"].compute()
            vas_final = global_metrics["vas_clean_final_post_remp"].compute()
            tm.log(
                f"compact-VAS MSC {next_index}/{len(selected_indices)} "
                f"scene={scene} frame={frame_id} raw/vas validRMSE="
                f"{raw_final['valid_RMSE_m']:.4f}/{vas_final['valid_RMSE_m']:.4f}m "
                f"VAS=[{raw_info['vas_validity_min']:.3f},"
                f"{raw_info['vas_validity_max']:.3f}] elapsed={(now-started)/60.0:.1f}m"
            )
            last_log = now

    global_rows = metric_rows(global_metrics, "raw_final_post_remp")
    macro_rows = [
        {"method": name, **acc.compute()} for name, acc in macro_metrics.items()
    ]
    scene_rows = []
    for scene, methods in sorted(scene_metrics.items()):
        for row in metric_rows(methods, "raw_final_post_remp"):
            row["scene"] = scene
            scene_rows.append(row)
    final_rows = [
        {"method": control, **global_metrics[f"{control}_final_post_remp"].compute()}
        for control in CONTROL_NAMES
    ]
    change_rows = {name: acc.compute() for name, acc in change_metrics.items()}
    control_summary = []
    for control in CONTROL_NAMES:
        rows = [row for row in control_rows if row["control"] == control]
        control_summary.append(
            {
                "control": control,
                "frames": len(rows),
                "mean_runtime_ms": sum(float(row["runtime_ms"]) for row in rows)
                / max(len(rows), 1),
                "peak_memory_gib": max(
                    (float(row["peak_memory_gib"]) for row in rows), default=0.0
                ),
                "mean_perturbed_fraction": sum(
                    float(row["perturbed_fraction"]) for row in rows
                )
                / max(len(rows), 1),
                "mean_replacement": sum(float(row["replacement_mean"]) for row in rows)
                / max(len(rows), 1),
            }
        )
    summary_by_control = {row["control"]: row for row in control_summary}
    pass_a_summary = summary_by_control["raw"]
    pass_b_summary = summary_by_control["vas_clean"]
    control_summary.append(
        {
            "control": "compact_vas_msc_two_pass",
            "frames": int(pass_a_summary["frames"]),
            "mean_runtime_ms": float(pass_a_summary["mean_runtime_ms"])
            + float(pass_b_summary["mean_runtime_ms"]),
            "peak_memory_gib": max(
                float(pass_a_summary["peak_memory_gib"]),
                float(pass_b_summary["peak_memory_gib"]),
            ),
            "mean_perturbed_fraction": 0.0,
            "mean_replacement": float(pass_b_summary["mean_replacement"]),
        }
    )
    decision = build_decision(final_rows, change_rows, control_summary, args)
    stage_rows = paper_stage_rows(stage_names, global_metrics, change_rows)
    final_paper_rows = [
        row for row in final_rows if row["method"] in ("raw", "vas_clean", "oracle_clean")
    ]
    scene_paper_rows = []
    for scene in sorted(scene_metrics):
        raw = scene_metrics[scene]["raw_final_post_remp"].compute()
        vas = scene_metrics[scene]["vas_clean_final_post_remp"].compute()
        scene_paper_rows.append(
            {
                "scene": scene,
                "frames": raw["frames"],
                "raw_valid_RMSE_m": raw["valid_RMSE_m"],
                "vas_valid_RMSE_m": vas["valid_RMSE_m"],
                "delta_valid_RMSE_m": vas["valid_RMSE_m"] - raw["valid_RMSE_m"],
                "raw_boundary_valid_RMSE_m": raw["boundary_valid_RMSE_m"],
                "vas_boundary_valid_RMSE_m": vas["boundary_valid_RMSE_m"],
                "delta_boundary_valid_RMSE_m": vas["boundary_valid_RMSE_m"]
                - raw["boundary_valid_RMSE_m"],
            }
        )

    payload = {
        "signature": signature,
        "global": {name: acc.compute() for name, acc in global_metrics.items()},
        "macro": {name: acc.compute() for name, acc in macro_metrics.items()},
        "decision": decision,
        "control_summary": control_summary,
        "depth_prediction_changes": change_rows,
    }
    tm.atomic_json_save(payload, args.out_dir / "msc_cost_leakage_metrics.json")
    atomic_csv(global_rows, args.out_dir / "msc_cost_leakage_global.csv")
    atomic_csv(macro_rows, args.out_dir / "msc_cost_leakage_frame_macro.csv")
    atomic_csv(scene_rows, args.out_dir / "msc_cost_leakage_per_scene.csv")
    atomic_csv(frame_rows, args.out_dir / "msc_cost_leakage_frame_sensitivity.csv")
    atomic_csv(control_rows, args.out_dir / "msc_cost_leakage_controls.csv")
    atomic_csv(
        [{"comparison": name, **metrics} for name, metrics in change_rows.items()],
        args.out_dir / "msc_cost_leakage_prediction_changes.csv",
    )
    atomic_csv(stage_rows, args.out_dir / "msc_cost_depth_stage_table.csv")
    atomic_csv(final_paper_rows, args.out_dir / "msc_cost_depth_final_table.csv")
    atomic_csv(scene_paper_rows, args.out_dir / "msc_cost_depth_scene_table.csv")
    atomic_csv(control_summary, args.out_dir / "msc_cost_runtime_table.csv")
    tm.atomic_json_save(
        serialize_progress(
            signature,
            len(selected_indices),
            global_metrics,
            macro_metrics,
            scene_metrics,
            frame_rows,
            control_rows,
            change_metrics,
        ),
        progress_path,
    )
    tm.log(
        f"compact-VAS MSC depth audit complete: {decision['status']} "
        f"vas_reduction={decision['vas_sensitivity_reduction']:.3f}; "
        f"saved {args.out_dir / 'msc_cost_leakage_metrics.json'}"
    )


if __name__ == "__main__":
    main()
