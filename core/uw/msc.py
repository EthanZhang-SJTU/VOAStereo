"""Validity-guided full-image disparity refinement for UnderwaterStereo.

MSC consumes a *pre-MSC* stereo disparity and frozen VAS guidance.  It never
hard-thresholds the validity map and never fabricates far depth: the output is
a continuous-valued disparity tensor that may contain sharp spatial jumps at
water/surface boundaries. Invalid/water pixels are supervised to zero disparity.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.uw.vas_features import (
    build_vas_feature_tensor,
    disparity_to_depth,
    pvis_boundary_score,
    pvis_valid_from_logits,
)
from core.uw.vas_head import VASHead


def _gn_groups(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class _ConvGNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


MSC_VARIANTS = ("legacy", "safe_v1", "learned_phi_v1")


class MSCRefiner(nn.Module):
    """Residual full-resolution disparity refiner conditioned on VAS ``V,B``.

    ``legacy`` retains scale/additive heads for old checkpoints; ``safe_v1``
    is an identity-initialized attenuation-only path. ``learned_phi_v1`` is a
    separate nonlinear soft-retention control: it sees only ``V,B`` and starts
    exactly at the fixed ``disp_raw * V`` baseline.
    """

    def __init__(
        self,
        max_disp: float = 192.0,
        hidden_channels: int = 32,
        num_blocks: int = 3,
        max_scale_delta: float = 0.99,
        max_additive_fraction: float = 0.25,
        variant: str = "legacy",
        safe_invalid_power: float = 2.0,
        safe_max_suppression: float = 1.0,
        phi_max_logit_delta: float = 6.0,
    ) -> None:
        super().__init__()
        if max_disp <= 0:
            raise ValueError("max_disp must be positive")
        if hidden_channels <= 0 or num_blocks <= 0:
            raise ValueError("hidden_channels and num_blocks must be positive")
        if variant not in MSC_VARIANTS:
            raise ValueError(f"unknown MSC variant {variant!r}; expected one of {MSC_VARIANTS}")
        if safe_invalid_power <= 0:
            raise ValueError("safe_invalid_power must be positive")
        if not 0 < safe_max_suppression <= 1:
            raise ValueError("safe_max_suppression must lie in (0, 1]")
        if phi_max_logit_delta <= 0:
            raise ValueError("phi_max_logit_delta must be positive")
        self.max_disp = float(max_disp)
        self.max_scale_delta = float(max_scale_delta)
        self.max_additive_fraction = float(max_additive_fraction)
        self.variant = str(variant)
        self.safe_invalid_power = float(safe_invalid_power)
        self.safe_max_suppression = float(safe_max_suppression)
        self.phi_max_logit_delta = float(phi_max_logit_delta)

        input_channels = 2 if self.variant == "learned_phi_v1" else 3
        layers: List[nn.Module] = [_ConvGNAct(input_channels, hidden_channels)]
        for _ in range(num_blocks - 1):
            layers.append(_ConvGNAct(hidden_channels, hidden_channels))
        self.trunk = nn.Sequential(*layers)
        if self.variant == "legacy":
            self.scale_head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
            self.delta_head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
            nn.init.zeros_(self.scale_head.weight)
            nn.init.zeros_(self.scale_head.bias)
            nn.init.zeros_(self.delta_head.weight)
            nn.init.zeros_(self.delta_head.bias)
        elif self.variant == "safe_v1":
            self.suppression_head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
            nn.init.zeros_(self.suppression_head.weight)
            nn.init.zeros_(self.suppression_head.bias)
        else:
            self.phi_residual_head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
            nn.init.zeros_(self.phi_residual_head.weight)
            nn.init.zeros_(self.phi_residual_head.bias)

    def forward(
        self,
        disp_raw: torch.Tensor,
        validity_prob: torch.Tensor,
        boundary_prob: torch.Tensor,
        return_debug: bool = False,
    ):
        if disp_raw.dim() != 4 or disp_raw.shape[1] != 1:
            raise ValueError(f"disp_raw must be [B,1,H,W]; got {tuple(disp_raw.shape)}")
        if validity_prob.shape != disp_raw.shape or boundary_prob.shape != disp_raw.shape:
            raise ValueError(
                "validity_prob and boundary_prob must match disp_raw; got "
                f"{tuple(validity_prob.shape)}, {tuple(boundary_prob.shape)}, "
                f"{tuple(disp_raw.shape)}"
            )

        raw = torch.nan_to_num(disp_raw.float(), nan=0.0, posinf=0.0, neginf=0.0)
        raw = raw.clamp_min(0.0)
        raw_norm = raw / self.max_disp
        validity = validity_prob.float().clamp(0.0, 1.0)
        boundary = boundary_prob.float().clamp(0.0, 1.0)
        if self.variant == "learned_phi_v1":
            # Keep raw disparity out of the calibration network. It appears
            # only in the final multiplicative retention operation.
            guidance = torch.cat([validity, boundary], dim=1)
        else:
            guidance = torch.cat([raw_norm, validity, boundary], dim=1)
        hidden = self.trunk(guidance)
        if self.variant == "legacy":
            scale = 1.0 + self.max_scale_delta * torch.tanh(self.scale_head(hidden))
            delta_norm = self.max_additive_fraction * torch.tanh(self.delta_head(hidden))
            refined = (raw_norm * scale + delta_norm).clamp_min(0.0) * self.max_disp
            debug = {
                "msc_scale": scale,
                "msc_delta_px": delta_norm * self.max_disp,
            }
        elif self.variant == "safe_v1":
            invalid_score = (1.0 - validity).pow(self.safe_invalid_power)
            valid_score = validity.pow(self.safe_invalid_power)
            invalid_confidence = invalid_score / (
                invalid_score + valid_score
            ).clamp_min(1e-6)
            signed_suppression = self.safe_max_suppression * torch.tanh(
                self.suppression_head(hidden)
            )
            candidate = raw * (1.0 - invalid_confidence * signed_suppression)
            refined = torch.minimum(candidate, raw).clamp_min(0.0)
            debug = {
                "msc_invalid_confidence": invalid_confidence,
                "msc_suppression": (
                    invalid_confidence * signed_suppression
                ).clamp(0.0, 1.0),
            }
        else:
            logit_delta = self.phi_max_logit_delta * torch.tanh(
                self.phi_residual_head(hidden)
            )
            base_for_logit = validity.clamp(1e-4, 1.0 - 1e-4)
            base_logit = torch.logit(base_for_logit)
            anchor = torch.sigmoid(base_logit)
            shifted = torch.sigmoid(base_logit + logit_delta)
            # Subtracting the same anchor makes the zero-initialized output
            # bit-exactly V, including V=0 and V=1 endpoints.
            phi = (validity + (shifted - anchor)).clamp(0.0, 1.0)
            refined = raw * phi
            debug = {
                "msc_phi": phi,
                "msc_phi_logit_delta": logit_delta,
            }
        if return_debug:
            return refined, debug
        return refined


class VASMSCRefinement(nn.Module):
    """Compose frozen VAS guidance with the trainable MSC disparity refiner."""

    def __init__(
        self,
        max_disp: float = 192.0,
        vas_hidden_channels: int = 32,
        vas_num_blocks: int = 3,
        vas_prior_valid: float = 0.9,
        msc_hidden_channels: int = 32,
        msc_num_blocks: int = 3,
        msc_variant: str = "legacy",
        msc_safe_invalid_power: float = 2.0,
        msc_safe_max_suppression: float = 1.0,
        msc_phi_max_logit_delta: float = 6.0,
        min_disp: float = 1e-3,
        cue_max_depth_m: float = 50.0,
        depth_grad_scale_m: float = 0.25,
        pvis_boundary_scale: float = 0.25,
        acoustic_residual_scale_m: float = 0.25,
        expand_membership_by: float = 0.0,
        detach_guidance: bool = True,
    ) -> None:
        super().__init__()
        self.vas_head = VASHead(
            hidden_channels=vas_hidden_channels,
            num_blocks=vas_num_blocks,
            prior_valid=vas_prior_valid,
        )
        self.refiner = MSCRefiner(
            max_disp=max_disp,
            hidden_channels=msc_hidden_channels,
            num_blocks=msc_num_blocks,
            variant=msc_variant,
            safe_invalid_power=msc_safe_invalid_power,
            safe_max_suppression=msc_safe_max_suppression,
            phi_max_logit_delta=msc_phi_max_logit_delta,
        )
        self.min_disp = float(min_disp)
        self.cue_max_depth_m = float(cue_max_depth_m)
        self.depth_grad_scale_m = float(depth_grad_scale_m)
        self.pvis_boundary_scale = float(pvis_boundary_scale)
        self.acoustic_residual_scale_m = float(acoustic_residual_scale_m)
        self.expand_membership_by = float(expand_membership_by)
        self.detach_guidance = bool(detach_guidance)

    def _guidance(
        self,
        disp_raw: torch.Tensor,
        semantic_logits: torch.Tensor,
        K_left: torch.Tensor,
        baseline_m: torch.Tensor,
        cones: List[List[Dict[str, Any]]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pvis_valid = pvis_valid_from_logits(semantic_logits).float()
        depth_for_vas = disparity_to_depth(
            disp_raw.float(),
            K_left,
            baseline_m,
            min_disp=self.min_disp,
            max_depth_m=self.cue_max_depth_m,
        ).float()
        features = build_vas_feature_tensor(
            P_vis_valid=pvis_valid,
            D=depth_for_vas,
            K_left=K_left,
            cones=cones,
            cone_proj_depth=depth_for_vas,
            depth_grad_scale_m=self.depth_grad_scale_m,
            pvis_boundary_scale=self.pvis_boundary_scale,
            acoustic_residual_scale_m=self.acoustic_residual_scale_m,
            max_depth_m=self.cue_max_depth_m,
            expand_membership_by=self.expand_membership_by,
        ).float()
        vas_logits, validity_prob = self.vas_head(features, return_prob=True)
        boundary_prob = pvis_boundary_score(validity_prob, scale=self.pvis_boundary_scale)
        return pvis_valid, depth_for_vas, vas_logits, validity_prob, boundary_prob

    def forward(
        self,
        disp_raw: torch.Tensor,
        semantic_logits: torch.Tensor,
        K_left: torch.Tensor,
        baseline_m: torch.Tensor,
        cones: Optional[List[List[Dict[str, Any]]]] = None,
        return_debug: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if K_left is None or baseline_m is None:
            raise ValueError("MSC requires K_left and baseline_m for VAS cue construction")
        batch_size = disp_raw.shape[0]
        if cones is None:
            cones = [[] for _ in range(batch_size)]
        if len(cones) != batch_size:
            raise ValueError(f"cones list length {len(cones)} != batch size {batch_size}")

        if self.detach_guidance:
            with torch.no_grad():
                pvis, depth, logits, validity, boundary = self._guidance(
                    disp_raw.detach(), semantic_logits.detach(), K_left, baseline_m, cones
                )
        else:
            pvis, depth, logits, validity, boundary = self._guidance(
                disp_raw, semantic_logits, K_left, baseline_m, cones
            )

        if return_debug:
            disp_msc, msc_debug = self.refiner(disp_raw, validity, boundary, return_debug=True)
        else:
            disp_msc = self.refiner(disp_raw, validity, boundary)
            msc_debug = {}
        result: Dict[str, torch.Tensor] = {
            "disp_raw": disp_raw,
            "disp_msc": disp_msc,
            "pvis_valid": pvis,
            "vas_logits": logits,
            "validity_prob": validity,
            "validity_boundary": boundary,
            "depth_for_vas": depth,
        }
        result.update(msc_debug)
        return result


def global_disparity_target(
    disp_gt: torch.Tensor,
    valid_gt: torch.Tensor,
    valid_disp: Optional[torch.Tensor] = None,
    min_disp: float = 0.0,
    max_disp: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """Build the full-image disparity target and mutually exclusive regions.

    Visible valid surfaces use their stereo ground truth.  Invalid/water pixels
    use target disparity zero.  Semantic-valid pixels without a finite positive
    disparity target are explicitly marked unknown and excluded from all loss
    and accuracy aggregates.
    """
    if disp_gt.dim() != 4 or disp_gt.shape[1] != 1:
        raise ValueError(f"disp_gt must be [B,1,H,W]; got {tuple(disp_gt.shape)}")
    if valid_gt.shape != disp_gt.shape:
        raise ValueError(f"valid_gt must match disp_gt; got {tuple(valid_gt.shape)}")
    semantic_valid = valid_gt > 0
    finite_positive = torch.isfinite(disp_gt) & (disp_gt > float(min_disp))
    if max_disp is not None:
        finite_positive = finite_positive & (disp_gt < float(max_disp))
    if valid_disp is not None:
        if valid_disp.shape != disp_gt.shape:
            raise ValueError("valid_disp must match disp_gt")
        finite_positive = finite_positive & (valid_disp > 0)
    surface = semantic_valid & finite_positive
    water = ~semantic_valid
    eval_mask = surface | water
    target = torch.where(surface, torch.nan_to_num(disp_gt, nan=0.0), torch.zeros_like(disp_gt))
    return {
        "target": target,
        "semantic_valid": semantic_valid,
        "surface": surface,
        "water": water,
        "eval_mask": eval_mask,
        "unknown": ~eval_mask,
    }


def boundary_band(valid_mask: torch.Tensor, radius: int = 3) -> torch.Tensor:
    """Return a symmetric boundary band around a binary validity mask."""
    if valid_mask.dim() != 4 or valid_mask.shape[1] != 1:
        raise ValueError(f"valid_mask must be [B,1,H,W]; got {tuple(valid_mask.shape)}")
    if radius < 0:
        raise ValueError("radius must be non-negative")
    if radius == 0:
        return torch.zeros_like(valid_mask, dtype=torch.bool)
    mask = valid_mask.float()
    kernel = 2 * int(radius) + 1
    maximum = F.max_pool2d(mask, kernel, stride=1, padding=radius)
    minimum = -F.max_pool2d(-mask, kernel, stride=1, padding=radius)
    return (maximum - minimum) > 0


REGIONAL_DISTANCE_BANDS = ((1, 2), (3, 4), (5, 8))


def prepare_regional_evaluation(
    disp_gt: torch.Tensor,
    valid_gt: torch.Tensor,
    valid_disp: Optional[torch.Tensor] = None,
    boundary_radius: int = 3,
    min_disp: float = 0.0,
    max_disp: Optional[float] = None,
) -> Dict[str, Any]:
    """Prepare target and region masks once for multiple prediction methods."""
    regions = global_disparity_target(
        disp_gt,
        valid_gt,
        valid_disp,
        min_disp=min_disp,
        max_disp=max_disp,
    )
    device = disp_gt.device
    semantic_valid = regions["semantic_valid"].to(device)
    masks: Dict[str, torch.Tensor] = {
        "all": regions["eval_mask"].to(device),
        "valid": regions["surface"].to(device),
        "water": regions["water"].to(device),
    }
    band = boundary_band(semantic_valid, boundary_radius)
    masks["boundary"] = band & masks["all"]
    masks["boundary_valid"] = band & masks["valid"]
    masks["boundary_water"] = band & masks["water"]

    # Grow a one-pixel semantic boundary iteratively. This computes all
    # Chebyshev-distance bands with small 3x3 operations instead of several
    # large max-pooling kernels on every prediction method.
    max_distance = max(high for _low, high in REGIONAL_DISTANCE_BANDS)
    distance_maps: Dict[int, torch.Tensor] = {}
    grown = boundary_band(semantic_valid, radius=1)
    distance_maps[1] = grown
    for distance in range(2, max_distance + 1):
        grown = F.max_pool2d(grown.float(), kernel_size=3, stride=1, padding=1) > 0
        distance_maps[distance] = grown
    masks["valid_interior"] = masks["valid"] & ~distance_maps[max_distance]
    masks["water_interior"] = masks["water"] & ~distance_maps[max_distance]
    for low, high in REGIONAL_DISTANCE_BANDS:
        inner = distance_maps[low - 1] if low > 1 else torch.zeros_like(distance_maps[high])
        ring = distance_maps[high] & ~inner
        token = f"d{low}_{high}"
        masks[f"valid_{token}"] = masks["valid"] & ring
        masks[f"water_{token}"] = masks["water"] & ring
    return {
        "target": regions["target"].detach(),
        "masks": masks,
        "mask_counts": {name: int(mask.sum().item()) for name, mask in masks.items()},
        "unknown_pixels": int(regions["unknown"].sum().item()),
    }


def _masked_smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    zero = pred.sum() * 0.0
    if not bool(mask.any()):
        return zero
    value = F.smooth_l1_loss(pred, target, beta=float(beta), reduction="none")
    weight = mask.to(dtype=value.dtype)
    return (value * weight).sum() / weight.sum().clamp_min(1.0)


def msc_loss(
    disp_pred: torch.Tensor,
    disp_gt: torch.Tensor,
    valid_gt: torch.Tensor,
    valid_disp: Optional[torch.Tensor] = None,
    validity_boundary: Optional[torch.Tensor] = None,
    validity_prob: Optional[torch.Tensor] = None,
    max_disp: float = 192.0,
    surface_weight: float = 2.0,
    water_weight: float = 1.0,
    boundary_weight: float = 0.4,
    smooth_weight: float = 0.05,
    boundary_radius: int = 3,
    barrier_strength: float = 4.0,
    affinity_strength: float = 8.0,
    disp_raw: Optional[torch.Tensor] = None,
    preserve_weight: float = 0.0,
    boundary_valid_weight: Optional[float] = None,
    boundary_water_weight: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Class-balanced MSC objective for global disparity prediction.

    All supervised terms operate on normalized disparity, so water area cannot
    dominate only because its raw disparity scale is large.  The smoothness
    term is blocked continuously by both the predicted VAS boundary and the
    soft same-validity affinity. This permits a sharp water/surface disparity
    jump without using a binary threshold. ``disp_raw`` enables a separate
    valid-surface identity penalty. Supplying either split boundary weight
    replaces the legacy combined-boundary contribution with two side-specific
    contributions.
    """
    if disp_pred.shape != disp_gt.shape:
        raise ValueError(f"disp_pred and disp_gt must match; got {tuple(disp_pred.shape)} vs {tuple(disp_gt.shape)}")
    if max_disp <= 0:
        raise ValueError("max_disp must be positive")
    regions = global_disparity_target(disp_gt, valid_gt, valid_disp)
    target = regions["target"].to(device=disp_pred.device, dtype=disp_pred.dtype)
    surface = regions["surface"].to(device=disp_pred.device)
    water = regions["water"].to(device=disp_pred.device)
    eval_mask = regions["eval_mask"].to(device=disp_pred.device)
    semantic_valid = regions["semantic_valid"].to(device=disp_pred.device)
    pred = torch.nan_to_num(disp_pred, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    pred_norm = pred / float(max_disp)
    target_norm = target / float(max_disp)
    beta = 1.0 / float(max_disp)

    surface_loss = _masked_smooth_l1(pred_norm, target_norm, surface, beta=beta)
    zero = pred_norm.sum() * 0.0
    water_loss = pred_norm[water].abs().mean() if bool(water.any()) else zero
    band = boundary_band(semantic_valid, radius=boundary_radius) & eval_mask
    boundary_loss = _masked_smooth_l1(pred_norm, target_norm, band, beta=beta)
    boundary_valid = band & surface
    boundary_water = band & water
    boundary_valid_loss = _masked_smooth_l1(
        pred_norm, target_norm, boundary_valid, beta=beta
    )
    boundary_water_loss = _masked_smooth_l1(
        pred_norm, target_norm, boundary_water, beta=beta
    )

    if disp_raw is None:
        if float(preserve_weight) != 0.0:
            raise ValueError("disp_raw is required when preserve_weight is non-zero")
        preserve_valid_loss = zero
    else:
        if disp_raw.shape != disp_pred.shape:
            raise ValueError("disp_raw must match disp_pred")
        raw = torch.nan_to_num(
            disp_raw.to(device=disp_pred.device, dtype=disp_pred.dtype),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min(0.0)
        preserve_error = (pred_norm - raw / float(max_disp)).abs()
        preserve_valid_loss = (
            preserve_error[surface].mean() if bool(surface.any()) else zero
        )

    if validity_boundary is None:
        boundary = torch.zeros_like(pred_norm)
    else:
        if validity_boundary.shape != disp_pred.shape:
            raise ValueError("validity_boundary must match disp_pred")
        boundary = validity_boundary.to(device=disp_pred.device, dtype=pred_norm.dtype).clamp(0.0, 1.0)
    if validity_prob is None:
        validity = torch.zeros_like(pred_norm)
        use_affinity = False
    else:
        if validity_prob.shape != disp_pred.shape:
            raise ValueError("validity_prob must match disp_pred")
        validity = validity_prob.to(device=disp_pred.device, dtype=pred_norm.dtype).clamp(0.0, 1.0)
        use_affinity = True
    dx = (pred_norm[..., :, 1:] - pred_norm[..., :, :-1]).abs()
    dy = (pred_norm[..., 1:, :] - pred_norm[..., :-1, :]).abs()
    pair_x = eval_mask[..., :, 1:] & eval_mask[..., :, :-1]
    pair_y = eval_mask[..., 1:, :] & eval_mask[..., :-1, :]
    boundary_x = torch.maximum(boundary[..., :, 1:], boundary[..., :, :-1])
    boundary_y = torch.maximum(boundary[..., 1:, :], boundary[..., :-1, :])
    if use_affinity:
        affinity_x = torch.exp(
            -float(affinity_strength)
            * (validity[..., :, 1:] - validity[..., :, :-1]).abs()
        )
        affinity_y = torch.exp(
            -float(affinity_strength)
            * (validity[..., 1:, :] - validity[..., :-1, :]).abs()
        )
    else:
        affinity_x = torch.ones_like(boundary_x)
        affinity_y = torch.ones_like(boundary_y)
    weight_x = (
        pair_x.to(pred_norm.dtype)
        * torch.exp(-float(barrier_strength) * boundary_x)
        * affinity_x
    )
    weight_y = (
        pair_y.to(pred_norm.dtype)
        * torch.exp(-float(barrier_strength) * boundary_y)
        * affinity_y
    )
    smooth_x = (dx * weight_x).sum() / weight_x.sum().clamp_min(1.0)
    smooth_y = (dy * weight_y).sum() / weight_y.sum().clamp_min(1.0)
    smooth_loss = smooth_x + smooth_y

    split_boundary = boundary_valid_weight is not None or boundary_water_weight is not None
    if split_boundary:
        boundary_contribution = (
            float(boundary_valid_weight or 0.0) * boundary_valid_loss
            + float(boundary_water_weight or 0.0) * boundary_water_loss
        )
    else:
        boundary_contribution = float(boundary_weight) * boundary_loss
    total = (
        float(surface_weight) * surface_loss
        + float(water_weight) * water_loss
        + boundary_contribution
        + float(preserve_weight) * preserve_valid_loss
        + float(smooth_weight) * smooth_loss
    )
    parts = {
        "total": float(total.detach().cpu()),
        "surface": float(surface_loss.detach().cpu()),
        "water": float(water_loss.detach().cpu()),
        "boundary": float(boundary_loss.detach().cpu()),
        "boundary_valid": float(boundary_valid_loss.detach().cpu()),
        "boundary_water": float(boundary_water_loss.detach().cpu()),
        "preserve_valid": float(preserve_valid_loss.detach().cpu()),
        "smooth": float(smooth_loss.detach().cpu()),
        "surface_pixels": float(surface.sum().detach().cpu()),
        "water_pixels": float(water.sum().detach().cpu()),
        "unknown_pixels": float((~eval_mask).sum().detach().cpu()),
    }
    return total, parts


class RegionalDisparityAccumulator:
    """Pixel-weighted disparity metrics for valid, water, and full-image regions."""

    REGION_SCHEMA_VERSION = 3
    DISTANCE_BANDS = REGIONAL_DISTANCE_BANDS
    REGION_NAMES = (
        "all",
        "valid",
        "water",
        "boundary",
        "boundary_valid",
        "boundary_water",
        "valid_interior",
        "water_interior",
        "valid_d1_2",
        "water_d1_2",
        "valid_d3_4",
        "water_d3_4",
        "valid_d5_8",
        "water_d5_8",
    )

    def __init__(self, bad_thresholds: Iterable[float] = (1.0, 3.0), boundary_radius: int = 3) -> None:
        self.bad_thresholds = tuple(float(value) for value in bad_thresholds)
        self.boundary_radius = int(boundary_radius)
        self.totals: Dict[str, float] = defaultdict(float)
        self.frames = 0

    def update(
        self,
        disp_pred: torch.Tensor,
        disp_gt: torch.Tensor,
        valid_gt: torch.Tensor,
        valid_disp: Optional[torch.Tensor] = None,
        prepared: Optional[Dict[str, Any]] = None,
    ) -> None:
        pred = torch.nan_to_num(disp_pred.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        if prepared is None:
            prepared = prepare_regional_evaluation(
                disp_gt, valid_gt, valid_disp, boundary_radius=self.boundary_radius
            )
        target = prepared["target"].to(pred.device, dtype=pred.dtype)
        if target.shape != pred.shape:
            raise ValueError("prepared regional target must match disp_pred")
        signed_error = pred - target
        error = signed_error.abs()
        masks = prepared["masks"]
        if set(masks) != set(self.REGION_NAMES):
            raise ValueError("prepared regional masks do not match accumulator schema")
        for name, mask in masks.items():
            mask = mask.to(pred.device)
            count = int(prepared["mask_counts"][name])
            self.totals[f"{name}_pixels"] += count
            if count == 0:
                continue
            self.totals[f"{name}_abs_error"] += float(error[mask].sum().item())
            self.totals[f"{name}_signed_error"] += float(
                signed_error[mask].sum().item()
            )
            for threshold in self.bad_thresholds:
                suffix = f"bad{threshold:g}"
                self.totals[f"{name}_{suffix}_count"] += float((error[mask] > threshold).sum().item())
        self.totals["unknown_pixels"] += int(prepared["unknown_pixels"])
        self.frames += int(disp_pred.shape[0])

    def compute(self) -> Dict[str, float]:
        result: Dict[str, float] = {"frames": int(self.frames)}
        for name in self.REGION_NAMES:
            pixels = int(self.totals[f"{name}_pixels"])
            result[f"{name}_pixels"] = pixels
            result[f"{name}_EPE"] = self.totals[f"{name}_abs_error"] / max(pixels, 1)
            # Positive bias means disparity is over-estimated; negative bias
            # means the prediction has drifted toward zero/far depth.
            result[f"{name}_bias"] = self.totals[f"{name}_signed_error"] / max(
                pixels, 1
            )
            for threshold in self.bad_thresholds:
                suffix = f"bad{threshold:g}"
                result[f"{name}_{suffix}"] = self.totals[f"{name}_{suffix}_count"] / max(pixels, 1)
        result["water_mean_disp"] = result["water_EPE"]
        result["unknown_pixels"] = int(self.totals["unknown_pixels"])
        return result

    def state_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable accumulator state for resumable audits."""
        return {
            "region_schema_version": self.REGION_SCHEMA_VERSION,
            "bad_thresholds": list(self.bad_thresholds),
            "boundary_radius": int(self.boundary_radius),
            "totals": dict(self.totals),
            "frames": int(self.frames),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        schema = int(state.get("region_schema_version", 1))
        if schema != self.REGION_SCHEMA_VERSION:
            raise ValueError(
                f"regional metric state schema {schema} != {self.REGION_SCHEMA_VERSION}"
            )
        thresholds = tuple(float(value) for value in state["bad_thresholds"])
        radius = int(state["boundary_radius"])
        if thresholds != self.bad_thresholds or radius != self.boundary_radius:
            raise ValueError("regional metric state configuration mismatch")
        self.totals = defaultdict(
            float,
            {str(key): float(value) for key, value in state.get("totals", {}).items()},
        )
        self.frames = int(state.get("frames", 0))


class ValidityAccumulator:
    """Pixel-weighted VAS metrics at one fixed threshold."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = float(threshold)
        self.totals: Dict[str, int] = defaultdict(int)

    def update(self, validity_prob: torch.Tensor, valid_gt: torch.Tensor) -> None:
        if validity_prob.shape != valid_gt.shape:
            raise ValueError("validity_prob and valid_gt must share shape")
        gt_valid = valid_gt.detach() > 0
        pred_valid = (validity_prob.detach() >= self.threshold) & torch.isfinite(validity_prob.detach())
        gt_invalid = ~gt_valid
        self.totals["tp_valid"] += int((gt_valid & pred_valid).sum().item())
        self.totals["fp_valid"] += int((gt_invalid & pred_valid).sum().item())
        self.totals["fn_valid"] += int((gt_valid & ~pred_valid).sum().item())
        self.totals["tp_invalid"] += int((gt_invalid & ~pred_valid).sum().item())
        self.totals["fp_invalid"] += int((gt_valid & ~pred_valid).sum().item())
        self.totals["n_valid"] += int(gt_valid.sum().item())
        self.totals["n_invalid"] += int(gt_invalid.sum().item())

    def compute(self) -> Dict[str, float]:
        t = self.totals
        valid_iou = t["tp_valid"] / max(t["tp_valid"] + t["fp_valid"] + t["fn_valid"], 1)
        invalid_iou = t["tp_invalid"] / max(t["tp_invalid"] + t["fp_invalid"] + t["fp_valid"], 1)
        return {
            "HR": t["fp_valid"] / max(t["n_invalid"], 1),
            "CR": t["tp_valid"] / max(t["n_valid"], 1),
            "valid_mIoU": 0.5 * (valid_iou + invalid_iou),
            "invalid_recall": t["tp_invalid"] / max(t["n_invalid"], 1),
            "invalid_precision": t["tp_invalid"] / max(t["tp_invalid"] + t["fp_invalid"], 1),
            "valid_iou": valid_iou,
            "invalid_iou": invalid_iou,
        }

    def state_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable accumulator state for resumable audits."""
        return {
            "threshold": float(self.threshold),
            "totals": dict(self.totals),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not math.isclose(float(state["threshold"]), self.threshold):
            raise ValueError("validity metric threshold mismatch")
        self.totals = defaultdict(
            int,
            {str(key): int(value) for key, value in state.get("totals", {}).items()},
        )


__all__ = [
    "MSC_VARIANTS",
    "MSCRefiner",
    "VASMSCRefinement",
    "global_disparity_target",
    "boundary_band",
    "prepare_regional_evaluation",
    "msc_loss",
    "RegionalDisparityAccumulator",
    "ValidityAccumulator",
]
