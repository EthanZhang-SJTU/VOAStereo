"""Feature maps for visual-stereo-acoustic validity selection (VAS).

The paper-facing compact contract consumes exactly three cues: frozen P_vis
validity, acoustic first-return shell support, and stereo feature residual L1.
The original seven-channel builder remains available for legacy MSC checkpoint
compatibility.

The VAS stage is intentionally kept separate from the stand-alone P_vis
training path.  The legacy path consumes already available UW outputs:

* P_vis_valid from the frozen semantic/P_vis decoder.
* D_raw, the current dense metric depth from the stereo branch.
* Ultrasonic cone readings in the same list-of-list format used by BCA.

Channel order for ``build_vas_feature_tensor``:

0. pvis_valid
1. depth_grad
2. pvis_boundary
3. u_abs_residual
4. u_pos_residual
5. u_hit_mask
6. u_nohit

``u_nohit`` is currently a zero placeholder because OceanSimUW filters
invalid/no-return readings before they reach the model.  The channel is
kept in the contract so a future dataloader extension can expose silent
cone evidence without changing the VAS head shape.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from core.uw.beam_cone import _backproject_grid, project_beam_cone


VAS_FEATURE_NAMES = (
    "pvis_valid",
    "depth_grad",
    "pvis_boundary",
    "u_abs_residual",
    "u_pos_residual",
    "u_hit_mask",
    "u_nohit",
)

# Compact paper-facing VAS contract.  The three channels correspond one-to-one
# with the visual (V), acoustic (A), and stereo-structural (S) cue families.
COMPACT_VAS_CONTRACT = "compact_vas_v2"
COMPACT_VAS_FEATURE_NAMES = (
    "pvis_valid",
    "acoustic_shell_support",
    "stereo_feature_residual_l1",
)
COMPACT_VAS_VARIANT_MASKS = {
    "V": (1.0, 0.0, 0.0),
    "VA": (1.0, 1.0, 0.0),
    "VS": (1.0, 0.0, 1.0),
    "VAS": (1.0, 1.0, 1.0),
}


def _require_b1hw(name: str, value: torch.Tensor) -> None:
    if value.dim() != 4 or value.shape[1] != 1:
        raise ValueError(f"{name} must be [B,1,H,W]; got {tuple(value.shape)}")


def _sanitize_depth(D: torch.Tensor, max_depth_m: Optional[float] = None) -> torch.Tensor:
    _require_b1hw("D", D)
    depth = torch.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
    depth = depth.clamp_min(0.0)
    if max_depth_m is not None:
        depth = depth.clamp_max(float(max_depth_m))
    return depth


def _gradient_l1(x: torch.Tensor) -> torch.Tensor:
    """One-sided L1 image gradient with the same shape as ``x``."""
    _require_b1hw("x", x)
    gx = torch.zeros_like(x)
    gy = torch.zeros_like(x)
    gx[..., :, 1:] = (x[..., :, 1:] - x[..., :, :-1]).abs()
    gy[..., 1:, :] = (x[..., 1:, :] - x[..., :-1, :]).abs()
    return gx + gy


def pvis_valid_from_logits(semantic_logits: torch.Tensor) -> torch.Tensor:
    """Convert UnderwaterStereo semantic logits to P(valid surface).

    The existing semantic decoder uses class 0 for invalid/invisible water
    and class 1 for valid visible surface.  A one-channel tensor is treated
    as a direct valid logit for convenience in tests and ablations.
    """
    if semantic_logits.dim() != 4:
        raise ValueError(
            f"semantic_logits must be [B,C,H,W]; got {tuple(semantic_logits.shape)}"
        )
    if semantic_logits.shape[1] == 1:
        return torch.sigmoid(semantic_logits)
    if semantic_logits.shape[1] == 2:
        return torch.softmax(semantic_logits.float(), dim=1)[:, 1:2].to(semantic_logits.dtype)
    raise ValueError(
        "semantic_logits must have either 1 valid-logit channel or 2 semantic channels"
    )


def disparity_to_depth(
    disp: torch.Tensor,
    K_left: torch.Tensor,
    baseline_m: torch.Tensor,
    min_disp: float = 1e-3,
    max_depth_m: Optional[float] = None,
) -> torch.Tensor:
    """Convert full-resolution disparity to metric z-depth in metres."""
    _require_b1hw("disp", disp)
    B = disp.shape[0]
    if K_left.shape != (B, 3, 3):
        raise ValueError(f"K_left must be [B,3,3]; got {tuple(K_left.shape)}")
    if baseline_m.numel() == 1:
        baseline = baseline_m.reshape(1).expand(B)
    elif baseline_m.shape == (B,):
        baseline = baseline_m
    else:
        raise ValueError(f"baseline_m must be scalar or [B]; got {tuple(baseline_m.shape)}")

    K = K_left.to(device=disp.device, dtype=disp.dtype)
    baseline = baseline.to(device=disp.device, dtype=disp.dtype).view(B, 1, 1, 1)
    fx = K[:, 0, 0].view(B, 1, 1, 1)
    valid = torch.isfinite(disp) & (disp > float(min_disp))
    safe_disp = torch.where(valid, disp, torch.full_like(disp, float(min_disp)))
    depth = (fx * baseline) / safe_disp
    depth = torch.where(valid, depth, torch.zeros_like(depth))
    if max_depth_m is not None:
        depth = depth.clamp_max(float(max_depth_m))
    return depth


def depth_gradient(
    D: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    scale_m: float = 0.25,
    max_depth_m: Optional[float] = None,
) -> torch.Tensor:
    """Normalised local depth discontinuity cue in [0, 1]."""
    depth = _sanitize_depth(D, max_depth_m=max_depth_m)
    grad = _gradient_l1(depth)
    if mask is not None:
        _require_b1hw("mask", mask)
        grad = grad * mask.to(device=grad.device, dtype=grad.dtype)
    return (grad / max(float(scale_m), 1e-6)).clamp(0.0, 1.0)


def pvis_boundary_score(
    P_vis_valid: torch.Tensor,
    scale: float = 0.25,
) -> torch.Tensor:
    """Boundary cue from the spatial gradient of P(valid surface)."""
    _require_b1hw("P_vis_valid", P_vis_valid)
    p = P_vis_valid.clamp(0.0, 1.0)
    return (_gradient_l1(p) / max(float(scale), 1e-6)).clamp(0.0, 1.0)


def acoustic_residual_maps(
    D: torch.Tensor,
    K_left: torch.Tensor,
    cones: List[List[Dict[str, Any]]],
    cone_proj_depth: Optional[torch.Tensor] = None,
    residual_scale_m: float = 0.25,
    max_depth_m: Optional[float] = None,
    expand_membership_by: float = 0.0,
    include_nohit: bool = True,
) -> Dict[str, torch.Tensor]:
    """Build ultrasonic residual maps for VAS.

    For every predicted 3-D point inside a cone, the signed residual is
    ``range_to_sensor - d_meas``.  If cones overlap, the cone with the
    smallest absolute residual owns the pixel.  Maps are zero outside all
    valid cones.
    """
    _require_b1hw("D", D)
    B, _, H, W = D.shape
    if K_left.shape != (B, 3, 3):
        raise ValueError(f"K_left must be [B,3,3]; got {tuple(K_left.shape)}")
    if len(cones) != B:
        raise ValueError(f"cones list length {len(cones)} != batch size {B}")

    device = D.device
    dtype = D.dtype
    K = K_left.to(device=device, dtype=dtype)
    depth = _sanitize_depth(D, max_depth_m=max_depth_m)
    membership_depth = (
        _sanitize_depth(cone_proj_depth, max_depth_m=max_depth_m)
        if cone_proj_depth is not None
        else depth
    )

    masks = project_beam_cone(
        membership_depth,
        K,
        cones,
        expand_membership_by=float(expand_membership_by),
    )
    Xn, Yn = _backproject_grid(K, H, W, device, dtype)
    X = Xn * depth[:, 0]
    Y = Yn * depth[:, 0]
    Z = depth[:, 0]

    best_key = torch.full((B, H, W), float("inf"), device=device, dtype=dtype)
    best_abs = torch.zeros((B, H, W), device=device, dtype=dtype)
    best_signed = torch.zeros((B, H, W), device=device, dtype=dtype)
    hit = torch.zeros((B, H, W), device=device, dtype=torch.bool)

    for b in range(B):
        if not cones[b]:
            continue
        for cone, mask in zip(cones[b], masks[b]):
            if mask.numel() == 0 or not mask.any():
                continue
            omega = float(cone.get("omega", 1.0))
            if omega <= 0:
                continue
            center = torch.as_tensor(cone["center_m"], device=device, dtype=dtype)
            d_meas = torch.as_tensor(float(cone["d_meas"]), device=device, dtype=dtype)
            vx = X[b] - center[0]
            vy = Y[b] - center[1]
            vz = Z[b] - center[2]
            ranges = torch.sqrt(vx * vx + vy * vy + vz * vz + 1e-12)
            signed = ranges - d_meas
            abs_res = signed.abs()
            update = mask & (abs_res.detach() < best_key[b])
            if not update.any():
                continue
            best_key[b][update] = abs_res.detach()[update]
            best_abs[b][update] = abs_res[update]
            best_signed[b][update] = signed[update]
            hit[b][update] = True

    hit_f = hit.unsqueeze(1).to(dtype=dtype)
    denom = max(float(residual_scale_m), 1e-6)
    u_abs = (best_abs.unsqueeze(1) / denom).clamp(0.0, 1.0) * hit_f
    u_pos = (best_signed.clamp_min(0.0).unsqueeze(1) / denom).clamp(0.0, 1.0) * hit_f
    u_nohit = torch.zeros_like(u_abs) if include_nohit else torch.empty(0, device=device)

    return {
        "u_abs_residual": u_abs,
        "u_pos_residual": u_pos,
        "u_hit_mask": hit_f,
        "u_nohit": u_nohit,
        "u_abs_residual_m": best_abs.unsqueeze(1) * hit_f,
        "u_signed_residual_m": best_signed.unsqueeze(1) * hit_f,
    }


def normalize_feature_residual_l1(
    residual_l1: torch.Tensor,
    quantile: float = 0.95,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Robustly normalise the full-resolution stereo feature residual.

    A per-frame quantile keeps the cue bounded and reproducible without
    introducing dataset-specific learned calibration parameters.
    """
    _require_b1hw("residual_l1", residual_l1)
    q = float(quantile)
    if not 0.0 < q <= 1.0:
        raise ValueError(f"quantile must be in (0,1]; got {quantile}")
    residual = torch.nan_to_num(
        residual_l1.float(), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min(0.0)
    scale = torch.quantile(residual.flatten(2), q, dim=2, keepdim=True)
    scale = scale.view(residual.shape[0], 1, 1, 1).clamp_min(float(eps))
    return (residual / scale).clamp(0.0, 1.0).to(residual_l1.dtype)


def acoustic_shell_support(
    residual_maps: Dict[str, torch.Tensor],
    residual_scale_m: float = 0.25,
) -> torch.Tensor:
    """Convert unsigned return residual into one bounded acoustic cue.

    The hit mask is folded into the score, so pixels outside active cones have
    zero support while points on the measured first-return shell approach one.
    """
    if "u_abs_residual_m" not in residual_maps or "u_hit_mask" not in residual_maps:
        raise KeyError("residual_maps must contain u_abs_residual_m and u_hit_mask")
    residual_m = residual_maps["u_abs_residual_m"]
    hit = residual_maps["u_hit_mask"].to(
        device=residual_m.device, dtype=residual_m.dtype
    )
    scale = max(float(residual_scale_m), 1e-6)
    return hit * torch.exp(-residual_m.clamp_min(0.0) / scale)


def build_compact_vas_feature_tensor(
    P_vis_valid: torch.Tensor,
    D: torch.Tensor,
    K_left: torch.Tensor,
    cones: List[List[Dict[str, Any]]],
    stereo_feature_residual_l1: torch.Tensor,
    cone_proj_depth: Optional[torch.Tensor] = None,
    acoustic_residual_scale_m: float = 0.25,
    stereo_residual_quantile: float = 0.95,
    max_depth_m: Optional[float] = None,
    expand_membership_by: float = 0.0,
    variant: str = "VAS",
    return_maps: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
    """Assemble the three-channel V-A-S tensor for one ablation variant."""
    _require_b1hw("P_vis_valid", P_vis_valid)
    _require_b1hw("D", D)
    _require_b1hw("stereo_feature_residual_l1", stereo_feature_residual_l1)
    if P_vis_valid.shape != D.shape or P_vis_valid.shape != stereo_feature_residual_l1.shape:
        raise ValueError(
            "P_vis_valid, D and stereo_feature_residual_l1 must share shape; got "
            f"{tuple(P_vis_valid.shape)}, {tuple(D.shape)}, "
            f"{tuple(stereo_feature_residual_l1.shape)}"
        )
    variant = str(variant).upper()
    if variant not in COMPACT_VAS_VARIANT_MASKS:
        raise ValueError(
            f"unknown compact VAS variant {variant!r}; "
            f"choose from {tuple(COMPACT_VAS_VARIANT_MASKS)}"
        )

    residual_maps = acoustic_residual_maps(
        D=D,
        K_left=K_left,
        cones=cones,
        cone_proj_depth=cone_proj_depth,
        residual_scale_m=acoustic_residual_scale_m,
        max_depth_m=max_depth_m,
        expand_membership_by=expand_membership_by,
        include_nohit=False,
    )
    maps: Dict[str, torch.Tensor] = {
        "pvis_valid": P_vis_valid.clamp(0.0, 1.0),
        "acoustic_shell_support": acoustic_shell_support(
            residual_maps, residual_scale_m=acoustic_residual_scale_m
        ),
        "stereo_feature_residual_l1": normalize_feature_residual_l1(
            stereo_feature_residual_l1, quantile=stereo_residual_quantile
        ),
    }
    mask = torch.as_tensor(
        COMPACT_VAS_VARIANT_MASKS[variant],
        device=D.device,
        dtype=D.dtype,
    ).view(1, len(COMPACT_VAS_FEATURE_NAMES), 1, 1)
    features = torch.cat(
        [maps[name].to(dtype=D.dtype) for name in COMPACT_VAS_FEATURE_NAMES], dim=1
    ) * mask
    maps.update(residual_maps)
    maps["variant_mask"] = mask
    if return_maps:
        return features, maps
    return features


def build_vas_feature_tensor(
    P_vis_valid: torch.Tensor,
    D: torch.Tensor,
    K_left: torch.Tensor,
    cones: List[List[Dict[str, Any]]],
    cone_proj_depth: Optional[torch.Tensor] = None,
    depth_grad_scale_m: float = 0.25,
    pvis_boundary_scale: float = 0.25,
    acoustic_residual_scale_m: float = 0.25,
    max_depth_m: Optional[float] = None,
    expand_membership_by: float = 0.0,
    return_maps: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
    """Assemble the canonical 7-channel VAS input tensor."""
    _require_b1hw("P_vis_valid", P_vis_valid)
    _require_b1hw("D", D)
    if P_vis_valid.shape != D.shape:
        raise ValueError(
            f"P_vis_valid and D must share shape; got {tuple(P_vis_valid.shape)} "
            f"vs {tuple(D.shape)}"
        )

    p = P_vis_valid.clamp(0.0, 1.0)
    maps: Dict[str, torch.Tensor] = {
        "pvis_valid": p,
        "depth_grad": depth_gradient(D, scale_m=depth_grad_scale_m, max_depth_m=max_depth_m),
        "pvis_boundary": pvis_boundary_score(p, scale=pvis_boundary_scale),
    }
    maps.update(
        acoustic_residual_maps(
            D=D,
            K_left=K_left,
            cones=cones,
            cone_proj_depth=cone_proj_depth,
            residual_scale_m=acoustic_residual_scale_m,
            max_depth_m=max_depth_m,
            expand_membership_by=expand_membership_by,
            include_nohit=True,
        )
    )
    features = torch.cat([maps[name] for name in VAS_FEATURE_NAMES], dim=1)
    if return_maps:
        return features, maps
    return features


__all__ = [
    "VAS_FEATURE_NAMES",
    "COMPACT_VAS_CONTRACT",
    "COMPACT_VAS_FEATURE_NAMES",
    "COMPACT_VAS_VARIANT_MASKS",
    "pvis_valid_from_logits",
    "disparity_to_depth",
    "depth_gradient",
    "pvis_boundary_score",
    "acoustic_residual_maps",
    "normalize_feature_residual_l1",
    "acoustic_shell_support",
    "build_compact_vas_feature_tensor",
    "build_vas_feature_tensor",
]
