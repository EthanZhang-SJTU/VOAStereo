"""Diagnostic controls for validity-guided cost-volume isolation.

These functions do not define the final invalid-pixel policy.  They operate on
the pre-aggregation stereo cost volume solely to test whether water-side
matching evidence changes valid-surface disparity.  Water disparity remains
unconstrained and is handled by the deployed validity output downstream.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


COST_PERTURBATIONS = ("none", "shuffle", "mean", "noise")
COST_GUIDES = ("none", "pvis", "vas", "oracle")
VGCI_DEFAULT_STRENGTH = 0.75
VGCI_DEFAULT_GAMMA = 0.5


def _require_volume(volume: torch.Tensor) -> None:
    if volume.ndim != 5:
        raise ValueError(f"cost volume must be [B,C,D,H,W], got {tuple(volume.shape)}")
    if not volume.is_floating_point():
        raise TypeError("cost volume must be floating point")


def resize_validity(
    validity: torch.Tensor,
    size: Tuple[int, int],
) -> torch.Tensor:
    """Resize a Bx1xHxW validity probability with area preservation."""
    if validity.ndim != 4 or validity.shape[1] != 1:
        raise ValueError(f"validity must be [B,1,H,W], got {tuple(validity.shape)}")
    value = torch.nan_to_num(validity.float(), nan=0.5).clamp(0.0, 1.0)
    if value.shape[-2:] != tuple(size):
        value = F.interpolate(value, size=size, mode="area")
    return value


def pvis_validity(semantic_logits: torch.Tensor) -> torch.Tensor:
    """Return the semantic valid-surface probability from two-class logits.

    This helper is retained for diagnostic cost-barrier controls; the
    paper-facing VAS path uses the strictly validated compact checkpoint.
    """
    if semantic_logits.ndim != 4 or semantic_logits.shape[1] != 2:
        raise ValueError(
            "semantic_logits must be [B,2,H,W] with class 1 denoting valid surface"
        )
    return torch.softmax(semantic_logits.float(), dim=1)[:, 1:2]


def barrier_weight(
    validity: torch.Tensor,
    gamma: float = 1.0,
    strength: float = 1.0,
) -> torch.Tensor:
    """Confidence-aware water membership used only for cost isolation.

    The weight is zero at an uncertain validity of 0.5 and approaches one for
    confidently invalid pixels.  Confident valid pixels always remain zero.
    """
    if gamma <= 0:
        raise ValueError("barrier gamma must be positive")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("barrier strength must lie in [0,1]")
    validity = torch.nan_to_num(validity.float(), nan=0.5).clamp(0.0, 1.0)
    invalid_confidence = (1.0 - 2.0 * validity).clamp(0.0, 1.0).pow(float(gamma))
    return (float(strength) * invalid_confidence).clamp(0.0, 1.0)


def water_mask(validity: torch.Tensor, max_valid_fraction: float = 0.1) -> torch.Tensor:
    """Select confidently water-only low-resolution cells for perturbation."""
    if not 0.0 <= max_valid_fraction < 1.0:
        raise ValueError("max_valid_fraction must lie in [0,1)")
    return validity <= float(max_valid_fraction)


def perturb_water_cost(
    volume: torch.Tensor,
    validity: torch.Tensor,
    mode: str,
    seed: int = 0,
    max_valid_fraction: float = 0.1,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Counterfactually change only confident-water spatial cells."""
    _require_volume(volume)
    if mode not in COST_PERTURBATIONS:
        raise ValueError(f"unknown cost perturbation {mode!r}")
    validity = resize_validity(validity, volume.shape[-2:]).to(volume.device)
    mask = water_mask(validity, max_valid_fraction=max_valid_fraction)
    changed = volume.clone()
    eligible_total = 0
    changed_total = 0
    for batch_index in range(volume.shape[0]):
        spatial = mask[batch_index, 0].reshape(-1)
        indices = spatial.nonzero(as_tuple=False).flatten()
        eligible_total += int(indices.numel())
        if mode == "none" or indices.numel() == 0:
            continue
        changed_total += int(indices.numel())
        flat = volume[batch_index].reshape(volume.shape[1], volume.shape[2], -1)
        selected = flat.index_select(2, indices)
        if mode == "shuffle":
            generator = torch.Generator(device=volume.device)
            generator.manual_seed(int(seed) + 104729 * batch_index)
            order = torch.randperm(indices.numel(), generator=generator, device=volume.device)
            replacement = selected.index_select(2, order)
        elif mode == "mean":
            replacement = selected.mean(dim=2, keepdim=True).expand_as(selected)
        else:
            generator = torch.Generator(device=volume.device)
            generator.manual_seed(int(seed) + 104729 * batch_index)
            mean = selected.mean(dim=2, keepdim=True)
            std = selected.std(dim=2, keepdim=True, unbiased=False).clamp_min(1e-6)
            noise = torch.randn(
                selected.shape,
                generator=generator,
                device=volume.device,
                dtype=volume.dtype,
            )
            replacement = mean + std * noise
        changed_flat = changed[batch_index].reshape(volume.shape[1], volume.shape[2], -1)
        changed_flat.index_copy_(2, indices, replacement)
    return changed, {
        "eligible_water_cells": float(eligible_total),
        "perturbed_cells": float(changed_total),
        "perturbed_fraction": float(changed_total)
        / max(volume.shape[0] * volume.shape[-2] * volume.shape[-1], 1),
    }


def isolate_water_cost(
    volume: torch.Tensor,
    validity: torch.Tensor,
    gamma: float = 1.0,
    strength: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Replace water evidence by an entity-derived null cost.

    The null tensor is the validity-weighted spatial mean for every channel and
    disparity bin.  It contains no water-side matching content and is not zero,
    avoiding the false interpretation that zero cost means a perfect match.
    """
    _require_volume(volume)
    validity = resize_validity(validity, volume.shape[-2:]).to(
        device=volume.device, dtype=volume.dtype
    )
    valid_weight = validity.unsqueeze(2)
    denominator = valid_weight.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    null_cost = (volume * valid_weight).sum(dim=(-2, -1), keepdim=True) / denominator
    replacement = barrier_weight(validity, gamma=gamma, strength=strength).to(
        device=volume.device, dtype=volume.dtype
    ).unsqueeze(2)
    isolated = volume + replacement * (null_cost - volume)
    return isolated, {
        "validity": validity,
        "replacement_weight": replacement.squeeze(2),
        "null_cost": null_cost,
    }


def apply_vgci(
    volume: torch.Tensor,
    validity: torch.Tensor,
    strength: float = VGCI_DEFAULT_STRENGTH,
    gamma: float = VGCI_DEFAULT_GAMMA,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Apply the production Validity-Guided Cost Isolation operator.

    Unlike the counterfactual audit controls below, this path accepts only a
    frozen VAS validity field and never perturbs matching evidence.
    """
    isolated, info = isolate_water_cost(
        volume,
        validity,
        gamma=float(gamma),
        strength=float(strength),
    )
    return isolated, {
        **info,
        "strength": torch.as_tensor(float(strength), device=volume.device),
        "gamma": torch.as_tensor(float(gamma), device=volume.device),
    }


def apply_cost_control(
    volume: torch.Tensor,
    semantic_logits: torch.Tensor,
    control: Optional[Dict[str, object]] = None,
    oracle_validity: Optional[torch.Tensor] = None,
    external_validity: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Apply a registered perturbation and optional source-isolation barrier."""
    _require_volume(volume)
    config = dict(control or {})
    guide_name = str(config.get("guide", "none"))
    perturbation = str(config.get("perturbation", "none"))
    if guide_name not in COST_GUIDES:
        raise ValueError(f"unknown cost guide {guide_name!r}")
    if perturbation not in COST_PERTURBATIONS:
        raise ValueError(f"unknown cost perturbation {perturbation!r}")

    pvis = resize_validity(pvis_validity(semantic_logits), volume.shape[-2:]).to(volume.device)
    if oracle_validity is not None:
        oracle = resize_validity(oracle_validity, volume.shape[-2:]).to(volume.device)
    else:
        oracle = None
    if external_validity is not None:
        external = resize_validity(external_validity, volume.shape[-2:]).to(volume.device)
    else:
        external = None
    perturb_guide = oracle if oracle is not None else pvis
    controlled, perturb_info = perturb_water_cost(
        volume,
        perturb_guide,
        mode=perturbation,
        seed=int(config.get("seed", 0)),
        max_valid_fraction=float(config.get("max_valid_fraction", 0.1)),
    )

    isolation_info: Dict[str, torch.Tensor] = {}
    if guide_name != "none":
        if guide_name == "pvis":
            guide = pvis
        elif guide_name == "vas":
            guide = external
        else:
            guide = oracle
        if guide is None:
            required = "external_validity" if guide_name == "vas" else "oracle_validity"
            raise ValueError(f"{guide_name} cost control requires {required}")
        controlled, isolation_info = isolate_water_cost(
            controlled,
            guide,
            gamma=float(config.get("gamma", 1.0)),
            strength=float(config.get("strength", 1.0)),
        )
    return controlled, {
        "guide": guide_name,
        "perturbation": perturbation,
        "pvis_validity": pvis,
        "external_validity": external,
        "oracle_validity": oracle,
        **perturb_info,
        **isolation_info,
    }


__all__ = [
    "COST_GUIDES",
    "COST_PERTURBATIONS",
    "apply_cost_control",
    "apply_vgci",
    "barrier_weight",
    "isolate_water_cost",
    "perturb_water_cost",
    "pvis_validity",
    "resize_validity",
    "water_mask",
    "VGCI_DEFAULT_GAMMA",
    "VGCI_DEFAULT_STRENGTH",
]
