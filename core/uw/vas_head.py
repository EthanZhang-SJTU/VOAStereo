"""Lightweight visual-stereo-acoustic validity selection head."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.uw.vas_features import (
    COMPACT_VAS_CONTRACT,
    COMPACT_VAS_FEATURE_NAMES,
    COMPACT_VAS_VARIANT_MASKS,
    VAS_FEATURE_NAMES,
)


COMPACT_VAS_SCHEMA_VERSION = 1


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


class VASHead(nn.Module):
    """Small CNN that predicts P(valid surface) from VAS cue maps."""

    def __init__(
        self,
        in_channels: int = len(VAS_FEATURE_NAMES),
        hidden_channels: int = 32,
        num_blocks: int = 3,
        dropout: float = 0.0,
        prior_valid: float = 0.9,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError("in_channels must be positive")
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")

        layers = [_ConvGNAct(in_channels, hidden_channels)]
        for _ in range(num_blocks - 1):
            layers.append(_ConvGNAct(hidden_channels, hidden_channels))
        if dropout > 0:
            layers.append(nn.Dropout2d(float(dropout)))
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

        prior = min(max(float(prior_valid), 1e-4), 1.0 - 1e-4)
        nn.init.constant_(self.head.bias, math.log(prior / (1.0 - prior)))

    def forward(self, features: torch.Tensor, return_prob: bool = False):
        logits = self.head(self.trunk(features))
        if return_prob:
            return logits, torch.sigmoid(logits)
        return logits


def _torch_load_checkpoint(path: Union[str, Path]) -> Mapping[str, Any]:
    """Load a VAS checkpoint on CPU across supported PyTorch versions."""
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(str(path), map_location="cpu")
    if not isinstance(payload, Mapping):
        raise TypeError(f"VAS checkpoint must be a mapping, got {type(payload)!r}")
    return payload


def validate_compact_vas_checkpoint(
    checkpoint: Mapping[str, Any],
    variant: str = "VAS",
) -> Mapping[str, Any]:
    """Validate and return metadata for a paper-facing compact VAS checkpoint.

    The compact training script stores a self-describing payload.  Loading by
    tensor shape alone is intentionally rejected because a legacy seven-channel
    VAS head can otherwise be mistaken for the compact three-cue contract.
    """
    expected_variant = str(variant).upper()
    if expected_variant not in COMPACT_VAS_VARIANT_MASKS:
        raise ValueError(
            f"unknown compact VAS variant {expected_variant!r}; "
            f"choose from {tuple(COMPACT_VAS_VARIANT_MASKS)}"
        )
    if checkpoint.get("schema_version") != COMPACT_VAS_SCHEMA_VERSION:
        raise RuntimeError(
            "compact VAS schema mismatch: "
            f"expected {COMPACT_VAS_SCHEMA_VERSION}, "
            f"got {checkpoint.get('schema_version')!r}"
        )
    if checkpoint.get("feature_contract") != COMPACT_VAS_CONTRACT:
        raise RuntimeError(
            "compact VAS feature contract mismatch: "
            f"expected {COMPACT_VAS_CONTRACT!r}, "
            f"got {checkpoint.get('feature_contract')!r}"
        )
    feature_names = tuple(checkpoint.get("feature_names", ()))
    if feature_names != COMPACT_VAS_FEATURE_NAMES:
        raise RuntimeError(
            "compact VAS feature order mismatch: "
            f"expected {COMPACT_VAS_FEATURE_NAMES!r}, got {feature_names!r}"
        )
    checkpoint_variant = str(checkpoint.get("variant", "")).upper()
    if checkpoint_variant != expected_variant:
        raise RuntimeError(
            f"compact VAS variant mismatch: expected {expected_variant!r}, "
            f"got {checkpoint_variant!r}"
        )
    expected_mask = tuple(COMPACT_VAS_VARIANT_MASKS[expected_variant])
    checkpoint_mask = tuple(float(value) for value in checkpoint.get("variant_mask", ()))
    if checkpoint_mask != expected_mask:
        raise RuntimeError(
            f"compact VAS mask mismatch for {expected_variant}: "
            f"expected {expected_mask!r}, got {checkpoint_mask!r}"
        )
    state = checkpoint.get("vas_head")
    if not isinstance(state, Mapping):
        raise RuntimeError("compact VAS checkpoint must contain a 'vas_head' state dict")
    return checkpoint


def load_compact_vas_checkpoint(
    head: VASHead,
    checkpoint: Union[str, Path, Mapping[str, Any]],
    variant: str = "VAS",
    strict: bool = True,
) -> Dict[str, Any]:
    """Strictly load one compact VAS variant into ``head``.

    Returns a small metadata dictionary suitable for logging and notebook
    assertions.  ``strict=True`` is the default and is part of the integration
    contract: missing or unexpected tensors are an error.
    """
    payload = (
        _torch_load_checkpoint(checkpoint)
        if isinstance(checkpoint, (str, Path))
        else checkpoint
    )
    if not isinstance(payload, Mapping):
        raise TypeError(f"VAS checkpoint must be a mapping, got {type(payload)!r}")
    validate_compact_vas_checkpoint(payload, variant=variant)
    state = payload["vas_head"]
    if not isinstance(state, Mapping):
        raise RuntimeError("compact VAS 'vas_head' payload is not a state dict")
    if not isinstance(head, VASHead):
        raise TypeError("head must be a VASHead instance")
    incompatible = head.load_state_dict(dict(state), strict=bool(strict))
    if strict and (incompatible.missing_keys or incompatible.unexpected_keys):
        raise RuntimeError(
            "compact VAS strict load failed: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return {
        "feature_contract": COMPACT_VAS_CONTRACT,
        "feature_names": tuple(COMPACT_VAS_FEATURE_NAMES),
        "variant": str(variant).upper(),
        "variant_mask": tuple(COMPACT_VAS_VARIANT_MASKS[str(variant).upper()]),
        "epoch": payload.get("epoch"),
        "metrics": payload.get("metrics", {}),
    }


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum().clamp_min(1.0)
    return (value * mask).sum() / denom


def _dice_loss(prob: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    prob = prob * mask
    target = target * mask
    intersection = (prob * target).sum()
    denom = prob.sum() + target.sum()
    return 1.0 - (2.0 * intersection + 1e-6) / (denom + 1e-6)


def vas_loss(
    logits: torch.Tensor,
    valid_gt: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    bce_weight: float = 1.0,
    dice_weight: float = 1.0,
    invalid_dice_weight: float = 1.0,
    pos_weight: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Binary validity loss over the whole image.

    ``valid_gt`` follows the OceanSim convention: 1/255 means visible valid
    surface, 0 means invalid water/invisible region.
    """
    if logits.dim() != 4 or logits.shape[1] != 1:
        raise ValueError(f"logits must be [B,1,H,W]; got {tuple(logits.shape)}")
    if valid_gt.shape != logits.shape:
        raise ValueError(
            f"valid_gt must match logits shape; got {tuple(valid_gt.shape)} "
            f"vs {tuple(logits.shape)}"
        )

    target = (valid_gt > 0).to(device=logits.device, dtype=logits.dtype)
    if valid_mask is None:
        mask = torch.ones_like(target)
    else:
        if valid_mask.shape != logits.shape:
            raise ValueError(
                f"valid_mask must match logits shape; got {tuple(valid_mask.shape)}"
            )
        mask = valid_mask.to(device=logits.device, dtype=logits.dtype)

    weight_tensor = None
    if pos_weight is not None:
        weight_tensor = torch.as_tensor(float(pos_weight), device=logits.device, dtype=logits.dtype)
    bce_map = F.binary_cross_entropy_with_logits(
        logits,
        target,
        reduction="none",
        pos_weight=weight_tensor,
    )
    bce = _masked_mean(bce_map, mask)
    prob = torch.sigmoid(logits)
    dice_valid = _dice_loss(prob, target, mask)
    dice_invalid = _dice_loss(1.0 - prob, 1.0 - target, mask)
    dice = (dice_valid + float(invalid_dice_weight) * dice_invalid) / (
        1.0 + float(invalid_dice_weight)
    )
    loss = float(bce_weight) * bce + float(dice_weight) * dice
    parts = {
        "bce": float(bce.detach().cpu()),
        "dice": float(dice.detach().cpu()),
        "dice_valid": float(dice_valid.detach().cpu()),
        "dice_invalid": float(dice_invalid.detach().cpu()),
    }
    return loss, parts


@torch.no_grad()
def validity_metrics(
    validity_prob: torch.Tensor,
    valid_gt: torch.Tensor,
    has_pred: Optional[torch.Tensor] = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """HR/CR/mIoU metrics with the same convention as eval_uw.ipynb."""
    if validity_prob.shape != valid_gt.shape:
        raise ValueError(
            f"validity_prob and valid_gt must share shape; got "
            f"{tuple(validity_prob.shape)} vs {tuple(valid_gt.shape)}"
        )
    gt_valid = (valid_gt > 0).bool()
    gt_invalid = ~gt_valid
    if has_pred is None:
        has_pred_b = torch.isfinite(validity_prob)
    else:
        if has_pred.shape != validity_prob.shape:
            raise ValueError(f"has_pred must match probability shape; got {tuple(has_pred.shape)}")
        has_pred_b = has_pred.bool()

    pred_valid = (validity_prob >= float(threshold)) & has_pred_b
    pred_invalid = ~pred_valid

    tp_valid = (gt_valid & pred_valid).sum().item()
    fp_valid = (gt_invalid & pred_valid).sum().item()
    fn_valid = (gt_valid & pred_invalid).sum().item()
    tp_invalid = (gt_invalid & pred_invalid).sum().item()
    fp_invalid = (gt_valid & pred_invalid).sum().item()
    fn_invalid = (gt_invalid & pred_valid).sum().item()
    n_valid = gt_valid.sum().item()
    n_invalid = gt_invalid.sum().item()

    valid_iou = tp_valid / max(tp_valid + fp_valid + fn_valid, 1)
    invalid_iou = tp_invalid / max(tp_invalid + fp_invalid + fn_invalid, 1)
    invalid_precision = tp_invalid / max(tp_invalid + fp_invalid, 1)
    return {
        "HR": fp_valid / n_invalid if n_invalid > 0 else float("nan"),
        "CR": tp_valid / n_valid if n_valid > 0 else float("nan"),
        "valid_mIoU": 0.5 * (valid_iou + invalid_iou),
        "invalid_recall": tp_invalid / n_invalid if n_invalid > 0 else float("nan"),
        "invalid_precision": invalid_precision,
        "valid_iou": valid_iou,
        "invalid_iou": invalid_iou,
    }


def apply_validity_to_depth(
    D_raw: torch.Tensor,
    validity_prob: torch.Tensor,
    threshold: float = 0.5,
    d_far_m: float = 50.0,
    return_mask: bool = False,
):
    """Produce the whole-image depth used for final VAS evaluation.

    Invalid/water pixels are assigned a finite far-depth sentinel for image
    metrics.  Downstream point-cloud export should use the returned mask and
    project only valid pixels.
    """
    if D_raw.shape != validity_prob.shape:
        raise ValueError(
            f"D_raw and validity_prob must share shape; got {tuple(D_raw.shape)} "
            f"vs {tuple(validity_prob.shape)}"
        )
    pred_valid = (validity_prob >= float(threshold)) & torch.isfinite(D_raw)
    far = torch.full_like(D_raw, float(d_far_m))
    D_eval = torch.where(pred_valid, D_raw, far)
    if return_mask:
        return D_eval, pred_valid
    return D_eval


__all__ = [
    "VASHead",
    "COMPACT_VAS_SCHEMA_VERSION",
    "validate_compact_vas_checkpoint",
    "load_compact_vas_checkpoint",
    "vas_loss",
    "validity_metrics",
    "apply_validity_to_depth",
]
