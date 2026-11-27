"""BCA training losses (paper Sec.~3.3.3, 3.3.5, 3.3.6).

Three loss terms that share the cone primitives defined in
``core.uw.beam_cone``:

* ``loss_beam`` (Eq.~(4)): Huber residual between the cone soft-min and
  the ultrasonic first-return distance, weighted by hardware
  confidence.
* ``loss_fly`` (Eq.~(6)): one-sided penalty that punishes any
  high-validity pixel inside a cone whose depth is closer than
  ``d_i - Delta``. Silent when no flying point exists.
* ``loss_cov`` (Eq.~(7)): coverage-floor safeguard preventing the
  validity head from collapsing to zero inside cones with high
  hardware confidence.

All three operate on a batch of frames with variable-length cone
lists. Frames with zero valid cones contribute zero loss without
producing NaNs or fake gradients.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from core.uw.beam_cone import cone_softmin, project_beam_cone


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _huber(residual: torch.Tensor, delta: float) -> torch.Tensor:
    abs_r = residual.abs()
    quadratic = 0.5 * residual * residual
    linear = delta * (abs_r - 0.5 * delta)
    return torch.where(abs_r <= delta, quadratic, linear)


def _zero_loss(reference: torch.Tensor) -> torch.Tensor:
    return torch.zeros((), device=reference.device, dtype=reference.dtype)


# ---------------------------------------------------------------------------
# (Eq. 4) loss_beam
# ---------------------------------------------------------------------------


def loss_beam(
    D: torch.Tensor,                           # [B,1,H,W] metric depth
    V: Optional[torch.Tensor],                 # [B,1,H,W] validity in [0,1] or None
    K_left: torch.Tensor,                      # [B,3,3]
    cones: List[List[Dict[str, Any]]],
    cone_proj_depth: Optional[torch.Tensor] = None,
    tau: float = 4.0,
    huber_delta: float = 0.1,
) -> torch.Tensor:
    """Validity-weighted Huber residual between cone soft-min and d_i.

    L_beam = sum_b sum_i omega_i * rho_h( D_tilde_{b,i} - d_i ).

    When a frame has no usable cones the per-frame contribution is
    zero (so backward keeps the rest of the batch's gradients intact).
    """
    if D.dim() != 4 or D.shape[1] != 1:
        raise ValueError(f"D must be [B,1,H,W]; got {tuple(D.shape)}")
    B = D.shape[0]
    if len(cones) != B:
        raise ValueError("cones batch size mismatch with D")
    if cone_proj_depth is None:
        cone_proj_depth = D

    masks = project_beam_cone(cone_proj_depth, K_left, cones)
    softmins = cone_softmin(D, V, masks=masks, tau=tau)

    total = _zero_loss(D)
    total_w = 0.0
    for b in range(B):
        for c, m_tilde in zip(cones[b], softmins[b]):
            if m_tilde is None:
                continue
            omega = float(c["omega"])
            if omega <= 0:
                continue
            d_meas = torch.as_tensor(float(c["d_meas"]), device=D.device, dtype=D.dtype)
            residual = m_tilde - d_meas
            total = total + omega * _huber(residual, huber_delta)
            total_w += omega
    if total_w == 0.0:
        return total
    return total / total_w


# ---------------------------------------------------------------------------
# (Eq. 6) loss_fly
# ---------------------------------------------------------------------------


def loss_fly(
    D: torch.Tensor,
    V: Optional[torch.Tensor],
    K_left: torch.Tensor,
    cones: List[List[Dict[str, Any]]],
    cone_proj_depth: Optional[torch.Tensor] = None,
    delta_m: float = 0.05,
) -> torch.Tensor:
    """One-sided flying-point penalty (paper Eq.~(6)).

    Pixels inside cone i with depth D(x) < d_i - delta_m are penalised by
    ``V(x) * (d_i - delta_m - D(x))^2``. Zero contribution wherever the
    constraint is satisfied, so the term is silent on clean frames.
    """
    if D.dim() != 4 or D.shape[1] != 1:
        raise ValueError(f"D must be [B,1,H,W]; got {tuple(D.shape)}")
    B = D.shape[0]
    if len(cones) != B:
        raise ValueError("cones batch size mismatch with D")
    if cone_proj_depth is None:
        cone_proj_depth = D

    masks = project_beam_cone(cone_proj_depth, K_left, cones)
    total = _zero_loss(D)
    total_w = 0.0
    for b in range(B):
        d_b = D[b, 0]
        v_b = V[b, 0] if V is not None else None
        for c, mask in zip(cones[b], masks[b]):
            if mask.numel() == 0 or not mask.any():
                continue
            omega = float(c["omega"])
            if omega <= 0:
                continue
            d_meas = float(c["d_meas"])
            threshold = d_meas - float(delta_m)
            d_in = d_b[mask]
            v_in = v_b[mask] if v_b is not None else torch.ones_like(d_in)
            violation = (threshold - d_in).clamp_min(0.0)
            penalty = (v_in * violation.pow(2)).sum() / max(int(mask.sum().item()), 1)
            total = total + omega * penalty
            total_w += omega
    if total_w == 0.0:
        return total
    return total / total_w


# ---------------------------------------------------------------------------
# (Eq. 7) loss_cov (validity-collapse safeguard)
# ---------------------------------------------------------------------------


def loss_cov(
    V: torch.Tensor,                            # [B,1,H,W] in [0,1]
    K_left: torch.Tensor,
    cones: List[List[Dict[str, Any]]],
    cone_proj_depth: torch.Tensor,
    c_min: float = 0.4,
) -> torch.Tensor:
    """Coverage-floor penalty: cone-averaged V must clear c_min.

    L_cov = sum_b sum_i omega_i * max(0, c_min - mean(V over cone))^2.

    Without this term, the validity head can drive V to zero inside the
    cones to short-circuit the acoustic supervision, defeating the
    flying-point penalty. ``cone_proj_depth`` is required (typically the
    current stereo depth) because cone membership cannot depend on V.
    """
    if V.dim() != 4 or V.shape[1] != 1:
        raise ValueError(f"V must be [B,1,H,W]; got {tuple(V.shape)}")
    B = V.shape[0]
    masks = project_beam_cone(cone_proj_depth, K_left, cones)
    total = _zero_loss(V)
    total_w = 0.0
    for b in range(B):
        v_b = V[b, 0]
        for c, mask in zip(cones[b], masks[b]):
            if mask.numel() == 0 or not mask.any():
                continue
            omega = float(c["omega"])
            if omega <= 0:
                continue
            v_mean = v_b[mask].mean()
            shortfall = (float(c_min) - v_mean).clamp_min(0.0)
            total = total + omega * shortfall.pow(2)
            total_w += omega
    if total_w == 0.0:
        return total
    return total / total_w


__all__ = ["loss_beam", "loss_fly", "loss_cov"]
