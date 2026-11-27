"""Differentiable beam-cone primitives for the validity-aware UW framework.

Contract & conventions
----------------------
Coordinate frame: rectified left-camera (OpenCV), +x right, +y down,
+z forward. All quantities are in metres unless noted.

A per-frame ultrasonic reading is a Python ``dict`` with NumPy arrays
on ``center_m`` (shape (3,)) and ``axis`` (shape (3,)), plus scalar
floats for ``theta_half_deg``, ``min_range_m``, ``max_range_m``,
``d_meas``, ``omega``. A batch's cones is a ``List[List[dict]]`` of
length ``B``. Frames with no valid cones are represented by an empty
inner list and contribute zero to every acoustic loss / scale fit.

Cone-membership masks are produced with ``torch.no_grad`` so that
gradients flow through the depth field only through the soft-min
aggregator. This realises the paper's Sec.~3.3.1 stop-grad design
choice.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Pixel grid helper
# ---------------------------------------------------------------------------


def _backproject_grid(
    K_left: torch.Tensor,        # [B,3,3]
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel normalised image rays (Xn = (u - cx)/fx, Yn = (v - cy)/fy).

    Returns Xn, Yn each shaped [B, H, W]. The unit-depth back-projection of
    pixel (u, v) is (Xn*z, Yn*z, z).
    """
    B = K_left.shape[0]
    fx = K_left[:, 0, 0].view(B, 1, 1)
    fy = K_left[:, 1, 1].view(B, 1, 1)
    cx = K_left[:, 0, 2].view(B, 1, 1)
    cy = K_left[:, 1, 2].view(B, 1, 1)
    us = torch.arange(width, device=device, dtype=dtype).view(1, 1, width)
    vs = torch.arange(height, device=device, dtype=dtype).view(1, height, 1)
    Xn = (us - cx) / fx
    Yn = (vs - cy) / fy
    Xn = Xn.expand(B, height, width)
    Yn = Yn.expand(B, height, width)
    return Xn, Yn


# ---------------------------------------------------------------------------
# Cone projection (Eq. (1) in the paper)
# ---------------------------------------------------------------------------


@torch.no_grad()
def project_beam_cone(
    D: torch.Tensor,                 # [B,1,H,W] metric z-depth in meters
    K_left: torch.Tensor,            # [B,3,3]
    cones: List[List[Dict[str, Any]]],
    expand_membership_by: float = 0.0,
) -> List[List[torch.Tensor]]:
    """Per-frame, per-cone boolean masks of in-cone pixels.

    Computed under ``no_grad`` so that the membership predicate does not
    feed gradients back into ``D``; this resolves the circular dependency
    described in Sec.~3.3.1 of the paper (cone membership depends on
    depth, but depth must learn from cone-based losses).

    ``expand_membership_by`` (radians) optionally relaxes the cone test by
    a fixed angle. Useful when bootstrapping training where the depth
    field is far from metric and would otherwise miss most cones.
    """
    if D.dim() != 4 or D.shape[1] != 1:
        raise ValueError(f"D must be [B,1,H,W]; got {tuple(D.shape)}")
    B, _, H, W = D.shape
    if K_left.shape != (B, 3, 3):
        raise ValueError(f"K_left must be [B,3,3]; got {tuple(K_left.shape)}")
    if len(cones) != B:
        raise ValueError(f"cones list length {len(cones)} != batch size {B}")

    Xn, Yn = _backproject_grid(K_left, H, W, D.device, D.dtype)  # [B,H,W]
    out: List[List[torch.Tensor]] = []
    for b in range(B):
        per_frame: List[torch.Tensor] = []
        d_b = D[b, 0]                  # [H,W]
        Xn_b = Xn[b]; Yn_b = Yn[b]
        # Pixel-wise reconstructed (X,Y,Z) in left-cam frame.
        X = Xn_b * d_b
        Y = Yn_b * d_b
        Z = d_b
        for c in cones[b]:
            center = torch.as_tensor(c["center_m"], dtype=D.dtype, device=D.device)
            axis = torch.as_tensor(c["axis"], dtype=D.dtype, device=D.device)
            axis = axis / (axis.norm() + 1e-9)
            theta = math.radians(float(c["theta_half_deg"])) + expand_membership_by
            cos_theta = math.cos(theta)
            r_min = float(c["min_range_m"])
            r_max = float(c["max_range_m"])

            vx = X - center[0]
            vy = Y - center[1]
            vz = Z - center[2]
            r = torch.sqrt(vx * vx + vy * vy + vz * vz + 1e-12)
            # cosine of angle between (p - center) and axis
            cos_ang = (vx * axis[0] + vy * axis[1] + vz * axis[2]) / r
            in_front = cos_ang > 0
            in_cone = in_front & (cos_ang >= cos_theta)
            in_range = (r >= r_min) & (r <= r_max)
            finite = torch.isfinite(d_b) & (d_b > 0)
            mask = in_cone & in_range & finite
            per_frame.append(mask)
        out.append(per_frame)
    return out


# ---------------------------------------------------------------------------
# Cone soft-min (Eq. (3))
# ---------------------------------------------------------------------------


def cone_softmin(
    D: torch.Tensor,                                 # [B,1,H,W]
    V: Optional[torch.Tensor],                       # [B,1,H,W] or None (treated as 1)
    masks: List[List[torch.Tensor]],
    tau: float = 4.0,
    eps: float = 1e-9,
) -> List[List[Optional[torch.Tensor]]]:
    """Validity-weighted soft-min of D inside each cone (paper Eq.~(3)).

    Returns ``None`` for cones whose mask is empty so callers can skip
    them without polluting the loss with zero-denominator artefacts.

    For numerical stability the exponent is shifted by the per-cone min
    of D inside the cone before exponentiation. Gradients flow through D
    (and V if provided); the mask is taken as a constant predicate.
    """
    if D.dim() != 4 or D.shape[1] != 1:
        raise ValueError(f"D must be [B,1,H,W]; got {tuple(D.shape)}")
    B = D.shape[0]
    if V is not None and V.shape != D.shape:
        raise ValueError(f"V must match D shape; got {tuple(V.shape)} vs {tuple(D.shape)}")

    out: List[List[Optional[torch.Tensor]]] = []
    for b in range(B):
        d_b = D[b, 0]
        v_b = V[b, 0] if V is not None else None
        per_frame: List[Optional[torch.Tensor]] = []
        for mask in masks[b]:
            if mask.numel() == 0 or not mask.any():
                per_frame.append(None)
                continue
            d_in = d_b[mask]
            d_in = d_in.clamp_min(0.0)
            d_min = d_in.min().detach()        # shift for numerical stability only
            w_exp = torch.exp(-tau * (d_in - d_min))
            if v_b is not None:
                w_in = v_b[mask] * w_exp
            else:
                w_in = w_exp
            num = (w_in * d_in).sum()
            den = w_in.sum() + eps
            per_frame.append(num / den)
        out.append(per_frame)
    return out


# ---------------------------------------------------------------------------
# Hybrid acoustic scale fit (Eq. (5))
# ---------------------------------------------------------------------------


def _huber_irls(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor,
    huber_delta: float, irls_iters: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Solve alpha*x + beta = y with Huber-IRLS.

    Operates on 1-D tensors. Each iteration recomputes per-sample Huber
    weights from current residuals and re-solves the WLS normal
    equations. ``alpha`` and ``beta`` are returned as 0-D tensors that
    share device/dtype with ``x``.
    """
    A = torch.stack([x, torch.ones_like(x)], dim=1)         # [N, 2]
    eye = torch.eye(2, device=x.device, dtype=x.dtype) * 1e-9

    def _solve(weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        wA = A * weights.unsqueeze(1)
        AtWA = A.t() @ wA + eye
        AtWy = A.t() @ (weights * y)
        sol = torch.linalg.solve(AtWA, AtWy)
        return sol[0], sol[1]

    alpha, beta = _solve(w)
    for _ in range(max(0, irls_iters)):
        r = alpha * x + beta - y
        wh = torch.where(r.abs() <= huber_delta,
                         torch.ones_like(r),
                         huber_delta / r.abs().clamp_min(1e-12))
        alpha, beta = _solve(w * wh)
    return alpha, beta


def _percentile_band(
    M_depth: torch.Tensor, valid: torch.Tensor,
    D_stereo: torch.Tensor, valid_stereo: torch.Tensor,
    pct_lo: float, pct_hi: float, max_pixels: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Sample (M, stereo) pairs inside the [pct_lo, pct_hi] percentile of M.

    Operates on a single frame (no batch dim). Returns sub-sampled 1-D
    tensors or ``None`` when too few pixels qualify. Gradients flow
    through M; the stereo target is detached so this side is treated as
    a fixed pseudo-GT, mirroring how ``compute_scale_shift``
    consumes the current stereo branch.
    """
    mask = valid & valid_stereo & torch.isfinite(M_depth) & torch.isfinite(D_stereo)
    n = int(mask.sum().item())
    if n < 200:
        return None
    mono = M_depth[mask]
    stereo = D_stereo[mask].detach()
    sorted_mono, _ = torch.sort(mono.detach())
    lo_idx = max(0, int(pct_lo * len(sorted_mono)) - 1)
    hi_idx = min(len(sorted_mono) - 1, int(pct_hi * len(sorted_mono)))
    lo = sorted_mono[lo_idx]
    hi = sorted_mono[hi_idx]
    band = (mono >= lo) & (mono <= hi)
    if int(band.sum().item()) < 200:
        return None
    mono_b = mono[band]
    stereo_b = stereo[band]
    if mono_b.numel() > max_pixels:
        # Deterministic stride for repeatable training updates.
        stride = mono_b.numel() // max_pixels
        idx = torch.arange(0, mono_b.numel(), stride, device=mono_b.device)[:max_pixels]
        mono_b = mono_b[idx]
        stereo_b = stereo_b[idx]
    return mono_b, stereo_b


def hybrid_acoustic_scale_fit(
    D_mono: torch.Tensor,                 # [B,1,H,W] relative mono depth (metres)
    D_stereo: torch.Tensor,               # [B,1,H,W] current stereo depth (metres)
    K_left: torch.Tensor,                 # [B,3,3]
    cones: List[List[Dict[str, Any]]],
    valid_mono: Optional[torch.Tensor] = None,        # [B,1,H,W] bool
    valid_stereo: Optional[torch.Tensor] = None,      # [B,1,H,W] bool
    cone_proj_depth: Optional[torch.Tensor] = None,   # [B,1,H,W], membership reference
    W_a: float = 0.95,
    tau: float = 4.0,
    huber_delta: float = 0.1,
    irls_iters: int = 2,
    pct_lo: float = 0.2, pct_hi: float = 0.9,
    max_stereo_pixels: int = 20000,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Hybrid acoustic + percentile-stereo scale fit (paper Eq.~(5)).

    For every frame in the batch, solve a per-frame Huber-IRLS problem
    that maps the relative mono depth onto a metric depth field via a
    single global affine transform. The objective is split between
    ``W_a`` total acoustic weight (3 ultrasonic cone soft-min equations,
    re-weighted by hardware confidence) and ``1 - W_a`` total stereo
    weight (a 20-90 percentile band of mono pixels, regressed onto the
    current stereo depth).

    The cone-membership predicate uses ``cone_proj_depth`` if provided,
    otherwise falls back to ``D_mono``. In the UnderwaterStereo forward
    integration the cone membership is computed on the current stereo
    prediction (already metric) so that the cone's 3-D footprint
    matches the calibrated sensor centres; the soft-min then aggregates
    mono values at those pixels.

    Returns
    -------
    alpha : [B] tensor on D_mono's device
    beta  : [B] tensor on D_mono's device
    info  : dict with per-batch diagnostics
                ``n_acoustic`` -- LongTensor [B]
                ``n_stereo``   -- LongTensor [B]
                ``fit_status`` -- list[str] of length B
    """
    if not (0.0 <= W_a <= 1.0):
        raise ValueError(f"W_a must be in [0,1]; got {W_a}")
    if D_mono.shape != D_stereo.shape:
        raise ValueError(f"D_mono and D_stereo shape mismatch: {tuple(D_mono.shape)} vs {tuple(D_stereo.shape)}")
    B = D_mono.shape[0]
    if K_left.shape[0] != B or len(cones) != B:
        raise ValueError("batch size mismatch across D_mono / K_left / cones")

    if valid_mono is None:
        valid_mono = torch.isfinite(D_mono) & (D_mono > 0)
    if valid_stereo is None:
        valid_stereo = torch.isfinite(D_stereo) & (D_stereo > 0)

    # Per-cone soft-mins of the mono field. Cone membership is computed on a
    # *metric* reference (cone_proj_depth) when supplied -- this avoids the
    # circular dependency where raw mono is not yet metric and would miss
    # the cones entirely. The soft-min itself still reads from D_mono so the
    # fit relates mono values to ultrasonic d_i.
    membership_depth = cone_proj_depth if cone_proj_depth is not None else D_mono
    masks = project_beam_cone(membership_depth, K_left, cones)
    softmins = cone_softmin(D_mono, V=None, masks=masks, tau=tau)

    alpha_out = torch.ones(B, device=D_mono.device, dtype=D_mono.dtype)
    beta_out = torch.zeros(B, device=D_mono.device, dtype=D_mono.dtype)
    info_n_acoustic = torch.zeros(B, dtype=torch.long, device=D_mono.device)
    info_n_stereo = torch.zeros(B, dtype=torch.long, device=D_mono.device)
    info_status: List[str] = []

    for b in range(B):
        # Acoustic equations
        a_xs: List[torch.Tensor] = []
        a_ys: List[float] = []
        a_ws: List[float] = []
        for c, m_tilde in zip(cones[b], softmins[b]):
            if m_tilde is None:
                continue
            omega = float(c["omega"])
            if omega <= 0 or not torch.isfinite(m_tilde):
                continue
            a_xs.append(m_tilde)
            a_ys.append(float(c["d_meas"]))
            a_ws.append(omega)
        n_acoustic = len(a_xs)
        info_n_acoustic[b] = n_acoustic

        # Stereo percentile band
        band = _percentile_band(
            D_mono[b, 0], valid_mono[b, 0].bool(),
            D_stereo[b, 0], valid_stereo[b, 0].bool(),
            pct_lo=pct_lo, pct_hi=pct_hi, max_pixels=max_stereo_pixels,
        )
        n_stereo = 0 if band is None else int(band[0].numel())
        info_n_stereo[b] = n_stereo

        # Resolve degenerate cases
        if n_acoustic == 0 and n_stereo == 0:
            info_status.append("no_data")
            continue
        if n_stereo == 0 or W_a >= 1.0 - 1e-6:
            # Pure acoustic
            if n_acoustic == 0:
                info_status.append("no_data")
                continue
            if n_acoustic == 1:
                m_tilde = a_xs[0]
                # alpha = d_meas / m_tilde, beta = 0 (single-anchor fallback)
                alpha = (torch.as_tensor(a_ys[0], device=D_mono.device, dtype=D_mono.dtype)
                         / m_tilde.clamp_min(1e-6))
                beta = torch.zeros((), device=D_mono.device, dtype=D_mono.dtype)
                alpha_out[b] = alpha
                beta_out[b] = beta
                info_status.append("acoustic_single")
                continue
            x = torch.stack(a_xs)
            y = torch.as_tensor(a_ys, device=D_mono.device, dtype=D_mono.dtype)
            w = torch.as_tensor(a_ws, device=D_mono.device, dtype=D_mono.dtype)
            alpha, beta = _huber_irls(x, y, w, huber_delta, irls_iters)
            alpha_out[b] = alpha
            beta_out[b] = beta
            info_status.append("acoustic_only")
            continue
        if n_acoustic == 0 or W_a <= 1e-6:
            # Pure stereo percentile fit (reduces to compute_scale_shift)
            mono_b, stereo_b = band  # type: ignore[misc]
            w = torch.ones_like(mono_b)
            alpha, beta = _huber_irls(mono_b, stereo_b, w, huber_delta, irls_iters)
            alpha_out[b] = alpha
            beta_out[b] = beta
            info_status.append("stereo_only")
            continue

        # Mixed: re-normalise per-side weights so they sum to W_a and 1-W_a.
        sum_omega = float(sum(a_ws)) or 1.0
        scale_a = W_a / sum_omega
        scale_s = (1.0 - W_a) / float(n_stereo)
        x_a = torch.stack(a_xs)
        y_a = torch.as_tensor(a_ys, device=D_mono.device, dtype=D_mono.dtype)
        w_a = torch.as_tensor(a_ws, device=D_mono.device, dtype=D_mono.dtype) * scale_a
        mono_b, stereo_b = band  # type: ignore[misc]
        w_s = torch.full_like(mono_b, scale_s)
        x = torch.cat([x_a, mono_b])
        y = torch.cat([y_a, stereo_b])
        w = torch.cat([w_a, w_s])
        alpha, beta = _huber_irls(x, y, w, huber_delta, irls_iters)
        alpha_out[b] = alpha
        beta_out[b] = beta
        info_status.append("hybrid")

    info = {
        "n_acoustic": info_n_acoustic,
        "n_stereo": info_n_stereo,
        "fit_status": info_status,
    }
    return alpha_out, beta_out, info


__all__ = [
    "project_beam_cone",
    "cone_softmin",
    "hybrid_acoustic_scale_fit",
]
