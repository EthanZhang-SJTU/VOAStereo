"""Unit tests for core.uw.beam_cone.

Designed to run on CPU without GPU / model checkpoints. Uses tiny
synthetic depth maps so every expected value can be hand-checked.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.uw.beam_cone import (  # noqa: E402
    project_beam_cone,
    cone_softmin,
    hybrid_acoustic_scale_fit,
)


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _make_K(B: int = 1, H: int = 720, W: int = 1280,
            fx: float = 447.04, fy: float = 447.04,
            cx: float = None, cy: float = None) -> torch.Tensor:
    """Return [B,3,3] intrinsics. Defaults to image-centred principal point
    so smaller synthetic frames behave like a centred crop."""
    if cx is None:
        cx = (W - 1) / 2.0
    if cy is None:
        cy = (H - 1) / 2.0
    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32)
    return K.unsqueeze(0).expand(B, 3, 3).contiguous()


def _make_cone(center=(0.0, -0.1, 0.0), axis=(0.0, 0.0, 1.0),
               theta_deg: float = 6.0, d_meas: float = 1.0,
               omega: float = 1.0) -> dict:
    return {
        "sensor_id": 0,
        "center_m": np.asarray(center, dtype=np.float32),
        "axis": np.asarray(axis, dtype=np.float32),
        "theta_half_deg": float(theta_deg),
        "min_range_m": 0.02,
        "max_range_m": 3.0,
        "d_meas": float(d_meas),
        "omega": float(omega),
    }


def _planar_depth(H: int, W: int, z: float) -> torch.Tensor:
    """Constant-depth z-plane facing the camera at distance z."""
    return torch.full((1, 1, H, W), float(z), dtype=torch.float32)


# ---------------------------------------------------------------------------
# T1: planar scene at known depth -> soft-min must recover z exactly
# ---------------------------------------------------------------------------


def test_T1_softmin_planar() -> None:
    H, W = 128, 192
    z = 1.5
    K = _make_K(H=H, W=W)
    D = _planar_depth(H, W, z)
    cone = _make_cone(d_meas=z)
    masks = project_beam_cone(D, K, [[cone]])
    assert masks[0][0].any(), "cone produced no in-cone pixels"
    sm = cone_softmin(D, V=None, masks=masks, tau=4.0)
    val = sm[0][0]
    assert val is not None
    assert abs(float(val) - z) < 1e-3, f"soft-min {float(val)} != {z}"
    print(f"[T1] soft-min(planar z={z}) = {float(val):.4f}  OK")


# ---------------------------------------------------------------------------
# T2: cone-membership predicate is detached from autograd
# ---------------------------------------------------------------------------


def test_T2_mask_no_grad() -> None:
    H, W = 64, 64
    D = _planar_depth(H, W, 1.0).requires_grad_(True)
    K = _make_K(H=H, W=W)
    cone = _make_cone()
    masks = project_beam_cone(D, K, [[cone]])
    assert masks[0][0].dtype == torch.bool
    assert not masks[0][0].requires_grad, "cone mask must not require grad"
    print("[T2] cone membership requires_grad=False  OK")


# ---------------------------------------------------------------------------
# T3: soft-min has a finite, non-zero gradient w.r.t. D
# ---------------------------------------------------------------------------


def test_T3_softmin_gradient() -> None:
    H, W = 64, 64
    K = _make_K(H=H, W=W)
    # Tilted plane so D inside the cone has a range of values
    z_grid = torch.linspace(0.8, 1.2, W).expand(H, W)
    D = z_grid.unsqueeze(0).unsqueeze(0).clone().requires_grad_(True)
    cone = _make_cone(d_meas=1.0)
    masks = project_beam_cone(D, K, [[cone]])
    sm = cone_softmin(D, V=None, masks=masks, tau=4.0)
    val = sm[0][0]
    assert val is not None and val.requires_grad
    val.sum().backward()
    grad_in_cone = D.grad[0, 0][masks[0][0]]
    assert torch.isfinite(D.grad).all(), "soft-min produced non-finite gradient"
    assert grad_in_cone.abs().sum() > 0, "soft-min gradient inside cone is all zero"
    print(f"[T3] soft-min gradient norm = {grad_in_cone.abs().sum():.4f}  OK")


# ---------------------------------------------------------------------------
# T4: hybrid_acoustic_scale_fit recovers a known affine when given clean data
# ---------------------------------------------------------------------------


def test_T4_hybrid_recovers_affine() -> None:
    H, W = 480, 640
    K = _make_K(H=H, W=W)
    # True mono is an affine of true metric: M_mono = (D_metric - beta_true) / alpha_true
    alpha_true, beta_true = 2.0, 0.3
    # Three vertical bands inside the FoV, each spans about W/3 columns.
    # Each cone center is aligned with the band centre at z=1.5 m via x = (u-cx)/fx * z.
    D_metric = _planar_depth(H, W, 1.5)
    D_metric[:, :, :, : W // 3] = 0.7
    D_metric[:, :, :, 2 * W // 3:] = 2.4
    M_mono = (D_metric - beta_true) / alpha_true

    # Cone centres chosen so each cone lies over its own band at the band's depth.
    cx = (W - 1) / 2.0
    fx = 447.04
    # Band centres along x in pixel space
    x_left_px = W // 6
    x_mid_px = W // 2
    x_right_px = 5 * W // 6
    def _cone_for(px, z, d):
        x_m = (px - cx) / fx * z
        return _make_cone(center=(float(x_m), 0.0, 0.0), theta_deg=12.0,
                          axis=(0.0, 0.0, 1.0), d_meas=d)
    cones = [[
        _cone_for(x_left_px, 0.7, 0.7),
        _cone_for(x_mid_px, 1.5, 1.5),
        _cone_for(x_right_px, 2.4, 2.4),
    ]]

    # Force pure acoustic (W_a = 1.0) so we test the acoustic-only path.
    # Pass D_metric as cone_proj_depth so the cone footprint is computed on
    # the metric reference (matches how UnderwaterStereo integration will use stereo).
    alpha, beta, info = hybrid_acoustic_scale_fit(
        D_mono=M_mono, D_stereo=D_metric, K_left=K, cones=cones,
        cone_proj_depth=D_metric,
        W_a=1.0, irls_iters=2,
    )
    a, b = float(alpha[0]), float(beta[0])
    err_alpha = abs(a - alpha_true) / alpha_true
    err_beta = abs(b - beta_true)
    print(f"[T4] recovered (alpha={a:.3f}, beta={b:.3f}); "
          f"true=({alpha_true}, {beta_true}); status={info['fit_status'][0]} "
          f"n_acoustic={int(info['n_acoustic'][0])}")
    # 10% tolerance because the soft-min with finite tau biases M_tilde
    # slightly above the cone's true minimum; tighter at higher tau but
    # gradients become less informative there.
    assert err_alpha < 0.10 and err_beta < 0.10, "affine recovery outside tolerance"


# ---------------------------------------------------------------------------
# T5: degenerate cases do not crash and return a safe identity-like fit
# ---------------------------------------------------------------------------


def test_T5_degenerate_no_data() -> None:
    H, W = 64, 64
    K = _make_K(H=H, W=W)
    D = _planar_depth(H, W, 1.0)
    cones = [[]]                                    # no cones at all
    alpha, beta, info = hybrid_acoustic_scale_fit(
        D_mono=D, D_stereo=D, K_left=K, cones=cones, W_a=1.0,
    )
    assert info["fit_status"][0] == "no_data"
    assert torch.isfinite(alpha).all() and torch.isfinite(beta).all()
    print(f"[T5] degenerate empty-cones returns ({float(alpha):.3f}, {float(beta):.3f})  OK")


# ---------------------------------------------------------------------------
# T6: zero confidence is filtered out
# ---------------------------------------------------------------------------


def test_T6_zero_omega_filtered() -> None:
    H, W = 64, 64
    K = _make_K(H=H, W=W)
    D = _planar_depth(H, W, 1.0)
    cones = [[_make_cone(omega=0.0, d_meas=99.0)]]
    alpha, beta, info = hybrid_acoustic_scale_fit(
        D_mono=D, D_stereo=D, K_left=K, cones=cones, W_a=1.0,
    )
    # No usable acoustic, no stereo (full-frame is constant -> percentile band
    # also degenerate) -> "no_data" or stereo_only depending on band content.
    assert int(info["n_acoustic"][0].item()) == 0
    print(f"[T6] omega=0 filtered: n_acoustic={int(info['n_acoustic'][0])}  OK")


# ---------------------------------------------------------------------------
# T7: batch with mixed cone counts handled correctly
# ---------------------------------------------------------------------------


def test_T7_mixed_batch() -> None:
    H, W = 480, 640
    K = _make_K(B=3, H=H, W=W)
    # Frame 0: three vertical bands so the 3 cones see distinct depths and
    # the 3-point fit is well-conditioned.
    D0 = _planar_depth(H, W, 1.5)[0].clone()
    D0[:, :, : W // 3] = 0.7
    D0[:, :, 2 * W // 3:] = 2.4
    D1 = _planar_depth(H, W, 1.0)[0]
    D2 = _planar_depth(H, W, 2.0)[0]
    D = torch.stack([D0, D1, D2], dim=0)
    cx = (W - 1) / 2.0
    fx = 447.04
    def _cone_for_px(px, z, d, theta=12.0):
        x_m = (px - cx) / fx * z
        return _make_cone(center=(float(x_m), 0.0, 0.0), theta_deg=theta,
                          axis=(0.0, 0.0, 1.0), d_meas=d)
    cones = [
        [_cone_for_px(W // 6, 0.7, 0.7),
         _cone_for_px(W // 2, 1.5, 1.5),
         _cone_for_px(5 * W // 6, 2.4, 2.4)],
        [],
        [_cone_for_px(W // 2, 2.0, 2.0)],
    ]
    alpha, beta, info = hybrid_acoustic_scale_fit(
        D_mono=D, D_stereo=D, K_left=K, cones=cones,
        cone_proj_depth=D, W_a=1.0,
    )
    assert alpha.shape == (3,) and beta.shape == (3,)
    print(f"[T7] batch fit_status = {info['fit_status']}  "
          f"n_acoustic = {info['n_acoustic'].tolist()}  OK")
    assert info["fit_status"][0] == "acoustic_only"
    assert info["fit_status"][1] == "no_data"
    assert info["fit_status"][2] == "acoustic_single"


# ---------------------------------------------------------------------------
# T8: gradient flows from hybrid alpha back through D_mono
# ---------------------------------------------------------------------------


def test_T8_hybrid_gradient_flows() -> None:
    H, W = 480, 640
    K = _make_K(H=H, W=W)
    z_grid = torch.linspace(0.8, 1.4, W).expand(H, W)
    D_mono = z_grid.unsqueeze(0).unsqueeze(0).clone().requires_grad_(True)
    D_stereo = z_grid.unsqueeze(0).unsqueeze(0).clone()
    cx = (W - 1) / 2.0
    fx = 447.04
    def _cone_at(px, z, d):
        x_m = (px - cx) / fx * z
        return _make_cone(center=(float(x_m), 0.0, 0.0), theta_deg=12.0,
                          axis=(0.0, 0.0, 1.0), d_meas=d)
    cones = [[
        _cone_at(W // 4, 0.9, 0.9),
        _cone_at(W // 2, 1.1, 1.1),
        _cone_at(3 * W // 4, 1.3, 1.3),
    ]]
    alpha, beta, info = hybrid_acoustic_scale_fit(
        D_mono=D_mono, D_stereo=D_stereo, K_left=K, cones=cones, W_a=0.95,
    )
    (alpha[0] + beta[0]).backward()
    assert D_mono.grad is not None and torch.isfinite(D_mono.grad).all()
    assert D_mono.grad.abs().sum() > 0
    print(f"[T8] hybrid grad norm = {D_mono.grad.abs().sum():.4f}  "
          f"status={info['fit_status'][0]}  OK")


# ---------------------------------------------------------------------------
# T9: stereo-only mode degenerates to stereo percentile fit
# ---------------------------------------------------------------------------


def test_T9_stereo_only() -> None:
    H, W = 96, 128
    K = _make_K(H=H, W=W)
    # True alpha = 1.5, beta = 0.2; M_mono = (D_metric - beta) / alpha
    alpha_true, beta_true = 1.5, 0.2
    z_grid = torch.linspace(0.5, 2.5, W).expand(H, W)
    D_metric = z_grid.unsqueeze(0).unsqueeze(0).clone()
    D_mono = (D_metric - beta_true) / alpha_true
    cones = [[]]
    alpha, beta, info = hybrid_acoustic_scale_fit(
        D_mono=D_mono, D_stereo=D_metric, K_left=K, cones=cones,
        W_a=0.95,    # but no acoustic available -> fallback to stereo-only
    )
    assert info["fit_status"][0] == "stereo_only"
    err_alpha = abs(float(alpha[0]) - alpha_true) / alpha_true
    err_beta = abs(float(beta[0]) - beta_true)
    print(f"[T9] stereo-only recovered ({float(alpha[0]):.3f}, {float(beta[0]):.3f})  "
          f"err_alpha={err_alpha:.3f}  err_beta={err_beta:.3f}")
    assert err_alpha < 0.05 and err_beta < 0.05


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> int:
    torch.manual_seed(0)
    t0 = time.time()
    tests = [
        test_T1_softmin_planar,
        test_T2_mask_no_grad,
        test_T3_softmin_gradient,
        test_T4_hybrid_recovers_affine,
        test_T5_degenerate_no_data,
        test_T6_zero_omega_filtered,
        test_T7_mixed_batch,
        test_T8_hybrid_gradient_flows,
        test_T9_stereo_only,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {fn.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed in {time.time()-t0:.1f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
