"""Unit tests for core.uw.losses (PR-B BCA losses).

Synthetic scenarios verified against hand-computed expected behaviour:

* loss_beam recovers zero on a matched scene and rises monotonically as
  the cone soft-min drifts from d_i.
* loss_beam(omega=0) is exactly zero.
* loss_fly is silent when no pixel violates d_i - Delta, and positive
  when an entire cone-of-pixels sits closer than d_i - Delta.
* loss_cov(V=1) is zero; loss_cov(V=0) saturates at omega * c_min^2.
* All three losses are NaN-free and zero on a batch with empty cones.
* All three losses propagate finite gradients back to D / V.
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

from core.uw.losses import loss_beam, loss_fly, loss_cov  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_K(B: int = 1, H: int = 480, W: int = 640,
            fx: float = 447.04) -> torch.Tensor:
    K = torch.tensor([[fx, 0, (W - 1) / 2.0], [0, fx, (H - 1) / 2.0], [0, 0, 1]],
                     dtype=torch.float32)
    return K.unsqueeze(0).expand(B, 3, 3).contiguous()


def _make_cone(center=(0.0, 0.0, 0.0), d_meas=1.0, omega=1.0,
               theta_deg=12.0) -> dict:
    return {
        "sensor_id": 0,
        "center_m": np.asarray(center, dtype=np.float32),
        "axis": np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
        "theta_half_deg": float(theta_deg),
        "min_range_m": 0.02,
        "max_range_m": 3.0,
        "d_meas": float(d_meas),
        "omega": float(omega),
    }


def _planar(H, W, z):
    return torch.full((1, 1, H, W), float(z), dtype=torch.float32)


# ---------------------------------------------------------------------------
# loss_beam
# ---------------------------------------------------------------------------


def test_B1_loss_beam_zero_on_matched_scene() -> None:
    H, W = 480, 640
    K = _make_K(H=H, W=W)
    z = 1.2
    D = _planar(H, W, z)
    cones = [[_make_cone(center=(0.0, 0.0, 0.0), d_meas=z)]]
    L = loss_beam(D=D, V=None, K_left=K, cones=cones, cone_proj_depth=D)
    assert torch.isfinite(L)
    assert float(L) < 5e-3, f"matched-scene loss should be ~0; got {float(L):.6f}"
    print(f"[B1] loss_beam(matched scene) = {float(L):.6f}  OK")


def test_B2_loss_beam_increases_with_residual() -> None:
    H, W = 480, 640
    K = _make_K(H=H, W=W)
    D = _planar(H, W, 1.0)
    losses = []
    for d_meas in (1.0, 1.1, 1.3, 1.5):
        cones = [[_make_cone(center=(0.0, 0.0, 0.0), d_meas=d_meas)]]
        L = loss_beam(D=D, V=None, K_left=K, cones=cones, cone_proj_depth=D,
                       huber_delta=0.1)
        losses.append(float(L))
    print(f"[B2] loss_beam at d_meas in [1.0,1.1,1.3,1.5] = {losses}")
    for prev, nxt in zip(losses, losses[1:]):
        assert nxt > prev - 1e-6, "loss_beam not monotonic in residual"


def test_B3_loss_beam_zero_omega() -> None:
    H, W = 480, 640
    K = _make_K(H=H, W=W)
    D = _planar(H, W, 1.0)
    cones = [[_make_cone(omega=0.0, d_meas=99.0)]]
    L = loss_beam(D=D, V=None, K_left=K, cones=cones, cone_proj_depth=D)
    assert float(L) == 0.0
    print(f"[B3] loss_beam(omega=0) = {float(L):.6f}  OK")


# ---------------------------------------------------------------------------
# loss_fly
# ---------------------------------------------------------------------------


def test_B4_loss_fly_silent_when_satisfied() -> None:
    H, W = 480, 640
    K = _make_K(H=H, W=W)
    D = _planar(H, W, 1.5)
    # All cone pixels at z=1.5 are FARTHER than d_meas - delta = 1.0 - 0.05 = 0.95
    # so the one-sided penalty must stay at 0.
    cones = [[_make_cone(center=(0.0, 0.0, 0.0), d_meas=1.0)]]
    L = loss_fly(D=D, V=None, K_left=K, cones=cones, cone_proj_depth=D,
                  delta_m=0.05)
    assert float(L) == 0.0
    print(f"[B4] loss_fly(all-far) = {float(L):.6f}  OK")


def test_B5_loss_fly_positive_when_violated() -> None:
    H, W = 480, 640
    K = _make_K(H=H, W=W)
    # cone pixels at z=0.5 are closer than d_meas - delta = 1.0 - 0.05 = 0.95
    D = _planar(H, W, 0.5)
    cones = [[_make_cone(center=(0.0, 0.0, 0.0), d_meas=1.0)]]
    L = loss_fly(D=D, V=None, K_left=K, cones=cones, cone_proj_depth=D,
                  delta_m=0.05)
    expected = (1.0 - 0.05 - 0.5) ** 2  # uniform pixels => mean of (0.45)^2
    assert abs(float(L) - expected) < 1e-3, f"got {float(L):.4f}, expected {expected:.4f}"
    print(f"[B5] loss_fly(close-scene) = {float(L):.6f} ~ {expected:.6f}  OK")


# ---------------------------------------------------------------------------
# loss_cov
# ---------------------------------------------------------------------------


def test_B6_loss_cov_zero_with_full_validity() -> None:
    H, W = 480, 640
    K = _make_K(H=H, W=W)
    V = torch.ones(1, 1, H, W)
    D = _planar(H, W, 1.0)
    cones = [[_make_cone(center=(0.0, 0.0, 0.0), d_meas=1.0)]]
    L = loss_cov(V=V, K_left=K, cones=cones, cone_proj_depth=D, c_min=0.4)
    assert float(L) == 0.0
    print(f"[B6] loss_cov(V=1) = {float(L):.6f}  OK")


def test_B7_loss_cov_saturates_with_zero_validity() -> None:
    H, W = 480, 640
    K = _make_K(H=H, W=W)
    V = torch.zeros(1, 1, H, W)
    D = _planar(H, W, 1.0)
    cones = [[_make_cone(center=(0.0, 0.0, 0.0), d_meas=1.0)]]
    L = loss_cov(V=V, K_left=K, cones=cones, cone_proj_depth=D, c_min=0.4)
    # Single cone, omega=1, mean V=0, shortfall=0.4 -> 0.16; normalised by sum_omega=1.
    expected = 0.4 ** 2
    assert abs(float(L) - expected) < 1e-3, f"got {float(L):.4f}, expected {expected:.4f}"
    print(f"[B7] loss_cov(V=0) = {float(L):.6f} ~ {expected:.6f}  OK")


# ---------------------------------------------------------------------------
# Empty-cone batches
# ---------------------------------------------------------------------------


def test_B8_empty_cones_zero() -> None:
    H, W = 64, 64
    K = _make_K(H=H, W=W)
    D = _planar(H, W, 1.0)
    V = torch.full((1, 1, H, W), 0.5)
    cones = [[]]
    L_beam = loss_beam(D=D, V=V, K_left=K, cones=cones, cone_proj_depth=D)
    L_fly = loss_fly(D=D, V=V, K_left=K, cones=cones, cone_proj_depth=D)
    L_cov = loss_cov(V=V, K_left=K, cones=cones, cone_proj_depth=D)
    for name, val in (("beam", L_beam), ("fly", L_fly), ("cov", L_cov)):
        assert float(val) == 0.0, f"loss_{name} non-zero on empty cones"
    print("[B8] all three losses == 0 on empty cones  OK")


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------


def test_B9_gradient_flow() -> None:
    H, W = 480, 640
    K = _make_K(H=H, W=W)
    z_grid = torch.linspace(0.8, 1.4, W).expand(H, W)
    D = z_grid.unsqueeze(0).unsqueeze(0).clone().requires_grad_(True)
    V = torch.sigmoid(torch.randn(1, 1, H, W)).requires_grad_(True)
    cones = [[
        _make_cone(center=(-0.10, 0.0, 0.0), d_meas=0.8),
        _make_cone(center=(0.10, 0.0, 0.0), d_meas=1.4),
    ]]

    L_beam = loss_beam(D=D, V=V, K_left=K, cones=cones, cone_proj_depth=D.detach())
    L_fly = loss_fly(D=D, V=V, K_left=K, cones=cones, cone_proj_depth=D.detach())
    L_cov = loss_cov(V=V, K_left=K, cones=cones, cone_proj_depth=D.detach())
    total = L_beam + L_fly + L_cov
    total.backward()
    assert D.grad is not None and torch.isfinite(D.grad).all() and D.grad.abs().sum() > 0
    assert V.grad is not None and torch.isfinite(V.grad).all() and V.grad.abs().sum() > 0
    print(f"[B9] grad norms: |dD|={D.grad.abs().sum():.4f}  "
          f"|dV|={V.grad.abs().sum():.4f}  OK")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> int:
    torch.manual_seed(0)
    t0 = time.time()
    tests = [
        test_B1_loss_beam_zero_on_matched_scene,
        test_B2_loss_beam_increases_with_residual,
        test_B3_loss_beam_zero_omega,
        test_B4_loss_fly_silent_when_satisfied,
        test_B5_loss_fly_positive_when_violated,
        test_B6_loss_cov_zero_with_full_validity,
        test_B7_loss_cov_saturates_with_zero_validity,
        test_B8_empty_cones_zero,
        test_B9_gradient_flow,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {fn.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} BCA-loss tests passed in {time.time()-t0:.1f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
