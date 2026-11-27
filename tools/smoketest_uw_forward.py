"""Static smoketest for PR-B+ UnderwaterStereo forward integration.

Does NOT load checkpoints, does NOT run mono encoder. Only validates:

* The patched ``UnderwaterStereo.forward`` signature accepts the new
  ``ultrasonic / K_left / baseline_m`` kwargs (checked via AST so we do
  not import torch -- the local yolo5 env is sometimes incomplete).
* The hybrid_acoustic_scale_fit import path resolves cleanly.
* The (alpha, beta, fit_status) plumbing returns sane dummy values when
  the function is exercised on tiny tensors.
* Backward-compatibility: ``forward`` still keeps the legacy
  ``compute_scale_shift`` path so passing ``ultrasonic=None`` does not
  alter UnderwaterStereo behaviour.

Run on CPU with the yolo5 conda env (where torch is installed)::

    python tools/smoketest_uw_forward.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Source-level checks (no torch import needed for UnderwaterStereo.forward inspection)
# ---------------------------------------------------------------------------


def _read_stereo_source() -> str:
    return (REPO_ROOT / "core" / "underwater_stereo.py").read_text(encoding="utf-8")


def _find_forward_args(src: str) -> list[str]:
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "UnderwaterStereo":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "forward":
                    return [a.arg for a in item.args.args] + [a.arg for a in item.args.kwonlyargs]
    raise AssertionError("UnderwaterStereo.forward not found in core/underwater_stereo.py")


def test_forward_signature() -> None:
    src = _read_stereo_source()
    args = _find_forward_args(src)
    needed = {"ultrasonic", "K_left", "baseline_m"}
    missing = needed - set(args)
    if missing:
        raise AssertionError(f"UnderwaterStereo.forward missing kwargs: {missing}; got {args}")
    print(f"[S1] UnderwaterStereo.forward signature exposes {sorted(needed)}  OK")


def test_backward_compat() -> None:
    """forward keeps the legacy compute_scale_shift fallback AND wires the
    new uw_* fields through every return path."""
    src = _read_stereo_source()
    if "use_acoustic_anchor" not in src:
        raise AssertionError("forward did not retain the acoustic-anchor branch")
    if "compute_scale_shift" not in src:
        raise AssertionError("forward dropped the legacy compute_scale_shift path")
    # The acoustic branch must be guarded by uw_mode + ultrasonic-not-None.
    if "uw_mode and ultrasonic is not None" not in src:
        raise AssertionError("acoustic branch is not gated on uw_mode + ultrasonic args")
    # All four return statements should publish (uw_alpha, uw_beta, uw_fit_status).
    for key in ("uw_alpha", "uw_beta", "uw_fit_status"):
        if src.count(key) < 4:
            raise AssertionError(f"forward must expose {key} on every return path "
                                  f"(found {src.count(key)} occurrences)")
    print("[S2] forward keeps the legacy fallback and publishes "
          "(uw_alpha, uw_beta, uw_fit_status) on every return  OK")


# ---------------------------------------------------------------------------
# Pure-torch checks (no model import; uses core.uw.beam_cone directly)
# ---------------------------------------------------------------------------


def test_uw_module_imports() -> None:
    from core.uw.beam_cone import (
        hybrid_acoustic_scale_fit, project_beam_cone, cone_softmin,
    )  # noqa: F401
    print("[S3] core.uw.beam_cone imports cleanly  OK")


def test_uw_dataloader_imports() -> None:
    from core.dataset.oceansim_uw import OceanSimUW, uw_collate_fn  # noqa: F401
    print("[S4] core.dataset.oceansim_uw imports cleanly  OK")


def test_uw_pipeline_glue() -> None:
    """Wire a synthetic 1/4-resolution batch end-to-end with three distinct
    cone depths so the affine fit is well-conditioned."""
    from core.uw.beam_cone import hybrid_acoustic_scale_fit

    B, H, W = 1, 180, 320         # 1/4 of 720x1280
    fx_full = 447.04
    fx_4x = fx_full * 0.25
    cx_4x = (W - 1) / 2.0
    cy_4x = (H - 1) / 2.0

    K_4x = torch.tensor([[fx_4x, 0, cx_4x], [0, fx_4x, cy_4x], [0, 0, 1]],
                        dtype=torch.float32).unsqueeze(0).expand(B, 3, 3).contiguous()

    # Three vertical bands at 0.7 / 1.5 / 2.4 m; mono = (depth - 0.3) / 2.0
    alpha_true, beta_true = 2.0, 0.3
    D_stereo = torch.full((B, 1, H, W), 1.5, dtype=torch.float32)
    D_stereo[..., : W // 3] = 0.7
    D_stereo[..., 2 * W // 3:] = 2.4
    D_mono = (D_stereo - beta_true) / alpha_true

    def _cone_for_px(px: int, z: float, d: float) -> dict:
        x_m = (px - cx_4x) / fx_4x * z
        return {
            "sensor_id": 0,
            "center_m": np.asarray([x_m, 0.0, 0.0], dtype=np.float32),
            "axis": np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
            "theta_half_deg": 12.0,
            "min_range_m": 0.02,
            "max_range_m": 3.0,
            "d_meas": d,
            "omega": 1.0,
        }
    cones = [[
        _cone_for_px(W // 6, 0.7, 0.7),
        _cone_for_px(W // 2, 1.5, 1.5),
        _cone_for_px(5 * W // 6, 2.4, 2.4),
    ]]

    alpha, beta, info = hybrid_acoustic_scale_fit(
        D_mono=D_mono, D_stereo=D_stereo, K_left=K_4x, cones=cones,
        cone_proj_depth=D_stereo, W_a=0.95,
    )
    a, b = float(alpha[0]), float(beta[0])
    err_alpha = abs(a - alpha_true) / alpha_true
    err_beta = abs(b - beta_true)
    print(f"[S5] hybrid_acoustic_scale_fit on 1/4 res: "
          f"alpha={a:.3f} beta={b:.3f}  (true={alpha_true}, {beta_true})  "
          f"err_alpha={err_alpha:.3f}  err_beta={err_beta:.3f}  "
          f"status={info['fit_status'][0]}")
    assert err_alpha < 0.10 and err_beta < 0.10, "affine recovery outside 10% tolerance"


def main() -> int:
    tests = [
        test_forward_signature,
        test_backward_compat,
        test_uw_module_imports,
        test_uw_dataloader_imports,
        test_uw_pipeline_glue,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {fn.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} smoketests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
