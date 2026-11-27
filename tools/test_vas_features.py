"""CPU smoke tests for the VAS feature builder and head."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.uw.vas_features import (  # noqa: E402
    COMPACT_VAS_FEATURE_NAMES,
    COMPACT_VAS_VARIANT_MASKS,
    VAS_FEATURE_NAMES,
    acoustic_shell_support,
    acoustic_residual_maps,
    build_compact_vas_feature_tensor,
    build_vas_feature_tensor,
    depth_gradient,
    disparity_to_depth,
    pvis_boundary_score,
    pvis_valid_from_logits,
    normalize_feature_residual_l1,
)
from core.uw.vas_head import (  # noqa: E402
    COMPACT_VAS_SCHEMA_VERSION,
    VASHead,
    apply_validity_to_depth,
    load_compact_vas_checkpoint,
    validity_metrics,
    vas_loss,
)
from tools.train_vas_compact import (  # noqa: E402
    capture_rng_state,
    make_epoch_train_loader,
    restore_rng_state,
)


def _make_K(B: int = 1, H: int = 64, W: int = 96, fx: float = 1000.0) -> torch.Tensor:
    fy = fx
    cx = (W - 1) / 2.0
    cy = (H - 1) / 2.0
    K = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float32)
    return K.unsqueeze(0).expand(B, 3, 3).contiguous()


def _cone(d_meas: float = 1.0, theta_deg: float = 2.0) -> dict:
    return {
        "sensor_id": 0,
        "center_m": np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
        "axis": np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
        "theta_half_deg": float(theta_deg),
        "min_range_m": 0.02,
        "max_range_m": 3.0,
        "d_meas": float(d_meas),
        "omega": 1.0,
    }


def test_no_cones_are_safe() -> None:
    B, H, W = 2, 32, 48
    D = torch.ones(B, 1, H, W)
    P = torch.full_like(D, 0.8)
    K = _make_K(B, H, W)
    features, maps = build_vas_feature_tensor(P, D, K, [[], []], return_maps=True)
    assert features.shape == (B, len(VAS_FEATURE_NAMES), H, W)
    assert torch.isfinite(features).all()
    assert maps["u_abs_residual"].abs().sum() == 0
    assert maps["u_hit_mask"].abs().sum() == 0
    print("[T1] no-cone VAS maps are finite zeros for acoustic channels  OK")


def test_acoustic_residual_monotonic() -> None:
    H, W = 64, 96
    D = torch.ones(1, 1, H, W)
    K = _make_K(1, H, W, fx=2000.0)
    matched = acoustic_residual_maps(D, K, [[_cone(d_meas=1.0)]], residual_scale_m=1.0)
    shifted = acoustic_residual_maps(D, K, [[_cone(d_meas=0.8)]], residual_scale_m=1.0)
    hit = matched["u_hit_mask"].bool()
    assert hit.any(), "synthetic cone should hit pixels"
    matched_mean = float(matched["u_abs_residual"][hit].mean())
    shifted_mean = float(shifted["u_pos_residual"][hit].mean())
    assert matched_mean < 0.02, matched_mean
    assert shifted_mean > matched_mean + 0.15, (matched_mean, shifted_mean)
    print(
        f"[T2] acoustic residuals respond to d_meas shift: "
        f"matched={matched_mean:.4f}, shifted_pos={shifted_mean:.4f}  OK"
    )


def test_visual_cues_and_depth_conversion() -> None:
    H, W = 16, 24
    logits = torch.zeros(1, 2, H, W)
    logits[:, 1, :, W // 2 :] = 4.0
    P = pvis_valid_from_logits(logits)
    boundary = pvis_boundary_score(P)
    assert P.shape == (1, 1, H, W)
    assert float(boundary.max()) > 0.5

    disp = torch.full((1, 1, H, W), 20.0)
    K = _make_K(1, H, W, fx=400.0)
    baseline = torch.tensor([0.1])
    D = disparity_to_depth(disp, K, baseline)
    assert abs(float(D.mean()) - 2.0) < 1e-5
    D[:, :, :, W // 2 :] = 3.0
    grad = depth_gradient(D, scale_m=0.5)
    assert float(grad.max()) > 0.9
    print("[T3] P_vis boundary, disparity->depth and depth-gradient cues  OK")


def test_compact_vas_contract() -> None:
    H, W = 32, 48
    D = torch.ones(1, 1, H, W)
    P = torch.full_like(D, 0.75)
    residual = torch.linspace(0.0, 2.0, H * W).view(1, 1, H, W)
    K = _make_K(1, H, W, fx=1200.0)
    cones = [[_cone(d_meas=1.0, theta_deg=4.0)]]
    full, maps = build_compact_vas_feature_tensor(
        P,
        D,
        K,
        cones,
        residual,
        acoustic_residual_scale_m=0.25,
        variant="VAS",
        return_maps=True,
    )
    assert full.shape == (1, len(COMPACT_VAS_FEATURE_NAMES), H, W)
    assert torch.isfinite(full).all()
    assert float(full[:, 0].mean()) == float(P.mean())
    assert float(full[:, 1].max()) <= 1.0
    assert float(full[:, 2].max()) <= 1.0
    assert maps["u_hit_mask"].any()

    for variant, expected in COMPACT_VAS_VARIANT_MASKS.items():
        features = build_compact_vas_feature_tensor(
            P, D, K, cones, residual, variant=variant
        )
        channel_energy = features.abs().sum(dim=(0, 2, 3)) > 0
        assert channel_energy.tolist() == [bool(value) for value in expected]

    no_cone, no_cone_maps = build_compact_vas_feature_tensor(
        P, D, K, [[]], residual, variant="VAS", return_maps=True
    )
    assert no_cone[:, 1].abs().sum() == 0
    assert no_cone_maps["u_hit_mask"].abs().sum() == 0

    normalised = normalize_feature_residual_l1(residual)
    assert torch.isfinite(normalised).all()
    assert 0.0 <= float(normalised.min()) <= float(normalised.max()) <= 1.0
    support = acoustic_shell_support(maps, residual_scale_m=0.25)
    assert support.shape == P.shape
    compact_head = VASHead(in_channels=3, hidden_channels=8, num_blocks=2, prior_valid=0.5)
    compact_logits = compact_head(full)
    compact_target = torch.ones_like(P)
    compact_loss, _ = vas_loss(compact_logits, compact_target)
    compact_loss.backward()
    assert compact_logits.shape == P.shape
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in compact_head.parameters()
    )
    print("[T4] compact V-A-S masks, normalisation and 3-channel head  OK")


def test_compact_checkpoint_contract() -> None:
    head = VASHead(in_channels=3, hidden_channels=8, num_blocks=2, prior_valid=0.5)
    payload = {
        "schema_version": COMPACT_VAS_SCHEMA_VERSION,
        "feature_contract": "compact_vas_v2",
        "feature_names": list(COMPACT_VAS_FEATURE_NAMES),
        "variant": "VAS",
        "variant_mask": list(COMPACT_VAS_VARIANT_MASKS["VAS"]),
        "vas_head": head.state_dict(),
    }
    metadata = load_compact_vas_checkpoint(head, payload, variant="VAS", strict=True)
    assert metadata["feature_contract"] == "compact_vas_v2"
    assert metadata["variant"] == "VAS"
    bad = dict(payload)
    bad["feature_names"] = ["legacy", "seven", "channels"]
    try:
        load_compact_vas_checkpoint(head, bad, variant="VAS", strict=True)
    except RuntimeError:
        pass
    else:
        raise AssertionError("legacy feature names must fail compact contract validation")
    bad_schema = dict(payload)
    bad_schema["schema_version"] = 0
    try:
        load_compact_vas_checkpoint(head, bad_schema, variant="VAS", strict=True)
    except RuntimeError:
        pass
    else:
        raise AssertionError("unsupported compact VAS schema must fail validation")
    print("[T4b] compact checkpoint metadata and strict loading  OK")


def test_vas_head_loss_metrics_and_legacy_depth_export() -> None:
    B, H, W = 2, 24, 32
    x = torch.rand(B, len(VAS_FEATURE_NAMES), H, W, requires_grad=True)
    target = torch.zeros(B, 1, H, W)
    target[:, :, :, : W // 2] = 1.0
    head = VASHead(hidden_channels=16, num_blocks=2, prior_valid=0.5)
    logits, prob = head(x, return_prob=True)
    loss, parts = vas_loss(logits, target, dice_weight=0.5)
    loss.backward()
    grad_sum = sum(
        float(p.grad.abs().sum())
        for p in head.parameters()
        if p.grad is not None and torch.isfinite(p.grad).all()
    )
    assert math.isfinite(float(loss.detach()))
    assert grad_sum > 0
    assert "bce" in parts and "dice" in parts

    perfect_prob = target.clone()
    m = validity_metrics(perfect_prob, target, threshold=0.5)
    assert m["HR"] == 0.0 and m["CR"] == 1.0 and m["valid_mIoU"] == 1.0

    D_raw = torch.full_like(target, 2.0)
    D_eval, valid_mask = apply_validity_to_depth(D_raw, perfect_prob, threshold=0.5, return_mask=True)
    assert valid_mask[:, :, :, : W // 2].all()
    assert not valid_mask[:, :, :, W // 2 :].any()
    assert float(D_eval[:, :, :, W // 2 :].mean()) == 50.0
    print("[T5] head/metrics and legacy D_far export helper compatibility  OK")


def test_resume_sampler_and_rng_state() -> None:
    dataset = torch.utils.data.TensorDataset(torch.arange(20))
    template = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True)
    args = SimpleNamespace(seed=666, batch_size=2, num_workers=0)

    def order(epoch: int):
        loader = make_epoch_train_loader(torch, template, args, epoch)
        return torch.cat([batch[0] for batch in loader]).tolist()

    assert order(3) == order(3)
    assert order(3) != order(4)

    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    state = capture_rng_state(torch)
    expected = (random.random(), float(np.random.rand()), float(torch.rand(())))
    restore_rng_state(torch, state)
    actual = (random.random(), float(np.random.rand()), float(torch.rand(())))
    assert actual == expected
    print("[T6] deterministic epoch sampler and RNG restore  OK")


def main() -> None:
    torch.manual_seed(7)
    test_no_cones_are_safe()
    test_acoustic_residual_monotonic()
    test_visual_cues_and_depth_conversion()
    test_compact_vas_contract()
    test_compact_checkpoint_contract()
    test_vas_head_loss_metrics_and_legacy_depth_export()
    test_resume_sampler_and_rng_state()
    print("All VAS smoke tests passed.")


if __name__ == "__main__":
    main()
