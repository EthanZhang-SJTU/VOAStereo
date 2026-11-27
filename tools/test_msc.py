"""CPU smoke tests for VAS-guided MSC refinement, losses, and metrics."""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.uw.msc import (  # noqa: E402
    MSCRefiner,
    RegionalDisparityAccumulator,
    VASMSCRefinement,
    ValidityAccumulator,
    global_disparity_target,
    msc_loss,
    prepare_regional_evaluation,
)
from tools.eval_msc_audit import (  # noqa: E402
    MacroRegionalAccumulator,
    build_audit_predictions,
    compute_acceptance_gate,
    finalize_outputs,
    method_names,
    restore_macro_map,
    restore_regional_map,
    serialize_progress,
    validate_restored_state,
)
from tools.eval_msc_gru_necessity import (  # noqa: E402
    build_decision,
    build_frame_drift_row,
    water_drift_correlations,
)
from tools.eval_msc_calibration_sweep import calibrated_gate  # noqa: E402
from tools.eval_msc_reliability_audit import (  # noqa: E402
    ConditionalSurfaceAccumulator,
    STEREO_RELIABILITY_FEATURE_NAMES,
    validate_reliability_maps,
)
from tools.train_msc import stratified_monitor_indices  # noqa: E402


def _make_regions(height: int = 24, width: int = 32):
    valid_gt = torch.zeros(1, 1, height, width)
    valid_gt[..., : width // 2] = 1.0
    disp_gt = torch.full_like(valid_gt, float("nan"))
    disp_gt[..., : width // 2] = 12.0
    valid_disp = torch.isfinite(disp_gt)
    return disp_gt, valid_gt, valid_disp


def test_identity_initialization_and_gradient() -> None:
    torch.manual_seed(7)
    disp_gt, valid_gt, valid_disp = _make_regions()
    raw = torch.where(valid_gt.bool(), torch.full_like(valid_gt, 10.0), torch.full_like(valid_gt, 30.0))
    validity = torch.where(valid_gt.bool(), torch.full_like(valid_gt, 0.9), torch.full_like(valid_gt, 0.1))
    boundary = torch.zeros_like(validity)
    refiner = MSCRefiner(max_disp=192, hidden_channels=16, num_blocks=2)
    pred = refiner(raw, validity, boundary)
    assert torch.equal(pred, raw), "zero-initialized MSC must be exactly identity"
    loss, parts = msc_loss(
        pred,
        disp_gt,
        valid_gt,
        valid_disp,
        boundary,
        validity_prob=validity,
        max_disp=192,
    )
    loss.backward()
    grad_sum = sum(
        float(param.grad.abs().sum())
        for param in refiner.parameters()
        if param.grad is not None
    )
    assert math.isfinite(float(loss)) and grad_sum > 0
    assert parts["surface_pixels"] > 0 and parts["water_pixels"] > 0
    print("[T1] MSC identity initialization and backward pass  OK")


def test_safe_refiner_identity_gradient_and_monotonicity() -> None:
    torch.manual_seed(11)
    _disp_gt, valid_gt, _valid_disp = _make_regions()
    raw = torch.full_like(valid_gt, 30.0)
    validity = torch.where(
        valid_gt.bool(), torch.full_like(valid_gt, 0.95), torch.full_like(valid_gt, 0.05)
    )
    boundary = torch.zeros_like(raw)
    refiner = MSCRefiner(
        max_disp=192,
        hidden_channels=8,
        num_blocks=1,
        variant="safe_v1",
        safe_invalid_power=2.0,
    )
    identity = refiner(raw, validity, boundary)
    assert torch.equal(identity, raw), "safe_v1 must start as exact identity"
    identity[~valid_gt.bool()].mean().backward()
    gradient = sum(
        float(parameter.grad.abs().sum())
        for parameter in refiner.parameters()
        if parameter.grad is not None
    )
    assert gradient > 0, "safe_v1 identity point must retain a training gradient"

    with torch.no_grad():
        refiner.suppression_head.bias.fill_(2.0)
        suppressed, debug = refiner(raw, validity, boundary, return_debug=True)
    assert bool((suppressed <= raw).all()), "safe_v1 may never increase disparity"
    valid_ratio = float(suppressed[valid_gt.bool()].mean() / raw[valid_gt.bool()].mean())
    water_ratio = float(suppressed[~valid_gt.bool()].mean() / raw[~valid_gt.bool()].mean())
    assert valid_ratio > 0.99 and water_ratio < 0.2, (valid_ratio, water_ratio)
    assert float(debug["msc_invalid_confidence"][valid_gt.bool()].max()) < 0.01
    assert float(debug["msc_invalid_confidence"][~valid_gt.bool()].min()) > 0.99
    print("[T1b] safe_v1 identity, gradient, and attenuation-only contract  OK")


def test_learned_phi_initialization_bounds_and_gradient() -> None:
    torch.manual_seed(13)
    raw = torch.rand(1, 1, 12, 20) * 40.0
    validity = torch.rand_like(raw)
    validity[..., 0, 0] = 0.0
    validity[..., 0, 1] = 1.0
    boundary = torch.rand_like(raw)
    refiner = MSCRefiner(
        max_disp=192,
        hidden_channels=8,
        num_blocks=1,
        variant="learned_phi_v1",
        phi_max_logit_delta=6.0,
    )
    initial, debug = refiner(raw, validity, boundary, return_debug=True)
    assert torch.equal(debug["msc_phi"], validity)
    assert torch.equal(initial, raw * validity)

    initial.mean().backward()
    gradient = sum(
        float(parameter.grad.abs().sum())
        for parameter in refiner.parameters()
        if parameter.grad is not None
    )
    assert gradient > 0, "learned_phi_v1 must be trainable at its soft-V anchor"

    with torch.no_grad():
        refiner.phi_residual_head.bias.fill_(1.5)
        output_a, debug_a = refiner(raw, validity, boundary, return_debug=True)
        _output_b, debug_b = refiner(raw * 3.0, validity, boundary, return_debug=True)
    assert bool((debug_a["msc_phi"] >= 0).all() and (debug_a["msc_phi"] <= 1).all())
    assert bool((output_a >= 0).all() and (output_a <= raw).all())
    assert torch.equal(debug_a["msc_phi"], debug_b["msc_phi"]), (
        "phi must depend on V,B only, never on raw disparity"
    )

    legacy = MSCRefiner(max_disp=192, hidden_channels=8, num_blocks=1, variant="legacy")
    try:
        legacy.load_state_dict(refiner.state_dict(), strict=True)
    except RuntimeError:
        pass
    else:
        raise AssertionError("strict loading must reject a learned-phi/legacy variant mix")
    print("[T1c] learned_phi_v1 anchor, bounds, gradient, and isolation  OK")


def _diagnostic_metrics(
    boundary: float, interior: float, valid_bias: float = 0.0
) -> dict:
    return {
        "boundary_valid_EPE": float(boundary),
        "valid_interior_EPE": float(interior),
        "boundary_valid_bad3": 0.2,
        "valid_interior_bad3": 0.2,
        "all_EPE": 10.0,
        "valid_EPE": float(interior),
        "valid_bias": float(valid_bias),
        "valid_interior_bias": float(valid_bias),
        "boundary_valid_bias": float(valid_bias),
        "water_EPE": 20.0,
        "boundary_EPE": float(boundary),
    }


def test_gru_diagnostic_separates_global_boundary_and_repaired_drift() -> None:
    args = SimpleNamespace(
        diagnostic_iters=[1, 22],
        iters=22,
        trigger_abs_px=0.5,
        trigger_rel=0.05,
        trigger_min_scenes=2,
    )
    names = ("iter_01_pre_remp", "iter_22_pre_remp", "final_post_remp")

    # A generic +1 px regression is whole-surface drift even though the
    # boundary-minus-interior contrast is unchanged.
    generic = {
        names[0]: _diagnostic_metrics(2.0, 2.0),
        names[1]: _diagnostic_metrics(3.0, 3.0),
        names[2]: _diagnostic_metrics(3.0, 3.0),
        "gt_validity_output_oracle": _diagnostic_metrics(3.0, 3.0),
    }
    generic_decision = build_decision(
        args, generic, {"a": generic, "b": generic}
    )
    assert generic_decision["status"] == "IN_GRU_GLOBAL_SURFACE_DRIFT_DETECTED"
    assert generic_decision["generic_recurrent_degradation_detected"] is True

    combined = {
        names[0]: _diagnostic_metrics(2.0, 2.0),
        names[1]: _diagnostic_metrics(4.0, 3.0),
        names[2]: _diagnostic_metrics(4.0, 3.0),
        "gt_validity_output_oracle": _diagnostic_metrics(4.0, 3.0),
    }
    combined_decision = build_decision(
        args, combined, {"a": combined, "b": combined}
    )
    assert combined_decision["status"] == (
        "IN_GRU_GLOBAL_AND_BOUNDARY_DRIFT_DETECTED"
    )

    repaired = {
        names[0]: _diagnostic_metrics(2.0, 2.0, valid_bias=0.0),
        names[1]: _diagnostic_metrics(3.0, 3.0, valid_bias=-1.0),
        names[2]: _diagnostic_metrics(2.0, 2.0, valid_bias=0.0),
        "gt_validity_output_oracle": _diagnostic_metrics(2.0, 2.0),
    }
    repaired_decision = build_decision(
        args, repaired, {"a": repaired, "b": repaired}
    )
    assert repaired_decision["status"] == "LATE_GRU_DRIFT_REPAIRED_BY_REMP"
    assert repaired_decision["gru_global"]["valid_bias_delta_px"] == -1.0
    assert repaired_decision["net_surface_damage_detected"] is False

    recurrent = {
        names[0]: _diagnostic_metrics(2.0, 2.0),
        names[1]: _diagnostic_metrics(3.0, 2.0),
        names[2]: _diagnostic_metrics(3.0, 2.0),
        "gt_validity_output_oracle": _diagnostic_metrics(3.0, 2.0),
    }
    recurrent_decision = build_decision(
        args, recurrent, {"a": recurrent, "b": recurrent}
    )
    assert recurrent_decision["status"] == "IN_GRU_BOUNDARY_CONTAMINATION_DETECTED"
    assert recurrent_decision["gru_triggered_scenes"] == 2

    remp_only = {
        names[0]: _diagnostic_metrics(2.0, 2.0),
        names[1]: _diagnostic_metrics(2.0, 2.0),
        names[2]: _diagnostic_metrics(3.0, 2.0),
        "gt_validity_output_oracle": _diagnostic_metrics(3.0, 2.0),
    }
    remp_decision = build_decision(
        args, remp_only, {"a": remp_only, "b": remp_only}
    )
    assert remp_decision["status"] == "REMP_BOUNDARY_DEGRADATION_ONLY"

    insufficient = build_decision(args, recurrent, {"a": recurrent})
    assert insufficient["status"] == "INSUFFICIENT_SCENE_COVERAGE"
    assert insufficient["recommended_placement"] == (
        "run_full_audit_before_placement_decision"
    )
    print("[T1d] Diagnostic A separates global, boundary, repaired, and REMP drift  OK")


def test_gru_frame_drift_and_water_correlation() -> None:
    args = SimpleNamespace(
        diagnostic_iters=[1, 4, 8, 12, 15, 16, 17, 18, 19, 20, 21, 22],
        iters=22,
    )
    rows = []
    for index, water_fraction in enumerate((0.1, 0.3, 0.5, 0.7)):
        water_pixels = int(1000 * water_fraction)

        def endpoint(valid_epe: float, bias: float) -> dict:
            metrics = _diagnostic_metrics(valid_epe, valid_epe, valid_bias=bias)
            metrics.update(
                {
                    "all_pixels": 1000,
                    "unknown_pixels": 0,
                    "water_pixels": water_pixels,
                    "valid_pixels": 1000 - water_pixels,
                    "valid_interior_pixels": 500,
                }
            )
            return metrics

        frame_metrics = {
            "iter_15_pre_remp": endpoint(1.0, 0.0),
            "iter_22_pre_remp": endpoint(
                1.0 + water_fraction, -water_fraction
            ),
            "final_post_remp": endpoint(
                1.0 + 0.5 * water_fraction, -0.5 * water_fraction
            ),
        }
        rows.append(
            build_frame_drift_row(
                args,
                dataset_position=index,
                validation_index=index,
                scene="scene_a" if index < 2 else "scene_b",
                frame_id=f"frame_{index}",
                frame_metrics=frame_metrics,
            )
        )

    round_trip = json.loads(json.dumps(rows))
    assert round_trip == rows
    correlations = water_drift_correlations(rows)
    target = next(
        row
        for row in correlations
        if row["scope"] == "all_frames"
        and row["metric"] == "late_gru_valid_EPE_delta_px"
    )
    assert math.isclose(target["pearson_r"], 1.0, abs_tol=1e-9)
    assert math.isclose(target["slope_per_10pp_water"], 0.1, abs_tol=1e-9)
    print("[T1f] per-frame GRU drift and water-fraction correlation  OK")


def test_continuous_calibration_gate() -> None:
    validity = torch.tensor([[[[0.0, 0.1, 0.5, 0.9, 1.0]]]])
    identity = calibrated_gate(validity, tau=0.5, temperature=1.0)
    assert torch.allclose(identity, validity, atol=1e-6)
    sharp = calibrated_gate(validity, tau=0.5, temperature=0.1)
    assert sharp[0, 0, 0, 0] == 0.0 and sharp[0, 0, 0, -1] == 1.0
    assert sharp[0, 0, 0, 1] < identity[0, 0, 0, 1]
    assert sharp[0, 0, 0, 3] > identity[0, 0, 0, 3]
    assert bool((sharp[..., 1:] >= sharp[..., :-1]).all())
    print("[T1e] continuous sigmoid calibration endpoints and sharpening  OK")


def test_global_target_and_regional_metrics() -> None:
    disp_gt, valid_gt, valid_disp = _make_regions()
    regions = global_disparity_target(disp_gt, valid_gt, valid_disp)
    assert bool((regions["target"][regions["water"]] == 0).all())
    perfect = regions["target"].clone()
    metrics = RegionalDisparityAccumulator()
    metrics.update(perfect, disp_gt, valid_gt, valid_disp)
    result = metrics.compute()
    for key in ("all_EPE", "valid_EPE", "water_EPE", "all_bad3", "water_bad3"):
        assert result[key] == 0.0, (key, result[key])
    assert result["all_pixels"] == result["valid_pixels"] + result["water_pixels"]
    assert result["all_bias"] == 0.0 and result["valid_interior_bias"] == 0.0
    print("[T2] zero-water target and valid/water/global metrics  OK")


def test_bounded_complete_and_conditional_metric_contracts() -> None:
    height, width = 8, 10
    valid_gt = torch.zeros(1, 1, height, width)
    valid_gt[..., : width // 2] = 1.0
    disp_gt = torch.full_like(valid_gt, float("nan"))
    disp_gt[valid_gt.bool()] = 12.0
    disp_gt[0, 0, 0, 0] = 192.0
    disp_gt[0, 0, 0, 1] = 240.0
    valid_disp = torch.isfinite(disp_gt)
    prepared = prepare_regional_evaluation(
        disp_gt,
        valid_gt,
        valid_disp,
        boundary_radius=2,
        min_disp=1e-3,
        max_disp=192.0,
    )
    assert prepared["unknown_pixels"] == 2
    assert prepared["mask_counts"]["valid"] == int(valid_gt.sum().item()) - 2

    prediction = prepared["target"].clone()
    scored_surface = torch.nonzero(
        prepared["masks"]["valid"].reshape(-1), as_tuple=False
    ).flatten()
    prediction.reshape(-1)[scored_surface[0]] = 0.0

    complete = RegionalDisparityAccumulator(boundary_radius=2)
    complete.update(prediction, disp_gt, valid_gt, valid_disp, prepared)
    complete_result = complete.compute()
    assert complete_result["valid_EPE"] > 0.0

    fx, baseline = 120.0, 0.1
    depth_gt = torch.full_like(disp_gt, float("nan"))
    depth_gt[prepared["masks"]["valid"]] = (
        fx * baseline / disp_gt[prepared["masks"]["valid"]]
    )
    batch = {
        "disp_gt": disp_gt,
        "depth_gt": depth_gt,
        "valid_gt": valid_gt,
        "valid_disp": valid_disp,
        "K_left": torch.tensor(
            [[[fx, 0.0, 0.0], [0.0, fx, 0.0], [0.0, 0.0, 1.0]]]
        ),
        "baseline_m": torch.tensor([baseline]),
    }
    conditional = ConditionalSurfaceAccumulator(
        min_disp=1e-3,
        max_disp=192.0,
        depth_min_m=0.05,
        depth_far_m=50.0,
        depth_bad_m=0.3,
        boundary_radius=2,
    )
    conditional.update(prediction, batch, prepared)
    conditional_result = conditional.compute()
    assert conditional_result["conditional_disp_valid_EPE"] == 0.0
    assert conditional_result["conditional_disp_valid_coverage"] < 1.0

    all_zero = ConditionalSurfaceAccumulator(1e-3, 192.0, 0.05, 50.0, 0.3, 2)
    all_zero.update(torch.zeros_like(prediction), batch, prepared)
    assert math.isnan(all_zero.compute()["conditional_disp_valid_EPE"])

    restored = ConditionalSurfaceAccumulator(1e-3, 192.0, 0.05, 50.0, 0.3, 2)
    restored.load_state_dict(json.loads(json.dumps(conditional.state_dict())))
    assert restored.compute() == conditional_result
    print("[T2b] bounded complete versus compare-compatible conditional metrics  OK")


def test_reliability_map_contract() -> None:
    raw = torch.zeros(1, 1, 8, 12)
    maps = {name: torch.zeros_like(raw) for name in STEREO_RELIABILITY_FEATURE_NAMES}
    validate_reliability_maps(raw, maps)
    bad = dict(maps)
    bad[STEREO_RELIABILITY_FEATURE_NAMES[0]] = torch.zeros(1, 1, 4, 6)
    try:
        validate_reliability_maps(raw, bad)
    except RuntimeError as error:
        assert "must match raw disparity" in str(error)
    else:
        raise AssertionError("shape mismatch was not rejected")
    print("[T2c] reliability feature names and full-resolution shapes  OK")


def test_vas_msc_composition_without_acoustic_returns() -> None:
    height, width = 24, 32
    raw = torch.full((1, 1, height, width), 20.0)
    semantic_logits = torch.zeros(1, 2, height, width)
    semantic_logits[:, 1] = 2.0
    K = torch.tensor(
        [[[100.0, 0.0, (width - 1) / 2], [0.0, 100.0, (height - 1) / 2], [0.0, 0.0, 1.0]]]
    )
    system = VASMSCRefinement(
        max_disp=192,
        vas_hidden_channels=8,
        vas_num_blocks=1,
        msc_hidden_channels=8,
        msc_num_blocks=1,
    )
    output = system(raw, semantic_logits, K, torch.tensor([0.1]), cones=[[]])
    assert torch.equal(output["disp_msc"], raw)
    assert output["validity_prob"].shape == raw.shape
    assert output["validity_boundary"].shape == raw.shape
    assert torch.isfinite(output["validity_prob"]).all()
    print("[T3] causal VAS->MSC composition with no acoustic returns  OK")


def test_validity_accumulator() -> None:
    _disp_gt, valid_gt, _valid_disp = _make_regions()
    perfect = valid_gt.clone()
    metrics = ValidityAccumulator(threshold=0.5)
    metrics.update(perfect, valid_gt)
    result = metrics.compute()
    assert result["HR"] == 0.0
    assert result["CR"] == 1.0
    assert result["valid_mIoU"] == 1.0
    assert result["invalid_recall"] == 1.0
    assert result["invalid_precision"] == 1.0
    print("[T4] pixel-weighted VAS metrics  OK")


def test_soft_affinity_preserves_water_surface_jump() -> None:
    disp_gt, valid_gt, valid_disp = _make_regions(height=16, width=24)
    pred = torch.where(valid_gt.bool(), torch.full_like(valid_gt, 12.0), torch.zeros_like(valid_gt))
    no_boundary = torch.zeros_like(pred)
    flat_validity = torch.full_like(pred, 0.5)
    separated_validity = torch.where(
        valid_gt.bool(), torch.full_like(pred, 0.95), torch.full_like(pred, 0.05)
    )
    _, flat_parts = msc_loss(
        pred,
        disp_gt,
        valid_gt,
        valid_disp,
        no_boundary,
        validity_prob=flat_validity,
        max_disp=192,
    )
    _, separated_parts = msc_loss(
        pred,
        disp_gt,
        valid_gt,
        valid_disp,
        no_boundary,
        validity_prob=separated_validity,
        max_disp=192,
    )
    assert separated_parts["smooth"] < flat_parts["smooth"] * 0.01, (
        flat_parts["smooth"],
        separated_parts["smooth"],
    )
    print("[T5] soft V affinity preserves a sharp water/surface disparity jump  OK")


def test_boundary_side_metrics_and_state_round_trip() -> None:
    disp_gt, valid_gt, valid_disp = _make_regions(height=18, width=30)
    target = global_disparity_target(disp_gt, valid_gt, valid_disp)["target"]
    prediction = target + 0.25
    metrics = RegionalDisparityAccumulator(boundary_radius=2)
    metrics.update(prediction, disp_gt, valid_gt, valid_disp)
    result = metrics.compute()
    assert result["boundary_pixels"] == (
        result["boundary_valid_pixels"] + result["boundary_water_pixels"]
    )
    assert result["boundary_valid_pixels"] > 0
    assert result["boundary_water_pixels"] > 0

    serialized = json.loads(json.dumps(metrics.state_dict()))
    restored = RegionalDisparityAccumulator(boundary_radius=2)
    restored.load_state_dict(serialized)
    assert restored.compute() == result

    validity = ValidityAccumulator(threshold=0.7)
    validity.update(valid_gt, valid_gt)
    validity_state = json.loads(json.dumps(validity.state_dict()))
    restored_validity = ValidityAccumulator(threshold=0.7)
    restored_validity.load_state_dict(validity_state)
    assert restored_validity.compute() == validity.compute()
    print("[T6] split boundary metrics and JSON state round-trip  OK")


def test_prepared_distance_regions_and_split_loss() -> None:
    disp_gt, valid_gt, valid_disp = _make_regions(height=24, width=40)
    raw = torch.where(valid_gt.bool(), torch.full_like(valid_gt, 11.0), torch.full_like(valid_gt, 24.0))
    pred = raw.clone()
    prepared = prepare_regional_evaluation(
        disp_gt, valid_gt, valid_disp, boundary_radius=3
    )
    direct = RegionalDisparityAccumulator(boundary_radius=3)
    reused = RegionalDisparityAccumulator(boundary_radius=3)
    direct.update(pred, disp_gt, valid_gt, valid_disp)
    reused.update(pred, disp_gt, valid_gt, valid_disp, prepared)
    assert direct.compute() == reused.compute()
    metrics = reused.compute()
    assert metrics["valid_pixels"] == (
        metrics["valid_interior_pixels"]
        + metrics["valid_d1_2_pixels"]
        + metrics["valid_d3_4_pixels"]
        + metrics["valid_d5_8_pixels"]
    )

    validity = valid_gt * 0.9 + (1.0 - valid_gt) * 0.1
    total, parts = msc_loss(
        pred,
        disp_gt,
        valid_gt,
        valid_disp,
        torch.zeros_like(pred),
        validity_prob=validity,
        max_disp=192,
        surface_weight=4.0,
        water_weight=1.0,
        boundary_weight=0.0,
        smooth_weight=0.0,
        disp_raw=raw,
        preserve_weight=2.0,
        boundary_valid_weight=2.0,
        boundary_water_weight=0.4,
    )
    assert math.isfinite(float(total))
    assert set(("boundary_valid", "boundary_water", "preserve_valid")) <= set(parts)
    assert parts["preserve_valid"] == 0.0
    print("[T6b] reusable distance bands and split safe loss  OK")


def test_audit_baseline_construction() -> None:
    raw = torch.tensor([[[[10.0, 20.0, float("nan")]]]])
    validity = torch.tensor([[[[1.0, 0.25, 0.75]]]])
    learned = torch.tensor([[[[9.0, 2.0, -1.0]]]])
    predictions = build_audit_predictions(raw, validity, learned, [0.5])
    assert torch.equal(predictions["raw"], torch.tensor([[[[10.0, 20.0, 0.0]]]]))
    assert torch.equal(predictions["soft_v"], torch.tensor([[[[10.0, 5.0, 0.0]]]]))
    assert torch.equal(predictions["hard_v_0p5"], torch.tensor([[[[10.0, 0.0, 0.0]]]]))
    assert torch.equal(predictions["msc"], torch.tensor([[[[9.0, 2.0, 0.0]]]]))
    vas_only = build_audit_predictions(raw, validity, None, [0.5])
    assert "msc" not in vas_only
    print("[T7] raw, soft-V, hard diagnostic, and learned audit baselines  OK")


def test_gate_rejects_canonical_legacy_result() -> None:
    pixel = {
        "raw": {
            "valid_EPE": 12.7559,
            "valid_bad3": 0.6621,
            "boundary_valid_EPE": 4.4185,
        },
        "hard_v_0p5": {"all_EPE": 7.4305, "boundary_valid_EPE": 10.0261},
        "hard_v_0p7": {"all_EPE": 7.4300, "boundary_valid_EPE": 12.5097},
        "msc": {
            "all_EPE": 7.7817,
            "valid_EPE": 13.4499,
            "valid_bad3": 0.7131,
            "boundary_valid_EPE": 8.8608,
            "water_EPE": 1.3798,
        },
    }
    decision = compute_acceptance_gate(SimpleNamespace(), pixel)
    assert decision is not None and decision["status"] == "FAIL"
    assert not decision["checks"]["valid_EPE_preserved"]
    assert not decision["checks"]["boundary_valid_EPE_preserved"]
    assert not decision["checks"]["global_hard_competitive"]
    print("[T7b] strict gate rejects the frozen legacy MSC-0 result  OK")


def test_scene_stratified_monitor_selection() -> None:
    items = [
        *[SimpleNamespace(scene="A", frame_id=f"a{index}") for index in range(5)],
        *[SimpleNamespace(scene="B", frame_id=f"b{index}") for index in range(2)],
        SimpleNamespace(scene="C", frame_id="c0"),
    ]
    selected = stratified_monitor_indices(items, total_samples=6, seed=666)
    selected_again = stratified_monitor_indices(items, total_samples=6, seed=666)
    assert selected == selected_again
    assert len(selected) == 6 and len(set(selected)) == 6
    assert {items[index].scene for index in selected} == {"A", "B", "C"}
    print("[T8] deterministic scene-stratified monitor coverage  OK")


def _audit_accumulators(names, prediction, disp_gt, valid_gt, valid_disp):
    regional = {}
    macro = {}
    for name in names:
        accumulator = RegionalDisparityAccumulator(boundary_radius=2)
        accumulator.update(prediction, disp_gt, valid_gt, valid_disp)
        regional[name] = accumulator
        macro[name] = MacroRegionalAccumulator()
        macro[name].update(accumulator.compute())
    return regional, macro


def test_audit_resume_and_finalize_branches() -> None:
    disp_gt, valid_gt, valid_disp = _make_regions(height=12, width=20)
    prediction = global_disparity_target(disp_gt, valid_gt, valid_disp)["target"]
    thresholds = [0.5]
    names = method_names(thresholds, include_msc=True)
    regional, macro = _audit_accumulators(
        names, prediction, disp_gt, valid_gt, valid_disp
    )
    scenes = {"scene_a": regional}
    validity = {"0.5": ValidityAccumulator(threshold=0.5)}
    validity["0.5"].update(valid_gt, valid_gt)
    state = serialize_progress(
        {"id": "unit"}, 1, regional, macro, scenes, validity
    )
    state = json.loads(json.dumps(state))
    restored_regional = restore_regional_map(state["global"], radius=2)
    restored_macro = restore_macro_map(state["macro"])
    restored_scenes = {
        scene: restore_regional_map(method_map, radius=2)
        for scene, method_map in state["scenes"].items()
    }
    restored_validity = {"0.5": ValidityAccumulator(threshold=0.5)}
    restored_validity["0.5"].load_state_dict(state["validity"]["0.5"])
    validate_restored_state(
        names,
        thresholds,
        restored_regional,
        restored_macro,
        restored_scenes,
        restored_validity,
    )

    with tempfile.TemporaryDirectory() as directory:
        args = SimpleNamespace(out_dir=Path(directory), thresholds=thresholds)
        output = finalize_outputs(
            args,
            {"id": "unit"},
            restored_regional,
            restored_macro,
            restored_scenes,
            restored_validity,
        )
        assert "msc_minus_soft_all_EPE" in output["comparison"]
        assert output["acceptance_gate"]["all_pass"] is True
        assert (Path(directory) / "msc_audit_global.csv").exists()
        assert (Path(directory) / "msc_audit_acceptance.csv").exists()
        assert (Path(directory) / "msc_audit_metrics.json").exists()

        vas_names = method_names(thresholds, include_msc=False)
        vas_regional, vas_macro = _audit_accumulators(
            vas_names, prediction, disp_gt, valid_gt, valid_disp
        )
        vas_output = finalize_outputs(
            args,
            {"id": "vas-unit"},
            vas_regional,
            vas_macro,
            {"scene_a": vas_regional},
            validity,
        )
        assert "msc_minus_soft_all_EPE" not in vas_output["comparison"]
    print("[T9] resumable MSC/VAS audit state and output finalization  OK")


def main() -> None:
    test_identity_initialization_and_gradient()
    test_safe_refiner_identity_gradient_and_monotonicity()
    test_learned_phi_initialization_bounds_and_gradient()
    test_gru_diagnostic_separates_global_boundary_and_repaired_drift()
    test_continuous_calibration_gate()
    test_gru_frame_drift_and_water_correlation()
    test_global_target_and_regional_metrics()
    test_bounded_complete_and_conditional_metric_contracts()
    test_reliability_map_contract()
    test_vas_msc_composition_without_acoustic_returns()
    test_validity_accumulator()
    test_soft_affinity_preserves_water_surface_jump()
    test_boundary_side_metrics_and_state_round_trip()
    test_prepared_distance_regions_and_split_loss()
    test_audit_baseline_construction()
    test_gate_rejects_canonical_legacy_result()
    test_scene_stratified_monitor_selection()
    test_audit_resume_and_finalize_branches()
    print("All MSC smoke tests passed.")


if __name__ == "__main__":
    main()
