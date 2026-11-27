"""CPU tests for VGCI and the retained counterfactual controls."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.uw.cost_barrier import (  # noqa: E402
    apply_cost_control,
    apply_vgci,
    barrier_weight,
    isolate_water_cost,
    perturb_water_cost,
)


def synthetic_inputs():
    torch.manual_seed(17)
    volume = torch.randn(1, 3, 5, 8, 10)
    validity = torch.ones(1, 1, 8, 10)
    validity[..., :, 5:] = 0.0
    logits = torch.cat([(1.0 - validity) * 8.0, validity * 8.0], dim=1)
    return volume, validity, logits


def test_noop_is_exact() -> None:
    volume, validity, logits = synthetic_inputs()
    output, info = apply_cost_control(
        volume, logits, {"guide": "none", "perturbation": "none"}, validity
    )
    assert torch.equal(output, volume)
    assert info["eligible_water_cells"] > 0
    assert info["perturbed_cells"] == 0
    print("[T1] disabled cost control is exactly identity  OK")


def test_perturbation_changes_only_water() -> None:
    volume, validity, _logits = synthetic_inputs()
    changed, info = perturb_water_cost(volume, validity, mode="noise", seed=11)
    expanded_valid = validity.bool().unsqueeze(2).expand_as(volume)
    assert torch.equal(changed[expanded_valid], volume[expanded_valid])
    assert not torch.equal(changed[~expanded_valid], volume[~expanded_valid])
    assert info["perturbed_cells"] == 40
    print("[T2] counterfactual perturbation changes only water cells  OK")


def test_oracle_isolation_removes_water_content() -> None:
    volume, validity, _logits = synthetic_inputs()
    perturbed, _ = perturb_water_cost(volume, validity, mode="noise", seed=29)
    isolated_a, info_a = isolate_water_cost(volume, validity, gamma=1.0, strength=1.0)
    isolated_b, info_b = isolate_water_cost(perturbed, validity, gamma=1.0, strength=1.0)
    assert torch.allclose(isolated_a, isolated_b, atol=1e-6, rtol=0.0)
    expanded_valid = validity.bool().unsqueeze(2).expand_as(volume)
    assert torch.equal(isolated_a[expanded_valid], volume[expanded_valid])
    assert float(info_a["replacement_weight"].min()) == 0.0
    assert float(info_b["replacement_weight"].max()) == 1.0
    print("[T3] oracle barrier removes all water-cost dependence  OK")


def test_confidence_aware_weight() -> None:
    validity = torch.tensor([[[[0.0, 0.25, 0.5, 0.75, 1.0]]]])
    weight = barrier_weight(validity, gamma=1.0, strength=1.0)
    expected = torch.tensor([[[[1.0, 0.5, 0.0, 0.0, 0.0]]]])
    assert torch.equal(weight, expected)
    print("[T4] uncertain and predicted-valid cells are not isolated  OK")


def test_registered_controls_are_deterministic() -> None:
    volume, validity, logits = synthetic_inputs()
    control = {
        "guide": "pvis",
        "perturbation": "shuffle",
        "seed": 31,
        "gamma": 1.0,
        "strength": 0.75,
    }
    output_a, _ = apply_cost_control(volume, logits, control, validity)
    output_b, _ = apply_cost_control(volume, logits, control, validity)
    assert torch.equal(output_a, output_b)
    print("[T5] registered controls are deterministic  OK")


def test_external_vas_guide_is_strict_and_deterministic() -> None:
    volume, validity, logits = synthetic_inputs()
    control = {
        "guide": "vas",
        "perturbation": "none",
        "gamma": 1.0,
        "strength": 1.0,
    }
    try:
        apply_cost_control(volume, logits, control, validity)
    except ValueError as exc:
        assert "external_validity" in str(exc)
    else:
        raise AssertionError("VAS guide must reject a missing external validity map")
    output_a, info_a = apply_cost_control(
        volume, logits, control, validity, external_validity=validity
    )
    output_b, _ = apply_cost_control(
        volume, logits, control, validity, external_validity=validity
    )
    assert torch.equal(output_a, output_b)
    assert torch.equal(info_a["external_validity"], validity)
    expanded_valid = validity.bool().unsqueeze(2).expand_as(volume)
    assert torch.equal(output_a[expanded_valid], volume[expanded_valid])
    print("[T6] external compact-VAS guide is strict and deterministic  OK")


def test_production_vgci_contract() -> None:
    volume, validity, _logits = synthetic_inputs()
    output_a, info_a = apply_vgci(volume, validity)
    output_b, _info_b = apply_vgci(volume, validity)
    assert torch.equal(output_a, output_b)
    expanded_valid = validity.bool().unsqueeze(2).expand_as(volume)
    assert torch.equal(output_a[expanded_valid], volume[expanded_valid])
    assert float(info_a["replacement_weight"].max()) <= 0.75 + 1e-6
    assert float(info_a["replacement_weight"].min()) == 0.0
    print("[T7] production VGCI is deterministic and preserves valid cells  OK")


def main() -> None:
    test_noop_is_exact()
    test_perturbation_changes_only_water()
    test_oracle_isolation_removes_water_content()
    test_confidence_aware_weight()
    test_registered_controls_are_deterministic()
    test_external_vas_guide_is_strict_and_deterministic()
    test_production_vgci_contract()
    print("All VGCI cost-space CPU tests passed.")


if __name__ == "__main__":
    main()
