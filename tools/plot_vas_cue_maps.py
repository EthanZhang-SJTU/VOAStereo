"""Render a single-frame VAS cue map figure from the frozen current model.

This is a visualization-only utility.  It performs one forward pass through a
frozen underwater stereo backbone and validity head, computes the registered
VAS cues, and
saves a 3x3 qualitative figure.  It does not train or alter any checkpoint.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.train_msc as tm  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--uw-ckpt", type=Path, required=True)
    parser.add_argument("--semantic-ckpt", "--pvis-ckpt", dest="semantic_ckpt", type=Path, required=True)
    parser.add_argument("--vas-ckpt", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional legacy figure path; omit when only exporting cue data.",
    )
    parser.add_argument(
        "--data-out",
        type=Path,
        default=None,
        help="Optional compressed NPZ containing the nine panel arrays.",
    )
    parser.add_argument("--scene", default="Nachsholim_1")
    parser.add_argument("--frame", default="frame_000002")
    parser.add_argument("--iters", type=int, default=22)
    parser.add_argument("--seed", type=int, default=666)
    return parser.parse_args()


def model_namespace(args: argparse.Namespace) -> SimpleNamespace:
    """Build the same frozen-model configuration used by calibration v2."""
    return SimpleNamespace(
        dataset_root=args.dataset_root,
        uw_ckpt=args.uw_ckpt,
        pvis_ckpt=args.semantic_ckpt,
        vas_ckpt=args.vas_ckpt,
        encoder="vitl",
        max_disp=192,
        iters=int(args.iters),
        uw_mode=True,
        W_a=0.95,
        uw_tau=4.0,
        uw_huber_delta=0.1,
        uw_irls_iters=2,
        vas_hidden_channels=32,
        vas_num_blocks=3,
        vas_prior_valid=0.9,
        msc_hidden_channels=32,
        msc_num_blocks=3,
        msc_variant="legacy",
        safe_invalid_power=2.0,
        safe_max_suppression=1.0,
        phi_max_logit_delta=6.0,
        min_disp=1e-3,
        cue_max_depth_m=50.0,
        depth_grad_scale_m=0.25,
        pvis_boundary_scale=0.25,
        acoustic_residual_scale_m=0.25,
        expand_membership_by=0.0,
        train_crop_hw=None,
        val_ratio=0.2,
        seed=int(args.seed),
        num_workers=0,
        batch_size=1,
        val_batch_size=1,
    )


def _match(value: object, target: str) -> bool:
    value = str(value)
    target = str(target)
    return value == target or value.removeprefix("frame_") == target.removeprefix("frame_")


def find_frame(dataset, scene: str, frame: str) -> int:
    matches = []
    for index, item in enumerate(dataset.items):
        item_scene = getattr(item, "scene", item["scene"] if isinstance(item, dict) else None)
        item_frame = getattr(item, "frame_id", item["frame_id"] if isinstance(item, dict) else None)
        if _match(item_scene, scene) and _match(item_frame, frame):
            matches.append(index)
    if len(matches) != 1:
        raise ValueError(
            f"expected one frame for scene={scene!r}, frame={frame!r}; found {matches}"
        )
    return matches[0]


def image_edge(image: np.ndarray) -> np.ndarray:
    gray = image.astype(np.float32).mean(axis=2)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:] = np.abs(gray[:, 1:] - gray[:, :-1])
    gy[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
    edge = gx + gy
    scale = max(float(np.percentile(edge, 99.0)), 1e-6)
    return np.clip(edge / scale, 0.0, 1.0)


def finite_limits(array: np.ndarray, fixed: tuple[float, float] | None = None):
    array = np.asarray(array, dtype=np.float32)
    finite = array[np.isfinite(array)]
    if fixed is not None:
        return fixed
    if finite.size == 0:
        return 0.0, 1.0
    low = float(np.percentile(finite, 1.0))
    high = float(np.percentile(finite, 99.0))
    if high <= low:
        high = low + 1.0
    return low, high


def main() -> None:
    args = parse_args()
    if args.out is None and args.data_out is None:
        raise ValueError("provide --out and/or --data-out")
    if args.out is None:
        args.out = args.data_out.with_suffix(".png")
    args.dataset_root = tm.resolve(args.dataset_root)
    args.uw_ckpt = tm.resolve(args.uw_ckpt)
    args.semantic_ckpt = tm.resolve(args.semantic_ckpt)
    args.vas_ckpt = tm.resolve(args.vas_ckpt)
    args.out = tm.resolve(args.out)
    if args.data_out is not None:
        args.data_out = tm.resolve(args.data_out)
    for name in ("dataset_root", "uw_ckpt", "semantic_ckpt", "vas_ckpt"):
        path = getattr(args, name)
        if path is None or not path.exists():
            raise FileNotFoundError(f"{name}: {path}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from torch.utils.data import DataLoader, Subset

    from core.dataset.oceansim_uw import uw_collate_fn
    from core.uw.msc import global_disparity_target
    from core.uw.vas_features import build_vas_feature_tensor
    from core.utils.utils import InputPadder

    tm.set_seed(args.seed)
    device = tm.require_cuda(torch)
    model_args = model_namespace(args)
    model = tm.build_model(model_args, device)
    model.eval()
    _train_ds, val_ds = tm.make_datasets(model_args)
    index = find_frame(val_ds, args.scene, args.frame)
    loader = DataLoader(
        Subset(val_ds, [index]),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=uw_collate_fn,
    )
    batch = tm.move_batch(next(iter(loader)), device)

    padder = InputPadder(batch["image1"].shape, divis_by=32)
    image1_p, image2_p = padder.pad(batch["image1"], batch["image2"])
    K_padded = batch["K_left"].clone()
    K_padded[:, 0, 2] += float(padder._pad[0])
    K_padded[:, 1, 2] += float(padder._pad[2])
    with torch.no_grad():
        output = model(
            image1_p,
            image2_p,
            iters=args.iters,
            test_mode=True,
            ultrasonic=batch["ultrasonic"],
            K_left=K_padded,
            baseline_m=batch["baseline_m"],
            apply_msc=False,
            return_reliability=True,
        )
        raw = padder.unpad(output["disp_preds"][-1]).float()
        semantic = padder.unpad(output["semantic_logits"]).float()
        reliability = {
            name: padder.unpad(value).float()
            for name, value in output["reliability_outputs"].items()
        }
        vas = model.refine_with_vas_msc(
            raw,
            semantic,
            batch["K_left"],
            batch["baseline_m"],
            ultrasonic=batch["ultrasonic"],
            return_debug=False,
        )
        _, maps = build_vas_feature_tensor(
            P_vis_valid=vas["pvis_valid"],
            D=vas["depth_for_vas"],
            K_left=batch["K_left"],
            cones=batch["ultrasonic"],
            cone_proj_depth=vas["depth_for_vas"],
            depth_grad_scale_m=model_args.depth_grad_scale_m,
            pvis_boundary_scale=model_args.pvis_boundary_scale,
            acoustic_residual_scale_m=model_args.acoustic_residual_scale_m,
            max_depth_m=model_args.cue_max_depth_m,
            return_maps=True,
        )

    image = batch["image1"][0].detach().cpu().permute(1, 2, 0).numpy().clip(0, 255).astype(np.uint8)
    target_info = global_disparity_target(
        batch["disp_gt"], batch["valid_gt"], batch["valid_disp"]
    )
    full_target = target_info["target"][0, 0].detach().cpu().numpy()
    raw_np = raw[0, 0].detach().cpu().numpy()
    target_vmax = max(
        float(np.percentile(np.concatenate([full_target.ravel(), raw_np.ravel()]), 99.0)),
        1.0,
    )
    pvis = vas["pvis_valid"][0, 0].detach().cpu().numpy()
    validity = vas["validity_prob"][0, 0].detach().cpu().numpy()
    image_grad = image_edge(image)
    depth_grad = maps["depth_grad"][0, 0].detach().cpu().numpy()
    acoustic_abs = maps["u_abs_residual"][0, 0].detach().cpu().numpy()
    feature_l1 = reliability["feature_residual_l1"][0, 0].detach().cpu().numpy()
    cost_entropy = reliability["cost_entropy"][0, 0].detach().cpu().numpy()
    cost_confidence = 1.0 - np.clip(cost_entropy, 0.0, 1.0)

    if args.data_out is not None:
        args.data_out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.data_out.with_suffix(args.data_out.suffix + ".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                image=image,
                gt_validity=full_target.astype(np.float32),
                pvis=pvis.astype(np.float32),
                image_edge=image_grad.astype(np.float32),
                depth_grad=depth_grad.astype(np.float32),
                feature_residual_l1=feature_l1.astype(np.float32),
                cost_confidence=cost_confidence.astype(np.float32),
                acoustic_residual=acoustic_abs.astype(np.float32),
                vas_validity=validity.astype(np.float32),
                target_vmax=np.asarray(target_vmax, dtype=np.float32),
                scene=np.asarray(args.scene),
                frame=np.asarray(args.frame),
            )
        temporary.replace(args.data_out)
        print(f"[cue-data] saved {args.data_out}")

    panels = [
        (image, "Left image", None, None),
        (
            full_target,
            "GT validity",
            "turbo",
            (0.0, target_vmax),
        ),
        (pvis, r"$V_{\mathrm{sem}}$", "viridis", (0.0, 1.0)),
        (acoustic_abs, r"Acoustic shell residual", "magma", (0.0, 1.0)),
        (feature_l1, "Stereo feature residual L1", "magma", None),
        (validity, "VAS validity", "viridis", (0.0, 1.0)),
        (image_grad, "Image context", "magma", (0.0, 1.0)),
        (depth_grad, "Depth context", "magma", (0.0, 1.0)),
        (cost_confidence, "Cost diagnostic", "viridis", (0.0, 1.0)),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(13.2, 12.4), constrained_layout=True)
    for axis, (array, title, cmap, limits) in zip(axes.flat, panels):
        if cmap is None:
            axis.imshow(array)
        else:
            vmin, vmax = finite_limits(array, limits)
            axis.imshow(array, cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    fig.suptitle(
        f"VAS cue maps: {args.scene}/{args.frame}",
        fontsize=13,
    )
    fig.savefig(args.out, dpi=180, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[cue-map] saved {args.out}")
    print(f"[cue-map] scene={args.scene} frame={args.frame} size={image.shape[:2]}")


if __name__ == "__main__":
    main()
