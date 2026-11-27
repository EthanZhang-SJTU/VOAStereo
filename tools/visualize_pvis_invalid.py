"""Export qualitative P_vis_invalid visualizations for OceanSim samples."""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.train_pvis_invalid import (  # noqa: E402
    discover_samples,
    extract_state_dict,
    read_valid_mask,
    split_samples,
    torch_load,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize UnderwaterStereo P_vis_invalid predictions.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--restore-ckpt", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label-source", choices=["semantic", "depth"], default="semantic")
    parser.add_argument("--image-size", type=int, nargs=2, default=[384, 672], metavar=("H", "W"))
    parser.add_argument("--num-samples", type=int, default=8, help="Number of samples to save; use <=0 for all.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--split-mode", choices=["scene", "within-scene"], default="scene")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--train-scenes", nargs="*", default=None)
    parser.add_argument("--val-scenes", nargs="*", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--verify-files", action="store_true")
    parser.add_argument("--encoder", default="vitl", choices=["vits", "vitb", "vitl"])
    parser.add_argument("--max-disp", type=int, default=192)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--progress-interval", type=float, default=15.0)
    parser.add_argument("--sample-split", choices=["val", "train", "all"], default="val")
    parser.add_argument(
        "--full-stereo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the full UnderwaterStereo class instead of the lightweight P_vis-only path.",
    )
    parser.set_defaults(train_feat_transfer=False)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def to_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0, 255).astype(np.uint8)


def heatmap_turbo(values: np.ndarray) -> Image.Image:
    try:
        import matplotlib.cm as cm

        rgba = cm.get_cmap("turbo")(np.clip(values, 0.0, 1.0))
        return Image.fromarray(to_uint8(rgba[..., :3] * 255.0), mode="RGB")
    except Exception:
        gray = to_uint8(np.clip(values, 0.0, 1.0) * 255.0)
        return Image.fromarray(np.stack([gray, gray, gray], axis=-1), mode="RGB")


def label_panel(image: Image.Image, label: str) -> Image.Image:
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), label, font=font)
    draw.rectangle((0, 0, bbox[2] + 14, bbox[3] + 10), fill=(0, 0, 0))
    draw.text((7, 5), label, fill=(255, 255, 255), font=font)
    return out


def mask_rgb(mask: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    rgb[mask] = color
    return Image.fromarray(rgb, mode="RGB")


def error_rgb(pred_invalid: np.ndarray, gt_invalid: np.ndarray) -> Image.Image:
    rgb = np.zeros((*gt_invalid.shape, 3), dtype=np.uint8)
    true_pos = pred_invalid & gt_invalid
    false_pos = pred_invalid & ~gt_invalid
    false_neg = ~pred_invalid & gt_invalid
    true_neg = ~pred_invalid & ~gt_invalid
    rgb[true_neg] = (25, 25, 25)
    rgb[true_pos] = (55, 170, 85)
    rgb[false_pos] = (220, 70, 70)
    rgb[false_neg] = (60, 130, 230)
    return Image.fromarray(rgb, mode="RGB")


def concat_panels(panels: list[Image.Image]) -> Image.Image:
    widths = [panel.width for panel in panels]
    heights = [panel.height for panel in panels]
    out = Image.new("RGB", (sum(widths), max(heights)), (0, 0, 0))
    x = 0
    for panel in panels:
        out.paste(panel, (x, 0))
        x += panel.width
    return out


def normalize_module_key(key: str, prefix: str) -> str | None:
    for candidate_prefix in (prefix, f"module.{prefix}"):
        if key.startswith(candidate_prefix):
            return key[len(candidate_prefix) :]
    return None


def load_prefixed_state(module, checkpoint, prefix: str, label: str) -> None:
    state = extract_state_dict(checkpoint)
    target = module.state_dict()
    compatible = {}
    skipped = 0
    for key, value in state.items():
        if not hasattr(value, "shape"):
            continue
        norm_key = normalize_module_key(str(key), prefix)
        if norm_key is not None and norm_key in target and tuple(value.shape) == tuple(target[norm_key].shape):
            compatible[norm_key] = value
        else:
            skipped += 1
    missing, unexpected = module.load_state_dict(compatible, strict=False)
    print(
        f"Loaded {len(compatible)} tensors into {label}; "
        f"missing={len(missing)}, unexpected={len(unexpected)}, skipped={skipped}",
        flush=True,
    )
    if missing:
        print(f"  missing sample: {missing[:8]}", flush=True)


def build_light_pvis_model(args: argparse.Namespace):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    sys.path.append(str(REPO_ROOT / "Depth-Anything-V2-list3"))
    from core.submodule import SemanticDecoder
    from depth_anything_v2.dpt import DepthAnythingV2, DepthAnythingV2_decoder

    class FeatTransfer(nn.Module):
        def __init__(self, dim_list):
            super().__init__()
            self.conv4x = nn.Sequential(
                nn.Conv2d(in_channels=int(48 + dim_list[0]), out_channels=48, kernel_size=5, stride=1, padding=2),
                nn.InstanceNorm2d(48),
                nn.ReLU(),
            )
            self.conv8x = nn.Sequential(
                nn.Conv2d(in_channels=int(64 + dim_list[0]), out_channels=64, kernel_size=5, stride=1, padding=2),
                nn.InstanceNorm2d(64),
                nn.ReLU(),
            )
            self.conv16x = nn.Sequential(
                nn.Conv2d(in_channels=int(192 + dim_list[0]), out_channels=192, kernel_size=5, stride=1, padding=2),
                nn.InstanceNorm2d(192),
                nn.ReLU(),
            )
            self.conv32x = nn.Sequential(
                nn.Conv2d(in_channels=dim_list[0], out_channels=160, kernel_size=3, stride=1, padding=1),
                nn.InstanceNorm2d(160),
                nn.ReLU(),
            )
            self.conv_up_32x = nn.ConvTranspose2d(160, 192, kernel_size=3, padding=1, output_padding=1, stride=2, bias=False)
            self.conv_up_16x = nn.ConvTranspose2d(192, 64, kernel_size=3, padding=1, output_padding=1, stride=2, bias=False)
            self.conv_up_8x = nn.ConvTranspose2d(64, 48, kernel_size=3, padding=1, output_padding=1, stride=2, bias=False)
            self.res_16x = nn.Conv2d(dim_list[0], 192, kernel_size=1, padding=0, stride=1)
            self.res_8x = nn.Conv2d(dim_list[0], 64, kernel_size=1, padding=0, stride=1)
            self.res_4x = nn.Conv2d(dim_list[0], 48, kernel_size=1, padding=0, stride=1)

        def forward(self, features):
            features_mono_list = []
            feat_32x = self.conv32x(features[3])
            feat_32x_up = self.conv_up_32x(feat_32x)
            feat_16x = self.conv16x(torch.cat((features[2], feat_32x_up), 1)) + self.res_16x(features[2])
            feat_16x_up = self.conv_up_16x(feat_16x)
            feat_8x = self.conv8x(torch.cat((features[1], feat_16x_up), 1)) + self.res_8x(features[1])
            feat_8x_up = self.conv_up_8x(feat_8x)
            feat_4x = self.conv4x(torch.cat((features[0], feat_8x_up), 1)) + self.res_4x(features[0])
            features_mono_list.append(feat_4x)
            features_mono_list.append(feat_8x)
            features_mono_list.append(feat_16x)
            features_mono_list.append(feat_32x)
            return features_mono_list

    class PVisOnly(nn.Module):
        def __init__(self, model_args):
            super().__init__()
            self.args = model_args
            self.intermediate_layer_idx = {
                "vits": [2, 5, 8, 11],
                "vitb": [2, 5, 8, 11],
                "vitl": [4, 11, 17, 23],
            }
            mono_model_configs = {
                "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
                "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
                "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
            }
            dim_list = [mono_model_configs[model_args.encoder]["features"]]
            depth_anything = DepthAnythingV2(**mono_model_configs[model_args.encoder])
            depth_anything_decoder = DepthAnythingV2_decoder(**mono_model_configs[model_args.encoder])
            dpt_path = REPO_ROOT / "pretrained" / f"depth_anything_v2_{model_args.encoder}.pth"
            print(f"Loading DAV2 checkpoint: {dpt_path}", flush=True)
            state_dict_dpt = torch_load(dpt_path)
            depth_anything.load_state_dict(state_dict_dpt, strict=True)
            depth_anything_decoder.load_state_dict(state_dict_dpt, strict=False)
            self.mono_encoder = depth_anything.pretrained
            self.feat_decoder = depth_anything_decoder.depth_head
            self.feat_transfer = FeatTransfer(dim_list)
            self.semantic_decoder = SemanticDecoder(num_classes=2)

        def forward_pvis(self, image1, return_logits=True):
            image1 = (2 * (image1 / 255.0) - 1.0).contiguous()
            height_ori, width_ori = image1.shape[2:]
            resize_image1 = F.interpolate(image1, scale_factor=14 / 16, mode="bilinear", align_corners=True)
            patch_h, patch_w = resize_image1.shape[-2] // 14, resize_image1.shape[-1] // 14
            features_left_encoder = self.mono_encoder.get_intermediate_layers(
                resize_image1,
                self.intermediate_layer_idx[self.args.encoder],
                return_class_token=True,
            )
            features_left = self.feat_decoder(features_left_encoder, patch_h, patch_w)
            features_left = self.feat_transfer(list(features_left))
            pvis_logits_4x = self.semantic_decoder(features_left)
            pvis_logits = F.interpolate(
                pvis_logits_4x,
                size=(height_ori, width_ori),
                mode="bilinear",
                align_corners=True,
            )
            pvis_prob = F.softmax(pvis_logits, dim=1)
            return {
                "p_vis_logits": pvis_logits,
                "p_vis_invalid": pvis_prob[:, 0:1],
                "p_vis_valid": pvis_prob[:, 1:2],
            }

    model_args = SimpleNamespace(encoder=args.encoder)
    model = PVisOnly(model_args)
    base_ckpt = torch_load(args.restore_ckpt)
    load_prefixed_state(model.feat_transfer, base_ckpt, "feat_transfer.", "feat_transfer")
    resume_ckpt = torch_load(args.resume)
    if isinstance(resume_ckpt, dict) and "semantic_decoder" in resume_ckpt:
        missing, unexpected = model.semantic_decoder.load_state_dict(resume_ckpt["semantic_decoder"], strict=False)
        print(
            f"Loaded semantic_decoder from {args.resume}; "
            f"missing={len(missing)}, unexpected={len(unexpected)}",
            flush=True,
        )
    else:
        load_prefixed_state(model.semantic_decoder, resume_ckpt, "semantic_decoder.", "semantic_decoder")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, device


def metrics(pred_invalid: np.ndarray, gt_invalid: np.ndarray, prob_invalid: np.ndarray) -> dict:
    tp = float(np.count_nonzero(pred_invalid & gt_invalid))
    fp = float(np.count_nonzero(pred_invalid & ~gt_invalid))
    fn = float(np.count_nonzero(~pred_invalid & gt_invalid))
    tn = float(np.count_nonzero(~pred_invalid & ~gt_invalid))
    invalid_iou = tp / max(tp + fp + fn, 1.0)
    valid_iou = tn / max(tn + fp + fn, 1.0)
    return {
        "pixel_acc": (tp + tn) / max(tp + fp + fn + tn, 1.0),
        "invalid_iou": invalid_iou,
        "valid_iou": valid_iou,
        "miou": 0.5 * (invalid_iou + valid_iou),
        "invalid_precision": tp / max(tp + fp, 1.0),
        "invalid_recall": tp / max(tp + fn, 1.0),
        "prob_invalid_mean": float(np.mean(prob_invalid)),
    }


def main() -> None:
    args = parse_args()
    args.dataset_root = resolve(args.dataset_root)
    args.restore_ckpt = resolve(args.restore_ckpt)
    args.resume = resolve(args.resume)
    args.out_dir = resolve(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    samples = discover_samples(args.dataset_root, verify_files=args.verify_files)
    train_samples, val_samples = split_samples(samples, args)
    if args.sample_split == "train":
        pool = train_samples
    elif args.sample_split == "all":
        pool = samples
    else:
        pool = val_samples
    if not pool:
        raise RuntimeError(f"No samples available for split={args.sample_split}")

    if args.num_samples <= 0:
        selected = list(pool)
    elif len(pool) <= args.num_samples:
        selected = list(pool)
    else:
        indices = np.linspace(0, len(pool) - 1, args.num_samples, dtype=int)
        selected = [pool[int(idx)] for idx in indices]
    index_width = max(2, len(str(len(selected))))

    if args.full_stereo:
        from tools.train_pvis_invalid import build_model

        model, device = build_model(args)
    else:
        model, device = build_light_pvis_model(args)
    model.eval()

    import torch

    rows = []
    image_size = (int(args.image_size[0]), int(args.image_size[1]))
    height, width = image_size
    with torch.no_grad():
        for idx, sample in enumerate(selected, start=1):
            left = Image.open(sample.left).convert("RGB")
            left_resized = left.resize((width, height), Image.BILINEAR)
            gt_valid = read_valid_mask(sample, args.label_source)
            gt_invalid = ~gt_valid
            gt_img = Image.fromarray(gt_invalid.astype(np.uint8) * 255, mode="L")
            gt_img = gt_img.resize((width, height), Image.NEAREST)
            gt_invalid = np.asarray(gt_img) > 127

            image_np = np.asarray(left_resized, dtype=np.float32)
            image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).contiguous()[None].to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=args.amp and device.type == "cuda",
            ):
                out = model.forward_pvis(image_tensor, return_logits=True)
            prob_invalid = out["p_vis_invalid"][0, 0].detach().float().cpu().numpy()
            pred_invalid = prob_invalid >= args.threshold

            row = {
                "sample_id": f"{sample.scene}/{sample.frame_id}",
                "scene": sample.scene,
                "frame_id": sample.frame_id,
                **metrics(pred_invalid, gt_invalid, prob_invalid),
            }
            rows.append(row)

            panels = [
                label_panel(left_resized, "left image"),
                label_panel(mask_rgb(gt_invalid, (235, 235, 235)), "GT invalid"),
                label_panel(heatmap_turbo(prob_invalid), "P_vis_invalid"),
                label_panel(mask_rgb(pred_invalid, (235, 235, 235)), "pred invalid"),
                label_panel(error_rgb(pred_invalid, gt_invalid), "error: green TP/red FP/blue FN"),
            ]
            canvas = concat_panels(panels)
            out_path = args.out_dir / f"pvis_{idx:0{index_width}d}_{sample.scene}_{sample.frame_id}.png"
            canvas.save(out_path)
            np.save(
                args.out_dir / f"pvis_{idx:0{index_width}d}_{sample.scene}_{sample.frame_id}.npy",
                prob_invalid.astype(np.float32),
            )
            row["visualization"] = str(out_path)
            print(f"saved {out_path}")

    with (args.out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    mean_miou = np.mean([row["miou"] for row in rows])
    mean_acc = np.mean([row["pixel_acc"] for row in rows])
    print(f"Visualized {len(rows)} samples to {args.out_dir}")
    print(f"Mean visualized pixel_acc={mean_acc:.4f}, miou={mean_miou:.4f}")


if __name__ == "__main__":
    main()
