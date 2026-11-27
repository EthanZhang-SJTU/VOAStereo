"""Train and evaluate the UnderwaterStereo visual invalid prior head.

The head reuses the backbone's DAV2 feature path:
mono_encoder -> feat_decoder -> feat_transfer -> semantic_decoder.

Class convention:
    0: invalid / invisible water region
    1: valid / visible surface region
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import random
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def format_bytes(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "unknown size"
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} GB"


@contextlib.contextmanager
def progress_scope(label: str, interval: float = 30.0):
    start = time.time()
    stop = threading.Event()
    interval = max(float(interval), 1.0)

    def heartbeat() -> None:
        while not stop.wait(interval):
            log(f"{label} still running; elapsed={time.time() - start:.1f}s")

    log(f"{label} started")
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=0.2)
        log(f"{label} finished in {time.time() - start:.1f}s")


@dataclass(frozen=True)
class OceanSimSample:
    scene: str
    frame_id: str
    left: Path
    semantic_valid: Path | None
    depth_left: Path | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/evaluate/export UnderwaterStereo P_vis_invalid using OceanSim valid masks."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REPO_ROOT.parent / "oceansim_stereo" / "stereo_oceansim",
        help="OceanSim root containing scene folders with manifest.jsonl.",
    )
    parser.add_argument(
        "--restore-ckpt",
        type=Path,
        default=Path("pretrained/mix_all.pth"),
        help="Base checkpoint for initializing the DAV2 feature transfer and stereo weights.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional P_vis/full checkpoint to resume or evaluate.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/pvis_invalid"))
    parser.add_argument("--mode", choices=["train", "eval", "export"], default="train")
    parser.add_argument(
        "--label-source",
        choices=["semantic", "depth"],
        default="semantic",
        help="semantic uses semantic_valid_left.png; depth uses finite positive depth_left.npy.",
    )
    parser.add_argument("--image-size", type=int, nargs=2, default=[384, 672], metavar=("H", "W"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument(
        "--split-mode",
        choices=["scene", "within-scene"],
        default="scene",
        help=(
            "scene holds out whole scenes; within-scene randomly splits frames "
            "inside every scene using --val-ratio."
        ),
    )
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--train-scenes", nargs="*", default=None)
    parser.add_argument("--val-scenes", nargs="*", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument(
        "--verify-files",
        action="store_true",
        help="Check that every referenced image file exists while discovering samples. Slow on Google Drive.",
    )
    parser.add_argument("--encoder", default="vitl", choices=["vits", "vitb", "vitl"])
    parser.add_argument("--max-disp", type=int, default=192)
    parser.add_argument("--dice-weight", type=float, default=0.3)
    parser.add_argument("--class-weights", choices=["auto", "none"], default="auto")
    parser.add_argument(
        "--class-weight-samples",
        type=int,
        default=128,
        help="Estimate class weights from this many training masks. Use 0 for all masks.",
    )
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=30.0,
        help="Seconds between heartbeat progress logs while a long startup step is running.",
    )
    parser.add_argument(
        "--train-feat-transfer",
        action="store_true",
        help="Also fine-tune feat_transfer. Default trains semantic_decoder only.",
    )
    parser.add_argument("--amp", action="store_true", help="Use CUDA fp16 autocast outside the model.")
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=1)
    parser.add_argument(
        "--save-step-interval",
        type=int,
        default=100,
        help="Save a lightweight interrupt-resume checkpoint every N train steps. Use <=0 to disable.",
    )
    parser.add_argument(
        "--auto-resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically resume train mode from <out-dir>/pvis_interrupt_latest.pth or pvis_last.pth.",
    )
    parser.add_argument(
        "--save-full-model",
        action="store_true",
        help="Also store the full UnderwaterStereo state_dict. Off by default to keep frequent checkpoints small.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--max-metric-pixels",
        type=int,
        default=2_000_000,
        help="Approximate AUROC/AUPRC with at most this many validation pixels.",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Output root for export mode. Defaults to <out-dir>/exports.",
    )
    parser.add_argument("--export-png", action="store_true", help="Also save 8-bit probability PNGs.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def discover_samples(dataset_root: Path, verify_files: bool = False) -> list[OceanSimSample]:
    samples: list[OceanSimSample] = []
    for scene_dir in sorted(path for path in dataset_root.iterdir() if path.is_dir()):
        manifest = scene_dir / "manifest.jsonl"
        if not manifest.exists():
            continue
        for row in read_jsonl(manifest):
            left_rel = row.get("left")
            if not left_rel:
                continue
            frame_id = str(row.get("frame_id") or Path(left_rel).parent.name)
            semantic_rel = row.get("semantic_valid_left")
            depth_rel = row.get("depth_left")
            sample = OceanSimSample(
                scene=scene_dir.name,
                frame_id=frame_id,
                left=scene_dir / left_rel,
                semantic_valid=scene_dir / semantic_rel if semantic_rel else None,
                depth_left=scene_dir / depth_rel if depth_rel else None,
            )
            if verify_files and not sample.left.exists():
                continue
            samples.append(sample)
    return samples


def split_samples(
    samples: list[OceanSimSample],
    args: argparse.Namespace,
) -> tuple[list[OceanSimSample], list[OceanSimSample]]:
    scenes = sorted({sample.scene for sample in samples})
    rng = random.Random(args.seed)
    split_mode = getattr(args, "split_mode", "scene")

    if args.train_scenes or args.val_scenes:
        train_scene_set = set(args.train_scenes or [])
        val_scene_set = set(args.val_scenes or [])
        if not train_scene_set:
            train_scene_set = set(scenes) - val_scene_set
        if not val_scene_set:
            val_scene_set = set(scenes) - train_scene_set
        train = [sample for sample in samples if sample.scene in train_scene_set]
        val = [sample for sample in samples if sample.scene in val_scene_set]
    elif split_mode == "within-scene":
        if not 0.0 < args.val_ratio < 1.0:
            raise ValueError("--val-ratio must be between 0 and 1 for within-scene split.")
        by_scene: dict[str, list[OceanSimSample]] = {scene: [] for scene in scenes}
        for sample in samples:
            by_scene[sample.scene].append(sample)
        train = []
        val = []
        for scene in scenes:
            scene_samples = by_scene[scene][:]
            rng.shuffle(scene_samples)
            if len(scene_samples) <= 1:
                train.extend(scene_samples)
                continue
            val_count = int(round(len(scene_samples) * args.val_ratio))
            val_count = min(max(val_count, 1), len(scene_samples) - 1)
            val.extend(scene_samples[:val_count])
            train.extend(scene_samples[val_count:])
    else:
        shuffled = scenes[:]
        rng.shuffle(shuffled)
        val_count = max(1, int(round(len(shuffled) * args.val_ratio))) if len(shuffled) > 1 else 1
        val_scene_set = set(shuffled[:val_count])
        train_scene_set = set(shuffled[val_count:]) or val_scene_set
        train = [sample for sample in samples if sample.scene in train_scene_set]
        val = [sample for sample in samples if sample.scene in val_scene_set]
    if args.max_train_samples:
        train = train[: args.max_train_samples]
    if args.max_val_samples:
        val = val[: args.max_val_samples]
    if not train:
        raise RuntimeError("No training samples after train/val split.")
    if not val:
        raise RuntimeError("No validation samples after train/val split.")
    return train, val


def read_valid_mask(sample: OceanSimSample, label_source: str) -> np.ndarray:
    if label_source == "semantic":
        if sample.semantic_valid is None or not sample.semantic_valid.exists():
            return read_valid_mask(sample, "depth")
        mask = np.array(Image.open(sample.semantic_valid))
        if mask.ndim == 3:
            mask = mask[..., 0]
        return mask > 127

    if sample.depth_left is None or not sample.depth_left.exists():
        raise FileNotFoundError(f"Missing depth label for {sample.scene}/{sample.frame_id}")
    depth = np.load(sample.depth_left)
    return np.isfinite(depth) & (depth > 0)


def resize_image_and_target(
    image: Image.Image,
    target: Image.Image,
    image_size: tuple[int, int],
) -> tuple[Image.Image, Image.Image]:
    height, width = image_size
    if image.size != (width, height):
        image = image.resize((width, height), Image.BILINEAR)
        target = target.resize((width, height), Image.NEAREST)
    return image, target


class OceanSimPVisDataset:
    def __init__(
        self,
        samples: list[OceanSimSample],
        label_source: str,
        image_size: tuple[int, int],
        training: bool,
    ) -> None:
        self.samples = samples
        self.label_source = label_source
        self.image_size = image_size
        self.training = training

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        import torch

        sample = self.samples[index]
        image = Image.open(sample.left).convert("RGB")
        valid_mask = read_valid_mask(sample, self.label_source)
        target = np.where(valid_mask, 1, 0).astype(np.uint8)
        target_image = Image.fromarray(target)
        image, target_image = resize_image_and_target(image, target_image, self.image_size)

        if self.training and random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            target_image = target_image.transpose(Image.FLIP_LEFT_RIGHT)

        image_np = np.asarray(image, dtype=np.float32)
        target_np = np.asarray(target_image, dtype=np.int64)
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).contiguous()
        target_tensor = torch.from_numpy(target_np).long()
        sample_id = f"{sample.scene}/{sample.frame_id}"
        return image_tensor, target_tensor, sample_id


def make_model_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        save_numpy=False,
        mixed_precision=False,
        valid_iters=12,
        encoder=args.encoder,
        hidden_dims=[128, 128, 128],
        corr_implementation="reg",
        shared_backbone=False,
        corr_levels=2,
        corr_radius=4,
        n_downsample=2,
        slow_fast_gru=False,
        n_gru_layers=3,
        max_disp=args.max_disp,
    )


def torch_load(path: Path):
    import torch

    try:
        size = path.stat().st_size
    except OSError:
        size = None
    log(f"torch.load reading {path} ({format_bytes(size)})")
    start = time.time()
    try:
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(path), map_location="cpu")
    log(f"torch.load finished {path} in {time.time() - start:.1f}s")
    return checkpoint


def extract_state_dict(checkpoint) -> dict:
    if not isinstance(checkpoint, dict):
        return checkpoint
    for key in ("model_state_dict", "state_dict", "model", "net", "network", "module"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value
    tensor_like = {key: value for key, value in checkpoint.items() if hasattr(value, "shape")}
    return tensor_like or checkpoint


def normalize_key(key: str, target_keys: set[str]) -> str:
    if key in target_keys:
        return key
    if key.startswith("module.") and key[len("module.") :] in target_keys:
        return key[len("module.") :]
    if f"module.{key}" in target_keys:
        return f"module.{key}"
    return key


def load_compatible_state(model, checkpoint_path: Path, label: str) -> None:
    checkpoint_path = resolve_path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing {label} checkpoint: {checkpoint_path}")

    log(f"Loading {label} checkpoint: {checkpoint_path}")
    with progress_scope(f"Loading {label} checkpoint", getattr(model.args, "progress_interval", 30.0)):
        checkpoint = torch_load(checkpoint_path)
    if isinstance(checkpoint, dict) and "semantic_decoder" in checkpoint:
        missing, unexpected = model.semantic_decoder.load_state_dict(
            checkpoint["semantic_decoder"],
            strict=False,
        )
        print(f"Loaded {label} semantic_decoder from {checkpoint_path}", flush=True)
        if missing or unexpected:
            print(f"  semantic missing={missing}, unexpected={unexpected}")
        if "feat_transfer" in checkpoint:
            missing, unexpected = model.feat_transfer.load_state_dict(
                checkpoint["feat_transfer"],
                strict=False,
            )
            print(f"Loaded {label} feat_transfer from {checkpoint_path}", flush=True)
            if missing or unexpected:
                print(f"  feat_transfer missing={missing}, unexpected={unexpected}")
        if "model_state_dict" not in checkpoint:
            return

    state = extract_state_dict(checkpoint)
    target = model.state_dict()
    target_keys = set(target.keys())
    compatible = {}
    skipped = []
    for key, value in state.items():
        if not hasattr(value, "shape"):
            continue
        norm_key = normalize_key(str(key), target_keys)
        if norm_key in target and tuple(value.shape) == tuple(target[norm_key].shape):
            compatible[norm_key] = value
        else:
            skipped.append(str(key))

    has_pvis_weights = any(key.startswith("semantic_decoder.") for key in compatible.keys())
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(
        f"Loaded {len(compatible)} tensors from {label} checkpoint {checkpoint_path}; "
        f"skipped {len(skipped)} incompatible tensors.",
        flush=True,
    )
    semantic_missing = [key for key in missing if key.startswith("semantic_decoder.")]
    nonsemantic_missing = [key for key in missing if not key.startswith("semantic_decoder.")]
    if semantic_missing or not has_pvis_weights:
        print("  P_vis head initialized randomly from the existing DAV2 feature path.", flush=True)
    if nonsemantic_missing:
        print(f"  Other missing tensors: {nonsemantic_missing[:12]}")
    if unexpected:
        print(f"  Unexpected tensors: {unexpected[:12]}")


def attach_forward_pvis(model) -> None:
    """Add the P_vis-only forward path to a full UnderwaterStereo instance."""
    import types
    import torch
    import torch.nn.functional as F

    def forward_pvis(self, image1, return_logits=True):
        image1 = (2 * (image1 / 255.0) - 1.0).contiguous()
        height_ori, width_ori = image1.shape[2:]
        resize_image1 = F.interpolate(
            image1,
            scale_factor=14 / 16,
            mode="bilinear",
            align_corners=True,
        )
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
        pvis_prob = torch.softmax(pvis_logits, dim=1)
        return {
            "p_vis_logits": pvis_logits,
            "p_vis_invalid": pvis_prob[:, 0:1],
            "p_vis_valid": pvis_prob[:, 1:2],
        }

    model.forward_pvis = types.MethodType(forward_pvis, model)


def build_model(args: argparse.Namespace):
    import torch
    from core.underwater_stereo import UnderwaterStereo

    os.chdir(REPO_ROOT)
    model_args = make_model_args(args)
    model_args.progress_interval = args.progress_interval
    with progress_scope("Constructing UnderwaterStereo model and DAV2 modules", args.progress_interval):
        model = UnderwaterStereo(model_args)
    attach_forward_pvis(model)
    load_compatible_state(model, args.restore_ckpt, "base")
    if args.resume is not None:
        load_compatible_state(model, args.resume, "resume")

    for param in model.parameters():
        param.requires_grad = False
    for param in model.semantic_decoder.parameters():
        param.requires_grad = True
    if args.train_feat_transfer:
        for param in model.feat_transfer.parameters():
            param.requires_grad = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with progress_scope(f"Moving model to {device}", args.progress_interval):
        model.to(device)
    return model, device


def trainable_parameters(model):
    return [param for param in model.parameters() if param.requires_grad]


def count_label_pixels(
    samples: list[OceanSimSample],
    label_source: str,
    max_samples: int = 0,
    seed: int = 666,
) -> np.ndarray:
    counts = np.zeros(2, dtype=np.float64)
    selected = list(samples)
    if max_samples and max_samples > 0 and len(selected) > max_samples:
        rng = random.Random(seed)
        selected = rng.sample(selected, max_samples)
    log(f"Estimating class weights from {len(selected)} mask(s).")
    start = time.time()
    progress_every = max(1, len(selected) // 10)
    for idx, sample in enumerate(selected, start=1):
        valid = read_valid_mask(sample, label_source)
        counts[1] += float(np.count_nonzero(valid))
        counts[0] += float(valid.size - np.count_nonzero(valid))
        if idx == len(selected) or idx % progress_every == 0:
            log(
                f"Class-weight masks {idx}/{len(selected)} "
                f"elapsed={time.time() - start:.1f}s"
            )
    return counts


def make_class_weight(args: argparse.Namespace, train_samples: list[OceanSimSample], device):
    import torch

    if args.class_weights == "none":
        return None
    counts = count_label_pixels(
        train_samples,
        args.label_source,
        max_samples=args.class_weight_samples,
        seed=args.seed,
    )
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (2.0 * counts)
    weights = weights / weights.mean()
    print(
        "Class pixel counts: "
        f"invalid={int(counts[0])}, valid={int(counts[1])}; "
        f"CE weights invalid={weights[0]:.3f}, valid={weights[1]:.3f}",
        flush=True,
    )
    return torch.tensor(weights, dtype=torch.float32, device=device)


def dice_loss(logits, target, eps: float = 1e-6):
    import torch
    import torch.nn.functional as F

    prob = F.softmax(logits, dim=1)
    target_oh = F.one_hot(target, num_classes=2).permute(0, 3, 1, 2).float()
    inter = (prob * target_oh).sum(dim=(0, 2, 3))
    denom = prob.sum(dim=(0, 2, 3)) + target_oh.sum(dim=(0, 2, 3))
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def segmentation_loss(logits, target, class_weight, dice_weight: float):
    import torch.nn.functional as F

    ce = F.cross_entropy(logits, target, weight=class_weight)
    if dice_weight <= 0:
        return ce, {"ce": float(ce.detach().cpu()), "dice": 0.0}
    dl = dice_loss(logits, target)
    loss = ce + dice_weight * dl
    return loss, {"ce": float(ce.detach().cpu()), "dice": float(dl.detach().cpu())}


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = scores.astype(np.float64)
    labels = labels.astype(np.bool_)
    pos = int(labels.sum())
    neg = int(labels.size - pos)
    if pos == 0 or neg == 0:
        return math.nan
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    return float((ranks[labels].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def binary_auprc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(np.bool_)
    pos = int(labels.sum())
    if pos == 0:
        return math.nan
    order = np.argsort(-scores)
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels, dtype=np.float64)
    fp = np.cumsum(~sorted_labels, dtype=np.float64)
    precision = tp / np.maximum(tp + fp, 1.0)
    recall = tp / float(pos)
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def append_metric_pixels(
    score_chunks: list[np.ndarray],
    label_chunks: list[np.ndarray],
    scores,
    target,
    max_pixels: int,
    rng: np.random.Generator,
) -> None:
    scores_np = scores.detach().float().cpu().numpy().reshape(-1)
    labels_np = (target.detach().cpu().numpy().reshape(-1) == 0)
    if scores_np.size > max_pixels:
        idx = rng.choice(scores_np.size, size=max_pixels, replace=False)
        scores_np = scores_np[idx]
        labels_np = labels_np[idx]
    score_chunks.append(scores_np.astype(np.float32, copy=False))
    label_chunks.append(labels_np.astype(np.bool_, copy=False))

    total = sum(chunk.size for chunk in score_chunks)
    if total > max_pixels:
        all_scores = np.concatenate(score_chunks)
        all_labels = np.concatenate(label_chunks)
        idx = rng.choice(all_scores.size, size=max_pixels, replace=False)
        score_chunks[:] = [all_scores[idx]]
        label_chunks[:] = [all_labels[idx]]


def evaluate(model, loader, device, args: argparse.Namespace, class_weight=None) -> dict:
    import torch

    model.eval()
    model.semantic_decoder.eval()
    if args.train_feat_transfer:
        model.feat_transfer.eval()

    confusion = np.zeros((2, 2), dtype=np.float64)
    losses: list[float] = []
    ce_values: list[float] = []
    dice_values: list[float] = []
    score_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    rng = np.random.default_rng(args.seed + 17)

    with torch.no_grad():
        for images, target, _sample_ids in loader:
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=args.amp and device.type == "cuda",
            ):
                out = model.forward_pvis(images, return_logits=True)
                logits = out["p_vis_logits"]
                loss, parts = segmentation_loss(logits, target, class_weight, args.dice_weight)
                prob_invalid = out["p_vis_invalid"][:, 0]
            pred = (prob_invalid < args.threshold).long()
            true = target.long()
            for gt in (0, 1):
                for pd in (0, 1):
                    confusion[gt, pd] += float(((true == gt) & (pred == pd)).sum().item())
            losses.append(float(loss.detach().cpu()))
            ce_values.append(parts["ce"])
            dice_values.append(parts["dice"])
            append_metric_pixels(
                score_chunks,
                label_chunks,
                prob_invalid,
                target,
                args.max_metric_pixels,
                rng,
            )

    tp_invalid = confusion[0, 0]
    fp_invalid = confusion[1, 0]
    fn_invalid = confusion[0, 1]
    tp_valid = confusion[1, 1]
    fp_valid = confusion[0, 1]
    fn_valid = confusion[1, 0]
    invalid_iou = tp_invalid / max(tp_invalid + fp_invalid + fn_invalid, 1.0)
    valid_iou = tp_valid / max(tp_valid + fp_valid + fn_valid, 1.0)
    acc = (tp_invalid + tp_valid) / max(confusion.sum(), 1.0)
    precision_invalid = tp_invalid / max(tp_invalid + fp_invalid, 1.0)
    recall_invalid = tp_invalid / max(tp_invalid + fn_invalid, 1.0)
    f1_invalid = (
        2.0 * precision_invalid * recall_invalid / max(precision_invalid + recall_invalid, 1e-12)
    )

    if score_chunks:
        all_scores = np.concatenate(score_chunks)
        all_labels = np.concatenate(label_chunks)
        auroc = binary_auroc(all_scores, all_labels)
        auprc = binary_auprc(all_scores, all_labels)
    else:
        auroc = math.nan
        auprc = math.nan

    return {
        "loss": float(np.mean(losses)) if losses else math.nan,
        "ce": float(np.mean(ce_values)) if ce_values else math.nan,
        "dice_loss": float(np.mean(dice_values)) if dice_values else math.nan,
        "pixel_acc": float(acc),
        "invalid_iou": float(invalid_iou),
        "valid_iou": float(valid_iou),
        "miou": float((invalid_iou + valid_iou) / 2.0),
        "invalid_precision": float(precision_invalid),
        "invalid_recall": float(recall_invalid),
        "invalid_f1": float(f1_invalid),
        "invalid_auroc": float(auroc),
        "invalid_auprc": float(auprc),
        "confusion_invalid_invalid": float(confusion[0, 0]),
        "confusion_invalid_valid": float(confusion[0, 1]),
        "confusion_valid_invalid": float(confusion[1, 0]),
        "confusion_valid_valid": float(confusion[1, 1]),
    }


def save_metrics(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, path)


def epoch_key(row: dict) -> int | None:
    try:
        return int(float(row.get("epoch")))
    except (TypeError, ValueError):
        return None


def read_metrics_history(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    except Exception as exc:
        print(f"Could not read existing metrics CSV {path}: {exc}", flush=True)
        return []


def merge_metric_histories(*histories: list[dict]) -> list[dict]:
    by_epoch: dict[int, dict] = {}
    extras: list[dict] = []
    for history in histories:
        for row in history:
            key = epoch_key(row)
            if key is None:
                extras.append(row)
            else:
                merged = dict(row)
                merged["epoch"] = key
                by_epoch[key] = merged
    return extras + [by_epoch[key] for key in sorted(by_epoch)]


def best_miou_from_history(history: list[dict], default: float = -1.0) -> float:
    best = default
    for row in history:
        try:
            value = float(row.get("miou"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            best = max(best, value)
    return best


def next_epoch_from_history(history: list[dict]) -> int | None:
    epochs = [key for key in (epoch_key(row) for row in history) if key is not None]
    if not epochs:
        return None
    return max(epochs) + 1


def atomic_torch_save(torch, payload: dict, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def checkpoint_payload(
    model,
    args: argparse.Namespace,
    epoch: int,
    metrics: dict,
    optimizer=None,
    scheduler=None,
    global_step: int = 0,
    best_miou: float | None = None,
    history: list[dict] | None = None,
    next_epoch: int | None = None,
) -> dict:
    payload = {
        "epoch": epoch,
        "next_epoch": epoch + 1 if next_epoch is None else next_epoch,
        "global_step": global_step,
        "best_miou": best_miou,
        "history": history or [],
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "metrics": metrics,
        "semantic_decoder": model.semantic_decoder.state_dict(),
    }
    if args.train_feat_transfer:
        payload["feat_transfer"] = model.feat_transfer.state_dict()
    if args.save_full_model:
        payload["model_state_dict"] = model.state_dict()
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    return payload


def save_checkpoint(
    model,
    args: argparse.Namespace,
    epoch: int,
    metrics: dict,
    name: str,
    optimizer=None,
    scheduler=None,
    global_step: int = 0,
    best_miou: float | None = None,
    history: list[dict] | None = None,
    next_epoch: int | None = None,
) -> Path:
    import torch

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / name
    payload = checkpoint_payload(
        model,
        args,
        epoch,
        metrics,
        optimizer=optimizer,
        scheduler=scheduler,
        global_step=global_step,
        best_miou=best_miou,
        history=history,
        next_epoch=next_epoch,
    )
    atomic_torch_save(torch, payload, path)
    return path


def select_train_resume_path(args: argparse.Namespace) -> Path | None:
    if args.resume is not None:
        return args.resume
    if not args.auto_resume:
        return None
    for name in ("pvis_interrupt_latest.pth", "pvis_last.pth"):
        path = args.out_dir / name
        if path.exists():
            return path
    return None


def move_optimizer_state_to_device(optimizer, device) -> None:
    import torch

    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def load_train_checkpoint_state(path: Path, optimizer, scheduler, device) -> dict:
    checkpoint = torch_load(path)
    if not isinstance(checkpoint, dict):
        return {}
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        move_optimizer_state_to_device(optimizer, device)
        print(f"Loaded optimizer state from {path}")
    if "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        print(f"Loaded scheduler state from {path}")
    return {
        "start_epoch": int(checkpoint.get("next_epoch", checkpoint.get("epoch", 0) + 1)),
        "global_step": int(checkpoint.get("global_step", 0)),
        "best_miou": float(checkpoint.get("best_miou", -1.0) or -1.0),
        "history": checkpoint.get("history", []) or [],
    }


def print_metrics(prefix: str, metrics: dict) -> None:
    keys = [
        "loss",
        "pixel_acc",
        "miou",
        "invalid_iou",
        "valid_iou",
        "invalid_recall",
        "invalid_auroc",
        "invalid_auprc",
    ]
    body = ", ".join(f"{key}={metrics[key]:.4f}" for key in keys)
    print(f"{prefix}: {body}")


def make_loaders(args: argparse.Namespace, train_samples, val_samples):
    import torch

    image_size = (int(args.image_size[0]), int(args.image_size[1]))
    log("Creating train/val datasets and DataLoaders")
    train_dataset = OceanSimPVisDataset(train_samples, args.label_source, image_size, training=True)
    val_dataset = OceanSimPVisDataset(val_samples, args.label_source, image_size, training=False)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return train_loader, val_loader


def train(args: argparse.Namespace) -> None:
    import torch

    log(f"Training startup. dataset_root={args.dataset_root}")
    with progress_scope("Discovering OceanSim samples", args.progress_interval):
        samples = discover_samples(args.dataset_root, verify_files=args.verify_files)
    with progress_scope("Splitting train/val samples", args.progress_interval):
        train_samples, val_samples = split_samples(samples, args)
    log(
        f"OceanSim samples: total={len(samples)}, train={len(train_samples)}, "
        f"val={len(val_samples)}"
    )
    log(f"Split mode: {args.split_mode}, val_ratio={args.val_ratio}, seed={args.seed}")
    log(f"Train scenes: {sorted({sample.scene for sample in train_samples})}")
    log(f"Val scenes: {sorted({sample.scene for sample in val_samples})}")

    train_resume_path = select_train_resume_path(args)
    if train_resume_path is not None:
        args.resume = train_resume_path
        print(f"Training will resume from: {train_resume_path}", flush=True)

    model, device = build_model(args)
    model.train()
    model.semantic_decoder.train()
    if args.train_feat_transfer:
        model.feat_transfer.train()

    params = trainable_parameters(model)
    log(f"Trainable tensors: {sum(param.numel() for param in params):,}")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
    )
    class_weight = make_class_weight(args, train_samples, device)
    train_loader, val_loader = make_loaders(args, train_samples, val_samples)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "pvis_train_args.json").open("w", encoding="utf-8") as handle:
        json.dump({key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, handle, indent=2)

    best_miou = -1.0
    history: list[dict] = []
    global_step = 0
    start_epoch = 1
    if train_resume_path is not None:
        with progress_scope("Loading training resume optimizer/scheduler state", args.progress_interval):
            resume_state = load_train_checkpoint_state(train_resume_path, optimizer, scheduler, device)
        start_epoch = max(1, int(resume_state.get("start_epoch", 1)))
        global_step = int(resume_state.get("global_step", 0))
        best_miou = float(resume_state.get("best_miou", -1.0))
        history = list(resume_state.get("history", []) or [])
        csv_history = read_metrics_history(args.out_dir / "pvis_metrics.csv")
        if csv_history:
            history = merge_metric_histories(csv_history, history)
            csv_next_epoch = next_epoch_from_history(history)
            if csv_next_epoch is not None:
                start_epoch = max(start_epoch, csv_next_epoch)
            best_miou = best_miou_from_history(history, best_miou)
            save_metrics(args.out_dir / "pvis_metrics.csv", history)
            print(
                f"Merged existing pvis_metrics.csv; completed_epochs="
                f"{[epoch_key(row) for row in history if epoch_key(row) is not None]}",
                flush=True,
            )
        print(
            f"Resume state: start_epoch={start_epoch}, "
            f"global_step={global_step}, best_miou={best_miou:.4f}"
        )

    if start_epoch > args.epochs:
        print(f"Nothing to train: start_epoch={start_epoch} is greater than epochs={args.epochs}.")
        if history:
            save_metrics(args.out_dir / "pvis_metrics.csv", history)
        return

    for epoch in range(start_epoch, args.epochs + 1):
        log(f"Epoch {epoch}/{args.epochs} started")
        model.eval()
        model.semantic_decoder.train()
        if args.train_feat_transfer:
            model.feat_transfer.train()

        running_loss = []
        start = time.time()
        first_batch_time = time.time()
        for batch_idx, (images, target, _sample_ids) in enumerate(train_loader, start=1):
            if batch_idx == 1:
                log(f"First train batch loaded in {time.time() - first_batch_time:.1f}s")
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=args.amp and device.type == "cuda",
            ):
                out = model.forward_pvis(images, return_logits=True)
                loss, parts = segmentation_loss(
                    out["p_vis_logits"],
                    target,
                    class_weight,
                    args.dice_weight,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            global_step += 1
            running_loss.append(float(loss.detach().cpu()))
            if global_step % args.log_interval == 0:
                log(
                    f"epoch={epoch} step={global_step} "
                    f"loss={np.mean(running_loss[-args.log_interval:]):.4f} "
                    f"ce={parts['ce']:.4f} dice={parts['dice']:.4f}"
                )
            if args.save_step_interval > 0 and global_step % args.save_step_interval == 0:
                save_checkpoint(
                    model,
                    args,
                    epoch,
                    {
                        "partial_epoch": epoch,
                        "recent_train_loss": float(np.mean(running_loss[-args.save_step_interval :])),
                    },
                    "pvis_interrupt_latest.pth",
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_step=global_step,
                    best_miou=best_miou,
                    history=history,
                    next_epoch=epoch,
                )
                log(f"saved interrupt checkpoint at step {global_step}")

        scheduler.step()
        train_loss = float(np.mean(running_loss)) if running_loss else math.nan
        with progress_scope(f"Evaluating epoch {epoch}", args.progress_interval):
            metrics = evaluate(model, val_loader, device, args, class_weight)
        metrics.update(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "seconds": float(time.time() - start),
            }
        )
        history = merge_metric_histories(history, [metrics])
        print_metrics(f"epoch={epoch} val", metrics)

        is_best = metrics["miou"] > best_miou
        if is_best:
            best_miou = metrics["miou"]

        save_checkpoint(
            model,
            args,
            epoch,
            metrics,
            "pvis_last.pth",
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=global_step,
            best_miou=best_miou,
            history=history,
        )
        save_checkpoint(
            model,
            args,
            epoch,
            metrics,
            "pvis_interrupt_latest.pth",
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=global_step,
            best_miou=best_miou,
            history=history,
        )
        if epoch % max(args.save_interval, 1) == 0:
            save_checkpoint(
                model,
                args,
                epoch,
                metrics,
                f"pvis_epoch_{epoch:03d}.pth",
                optimizer=optimizer,
                scheduler=scheduler,
                global_step=global_step,
                best_miou=best_miou,
                history=history,
            )
        if is_best:
            best_path = save_checkpoint(
                model,
                args,
                epoch,
                metrics,
                "pvis_best.pth",
                optimizer=optimizer,
                scheduler=scheduler,
                global_step=global_step,
                best_miou=best_miou,
                history=history,
            )
            print(f"  new best: {best_path}")

        save_metrics(args.out_dir / "pvis_metrics.csv", history)


def run_eval(args: argparse.Namespace) -> None:
    samples = discover_samples(args.dataset_root, verify_files=args.verify_files)
    train_samples, val_samples = split_samples(samples, args)
    _train_loader, val_loader = make_loaders(args, train_samples, val_samples)
    model, device = build_model(args)
    class_weight = make_class_weight(args, train_samples, device)
    metrics = evaluate(model, val_loader, device, args, class_weight)
    print_metrics("eval", metrics)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_metrics(args.out_dir / "pvis_eval_metrics.csv", [metrics])


def export(args: argparse.Namespace) -> None:
    import torch

    samples = discover_samples(args.dataset_root, verify_files=args.verify_files)
    export_dir = args.export_dir or (args.out_dir / "exports")
    image_size = (int(args.image_size[0]), int(args.image_size[1]))
    dataset = OceanSimPVisDataset(samples, args.label_source, image_size, training=False)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    model, device = build_model(args)
    model.eval()
    export_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    with torch.no_grad():
        for images, _target, sample_ids in loader:
            images = images.to(device, non_blocking=True)
            out = model.forward_pvis(images, return_logits=True)
            probs = out["p_vis_invalid"][:, 0].detach().float().cpu().numpy()
            for prob, sample_id in zip(probs, sample_ids):
                scene, frame_id = sample_id.split("/", 1)
                frame_dir = export_dir / scene / frame_id
                frame_dir.mkdir(parents=True, exist_ok=True)
                npy_path = frame_dir / "p_vis_invalid.npy"
                np.save(npy_path, prob.astype(np.float32))
                png_path = None
                if args.export_png:
                    png_path = frame_dir / "p_vis_invalid.png"
                    Image.fromarray(np.clip(prob * 255.0, 0, 255).astype(np.uint8)).save(png_path)
                rows.append(
                    {
                        "sample_id": sample_id,
                        "p_vis_invalid": str(npy_path),
                        "p_vis_invalid_png": str(png_path) if png_path else "",
                    }
                )
    save_metrics(export_dir / "pvis_export_manifest.csv", rows)
    print(f"Exported {len(rows)} P_vis_invalid maps to {export_dir}")


def main() -> None:
    log(f"train_pvis_invalid.py entered main; argv={' '.join(sys.argv[1:])}")
    args = parse_args()
    set_seed(args.seed)
    if args.image_size[0] % 32 != 0 or args.image_size[1] % 32 != 0:
        raise SystemExit("--image-size H W should use multiples of 32 for the UnderwaterStereo DAV2 path.")
    args.dataset_root = resolve_path(args.dataset_root)
    args.restore_ckpt = resolve_path(args.restore_ckpt)
    args.out_dir = resolve_path(args.out_dir)
    if args.resume is not None:
        args.resume = resolve_path(args.resume)
    if args.export_dir is not None:
        args.export_dir = resolve_path(args.export_dir)

    if args.mode == "train":
        train(args)
    elif args.mode == "eval":
        run_eval(args)
    elif args.mode == "export":
        export(args)
    else:
        raise ValueError(args.mode)


if __name__ == "__main__":
    main()
