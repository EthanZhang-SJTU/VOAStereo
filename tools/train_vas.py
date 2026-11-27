"""Compatibility trainer for validity cue selection on a frozen backbone.

The paper-facing compact protocol is implemented by
``tools/train_vas_compact.py``. This module does not update UnderwaterStereo, BCA, or
HAC weights and is retained for checkpoint/data-loader compatibility.

    frozen UnderwaterStereo -> final disparity + semantic logits
    disparity      -> D_raw metric depth
    semantic logits -> visual-semantic valid-surface cue
    D_raw + cones  -> ultrasonic residual cue maps

The final full-image protocol is:

    D_raw  : dense stereo depth
    V      : VAS probability of valid visible surface
    D_eval : D_raw where V >= threshold, otherwise D_far

Use ``D_eval`` for image metrics, and project point clouds only where
``V >= threshold``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_FULL_UW_CKPT = Path(
    "checkpoints/uw_oceansim/"
    "uw_20260629_100021_Wa0.95_lb1.0_lf0.5_lc0.2_pvis_head_complement/"
    "uw_final.pth"
)
DEFAULT_PVIS_CKPT = Path("checkpoints/pvis_invalid_oceansim/pvis_best.pth")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/evaluate VASHead on frozen underwater stereo outputs."
    )
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT.parent / "oceansim_stereo" / "stereo_oceansim")
    parser.add_argument("--uw-ckpt", type=Path, default=DEFAULT_FULL_UW_CKPT)
    parser.add_argument(
        "--pvis-ckpt",
        type=Path,
        default=DEFAULT_PVIS_CKPT,
        help="Optional standalone P_vis checkpoint to overlay semantic_decoder/feat_transfer.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/vas_oceansim"))
    parser.add_argument("--resume", type=Path, default=None, help="VAS checkpoint for resume/eval.")
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--auto-resume", dest="auto_resume", action="store_true", default=True)
    parser.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")

    parser.add_argument("--encoder", choices=["vits", "vitb", "vitl"], default="vitl")
    parser.add_argument("--max-disp", type=int, default=192)
    parser.add_argument("--iters", type=int, default=22)
    parser.add_argument("--uw-mode", dest="uw_mode", action="store_true", default=True)
    parser.add_argument("--no-uw-mode", dest="uw_mode", action="store_false")
    parser.add_argument("--W-a", type=float, default=0.95)
    parser.add_argument("--uw-tau", type=float, default=4.0)
    parser.add_argument("--uw-huber-delta", type=float, default=0.1)
    parser.add_argument("--uw-irls-iters", type=int, default=2)

    parser.add_argument("--train-crop-hw", type=int, nargs=2, default=[320, 736])
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=50)
    parser.add_argument(
        "--save-step-interval",
        type=int,
        default=50,
        help="Save vas_interrupt_latest.pth every N train batches. Use <=0 to disable.",
    )
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=30.0,
        help="Seconds between heartbeat progress logs during train/eval loops.",
    )

    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true", help="Use CUDA autocast for VASHead.")
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--log-interval", type=int, default=20)

    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--num-blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--prior-valid", type=float, default=0.9)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--invalid-dice-weight", type=float, default=1.0)
    parser.add_argument("--pos-weight", type=float, default=None)

    parser.add_argument("--depth-grad-scale-m", type=float, default=0.25)
    parser.add_argument("--pvis-boundary-scale", type=float, default=0.25)
    parser.add_argument("--acoustic-residual-scale-m", type=float, default=0.25)
    parser.add_argument("--expand-membership-by", type=float, default=0.0)
    parser.add_argument("--min-disp", type=float, default=1e-3)
    parser.add_argument("--d-far-m", type=float, default=50.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--thresholds", type=float, nargs="*", default=[0.3, 0.5, 0.7, 0.9])
    return parser.parse_args()


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        save_numpy=False,
        mixed_precision=False,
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
        valid_iters=args.iters,
        uw_mode=bool(args.uw_mode),
        W_a=float(args.W_a),
        uw_tau=float(args.uw_tau),
        uw_huber_delta=float(args.uw_huber_delta),
        uw_irls_iters=int(args.uw_irls_iters),
        vas_enabled=False,
        vas_checkpoint=None,
    )


def torch_load(torch, path: Path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def extract_state_dict(checkpoint) -> dict:
    if not isinstance(checkpoint, dict):
        return checkpoint
    for key in ("model_state_dict", "state_dict", "model", "net", "network", "module"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value
    return checkpoint


def normalize_state_dict(state: dict, target: dict) -> dict:
    target_keys = set(target.keys())
    out = {}
    for key, value in state.items():
        if not hasattr(value, "shape"):
            continue
        key = str(key)
        if key in target:
            out[key] = value
        elif key.startswith("module.") and key[len("module.") :] in target_keys:
            out[key[len("module.") :]] = value
        elif f"module.{key}" in target_keys:
            out[f"module.{key}"] = value
        else:
            out[key] = value
    return out


def load_stereo_checkpoint(torch, model, path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"UW checkpoint not found: {path}")
    log(f"Loading frozen UW checkpoint: {path}")
    ckpt = torch_load(torch, path)
    state = extract_state_dict(ckpt)
    norm = normalize_state_dict(state, model.state_dict())
    missing, unexpected = model.load_state_dict(norm, strict=False)
    mono_missing = [
        item for item in missing
        if item.startswith(("mono_encoder.", "mono_decoder.", "feat_decoder."))
    ]
    if mono_missing:
        raise RuntimeError(f"Mono branch weights missing: {mono_missing[:5]}")
    log(
        f"Loaded UW tensors={len(norm)} missing={len(missing)} unexpected={len(unexpected)}"
    )


def load_pvis_overlay(torch, model, path: Path | None) -> None:
    if path is None:
        return
    if not path.exists():
        log(f"P_vis overlay not found, skipping: {path}")
        return
    ckpt = torch_load(torch, path)
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"Unexpected P_vis checkpoint structure: {type(ckpt)}")
    loaded: List[str] = []
    if "semantic_decoder" in ckpt:
        miss, unex = model.semantic_decoder.load_state_dict(ckpt["semantic_decoder"], strict=False)
        loaded.append(f"semantic_decoder(missing={len(miss)}, unexpected={len(unex)})")
    if "feat_transfer" in ckpt:
        miss, unex = model.feat_transfer.load_state_dict(ckpt["feat_transfer"], strict=False)
        loaded.append(f"feat_transfer(missing={len(miss)}, unexpected={len(unex)})")
    if loaded:
        log(f"Loaded P_vis overlay from {path.name}: {', '.join(loaded)}")
    else:
        log(f"P_vis overlay had no semantic_decoder/feat_transfer keys: {path}")


def build_frozen_stereo(args: argparse.Namespace, device):
    import torch
    from core.underwater_stereo import UnderwaterStereo

    os.chdir(REPO_ROOT)
    model = UnderwaterStereo(model_args(args))
    load_stereo_checkpoint(torch, model, args.uw_ckpt)
    load_pvis_overlay(torch, model, args.pvis_ckpt)
    for param in model.parameters():
        param.requires_grad_(False)
    model.to(device).eval()
    return model


def make_loaders(args: argparse.Namespace):
    import torch
    from core.dataset.oceansim_uw import OceanSimUW, uw_collate_fn

    crop = tuple(int(x) for x in args.train_crop_hw) if args.train_crop_hw else None
    train_ds = OceanSimUW(
        root=args.dataset_root,
        mode="train",
        val_ratio=args.val_ratio,
        scenes=getattr(args, "scenes", None),
        seed=args.seed,
        train_crop_hw=crop,
        verify_frame_paths=getattr(args, "verify_frame_paths", True),
        read_retries=getattr(args, "read_retries", 1),
    )
    val_ds = OceanSimUW(
        root=args.dataset_root,
        mode="val",
        val_ratio=args.val_ratio,
        scenes=getattr(args, "scenes", None),
        seed=args.seed,
        verify_frame_paths=getattr(args, "verify_frame_paths", True),
        read_retries=getattr(args, "read_retries", 1),
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=uw_collate_fn,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=uw_collate_fn,
    )
    log(f"Data: train={len(train_ds)} crop={crop}; val={len(val_ds)} full-res")
    return train_loader, val_loader


def move_batch(batch: dict, device) -> dict:
    import torch

    out = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return out


def pad_and_shift_K(image1, image2, K_left_orig):
    from core.utils.utils import InputPadder

    padder = InputPadder(image1.shape, divis_by=32)
    image1_p, image2_p = padder.pad(image1, image2)
    K_left = K_left_orig.clone()
    K_left[:, 0, 2] = K_left_orig[:, 0, 2] + float(padder._pad[0])
    K_left[:, 1, 2] = K_left_orig[:, 1, 2] + float(padder._pad[2])
    return padder, image1_p, image2_p, K_left


def build_features_from_batch(model, batch: dict, args: argparse.Namespace, device):
    import torch
    from core.uw.vas_features import (
        build_vas_feature_tensor,
        disparity_to_depth,
        pvis_valid_from_logits,
    )

    with torch.no_grad():
        padder, image1_p, image2_p, K_padded = pad_and_shift_K(
            batch["image1"], batch["image2"], batch["K_left"]
        )
        out = model(
            image1_p,
            image2_p,
            iters=args.iters,
            test_mode=True,
            ultrasonic=batch["ultrasonic"],
            K_left=K_padded,
            baseline_m=batch["baseline_m"],
        )
        disp = padder.unpad(out["disp_preds"][-1]).float()
        semantic_logits = padder.unpad(out["semantic_logits"]).float()
        pvis_valid = pvis_valid_from_logits(semantic_logits).float()
        depth = disparity_to_depth(
            disp,
            batch["K_left"],
            batch["baseline_m"],
            min_disp=args.min_disp,
            max_depth_m=args.d_far_m,
        ).float()
        features = build_vas_feature_tensor(
            P_vis_valid=pvis_valid,
            D=depth,
            K_left=batch["K_left"],
            cones=batch["ultrasonic"],
            cone_proj_depth=depth,
            depth_grad_scale_m=args.depth_grad_scale_m,
            pvis_boundary_scale=args.pvis_boundary_scale,
            acoustic_residual_scale_m=args.acoustic_residual_scale_m,
            max_depth_m=args.d_far_m,
            expand_membership_by=args.expand_membership_by,
        ).float()
        has_pred = torch.isfinite(depth) & (depth > 0)
        target = batch["valid_gt"].float()
    return features.to(device), target.to(device), depth.to(device), pvis_valid.to(device), has_pred.to(device)


def threshold_suffix(threshold: float) -> str:
    return f"{float(threshold):.3g}"


def update_counts(counts: Dict[str, float], prob, target, has_pred, thresholds: Iterable[float]) -> None:
    gt_valid = (target > 0).bool()
    gt_invalid = ~gt_valid
    counts["n_valid"] += float(gt_valid.sum().item())
    counts["n_invalid"] += float(gt_invalid.sum().item())
    for threshold in thresholds:
        suffix = threshold_suffix(threshold)
        pred_valid = (prob >= float(threshold)) & has_pred.bool()
        pred_invalid = ~pred_valid
        counts[f"tp_valid@{suffix}"] += float((gt_valid & pred_valid).sum().item())
        counts[f"fp_valid@{suffix}"] += float((gt_invalid & pred_valid).sum().item())
        counts[f"fn_valid@{suffix}"] += float((gt_valid & pred_invalid).sum().item())
        counts[f"tp_invalid@{suffix}"] += float((gt_invalid & pred_invalid).sum().item())
        counts[f"fp_invalid@{suffix}"] += float((gt_valid & pred_invalid).sum().item())
        counts[f"fn_invalid@{suffix}"] += float((gt_invalid & pred_valid).sum().item())


def finalize_counts(counts: Dict[str, float], thresholds: Iterable[float], main_threshold: float) -> dict:
    out = {}
    n_valid = counts.get("n_valid", 0.0)
    n_invalid = counts.get("n_invalid", 0.0)
    for threshold in thresholds:
        suffix = threshold_suffix(threshold)
        tp_v = counts.get(f"tp_valid@{suffix}", 0.0)
        fp_v = counts.get(f"fp_valid@{suffix}", 0.0)
        fn_v = counts.get(f"fn_valid@{suffix}", 0.0)
        tp_i = counts.get(f"tp_invalid@{suffix}", 0.0)
        fp_i = counts.get(f"fp_invalid@{suffix}", 0.0)
        fn_i = counts.get(f"fn_invalid@{suffix}", 0.0)
        valid_iou = tp_v / max(tp_v + fp_v + fn_v, 1.0)
        invalid_iou = tp_i / max(tp_i + fp_i + fn_i, 1.0)
        out[f"HR@{suffix}"] = fp_v / n_invalid if n_invalid > 0 else math.nan
        out[f"CR@{suffix}"] = tp_v / n_valid if n_valid > 0 else math.nan
        out[f"valid_mIoU@{suffix}"] = 0.5 * (valid_iou + invalid_iou)
        out[f"invalid_recall@{suffix}"] = tp_i / n_invalid if n_invalid > 0 else math.nan
        out[f"invalid_precision@{suffix}"] = tp_i / max(tp_i + fp_i, 1.0)
    main = threshold_suffix(main_threshold)
    for key in ("HR", "CR", "valid_mIoU", "invalid_recall", "invalid_precision"):
        out[key] = out.get(f"{key}@{main}", math.nan)
    return out


def autocast_dtype(torch, args: argparse.Namespace):
    if args.amp_dtype == "fp16":
        return torch.float16
    return torch.bfloat16


def evaluate(model, vas_head, loader, args: argparse.Namespace, device) -> dict:
    import torch
    from core.uw.vas_head import vas_loss

    was_training = vas_head.training
    vas_head.eval()
    thresholds = list(args.thresholds)
    if args.threshold not in thresholds:
        thresholds = [args.threshold] + thresholds
    counts: Dict[str, float] = defaultdict(float)
    losses: List[float] = []
    pvis_counts: Dict[str, float] = defaultdict(float)
    start = time.time()
    last_progress = start
    total_batches = len(loader)
    if args.max_val_batches is not None:
        total_batches = min(total_batches, int(args.max_val_batches))

    for batch_idx, batch in enumerate(loader, start=1):
        if args.max_val_batches is not None and batch_idx > args.max_val_batches:
            break
        batch = move_batch(batch, device)
        features, target, _depth, pvis_valid, has_pred = build_features_from_batch(
            model, batch, args, device
        )
        with torch.no_grad():
            logits, prob = vas_head(features, return_prob=True)
            loss, _parts = vas_loss(
                logits,
                target,
                dice_weight=args.dice_weight,
                invalid_dice_weight=args.invalid_dice_weight,
                pos_weight=args.pos_weight,
            )
        losses.append(float(loss.detach().cpu()))
        update_counts(counts, prob, target, has_pred, thresholds)
        update_counts(pvis_counts, pvis_valid, target, has_pred, thresholds)
        now = time.time()
        if now - last_progress >= float(args.progress_interval):
            log(
                f"eval progress batch={batch_idx}/{total_batches} "
                f"elapsed={(now - start) / 60.0:.1f}m "
                f"loss={np.mean(losses):.4f}"
            )
            last_progress = now

    metrics = finalize_counts(counts, thresholds, args.threshold)
    pvis_metrics = finalize_counts(pvis_counts, thresholds, args.threshold)
    metrics.update({f"pvis0_{key}": value for key, value in pvis_metrics.items()})
    metrics["loss"] = float(np.mean(losses)) if losses else math.nan
    metrics["batches"] = len(losses)
    if was_training:
        vas_head.train()
    return metrics


def atomic_save(torch, payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def checkpoint_payload(vas_head, args: argparse.Namespace, epoch: int, metrics: dict,
                       optimizer=None, best_miou: float = -1.0,
                       global_step: int = 0, next_epoch: Optional[int] = None) -> dict:
    from core.uw.vas_features import VAS_FEATURE_NAMES

    payload = {
        "epoch": int(epoch),
        "next_epoch": int(epoch) + 1 if next_epoch is None else int(next_epoch),
        "global_step": int(global_step),
        "best_miou": float(best_miou),
        "metrics": metrics,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "feature_names": list(VAS_FEATURE_NAMES),
        "vas_head": vas_head.state_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    return payload


def save_checkpoint(torch, vas_head, args: argparse.Namespace, epoch: int, metrics: dict,
                    name: str, optimizer=None, best_miou: float = -1.0,
                    global_step: int = 0, next_epoch: Optional[int] = None) -> Path:
    path = args.out_dir / name
    atomic_save(
        torch,
        checkpoint_payload(
            vas_head, args, epoch, metrics, optimizer, best_miou,
            global_step=global_step, next_epoch=next_epoch,
        ),
        path,
    )
    return path


def load_vas_checkpoint(torch, vas_head, path: Path, optimizer=None, device=None) -> dict:
    ckpt = torch_load(torch, path)
    if "vas_head" not in ckpt:
        raise RuntimeError(f"VAS checkpoint lacks 'vas_head': {path}")
    missing, unexpected = vas_head.load_state_dict(ckpt["vas_head"], strict=False)
    log(f"Loaded VAS head from {path}: missing={len(missing)} unexpected={len(unexpected)}")
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if device is not None:
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.to(device)
    return ckpt


def write_metrics_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row.keys()})
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def select_resume(args: argparse.Namespace) -> Path | None:
    if args.resume is not None:
        return args.resume
    if args.mode == "train" and args.auto_resume:
        for name in ("vas_interrupt_latest.pth", "vas_last.pth", "vas_best.pth"):
            path = args.out_dir / name
            if path.exists():
                return path
    return None


def print_metrics(prefix: str, metrics: dict) -> None:
    keys = ["loss", "HR", "CR", "valid_mIoU", "invalid_recall", "invalid_precision"]
    body = "  ".join(f"{key}={metrics.get(key, math.nan):.4f}" for key in keys)
    log(f"{prefix}: {body}")


def train(args: argparse.Namespace) -> None:
    import torch
    from core.uw.vas_head import VASHead, vas_loss

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")
    model = build_frozen_stereo(args, device)
    vas_head = VASHead(
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
        dropout=args.dropout,
        prior_valid=args.prior_valid,
    ).to(device)
    optimizer = torch.optim.AdamW(
        vas_head.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    train_loader, val_loader = make_loaders(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "vas_train_args.json").open("w", encoding="utf-8") as handle:
        json.dump({key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, handle, indent=2)

    start_epoch = 1
    best_miou = -1.0
    global_step = 0
    history: List[dict] = []
    resume_path = select_resume(args)
    if resume_path is not None and resume_path.exists():
        ckpt = load_vas_checkpoint(torch, vas_head, resume_path, optimizer, device)
        start_epoch = int(ckpt.get("next_epoch", ckpt.get("epoch", 0) + 1))
        best_miou = float(ckpt.get("best_miou", -1.0))
        global_step = int(ckpt.get("global_step", 0))
        log(
            f"resume start_epoch={start_epoch} global_step={global_step} "
            f"best_miou={best_miou:.4f}"
        )

    for epoch in range(start_epoch, args.epochs + 1):
        vas_head.train()
        losses: List[float] = []
        start = time.time()
        last_progress = start
        total_batches = len(train_loader)
        if args.max_train_batches is not None:
            total_batches = min(total_batches, int(args.max_train_batches))
        for batch_idx, batch in enumerate(train_loader, start=1):
            if args.max_train_batches is not None and batch_idx > args.max_train_batches:
                break
            batch = move_batch(batch, device)
            features, target, _depth, _pvis_valid, _has_pred = build_features_from_batch(
                model, batch, args, device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype(torch, args),
                enabled=args.amp and device.type == "cuda",
            ):
                logits = vas_head(features)
                loss, parts = vas_loss(
                    logits,
                    target,
                    dice_weight=args.dice_weight,
                    invalid_dice_weight=args.invalid_dice_weight,
                    pos_weight=args.pos_weight,
                )
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(vas_head.parameters(), args.grad_clip)
            optimizer.step()
            global_step += 1
            losses.append(float(loss.detach().cpu()))
            if batch_idx % max(args.log_interval, 1) == 0:
                log(
                    f"epoch={epoch} batch={batch_idx} "
                    f"loss={np.mean(losses[-args.log_interval:]):.4f} "
                    f"bce={parts['bce']:.4f} dice={parts['dice']:.4f}"
                )
            now = time.time()
            if now - last_progress >= float(args.progress_interval):
                log(
                    f"train progress epoch={epoch}/{args.epochs} "
                    f"batch={batch_idx}/{total_batches} global_step={global_step} "
                    f"elapsed={(now - start) / 60.0:.1f}m "
                    f"loss={np.mean(losses):.4f}"
                )
                last_progress = now
            if args.save_step_interval > 0 and global_step % args.save_step_interval == 0:
                save_checkpoint(
                    torch,
                    vas_head,
                    args,
                    epoch,
                    {
                        "partial_epoch": epoch,
                        "partial_batch": batch_idx,
                        "recent_train_loss": float(np.mean(losses[-args.save_step_interval :])),
                    },
                    "vas_interrupt_latest.pth",
                    optimizer=optimizer,
                    best_miou=best_miou,
                    global_step=global_step,
                    next_epoch=epoch,
                )
                log(f"saved interrupt checkpoint at global_step={global_step}")

        metrics = evaluate(model, vas_head, val_loader, args, device)
        metrics.update({
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else math.nan,
            "seconds": float(time.time() - start),
            "lr": float(optimizer.param_groups[0]["lr"]),
        })
        history.append(metrics)
        print_metrics(f"epoch={epoch} val", metrics)
        is_best = metrics["valid_mIoU"] > best_miou
        if is_best:
            best_miou = metrics["valid_mIoU"]
            best_path = save_checkpoint(
                torch, vas_head, args, epoch, metrics, "vas_best.pth",
                optimizer=optimizer, best_miou=best_miou,
                global_step=global_step,
            )
            log(f"new best: {best_path}")
        save_checkpoint(
            torch, vas_head, args, epoch, metrics, "vas_last.pth",
            optimizer=optimizer, best_miou=best_miou,
            global_step=global_step,
        )
        save_checkpoint(
            torch, vas_head, args, epoch, metrics, "vas_interrupt_latest.pth",
            optimizer=optimizer, best_miou=best_miou,
            global_step=global_step,
        )
        write_metrics_csv(args.out_dir / "vas_metrics.csv", history)


def run_eval(args: argparse.Namespace) -> None:
    import torch
    from core.uw.vas_head import VASHead

    set_seed(args.seed)
    if args.resume is None:
        raise ValueError("--mode eval requires --resume <vas checkpoint>")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_frozen_stereo(args, device)
    vas_head = VASHead(
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
        dropout=args.dropout,
        prior_valid=args.prior_valid,
    ).to(device)
    load_vas_checkpoint(torch, vas_head, args.resume)
    _train_loader, val_loader = make_loaders(args)
    metrics = evaluate(model, vas_head, val_loader, args, device)
    print_metrics("eval", metrics)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "vas_eval_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)


def main() -> None:
    args = parse_args()
    args.dataset_root = resolve(args.dataset_root)
    args.uw_ckpt = resolve(args.uw_ckpt)
    args.pvis_ckpt = resolve(args.pvis_ckpt)
    args.out_dir = resolve(args.out_dir)
    args.resume = resolve(args.resume)
    if args.max_train_batches is not None and args.max_train_batches <= 0:
        args.max_train_batches = None
    if args.max_val_batches is not None and args.max_val_batches <= 0:
        args.max_val_batches = None
    if args.mode == "train":
        train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
