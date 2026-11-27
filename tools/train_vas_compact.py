"""Train the compact three-cue V/VA/VS/VAS validity ablation.

The UnderwaterStereo backbone and visual-semantic decoder stay frozen.  A single
backbone forward produces the canonical three-channel tensor

    [visual-semantic validity, acoustic return-shell support,
     stereo feature residual]

and four parameter-matched VAS heads are trained with fixed cue masks.  The
script is resumable and exports a strict, self-describing checkpoint for each
variant under ``<out-dir>/variants/<variant>/vas_best.pth``.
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
from typing import Dict, Iterable, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.train_vas as legacy  # noqa: E402


VARIANTS = ("V", "VA", "VS", "VAS")
SCHEMA_VERSION = 1


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(path: Optional[Path]) -> Optional[Path]:
    if path is None:
        return None
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train compact V/VA/VS/VAS heads on one frozen UnderwaterStereo forward."
    )
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT.parent / "oceansim_stereo" / "stereo_oceansim")
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=None,
        help="Optional OceanSim scene allow-list, for example: --scenes Pool_1",
    )
    parser.add_argument(
        "--verify-frame-paths", dest="verify_frame_paths", action="store_true", default=True
    )
    parser.add_argument(
        "--no-verify-frame-paths", dest="verify_frame_paths", action="store_false"
    )
    parser.add_argument(
        "--read-retries",
        type=int,
        default=1,
        help="Retry transient dataset reads; useful for Colab Drive FUSE.",
    )
    parser.add_argument("--uw-ckpt", type=Path, default=legacy.DEFAULT_FULL_UW_CKPT)
    parser.add_argument("--pvis-ckpt", type=Path, default=legacy.DEFAULT_PVIS_CKPT)
    parser.add_argument(
        "--init-vas-ckpt",
        type=Path,
        default=None,
        help=(
            "Warm-start the VAS variant from a strict vas_best.pth checkpoint. "
            "Used only when no resumable joint checkpoint is found."
        ),
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("checkpoints/vas_oceansim/compact_vas_v2")
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument(
        "--eval-last",
        action="store_true",
        help="Evaluate the joint last-epoch heads instead of each variant's best checkpoint.",
    )
    parser.add_argument("--auto-resume", action="store_true", default=True)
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
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)

    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp-dtype", choices=("bf16", "fp16"), default="fp16")
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--num-blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--prior-valid", type=float, default=0.9)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--invalid-dice-weight", type=float, default=1.0)
    parser.add_argument("--pos-weight", type=float)

    parser.add_argument("--acoustic-residual-scale-m", type=float, default=0.25)
    parser.add_argument("--stereo-residual-quantile", type=float, default=0.95)
    parser.add_argument("--expand-membership-by", type=float, default=0.0)
    parser.add_argument("--min-disp", type=float, default=1e-3)
    parser.add_argument("--d-far-m", type=float, default=50.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--thresholds", type=float, nargs="*", default=[0.3, 0.5, 0.7, 0.9]
    )
    parser.add_argument("--ranking-bins", type=int, default=4096)
    parser.add_argument(
        "--ranking-low-v-threshold",
        type=float,
        default=0.6,
        help="Restrict AUROC/AUPRC/SR@WR95 to pixels below this frozen P_vis validity.",
    )
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--progress-interval", type=float, default=30.0)
    parser.add_argument("--save-step-interval", type=int, default=25)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def require_cuda(torch):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Compact VAS training requires CUDA. In Colab select a GPU runtime "
            "and rerun the environment cells."
        )
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    log(
        f"torch={torch.__version__} cuda={torch.version.cuda} "
        f"gpu={props.name} vram={props.total_memory / 2**30:.1f}GiB"
    )
    return device


def compact_mask(torch, variant: str, device, dtype):
    from core.uw.vas_features import COMPACT_VAS_VARIANT_MASKS

    return torch.as_tensor(
        COMPACT_VAS_VARIANT_MASKS[variant], device=device, dtype=dtype
    ).view(1, 3, 1, 1)


def build_compact_features(model, batch: dict, args, device):
    import torch
    from core.uw.vas_features import (
        build_compact_vas_feature_tensor,
        disparity_to_depth,
        pvis_valid_from_logits,
    )

    with torch.no_grad():
        padder, image1_p, image2_p, K_padded = legacy.pad_and_shift_K(
            batch["image1"], batch["image2"], batch["K_left"]
        )
        output = model(
            image1_p,
            image2_p,
            iters=args.iters,
            test_mode=True,
            ultrasonic=batch["ultrasonic"],
            K_left=K_padded,
            baseline_m=batch["baseline_m"],
            return_reliability=True,
        )
        reliability = output.get("reliability_outputs", {})
        if "feature_residual_l1" not in reliability:
            raise RuntimeError("UnderwaterStereo did not return feature_residual_l1")
        disp = padder.unpad(output["disp_preds"][-1]).float()
        semantic = padder.unpad(output["semantic_logits"]).float()
        feature_residual = padder.unpad(reliability["feature_residual_l1"]).float()
        pvis = pvis_valid_from_logits(semantic).float()
        depth = disparity_to_depth(
            disp,
            batch["K_left"],
            batch["baseline_m"],
            min_disp=args.min_disp,
            max_depth_m=args.d_far_m,
        ).float()
        features, maps = build_compact_vas_feature_tensor(
            P_vis_valid=pvis,
            D=depth,
            K_left=batch["K_left"],
            cones=batch["ultrasonic"],
            stereo_feature_residual_l1=feature_residual,
            cone_proj_depth=depth,
            acoustic_residual_scale_m=args.acoustic_residual_scale_m,
            stereo_residual_quantile=args.stereo_residual_quantile,
            max_depth_m=args.d_far_m,
            expand_membership_by=args.expand_membership_by,
            variant="VAS",
            return_maps=True,
        )
        target = batch["valid_gt"].float()
        has_pred = torch.isfinite(depth) & (depth > 0)
    return features.to(device), target.to(device), has_pred.to(device), maps


def threshold_suffix(threshold: float) -> str:
    return f"{float(threshold):.3g}"


def update_counts(counts, prob, target, has_pred, thresholds: Iterable[float]) -> None:
    gt_valid = target > 0
    gt_invalid = ~gt_valid
    counts["n_valid"] += int(gt_valid.sum().item())
    counts["n_invalid"] += int(gt_invalid.sum().item())
    for threshold in thresholds:
        suffix = threshold_suffix(threshold)
        pred_valid = (prob >= float(threshold)) & has_pred
        pred_invalid = ~pred_valid
        counts[f"tp_valid@{suffix}"] += int((gt_valid & pred_valid).sum().item())
        counts[f"fp_valid@{suffix}"] += int((gt_invalid & pred_valid).sum().item())
        counts[f"fn_valid@{suffix}"] += int((gt_valid & pred_invalid).sum().item())
        counts[f"tp_invalid@{suffix}"] += int((gt_invalid & pred_invalid).sum().item())
        counts[f"fp_invalid@{suffix}"] += int((gt_valid & pred_invalid).sum().item())


def finalize_counts(counts, thresholds: Iterable[float], main_threshold: float) -> dict:
    metrics = {}
    n_valid = counts["n_valid"]
    n_invalid = counts["n_invalid"]
    for threshold in thresholds:
        suffix = threshold_suffix(threshold)
        tp_v = counts[f"tp_valid@{suffix}"]
        fp_v = counts[f"fp_valid@{suffix}"]
        fn_v = counts[f"fn_valid@{suffix}"]
        tp_i = counts[f"tp_invalid@{suffix}"]
        fp_i = counts[f"fp_invalid@{suffix}"]
        valid_iou = tp_v / max(tp_v + fp_v + fn_v, 1)
        invalid_iou = tp_i / max(tp_i + fp_i + fp_v, 1)
        metrics[f"HR@{suffix}"] = fp_v / max(n_invalid, 1)
        metrics[f"CR@{suffix}"] = tp_v / max(n_valid, 1)
        metrics[f"valid_mIoU@{suffix}"] = 0.5 * (valid_iou + invalid_iou)
        metrics[f"invalid_recall@{suffix}"] = tp_i / max(n_invalid, 1)
        metrics[f"invalid_precision@{suffix}"] = tp_i / max(tp_i + fp_i, 1)
    main = threshold_suffix(main_threshold)
    for key in ("HR", "CR", "valid_mIoU", "invalid_recall", "invalid_precision"):
        metrics[key] = metrics[f"{key}@{main}"]
    return metrics


class RankingHistogram:
    """Streaming approximation of pixel-level AUROC, AUPRC and SR@WR95."""

    def __init__(self, bins: int):
        if bins < 32:
            raise ValueError("ranking-bins must be at least 32")
        self.bins = int(bins)
        self.surface = np.zeros(self.bins, dtype=np.int64)
        self.water = np.zeros(self.bins, dtype=np.int64)

    def update(self, probability, target, has_pred, candidate_mask) -> None:
        import torch

        score = probability.detach().float().clamp(0.0, 1.0)
        index = (score * (self.bins - 1)).long()
        candidate = candidate_mask.bool() & has_pred
        surface = (target > 0) & candidate
        water = (~(target > 0)) & candidate
        self.surface += torch.bincount(
            index[surface], minlength=self.bins
        ).cpu().numpy()
        self.water += torch.bincount(index[water], minlength=self.bins).cpu().numpy()

    def compute(self) -> dict:
        positives = max(int(self.surface.sum()), 1)
        negatives = max(int(self.water.sum()), 1)
        tp = np.cumsum(self.surface[::-1], dtype=np.float64)
        fp = np.cumsum(self.water[::-1], dtype=np.float64)
        recall = tp / positives
        fpr = fp / negatives
        precision = tp / np.maximum(tp + fp, 1.0)
        x = np.concatenate(([0.0], fpr, [1.0]))
        y = np.concatenate(([0.0], recall, [1.0]))
        auc = float(np.trapz(y, x))
        delta_recall = np.diff(np.concatenate(([0.0], recall)))
        auprc = float(np.sum(delta_recall * precision))
        eligible = recall[fpr <= 0.05 + 1e-12]
        sr95 = float(eligible.max()) if eligible.size else 0.0
        return {
            "AUROC": auc,
            "AUPRC": auprc,
            "SR@WR95": sr95,
            "ranking_surface_pixels": int(self.surface.sum()),
            "ranking_water_pixels": int(self.water.sum()),
        }


def evaluate(model, heads, loader, args, device) -> Dict[str, dict]:
    import torch
    from core.uw.vas_head import vas_loss

    thresholds = list(dict.fromkeys([args.threshold, *args.thresholds]))
    for head in heads.values():
        head.eval()
    counts = {name: defaultdict(int) for name in VARIANTS}
    rankings = {name: RankingHistogram(args.ranking_bins) for name in VARIANTS}
    losses = {name: [] for name in VARIANTS}
    start = time.time()
    last_progress = start
    total = len(loader) if args.max_val_batches is None else min(len(loader), args.max_val_batches)
    for batch_index, batch in enumerate(loader, start=1):
        if args.max_val_batches is not None and batch_index > args.max_val_batches:
            break
        batch = legacy.move_batch(batch, device)
        features, target, has_pred, _maps = build_compact_features(model, batch, args, device)
        ranking_candidates = features[:, 0:1] < float(args.ranking_low_v_threshold)
        with torch.no_grad():
            for name in VARIANTS:
                x = features * compact_mask(torch, name, device, features.dtype)
                logits, prob = heads[name](x, return_prob=True)
                loss, _ = vas_loss(
                    logits,
                    target,
                    dice_weight=args.dice_weight,
                    invalid_dice_weight=args.invalid_dice_weight,
                    pos_weight=args.pos_weight,
                )
                losses[name].append(float(loss.cpu()))
                update_counts(counts[name], prob, target, has_pred, thresholds)
                rankings[name].update(prob, target, has_pred, ranking_candidates)
        now = time.time()
        if now - last_progress >= args.progress_interval:
            log(f"eval batch={batch_index}/{total} elapsed={(now-start)/60:.1f}m")
            last_progress = now
    output = {}
    for name in VARIANTS:
        metrics = finalize_counts(counts[name], thresholds, args.threshold)
        metrics.update(rankings[name].compute())
        metrics["loss"] = float(np.mean(losses[name])) if losses[name] else math.nan
        metrics["batches"] = len(losses[name])
        output[name] = metrics
    return output


def atomic_torch_save(torch, payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def args_payload(args) -> dict:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def capture_rng_state(torch) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(torch, state: Optional[dict]) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])


def make_epoch_train_loader(torch, template_loader, args, epoch: int):
    """Recreate a deterministic shuffled loader for one epoch.

    Replaying skipped batches advances dataset-worker augmentation RNGs to the
    same point after a process restart, while the frozen sampler seed preserves
    sample order.
    """
    generator = torch.Generator()
    generator.manual_seed(int(args.seed) + 1_000_003 * int(epoch))
    return torch.utils.data.DataLoader(
        template_loader.dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=template_loader.collate_fn,
        generator=generator,
    )


def joint_payload(
    torch,
    heads,
    optimizer,
    scaler,
    args,
    epoch,
    next_epoch,
    next_batch_index,
    global_step,
    best,
    running=None,
) -> dict:
    from core.uw.vas_features import (
        COMPACT_VAS_CONTRACT,
        COMPACT_VAS_FEATURE_NAMES,
        COMPACT_VAS_VARIANT_MASKS,
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "feature_contract": COMPACT_VAS_CONTRACT,
        "feature_names": list(COMPACT_VAS_FEATURE_NAMES),
        "variant_masks": COMPACT_VAS_VARIANT_MASKS,
        "variants": list(VARIANTS),
        "epoch": int(epoch),
        "next_epoch": int(next_epoch),
        "next_batch_index": int(next_batch_index),
        "global_step": int(global_step),
        "best_miou": {key: float(value) for key, value in best.items()},
        "heads": {name: heads[name].state_dict() for name in VARIANTS},
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch_running_losses": {
            name: [float(value) for value in values]
            for name, values in (running or {}).items()
        },
        "rng_state": capture_rng_state(torch),
        "args": args_payload(args),
    }


def export_variant(torch, head, args, variant: str, epoch: int, metrics: dict, name: str):
    from core.uw.vas_features import (
        COMPACT_VAS_CONTRACT,
        COMPACT_VAS_FEATURE_NAMES,
        COMPACT_VAS_VARIANT_MASKS,
    )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "feature_contract": COMPACT_VAS_CONTRACT,
        "feature_names": list(COMPACT_VAS_FEATURE_NAMES),
        "variant": variant,
        "variant_mask": list(COMPACT_VAS_VARIANT_MASKS[variant]),
        "epoch": int(epoch),
        "metrics": metrics,
        "args": args_payload(args),
        "vas_head": head.state_dict(),
    }
    path = args.out_dir / "variants" / variant / name
    atomic_torch_save(torch, payload, path)
    return path


def select_resume(args) -> Optional[Path]:
    if args.resume is not None:
        return args.resume
    if not args.auto_resume:
        return None
    for name in ("compact_interrupt_latest.pth", "compact_last.pth"):
        path = args.out_dir / name
        if path.exists():
            return path
    return None


def load_joint(torch, path, heads, optimizer=None, scaler=None, device=None):
    from core.uw.vas_features import COMPACT_VAS_CONTRACT, COMPACT_VAS_FEATURE_NAMES

    checkpoint = legacy.torch_load(torch, path)
    if checkpoint.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"compact VAS schema mismatch: {path}")
    if checkpoint.get("feature_contract") != COMPACT_VAS_CONTRACT:
        raise RuntimeError(f"compact VAS feature contract mismatch: {path}")
    if tuple(checkpoint.get("feature_names", ())) != COMPACT_VAS_FEATURE_NAMES:
        raise RuntimeError(f"compact VAS feature order mismatch: {path}")
    if tuple(checkpoint.get("variants", ())) != VARIANTS:
        raise RuntimeError(f"compact VAS variant contract mismatch: {path}")
    for name in VARIANTS:
        heads[name].load_state_dict(checkpoint["heads"][name], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if device is not None:
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.to(device)
    if scaler is not None and checkpoint.get("scaler_state_dict"):
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint


def load_variant_best(torch, head, path: Path, variant: str) -> dict:
    from core.uw.vas_features import (
        COMPACT_VAS_CONTRACT,
        COMPACT_VAS_FEATURE_NAMES,
        COMPACT_VAS_VARIANT_MASKS,
    )
    from core.uw.vas_head import COMPACT_VAS_SCHEMA_VERSION

    checkpoint = legacy.torch_load(torch, path)
    expected_mask = tuple(COMPACT_VAS_VARIANT_MASKS[variant])
    if checkpoint.get("schema_version") != COMPACT_VAS_SCHEMA_VERSION:
        raise RuntimeError(f"compact VAS schema mismatch: {path}")
    if checkpoint.get("feature_contract") != COMPACT_VAS_CONTRACT:
        raise RuntimeError(f"compact VAS feature contract mismatch: {path}")
    if tuple(checkpoint.get("feature_names", ())) != COMPACT_VAS_FEATURE_NAMES:
        raise RuntimeError(f"compact VAS feature order mismatch: {path}")
    if checkpoint.get("variant") != variant:
        raise RuntimeError(f"expected variant {variant}, got {checkpoint.get('variant')}: {path}")
    if tuple(checkpoint.get("variant_mask", ())) != expected_mask:
        raise RuntimeError(f"compact VAS mask mismatch for {variant}: {path}")
    head.load_state_dict(checkpoint["vas_head"], strict=True)
    return checkpoint


def read_history(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_history(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def build_heads(args, device):
    import torch
    from core.uw.vas_head import VASHead

    return torch.nn.ModuleDict(
        {
            name: VASHead(
                in_channels=3,
                hidden_channels=args.hidden_channels,
                num_blocks=args.num_blocks,
                dropout=args.dropout,
                prior_valid=args.prior_valid,
            )
            for name in VARIANTS
        }
    ).to(device)


def train(args) -> None:
    import torch
    from core.uw.vas_head import vas_loss

    set_seed(args.seed)
    device = require_cuda(torch)
    model = legacy.build_frozen_stereo(args, device)
    heads = build_heads(args, device)
    optimizer = torch.optim.AdamW(
        heads.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    amp_dtype = torch.float16 if args.amp_dtype == "fp16" else torch.bfloat16
    scaler_enabled = bool(args.amp and args.amp_dtype == "fp16")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
    train_loader_template, val_loader = legacy.make_loaders(args)
    steps_per_epoch = (
        len(train_loader_template)
        if args.max_train_batches is None
        else min(len(train_loader_template), args.max_train_batches)
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "compact_train_args.json").write_text(
        json.dumps(args_payload(args), indent=2), encoding="utf-8"
    )

    start_epoch = 1
    start_batch_index = 1
    global_step = 0
    resume_running = None
    resume_rng_state = None
    best = {name: -1.0 for name in VARIANTS}
    history_path = args.out_dir / "compact_vas_metrics.csv"
    history: List[dict] = read_history(history_path)
    resume = select_resume(args)
    if resume is not None and resume.exists():
        checkpoint = load_joint(
            torch, resume, heads, optimizer=optimizer, scaler=scaler, device=device
        )
        start_epoch = int(checkpoint.get("next_epoch", 1))
        global_step = int(checkpoint.get("global_step", 0))
        best.update(checkpoint.get("best_miou", {}))
        if "next_batch_index" in checkpoint:
            start_batch_index = int(checkpoint["next_batch_index"])
        elif start_epoch == int(checkpoint.get("epoch", start_epoch)):
            # Backward compatibility for checkpoints written before the batch
            # cursor was added. The weights/optimizer are exact; only the old
            # sampler order cannot be reconstructed perfectly.
            start_batch_index = global_step - (start_epoch - 1) * steps_per_epoch + 1
            if not 1 <= start_batch_index <= steps_per_epoch + 1:
                start_batch_index = 1
                log("legacy checkpoint cursor could not be inferred; restarting current epoch")
            else:
                log(
                    "legacy checkpoint: inferred next batch="
                    f"{start_batch_index}; future checkpoints store an exact cursor"
                )
        resume_running = checkpoint.get("epoch_running_losses") or None
        resume_rng_state = checkpoint.get("rng_state")
        log(
            f"resumed {resume.name}: epoch={start_epoch} "
            f"next_batch={start_batch_index}/{steps_per_epoch} "
            f"step={global_step} best={best}"
        )
    elif args.init_vas_ckpt is not None:
        if not args.init_vas_ckpt.exists():
            raise FileNotFoundError(
                f"initial compact VAS checkpoint not found: {args.init_vas_ckpt}"
            )
        checkpoint = load_variant_best(
            torch, heads["VAS"], args.init_vas_ckpt, variant="VAS"
        )
        source_metric = (checkpoint.get("metrics") or {}).get("valid_mIoU")
        metric_text = "unknown" if source_metric is None else f"{float(source_metric):.4f}"
        log(
            "warm-started VAS from "
            f"{args.init_vas_ckpt} (source valid_mIoU={metric_text}); "
            "V/VA/VS remain freshly initialized"
        )

    if start_epoch > args.epochs:
        log(
            f"training already complete: checkpoint next_epoch={start_epoch} "
            f"> requested epochs={args.epochs}"
        )
        return

    for epoch in range(start_epoch, args.epochs + 1):
        if args.num_workers == 0:
            data_seed = int(args.seed) + 1_000_003 * int(epoch)
            random.seed(data_seed)
            np.random.seed(data_seed % (2**32))
            torch.manual_seed(data_seed)
        epoch_start_batch = start_batch_index if epoch == start_epoch else 1
        if not 1 <= epoch_start_batch <= steps_per_epoch + 1:
            raise RuntimeError(
                f"invalid resume cursor epoch={epoch} batch={epoch_start_batch}; "
                f"expected [1,{steps_per_epoch + 1}]"
            )
        heads.train()
        running = {
            name: list((resume_running or {}).get(name, []))
            if epoch == start_epoch
            else []
            for name in VARIANTS
        }
        start = time.time()
        last_progress = start
        total = steps_per_epoch
        epoch_training_complete = epoch_start_batch == steps_per_epoch + 1
        recovered_completed_epoch = epoch == start_epoch and epoch_training_complete
        if epoch_training_complete:
            log(
                f"resume cursor marks epoch={epoch} training complete "
                f"({steps_per_epoch}/{steps_per_epoch}); proceeding directly to validation"
            )
            train_loader = ()
        else:
            train_loader = make_epoch_train_loader(
                torch, train_loader_template, args, epoch
            )
        if epoch_start_batch > 1 and not epoch_training_complete:
            log(
                f"resume cursor active: epoch={epoch}/{args.epochs} "
                f"skipping loaded batches 1..{epoch_start_batch - 1}, "
                f"next={epoch_start_batch}/{total}"
            )
        rng_restored = False
        for batch_index, batch in enumerate(train_loader, start=1):
            if args.max_train_batches is not None and batch_index > args.max_train_batches:
                break
            if batch_index < epoch_start_batch:
                continue
            if epoch == start_epoch and resume_rng_state is not None and not rng_restored:
                restore_rng_state(torch, resume_rng_state)
                rng_restored = True
            batch = legacy.move_batch(batch, device)
            features, target, _has_pred, _maps = build_compact_features(
                model, batch, args, device
            )
            optimizer.zero_grad(set_to_none=True)
            variant_losses = []
            with torch.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=bool(args.amp)
            ):
                for name in VARIANTS:
                    x = features * compact_mask(torch, name, device, features.dtype)
                    logits = heads[name](x)
                    loss, _parts = vas_loss(
                        logits,
                        target,
                        dice_weight=args.dice_weight,
                        invalid_dice_weight=args.invalid_dice_weight,
                        pos_weight=args.pos_weight,
                    )
                    variant_losses.append(loss)
                    running[name].append(float(loss.detach().cpu()))
                # The heads share no parameters. Summing gives every head its full
                # standalone gradient while retaining one backward pass.
                total_loss = torch.stack(variant_losses).sum()
            scaler.scale(total_loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(heads.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            global_step += 1

            if batch_index % max(args.log_interval, 1) == 0:
                body = " ".join(
                    f"{name}={np.mean(running[name][-args.log_interval:]):.4f}"
                    for name in VARIANTS
                )
                log(f"epoch={epoch} batch={batch_index}/{total} {body}")
            now = time.time()
            if now - last_progress >= args.progress_interval:
                log(
                    f"train epoch={epoch}/{args.epochs} batch={batch_index}/{total} "
                    f"step={global_step} elapsed={(now-start)/60:.1f}m"
                )
                last_progress = now
            if args.save_step_interval > 0 and global_step % args.save_step_interval == 0:
                atomic_torch_save(
                    torch,
                    joint_payload(
                        torch,
                        heads,
                        optimizer,
                        scaler,
                        args,
                        epoch,
                        epoch,
                        batch_index + 1,
                        global_step,
                        best,
                        running=running,
                    ),
                    args.out_dir / "compact_interrupt_latest.pth",
                )
                log(f"saved interrupt checkpoint at step={global_step}")

        if epoch == start_epoch and resume_rng_state is not None and not rng_restored:
            restore_rng_state(torch, resume_rng_state)
        metrics = evaluate(model, heads, val_loader, args, device)
        epoch_rows = []
        for name in VARIANTS:
            row = {
                "epoch": epoch,
                "variant": name,
                "train_loss": float(np.mean(running[name])) if running[name] else math.nan,
                **metrics[name],
            }
            epoch_rows.append(row)
            log(
                f"val {name}: loss={row['loss']:.4f} HR={row['HR']:.4f} "
                f"CR={row['CR']:.4f} mIoU={row['valid_mIoU']:.4f} "
                f"SR@WR95={row['SR@WR95']:.4f}"
            )
            if row["valid_mIoU"] > best[name]:
                best[name] = row["valid_mIoU"]
                path = export_variant(
                    torch, heads[name], args, name, epoch, row, "vas_best.pth"
                )
                log(f"new best {name}: {path}")
            export_variant(torch, heads[name], args, name, epoch, row, "vas_last.pth")
        history.extend(epoch_rows)
        write_history(history_path, history)
        payload = joint_payload(
            torch,
            heads,
            optimizer,
            scaler,
            args,
            epoch,
            epoch + 1,
            1,
            global_step,
            best,
        )
        payload["metrics"] = metrics
        atomic_torch_save(torch, payload, args.out_dir / "compact_last.pth")
        atomic_torch_save(
            torch, payload, args.out_dir / "compact_interrupt_latest.pth"
        )
        start_batch_index = 1
        resume_running = None
        resume_rng_state = None
        if recovered_completed_epoch:
            log(
                f"recovered and validated completed epoch={epoch}; stopping before "
                f"epoch={epoch + 1}. Rerun explicitly only if more training is required."
            )
            break


def run_eval(args) -> None:
    import torch

    if args.resume is None:
        raise ValueError("--mode eval requires --resume compact_last.pth")
    set_seed(args.seed)
    device = require_cuda(torch)
    model = legacy.build_frozen_stereo(args, device)
    heads = build_heads(args, device)
    load_joint(torch, args.resume, heads)
    if not args.eval_last:
        for name in VARIANTS:
            path = args.out_dir / "variants" / name / "vas_best.pth"
            if not path.exists():
                raise FileNotFoundError(
                    f"best checkpoint for {name} is missing: {path}; "
                    "use --eval-last only for an explicit last-epoch diagnostic"
                )
            checkpoint = load_variant_best(torch, heads[name], path, name)
            log(
                f"loaded best {name}: epoch={checkpoint.get('epoch')} "
                f"mIoU={checkpoint.get('metrics', {}).get('valid_mIoU', float('nan')):.4f}"
            )
    _train_loader, val_loader = legacy.make_loaders(args)
    metrics = evaluate(model, heads, val_loader, args, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "compact_vas_eval_metrics.json"
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for name in VARIANTS:
        row = metrics[name]
        log(
            f"eval {name}: HR={row['HR']:.4f} CR={row['CR']:.4f} "
            f"mIoU={row['valid_mIoU']:.4f} SR@WR95={row['SR@WR95']:.4f}"
        )
    log(f"saved {path}")


def main() -> None:
    args = parse_args()
    for field in (
        "dataset_root",
        "uw_ckpt",
        "pvis_ckpt",
        "init_vas_ckpt",
        "out_dir",
        "resume",
    ):
        setattr(args, field, resolve(getattr(args, field)))
    if args.max_train_batches is not None and args.max_train_batches <= 0:
        args.max_train_batches = None
    if args.max_val_batches is not None and args.max_val_batches <= 0:
        args.max_val_batches = None
    if args.read_retries <= 0:
        raise ValueError("--read-retries must be positive")
    if not 0.0 < args.ranking_low_v_threshold < 1.0:
        raise ValueError("--ranking-low-v-threshold must lie strictly between 0 and 1")
    for threshold in [args.threshold, *args.thresholds]:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"validity threshold must lie in [0,1]; got {threshold}")
    if args.mode == "train":
        train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
