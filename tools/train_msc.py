"""Formal MSC training on top of frozen Full-BCA UnderwaterStereo and VAS-1.

The trainable component is only ``model.vas_msc.refiner``.  UnderwaterStereo, P_vis,
HAC/BCA, and VAS-1 are frozen.  VAS consumes the pre-MSC disparity and produces
continuous V/B guidance; MSC then predicts final full-image disparity.  Water
has disparity target zero, while semantic-valid pixels without finite stereo GT
remain unknown rather than being relabelled as water.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_UW_CKPT = Path(
    "checkpoints/uw_oceansim/"
    "uw_20260629_100021_Wa0.95_lb1.0_lf0.5_lc0.2_pvis_head_complement/uw_step_010000.pth"
)
DEFAULT_PVIS_CKPT = Path("checkpoints/pvis_invalid_oceansim/pvis_best.pth")
DEFAULT_VAS_CKPT = Path("checkpoints/vas_oceansim/vas1_full/vas_best.pth")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(path: Optional[Path]) -> Optional[Path]:
    if path is None:
        return None
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the VAS-guided MSC disparity adapter on frozen Full-BCA UnderwaterStereo."
    )
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT.parent / "oceansim_stereo" / "stereo_oceansim")
    parser.add_argument("--uw-ckpt", type=Path, default=DEFAULT_UW_CKPT)
    parser.add_argument("--pvis-ckpt", type=Path, default=DEFAULT_PVIS_CKPT)
    parser.add_argument("--vas-ckpt", type=Path, default=DEFAULT_VAS_CKPT)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("checkpoints/msc_oceansim/formal_vb_step10000"),
    )
    parser.add_argument("--resume", type=Path, default=None)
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
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)

    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--progress-interval", type=float, default=30.0)
    parser.add_argument("--save-step-interval", type=int, default=25)
    parser.add_argument(
        "--val-step-interval",
        type=int,
        default=250,
        help="Run a fixed scene-stratified validation monitor every N optimizer steps; 0 disables it.",
    )
    parser.add_argument(
        "--monitor-val-batches",
        type=int,
        default=40,
        help="Number of fixed scene-stratified validation samples (legacy option name).",
    )

    parser.add_argument("--vas-hidden-channels", type=int, default=32)
    parser.add_argument("--vas-num-blocks", type=int, default=3)
    parser.add_argument("--vas-prior-valid", type=float, default=0.9)
    parser.add_argument("--msc-hidden-channels", type=int, default=32)
    parser.add_argument("--msc-num-blocks", type=int, default=3)
    parser.add_argument(
        "--msc-variant",
        choices=["legacy", "safe_v1", "learned_phi_v1"],
        default="legacy",
    )
    parser.add_argument("--safe-invalid-power", type=float, default=2.0)
    parser.add_argument("--safe-max-suppression", type=float, default=1.0)
    parser.add_argument("--phi-max-logit-delta", type=float, default=6.0)
    parser.add_argument("--min-disp", type=float, default=1e-3)
    parser.add_argument("--cue-max-depth-m", type=float, default=50.0)
    parser.add_argument("--depth-grad-scale-m", type=float, default=0.25)
    parser.add_argument("--pvis-boundary-scale", type=float, default=0.25)
    parser.add_argument("--acoustic-residual-scale-m", type=float, default=0.25)
    parser.add_argument("--expand-membership-by", type=float, default=0.0)

    parser.add_argument("--surface-weight", type=float, default=2.0)
    parser.add_argument("--water-weight", type=float, default=1.0)
    parser.add_argument("--boundary-weight", type=float, default=0.4)
    parser.add_argument("--preserve-weight", type=float, default=0.0)
    parser.add_argument("--boundary-valid-weight", type=float, default=None)
    parser.add_argument("--boundary-water-weight", type=float, default=None)
    parser.add_argument("--smooth-weight", type=float, default=0.05)
    parser.add_argument("--boundary-radius", type=int, default=3)
    parser.add_argument("--barrier-strength", type=float, default=4.0)
    parser.add_argument("--affinity-strength", type=float, default=8.0)
    parser.add_argument("--vas-threshold", type=float, default=0.5)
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
            "Formal MSC training requires a CUDA runtime. In Colab select a GPU runtime, "
            "then rerun the notebook from its environment cell."
        )
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    log(f"torch={torch.__version__} cuda={torch.version.cuda} gpu={props.name} vram={props.total_memory / 2**30:.1f}GiB")
    return device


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
        msc_enabled=True,
        msc_apply_in_forward=False,
        msc_vas_hidden_channels=int(args.vas_hidden_channels),
        msc_vas_num_blocks=int(args.vas_num_blocks),
        msc_vas_prior_valid=float(args.vas_prior_valid),
        msc_hidden_channels=int(args.msc_hidden_channels),
        msc_num_blocks=int(args.msc_num_blocks),
        msc_variant=str(args.msc_variant),
        msc_safe_invalid_power=float(args.safe_invalid_power),
        msc_safe_max_suppression=float(args.safe_max_suppression),
        msc_phi_max_logit_delta=float(args.phi_max_logit_delta),
        msc_min_disp=float(args.min_disp),
        msc_cue_max_depth_m=float(args.cue_max_depth_m),
        msc_depth_grad_scale_m=float(args.depth_grad_scale_m),
        msc_pvis_boundary_scale=float(args.pvis_boundary_scale),
        msc_acoustic_residual_scale_m=float(args.acoustic_residual_scale_m),
        msc_expand_membership_by=float(args.expand_membership_by),
        msc_detach_guidance=True,
    )


def torch_load(torch, path: Path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def file_fingerprint(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {"name": path.name, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def load_vas_checkpoint(torch, model, path: Path) -> None:
    if model.vas_msc is None:
        raise RuntimeError("model was not constructed with msc_enabled=True")
    checkpoint = torch_load(torch, path)
    state = checkpoint.get("vas_head") if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict):
        raise RuntimeError(
            f"VAS checkpoint must contain a 'vas_head' state dict: {path}. "
            "Do not pass the whole training checkpoint to VASHead.load_state_dict()."
        )
    missing, unexpected = model.vas_msc.vas_head.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"VAS strict load failed: missing={missing}, unexpected={unexpected}")
    log(f"loaded legacy VAS-1 strictly: {path.name} tensors={len(state)}")


def build_model(args: argparse.Namespace, device):
    import torch
    import tools.train_vas as tv
    from core.underwater_stereo import UnderwaterStereo

    os.chdir(REPO_ROOT)
    model = UnderwaterStereo(model_args(args))
    tv.load_stereo_checkpoint(torch, model, args.uw_ckpt)
    tv.load_pvis_overlay(torch, model, args.pvis_ckpt)
    load_vas_checkpoint(torch, model, args.vas_ckpt)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.vas_msc.refiner.parameters():
        parameter.requires_grad_(True)
    model.to(device)
    model.eval()
    model.vas_msc.vas_head.eval()
    model.vas_msc.refiner.train()
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    frozen = sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)
    log(
        f"model ready: MSC variant={args.msc_variant}; "
        f"trainable params={trainable:,}; frozen params={frozen:,}"
    )
    return model


def make_datasets(args: argparse.Namespace):
    from core.dataset.oceansim_uw import OceanSimUW

    crop = tuple(int(value) for value in args.train_crop_hw) if args.train_crop_hw else None
    train_ds = OceanSimUW(
        args.dataset_root,
        mode="train",
        val_ratio=args.val_ratio,
        seed=args.seed,
        train_crop_hw=crop,
    )
    val_ds = OceanSimUW(
        args.dataset_root,
        mode="val",
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    log(f"data: train={len(train_ds)} crop={crop}; val={len(val_ds)} full-resolution")
    return train_ds, val_ds


def make_loader(dataset, args: argparse.Namespace, epoch: Optional[int], train: bool):
    import torch
    from core.dataset.oceansim_uw import uw_collate_fn

    generator = None
    if train:
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(int(epoch or 0))
        generator = torch.Generator()
        generator.manual_seed(int(args.seed) + 1009 * int(epoch or 0))
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size if train else args.val_batch_size,
        shuffle=train,
        generator=generator,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=uw_collate_fn,
    )


def stratified_monitor_indices(items, total_samples: int, seed: int) -> List[int]:
    """Select a deterministic near-equal number of samples from every scene."""
    total_samples = min(max(int(total_samples), 0), len(items))
    if total_samples == 0:
        return []
    grouped: Dict[str, List[int]] = defaultdict(list)
    for index, item in enumerate(items):
        scene = item.scene if hasattr(item, "scene") else item["scene"]
        grouped[str(scene)].append(index)
    if not grouped:
        return []

    scene_names = sorted(grouped)
    allocation = {scene: 0 for scene in scene_names}
    remaining = total_samples
    while remaining > 0:
        progressed = False
        for scene in scene_names:
            if allocation[scene] >= len(grouped[scene]):
                continue
            allocation[scene] += 1
            remaining -= 1
            progressed = True
            if remaining == 0:
                break
        if not progressed:
            break

    selected: List[int] = []
    for scene in scene_names:
        count = allocation[scene]
        candidates = grouped[scene]
        if count == 0:
            continue
        if count == len(candidates):
            chosen = candidates
        else:
            digest = hashlib.blake2b(
                f"{int(seed)}:{scene}".encode("utf-8"), digest_size=8
            ).digest()
            scene_seed = int.from_bytes(digest, "little", signed=False)
            rng = random.Random(scene_seed)
            chosen = rng.sample(candidates, count)
        selected.extend(chosen)
    return sorted(selected)


def make_stratified_monitor_dataset(val_ds, total_samples: int, seed: int):
    import torch

    indices = stratified_monitor_indices(val_ds.items, total_samples, seed)
    subset = torch.utils.data.Subset(val_ds, indices)
    counts = Counter(val_ds.items[index].scene for index in indices)
    return subset, dict(sorted(counts.items()))


def move_batch(batch: dict, device) -> dict:
    import torch

    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def forward_raw_and_msc(model, batch: dict, args: argparse.Namespace, train_refiner: bool):
    """Run frozen UnderwaterStereo, unpad it, then apply VAS+MSC in original coordinates."""
    import torch
    from core.utils.utils import InputPadder

    padder = InputPadder(batch["image1"].shape, divis_by=32)
    image1_p, image2_p = padder.pad(batch["image1"], batch["image2"])
    K_padded = batch["K_left"].clone()
    K_padded[:, 0, 2] += float(padder._pad[0])
    K_padded[:, 1, 2] += float(padder._pad[2])
    with torch.no_grad():
        raw_out = model(
            image1_p,
            image2_p,
            iters=args.iters,
            test_mode=True,
            ultrasonic=batch["ultrasonic"],
            K_left=K_padded,
            baseline_m=batch["baseline_m"],
            apply_msc=False,
        )
        disp_raw = padder.unpad(raw_out["disp_preds"][-1]).float()
        semantic_logits = padder.unpad(raw_out["semantic_logits"]).float()

    if train_refiner:
        model.vas_msc.refiner.train()
        msc_out = model.refine_with_vas_msc(
            disp_raw,
            semantic_logits,
            batch["K_left"],
            batch["baseline_m"],
            ultrasonic=batch["ultrasonic"],
            return_debug=False,
        )
    else:
        model.vas_msc.refiner.eval()
        with torch.no_grad():
            msc_out = model.refine_with_vas_msc(
                disp_raw,
                semantic_logits,
                batch["K_left"],
                batch["baseline_m"],
                ultrasonic=batch["ultrasonic"],
                return_debug=False,
            )
    return disp_raw, msc_out


def _new_loss_totals() -> Dict[str, float]:
    return defaultdict(float)


def _mean_loss_parts(totals: Dict[str, float], count: int) -> Dict[str, float]:
    return {key: value / max(count, 1) for key, value in totals.items()}


def evaluate(
    model,
    val_ds,
    args: argparse.Namespace,
    device,
    max_batches: Optional[int] = None,
    progress_label: str = "val",
) -> Dict[str, Any]:
    from core.uw.msc import (
        RegionalDisparityAccumulator,
        ValidityAccumulator,
        prepare_regional_evaluation,
    )

    model.eval()
    model.vas_msc.vas_head.eval()
    model.vas_msc.refiner.eval()
    raw_metrics = RegionalDisparityAccumulator()
    msc_metrics = RegionalDisparityAccumulator()
    vas_metrics = ValidityAccumulator(threshold=args.vas_threshold)
    loader = make_loader(val_ds, args, epoch=None, train=False)
    effective_limit = args.max_val_batches if max_batches is None else max_batches
    total = len(loader) if effective_limit is None else min(len(loader), int(effective_limit))
    start = last_log = time.time()
    for batch_index, batch in enumerate(loader, start=1):
        if effective_limit is not None and batch_index > int(effective_limit):
            break
        batch = move_batch(batch, device)
        raw, result = forward_raw_and_msc(model, batch, args, train_refiner=False)
        prepared = prepare_regional_evaluation(
            batch["disp_gt"], batch["valid_gt"], batch["valid_disp"]
        )
        raw_metrics.update(
            raw, batch["disp_gt"], batch["valid_gt"], batch["valid_disp"], prepared
        )
        msc_metrics.update(
            result["disp_msc"],
            batch["disp_gt"],
            batch["valid_gt"],
            batch["valid_disp"],
            prepared,
        )
        vas_metrics.update(result["validity_prob"], batch["valid_gt"])
        now = time.time()
        if batch_index == 1 or batch_index == total or now - last_log >= args.progress_interval:
            raw_now = raw_metrics.compute()
            msc_now = msc_metrics.compute()
            log(
                f"{progress_label} {batch_index}/{total} elapsed={(now - start) / 60.0:.1f}m "
                f"raw(all/valid/water)={raw_now['all_EPE']:.3f}/{raw_now['valid_EPE']:.3f}/{raw_now['water_EPE']:.3f} "
                f"msc={msc_now['all_EPE']:.3f}/{msc_now['valid_EPE']:.3f}/{msc_now['water_EPE']:.3f}"
            )
            last_log = now
    raw_out = raw_metrics.compute()
    msc_out = msc_metrics.compute()
    vas_out = vas_metrics.compute()
    delta = {key: msc_out[key] - raw_out[key] for key in msc_out if key in raw_out and key.endswith(("EPE", "bad1", "bad3"))}
    return {"raw": raw_out, "msc": msc_out, "delta": delta, "vas": vas_out}


def balanced_score(metrics: Dict[str, Any]) -> float:
    """Equal relative weight for global and valid-surface EPE.

    This is a checkpoint selector, not a paper metric.  It prevents a late
    epoch that only suppresses water from replacing a more balanced earlier
    model.  Water improvement is enforced separately before the score is used.
    """
    raw = metrics["raw"]
    msc = metrics["msc"]
    return 0.5 * (msc["all_EPE"] / max(raw["all_EPE"], 1e-6)) + 0.5 * (
        msc["valid_EPE"] / max(raw["valid_EPE"], 1e-6)
    )


def json_ready(value: Any):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def atomic_json_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(json_ready(payload), indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(torch, payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def checkpoint_payload(
    model,
    optimizer,
    args: argparse.Namespace,
    epoch: int,
    next_batch: int,
    global_step: int,
    best_global: float,
    best_balanced: float,
    metrics: Optional[Dict[str, Any]],
) -> dict:
    return {
        "schema_version": 2,
        "msc_variant": str(args.msc_variant),
        "msc_refiner": model.vas_msc.refiner.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "next_batch": int(next_batch),
        "global_step": int(global_step),
        "best_global": float(best_global),
        "best_balanced": float(best_balanced),
        "metrics": metrics,
        "args": vars(args).copy(),
        "base_uw": file_fingerprint(args.uw_ckpt),
        "vas": file_fingerprint(args.vas_ckpt),
    }


def move_optimizer_state(optimizer, device) -> None:
    import torch

    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def load_msc_checkpoint(torch, model, optimizer, path: Path, device, args: argparse.Namespace) -> dict:
    checkpoint = torch_load(torch, path)
    if not isinstance(checkpoint, dict) or "msc_refiner" not in checkpoint:
        raise RuntimeError(f"invalid MSC checkpoint: {path}")
    checkpoint_args = checkpoint.get("args", {})
    recorded_variant = str(
        checkpoint.get(
            "msc_variant",
            checkpoint_args.get("msc_variant", "legacy")
            if isinstance(checkpoint_args, dict)
            else "legacy",
        )
    )
    if recorded_variant != str(args.msc_variant):
        raise RuntimeError(
            f"MSC variant mismatch: checkpoint={recorded_variant}, model={args.msc_variant}"
        )
    for name, expected in (("base_uw", file_fingerprint(args.uw_ckpt)), ("vas", file_fingerprint(args.vas_ckpt))):
        recorded = checkpoint.get(name)
        if recorded != expected:
            raise RuntimeError(f"checkpoint {name} fingerprint mismatch; refusing to mix runs")
    model.vas_msc.refiner.load_state_dict(checkpoint["msc_refiner"], strict=True)
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        move_optimizer_state(optimizer, device)
    return checkpoint


def write_history(path: Path, rows: List[Dict[str, Any]]) -> None:
    atomic_json_save(rows, path.with_suffix(".json"))
    if not rows:
        return
    keys = sorted({key for row in rows for key in row.keys()})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def flatten_epoch_metrics(epoch: int, train_parts: Dict[str, float], evaluation: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {"epoch": int(epoch)}
    row.update({f"train_{key}": value for key, value in train_parts.items()})
    for namespace in ("raw", "msc", "delta", "vas"):
        row.update({f"{namespace}_{key}": value for key, value in evaluation[namespace].items()})
    row["balanced_score"] = balanced_score(evaluation)
    return row


def select_resume(args: argparse.Namespace) -> Optional[Path]:
    if args.resume is not None:
        return args.resume
    if args.mode == "train" and args.auto_resume:
        candidate = args.out_dir / "msc_interrupt_latest.pth"
        if candidate.exists():
            return candidate
    return None


def train(args: argparse.Namespace) -> None:
    import torch
    from core.uw.msc import msc_loss

    set_seed(args.seed)
    device = require_cuda(torch)
    model = build_model(args, device)
    train_ds, val_ds = make_datasets(args)
    monitor_ds = None
    if args.val_step_interval > 0 and args.monitor_val_batches > 0:
        monitor_ds, monitor_counts = make_stratified_monitor_dataset(
            val_ds,
            total_samples=args.monitor_val_batches,
            seed=args.seed + 1701,
        )
        log(
            f"stratified monitor: samples={len(monitor_ds)} "
            f"scene_counts={monitor_counts}"
        )
    optimizer = torch.optim.AdamW(model.vas_msc.refiner.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start_epoch, resume_batch, global_step = 1, 0, 0
    best_global, best_balanced = math.inf, math.inf
    history: List[Dict[str, Any]] = []
    history_path = args.out_dir / "msc_metrics.csv"
    monitor_history: List[Dict[str, Any]] = []
    monitor_path = args.out_dir / "msc_monitor_metrics.csv"
    if history_path.with_suffix(".json").exists():
        try:
            history = json.loads(history_path.with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            history = []
    if monitor_path.with_suffix(".json").exists():
        try:
            monitor_history = json.loads(monitor_path.with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            monitor_history = []
    resume = select_resume(args)
    if resume is not None and resume.exists():
        checkpoint = load_msc_checkpoint(torch, model, optimizer, resume, device, args)
        start_epoch = int(checkpoint.get("epoch", 1))
        resume_batch = int(checkpoint.get("next_batch", 0))
        global_step = int(checkpoint.get("global_step", 0))
        best_global = float(checkpoint.get("best_global", math.inf))
        best_balanced = float(checkpoint.get("best_balanced", math.inf))
        log(f"resumed {resume.name}: epoch={start_epoch} next_batch={resume_batch} step={global_step}")
    if start_epoch > args.epochs:
        log(f"already complete through epoch {start_epoch - 1}; use --mode eval to evaluate a checkpoint")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_save(vars(args), args.out_dir / "msc_train_args.json")
    for epoch in range(start_epoch, args.epochs + 1):
        loader = make_loader(train_ds, args, epoch=epoch, train=True)
        total_batches = len(loader) if args.max_train_batches is None else min(len(loader), int(args.max_train_batches))
        skip_batches = resume_batch if epoch == start_epoch else 0
        model.eval()
        model.vas_msc.vas_head.eval()
        model.vas_msc.refiner.train()
        running = _new_loss_totals()
        train_count = 0
        epoch_start = last_log = time.time()
        for batch_index, batch in enumerate(loader, start=1):
            if batch_index <= skip_batches:
                continue
            if args.max_train_batches is not None and batch_index > int(args.max_train_batches):
                break
            batch = move_batch(batch, device)
            raw, result = forward_raw_and_msc(model, batch, args, train_refiner=True)
            optimizer.zero_grad(set_to_none=True)
            loss, parts = msc_loss(
                result["disp_msc"],
                batch["disp_gt"],
                batch["valid_gt"],
                batch["valid_disp"],
                result["validity_boundary"],
                validity_prob=result["validity_prob"],
                max_disp=args.max_disp,
                surface_weight=args.surface_weight,
                water_weight=args.water_weight,
                boundary_weight=args.boundary_weight,
                smooth_weight=args.smooth_weight,
                boundary_radius=args.boundary_radius,
                barrier_strength=args.barrier_strength,
                affinity_strength=args.affinity_strength,
                disp_raw=raw,
                preserve_weight=args.preserve_weight,
                boundary_valid_weight=args.boundary_valid_weight,
                boundary_water_weight=args.boundary_water_weight,
            )
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.vas_msc.refiner.parameters(), args.grad_clip))
            optimizer.step()
            global_step += 1
            train_count += 1
            for key, value in parts.items():
                running[key] += float(value)
            running["grad_norm"] += grad_norm
            running["clipped_steps"] += float(grad_norm > args.grad_clip)
            now = time.time()
            should_log = (
                train_count == 1
                or train_count % max(args.log_interval, 1) == 0
                or now - last_log >= args.progress_interval
                or batch_index == total_batches
            )
            if should_log:
                mean = _mean_loss_parts(running, train_count)
                water_mask = batch["valid_gt"] <= 0
                live_water = float(result["disp_msc"][water_mask].mean().detach()) if bool(water_mask.any()) else math.nan
                log(
                    f"epoch={epoch}/{args.epochs} batch={batch_index}/{total_batches} step={global_step} "
                    f"loss={mean['total']:.5f} surface={mean['surface']:.5f} water={mean['water']:.5f} "
                    f"boundary(v/w)={mean['boundary_valid']:.5f}/{mean['boundary_water']:.5f} "
                    f"preserve={mean['preserve_valid']:.5f} smooth={mean['smooth']:.5f} "
                    f"grad={grad_norm:.3f} clip_rate={mean['clipped_steps']:.2f} "
                    f"live_water_disp={live_water:.3f}"
                )
                last_log = now
            next_epoch = epoch if batch_index < total_batches else epoch + 1
            next_batch = batch_index if batch_index < total_batches else 0
            if args.save_step_interval > 0 and global_step % args.save_step_interval == 0:
                atomic_torch_save(
                    torch,
                    checkpoint_payload(
                        model, optimizer, args, next_epoch, next_batch, global_step,
                        best_global, best_balanced, {"partial_loss": parts},
                    ),
                    args.out_dir / "msc_interrupt_latest.pth",
                )
                log(f"saved interrupt checkpoint at step={global_step}")
            if (
                monitor_ds is not None
                and args.val_step_interval > 0
                and global_step % args.val_step_interval == 0
            ):
                monitor_batches = math.ceil(
                    len(monitor_ds) / max(int(args.val_batch_size), 1)
                )
                monitor = evaluate(
                    model,
                    monitor_ds,
                    args,
                    device,
                    max_batches=monitor_batches,
                    progress_label=f"monitor@{global_step}",
                )
                monitor_row = flatten_epoch_metrics(epoch, _mean_loss_parts(running, train_count), monitor)
                monitor_row.update({"global_step": global_step, "batch": batch_index})
                monitor_history = [
                    item for item in monitor_history if int(item.get("global_step", -1)) != global_step
                ]
                monitor_history.append(monitor_row)
                monitor_history.sort(key=lambda item: int(item["global_step"]))
                write_history(monitor_path, monitor_history)
                atomic_torch_save(
                    torch,
                    checkpoint_payload(
                        model, optimizer, args, epoch, batch_index, global_step,
                        best_global, best_balanced, {"monitor": monitor},
                    ),
                    args.out_dir / f"msc_monitor_step_{global_step:06d}.pth",
                )
                log(
                    f"monitor step={global_step}: all={monitor['msc']['all_EPE']:.3f} "
                    f"valid={monitor['msc']['valid_EPE']:.3f} water={monitor['msc']['water_EPE']:.3f} "
                    f"balanced={balanced_score(monitor):.4f}"
                )

        resume_batch = 0
        evaluation = evaluate(model, val_ds, args, device)
        train_mean = _mean_loss_parts(running, train_count)
        row = flatten_epoch_metrics(epoch, train_mean, evaluation)
        row["seconds"] = time.time() - epoch_start
        row["lr"] = optimizer.param_groups[0]["lr"]
        history = [item for item in history if int(item.get("epoch", -1)) != epoch]
        history.append(row)
        history.sort(key=lambda item: int(item["epoch"]))
        write_history(history_path, history)

        raw_metrics, msc_metrics = evaluation["raw"], evaluation["msc"]
        score = row["balanced_score"]
        global_improves = msc_metrics["all_EPE"] < raw_metrics["all_EPE"]
        water_improves = (
            msc_metrics["water_EPE"] < raw_metrics["water_EPE"]
            and msc_metrics["water_bad3"] < raw_metrics["water_bad3"]
        )
        log(
            f"epoch={epoch} val raw(all/valid/water)="
            f"{raw_metrics['all_EPE']:.3f}/{raw_metrics['valid_EPE']:.3f}/{raw_metrics['water_EPE']:.3f}; "
            f"msc={msc_metrics['all_EPE']:.3f}/{msc_metrics['valid_EPE']:.3f}/{msc_metrics['water_EPE']:.3f}; "
            f"bad3(all/valid/water)={msc_metrics['all_bad3']:.3f}/{msc_metrics['valid_bad3']:.3f}/{msc_metrics['water_bad3']:.3f}; "
            f"balanced={score:.4f}"
        )
        if msc_metrics["all_EPE"] < best_global:
            best_global = msc_metrics["all_EPE"]
            atomic_torch_save(
                torch,
                checkpoint_payload(model, optimizer, args, epoch + 1, 0, global_step, best_global, best_balanced, evaluation),
                args.out_dir / "msc_best_global.pth",
            )
            log("saved msc_best_global.pth")
        if global_improves and water_improves and score < best_balanced:
            best_balanced = score
            atomic_torch_save(
                torch,
                checkpoint_payload(model, optimizer, args, epoch + 1, 0, global_step, best_global, best_balanced, evaluation),
                args.out_dir / "msc_best_balanced.pth",
            )
            log("saved msc_best_balanced.pth")
        atomic_torch_save(
            torch,
            checkpoint_payload(model, optimizer, args, epoch + 1, 0, global_step, best_global, best_balanced, evaluation),
            args.out_dir / "msc_last.pth",
        )
        atomic_torch_save(
            torch,
            checkpoint_payload(model, optimizer, args, epoch + 1, 0, global_step, best_global, best_balanced, evaluation),
            args.out_dir / "msc_interrupt_latest.pth",
        )


def run_eval(args: argparse.Namespace) -> None:
    import torch

    if args.resume is None:
        raise ValueError("--mode eval requires --resume <msc checkpoint>")
    set_seed(args.seed)
    device = require_cuda(torch)
    model = build_model(args, device)
    load_msc_checkpoint(torch, model, optimizer=None, path=args.resume, device=device, args=args)
    _train_ds, val_ds = make_datasets(args)
    metrics = evaluate(model, val_ds, args, device)
    metrics["balanced_score"] = balanced_score(metrics)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_save(metrics, args.out_dir / "msc_eval_metrics.json")
    log(f"saved {args.out_dir / 'msc_eval_metrics.json'}")


def main() -> None:
    args = parse_args()
    for field in ("dataset_root", "uw_ckpt", "pvis_ckpt", "vas_ckpt", "out_dir", "resume"):
        setattr(args, field, resolve(getattr(args, field)))
    if not args.dataset_root.exists():
        raise FileNotFoundError(args.dataset_root)
    for name in ("uw_ckpt", "pvis_ckpt", "vas_ckpt"):
        path = getattr(args, name)
        if path is None or not path.exists():
            raise FileNotFoundError(f"{name}: {path}")
    for name in (
        "surface_weight",
        "water_weight",
        "boundary_weight",
        "preserve_weight",
        "smooth_weight",
    ):
        if float(getattr(args, name)) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    for name in ("boundary_valid_weight", "boundary_water_weight"):
        value = getattr(args, name)
        if value is not None and float(value) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if args.mode == "train":
        train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
