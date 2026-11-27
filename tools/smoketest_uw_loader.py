"""Smoke test for ``core.dataset.oceansim_uw``.

Run locally (no GPU, no UnderwaterStereo model load) to verify the dataloader
returns well-formed batches before wiring it into training.

Default dataset alongside the paper project::

    ../oceansim_stereo/stereo_oceansim

Override via ``--root`` for Drive / Colab.

Checks performed:
    * Train and val splits combine to the whole dataset.
    * Every scene appears in both splits.
    * One batch can be collated with the custom collate_fn.
    * Tensor shapes and dtypes match the documented contract.
    * Sample-level ultrasonic cones project to plausible z-depths.
    * Validity / depth / disparity masks are mutually consistent.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.dataset.oceansim_uw import OceanSimUW, uw_collate_fn  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=REPO_ROOT.parent / "oceansim_stereo/stereo_oceansim")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--max-batches", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


def _check_split_coverage(root: Path, val_ratio: float) -> None:
    log("Building train / val / all splits ...")
    train_ds = OceanSimUW(root, mode="train", val_ratio=val_ratio)
    val_ds = OceanSimUW(root, mode="val", val_ratio=val_ratio)
    all_ds = OceanSimUW(root, mode="all", val_ratio=val_ratio)
    log(f"  train={len(train_ds)} val={len(val_ds)} all={len(all_ds)}")
    assert len(train_ds) + len(val_ds) == len(all_ds), \
        f"split coverage mismatch: {len(train_ds)} + {len(val_ds)} != {len(all_ds)}"

    train_scenes = Counter(it.scene for it in train_ds.items)
    val_scenes = Counter(it.scene for it in val_ds.items)
    missing_in_train = [s for s in val_scenes if s not in train_scenes]
    missing_in_val = [s for s in train_scenes if s not in val_scenes]
    log(f"  scenes in train: {len(train_scenes)}  in val: {len(val_scenes)}")
    if missing_in_train or missing_in_val:
        raise AssertionError(
            f"some scenes missing from a split: train-missing={missing_in_train} "
            f"val-missing={missing_in_val}"
        )

    # Per-scene split ratio sanity (~val_ratio, allow +/- 0.1)
    for scene in train_scenes:
        total = train_scenes[scene] + val_scenes.get(scene, 0)
        observed = val_scenes.get(scene, 0) / total
        if abs(observed - val_ratio) > 0.1:
            log(f"  warn: scene {scene} val ratio {observed:.2f} differs from {val_ratio:.2f}")


def _check_batch(root: Path, batch_size: int, max_batches: int, num_workers: int) -> None:
    log("Iterating a few batches from the val split ...")
    ds = OceanSimUW(root, mode="val", val_ratio=0.2)
    if len(ds) == 0:
        raise RuntimeError("val split is empty")
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        collate_fn=uw_collate_fn, num_workers=num_workers, drop_last=False,
    )
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        log(f"  batch {i}: scenes={batch['scene']} frames={batch['frame_id']}")
        for key, expected_shape in [
            ("image1", (batch_size, 3)),
            ("image2", (batch_size, 3)),
            ("disp_gt", (batch_size, 1)),
            ("depth_gt", (batch_size, 1)),
            ("valid_gt", (batch_size, 1)),
            ("valid_depth", (batch_size, 1)),
            ("valid_disp", (batch_size, 1)),
        ]:
            tensor = batch[key]
            assert tensor.shape[:2] == expected_shape, \
                f"{key} shape mismatch: got {tuple(tensor.shape)}"
        assert batch["K_left"].shape == (batch_size, 3, 3)
        assert batch["baseline_m"].shape == (batch_size,)
        assert isinstance(batch["ultrasonic"], list) and len(batch["ultrasonic"]) == batch_size
        assert batch["image1"].dtype == torch.float32

        depth = batch["depth_gt"][0, 0].numpy()
        valid_gt = batch["valid_gt"][0, 0].numpy() > 0
        valid_depth = batch["valid_depth"][0, 0].numpy() > 0
        # The depth-valid mask is a strict subset of the visibility mask.
        assert not (valid_depth & ~valid_gt).any(), "valid_depth has pixels outside valid_gt"

        cones = batch["ultrasonic"][0]
        log(f"    sample 0: H,W={tuple(depth.shape)} "
            f"valid_gt={float(valid_gt.mean()):.3f} "
            f"finite_depth_in_visible={float(valid_depth.mean()):.3f} "
            f"N_cones={len(cones)}")
        for c in cones:
            d = c["d_meas"]
            assert 0.02 <= d <= 3.0 + 0.5, f"cone d_meas out of plausible range: {d}"
            for fld in ("center_m", "axis"):
                arr = c[fld]
                assert isinstance(arr, np.ndarray) and arr.shape == (3,)
            assert 0.0 < c["omega"] <= 1.0
        log(f"    cones: {[round(c['d_meas'], 3) for c in cones]} m  "
            f"omega: {[round(c['omega'], 3) for c in cones]}")


def main() -> int:
    args = parse_args()
    if not args.root.exists():
        log(f"root does not exist: {args.root}")
        return 1
    log(f"OceanSim root: {args.root}")
    t0 = time.time()
    _check_split_coverage(args.root, args.val_ratio)
    _check_batch(args.root, args.batch_size, args.max_batches, args.num_workers)
    log(f"smoke test OK in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
