"""OceanSim underwater stereo dataset loader for the validity-aware framework.

Layout consumed (Drive or local mirror):

    <root>/<scene>/
        manifest.jsonl
        rig_config.json
        frame_xxxxxx/
            left.png
            right.png
            depth_left.npy          # z-depth (meters), inf where invalid
            disparity_gt.npy        # fx*b/z, inf where invalid
            semantic_valid_left.png # 255=visible-surface, 0=invalid water
            ultrasonic.json
            metadata.json
            ...

Each item returned by __getitem__ is a dict with fixed-size tensors plus
the variable-length ultrasonic readings as a list of dicts. The custom
``uw_collate_fn`` keeps the ultrasonic list as a list-of-list across the
batch so that frames with zero valid cones contribute zero to all
acoustic losses without padding artefacts.

Train/val split:
    Within each scene, the manifest is sorted and evenly subsampled. A
    deterministic stride-based partition allocates ``val_ratio`` of every
    scene to validation, keeping all scenes represented on both sides.

Spatial augmentation is limited to an optional deterministic training crop.
The stereo pair and all pixel-space targets share the crop, and the camera
principal point is shifted accordingly. Crop coordinates vary by epoch but
remain exactly reproducible within an interrupted epoch. Scaling and flipping
remain disabled because they would also require transforming acoustic geometry.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _stable_seed(*parts: object) -> int:
    """Return a process-independent uint32 seed for deterministic sampling."""
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _read_manifest(scene_dir: Path) -> List[Dict[str, Any]]:
    path = scene_dir / "manifest.jsonl"
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_rig(scene_dir: Path) -> Dict[str, Any]:
    cfg = json.loads((scene_dir / "rig_config.json").read_text(encoding="utf-8"))
    return {
        "K_left": np.asarray(cfg["K_left"], dtype=np.float32),
        "K_right": np.asarray(cfg["K_right"], dtype=np.float32),
        "baseline_m": float(cfg["baseline_m"]),
        "image_size": tuple(cfg.get("image_size", (1280, 720))),
    }


def _read_image(path: Path) -> np.ndarray:
    """Load an RGB image as ``uint8`` H,W,3 (writable, NumPy-owned)."""
    img = Image.open(path).convert("RGB")
    # ``np.asarray`` returns a read-only buffer for PIL images on some Pillow
    # builds, which PyTorch warns about. Copy once here to make it writable.
    return np.array(img, dtype=np.uint8, copy=True)


def _read_npy(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32)


def _read_valid_mask(path: Path) -> np.ndarray:
    return (np.asarray(Image.open(path), dtype=np.uint8) == 255).astype(np.uint8)


def _read_ultrasonic(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("sensors", []))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Item:
    scene: str
    frame_id: str
    scene_dir: Path
    frame_dir: Path


class OceanSimUW(Dataset):
    """Validity-aware underwater stereo dataset over the OceanSim release.

    Parameters
    ----------
    root : str | Path
        Directory containing ``<scene>/manifest.jsonl`` and ``rig_config.json``.
    mode : {'train', 'val', 'all'}
        Each scene is partitioned via a deterministic stride-based split
        controlled by ``val_ratio``. ``'all'`` returns every frame.
    val_ratio : float in (0,1)
        Fraction of each scene's frames assigned to validation.
    scenes : sequence of str, optional
        Restricts the dataset to the given scene names.
    seed : int
        Seed for the stride-based split (held fixed across runs).
    max_depth_m, min_depth_m : float
        Clamp range used when constructing the depth / valid masks.
    meas_key : {'d_noisy_m', 'd_clean_m'}
        Which ultrasonic range field to expose as the acoustic target.
    require_disp_gt : bool
        Drop frames where ``disparity_gt.npy`` is missing.
    photometric_aug : bool
        Reserved for future colour-jitter augmentation; currently no-op.
    train_crop_hw : pair of int, optional
        Deterministic epoch-varying `(height, width)` crop used only in train
        mode. The principal point is shifted to the cropped coordinate frame.
    verify_frame_paths : bool
        Check every frame directory and disparity file while constructing the
        index. Disable only for a trusted manifest on high-latency remote
        filesystems (for example Colab Drive FUSE); files are still opened and
        validated naturally in ``__getitem__``.
    read_retries : int
        Number of attempts for transient filesystem read failures. The default
        of one preserves legacy behavior.
    """

    def __init__(
        self,
        root: str | Path,
        mode: str = "train",
        val_ratio: float = 0.2,
        scenes: Optional[Sequence[str]] = None,
        seed: int = 20260522,
        max_depth_m: float = 10.0,
        min_depth_m: float = 0.05,
        meas_key: str = "d_noisy_m",
        require_disp_gt: bool = True,
        photometric_aug: bool = False,
        train_crop_hw: Optional[Tuple[int, int]] = None,
        verify_frame_paths: bool = True,
        read_retries: int = 1,
    ) -> None:
        super().__init__()
        if mode not in {"train", "val", "all"}:
            raise ValueError(f"unknown mode: {mode}")
        if not (0.0 < val_ratio < 1.0):
            raise ValueError(f"val_ratio must be in (0,1); got {val_ratio}")
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"OceanSim root not found: {self.root}")
        self.mode = mode
        self.val_ratio = val_ratio
        self.seed = seed
        self.max_depth_m = float(max_depth_m)
        self.min_depth_m = float(min_depth_m)
        self.meas_key = meas_key
        self.require_disp_gt = require_disp_gt
        self.verify_frame_paths = bool(verify_frame_paths)
        self.read_retries = max(1, int(read_retries))
        self.photometric_aug = photometric_aug
        self.epoch = 0
        # Random crop applied at training time. Cropped principal point
        # in K_left is shifted accordingly so cone-projection geometry
        # remains consistent with the cropped image frame. Ultrasonic
        # cone parameters (center_m, axis, theta) are physical and need
        # no adjustment.
        self.train_crop_hw = (
            (int(train_crop_hw[0]), int(train_crop_hw[1]))
            if train_crop_hw is not None else None
        )

        scene_names = sorted([p.name for p in self.root.iterdir() if p.is_dir()])
        if scenes is not None:
            keep = set(scenes)
            scene_names = [s for s in scene_names if s in keep]
        if not scene_names:
            raise RuntimeError(f"no scenes found under {self.root}")
        self.scene_names = scene_names

        self._rigs: Dict[str, Dict[str, Any]] = {
            name: _read_rig(self.root / name) for name in scene_names
        }

        self.items: List[_Item] = self._build_items()

    # ---- index ----------------------------------------------------------

    def _build_items(self) -> List[_Item]:
        items: List[_Item] = []
        for scene in self.scene_names:
            scene_dir = self.root / scene
            manifest = _read_manifest(scene_dir)
            if not manifest:
                continue
            # Deterministic stride-based split per scene to keep all scenes
            # represented in both train and val.
            rng = np.random.default_rng(self.seed + _stable_seed(scene))
            indices = np.arange(len(manifest))
            rng.shuffle(indices)
            n_val = max(1, int(round(len(indices) * self.val_ratio)))
            val_set = set(indices[:n_val].tolist())
            for idx, row in enumerate(manifest):
                if self.mode == "train" and idx in val_set:
                    continue
                if self.mode == "val" and idx not in val_set:
                    continue
                frame_id = row.get("frame_id") or f"frame_{idx+1:06d}"
                frame_dir = scene_dir / frame_id
                if self.verify_frame_paths and not frame_dir.exists():
                    continue
                if (
                    self.verify_frame_paths
                    and self.require_disp_gt
                    and not (frame_dir / "disparity_gt.npy").exists()
                ):
                    continue
                items.append(_Item(scene=scene, frame_id=frame_id,
                                    scene_dir=scene_dir, frame_dir=frame_dir))
        return items

    # ---- frame fetch ----------------------------------------------------

    def __len__(self) -> int:
        return len(self.items)

    def set_epoch(self, epoch: int) -> None:
        """Select a deterministic epoch-specific training crop sequence."""
        self.epoch = int(epoch)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        for attempt in range(1, self.read_retries + 1):
            try:
                return self._getitem_once(index)
            except (OSError, EOFError, ValueError) as exc:
                if attempt >= self.read_retries:
                    raise
                delay = min(2 ** (attempt - 1), 8)
                print(
                    f"[OceanSimUW read retry] sample={index} "
                    f"attempt={attempt}/{self.read_retries} "
                    f"error={type(exc).__name__}; waiting {delay}s",
                    flush=True,
                )
                time.sleep(delay)
        raise RuntimeError("unreachable OceanSimUW retry state")

    def _getitem_once(self, index: int) -> Dict[str, Any]:
        item = self.items[index]
        rig = self._rigs[item.scene]
        left = _read_image(item.frame_dir / "left.png")
        right = _read_image(item.frame_dir / "right.png")

        depth = _read_npy(item.frame_dir / "depth_left.npy")
        depth = np.where(np.isfinite(depth), depth, np.nan).astype(np.float32)

        disp = _read_npy(item.frame_dir / "disparity_gt.npy")
        disp = np.where(np.isfinite(disp), disp, np.nan).astype(np.float32)

        valid_gt = _read_valid_mask(item.frame_dir / "semantic_valid_left.png")
        # Combined validity: visible-surface mask AND finite GT depth in range
        valid_depth = (valid_gt > 0) & np.isfinite(depth) & (depth >= self.min_depth_m) & (depth <= self.max_depth_m)
        valid_disp = (valid_gt > 0) & np.isfinite(disp) & (disp > 0)

        sensors_raw = _read_ultrasonic(item.frame_dir / "ultrasonic.json")
        ultrasonic = self._cones_from_sensors(sensors_raw)

        # Optional photometric augmentation hook (currently no-op).
        if self.photometric_aug:
            left = self._augment_image(left)
            right = self._augment_image(right)

        # Random crop at training time. Adjusts (cx, cy) in K_left to keep
        # the principal point at the same physical location relative to
        # the crop. Stereo pairs share the same crop window so the
        # rectified-epipolar geometry is preserved.
        K_left_arr = rig["K_left"].copy()
        if self.mode == "train" and self.train_crop_hw is not None:
            crop_h, crop_w = self.train_crop_hw
            H_img, W_img = left.shape[:2]
            if crop_h > H_img or crop_w > W_img:
                raise ValueError(
                    f"crop {self.train_crop_hw} larger than image {(H_img, W_img)}"
                )
            # The epoch key changes crop coverage while preserving exact resume
            # behavior within an epoch.
            rng = np.random.default_rng(
                (
                    self.seed
                    + _stable_seed(item.scene, item.frame_id, self.epoch)
                )
                & 0xFFFFFFFF
            )
            top = int(rng.integers(0, H_img - crop_h + 1))
            leftp = int(rng.integers(0, W_img - crop_w + 1))
            left = left[top:top + crop_h, leftp:leftp + crop_w]
            right = right[top:top + crop_h, leftp:leftp + crop_w]
            depth = depth[top:top + crop_h, leftp:leftp + crop_w]
            disp = disp[top:top + crop_h, leftp:leftp + crop_w]
            valid_gt = valid_gt[top:top + crop_h, leftp:leftp + crop_w]
            valid_depth = valid_depth[top:top + crop_h, leftp:leftp + crop_w]
            valid_disp = valid_disp[top:top + crop_h, leftp:leftp + crop_w]
            K_left_arr[0, 2] -= leftp
            K_left_arr[1, 2] -= top

        # To CHW float tensors. Images stay in [0,255] to match UnderwaterStereo forward
        # (it internally rescales to [-1,1]).
        image1 = torch.from_numpy(left.transpose(2, 0, 1)).contiguous().float()
        image2 = torch.from_numpy(right.transpose(2, 0, 1)).contiguous().float()
        depth_t = torch.from_numpy(depth)[None].contiguous()
        disp_t = torch.from_numpy(disp)[None].contiguous()
        valid_gt_t = torch.from_numpy(valid_gt.astype(np.uint8))[None].contiguous()
        valid_depth_t = torch.from_numpy(valid_depth.astype(np.uint8))[None].contiguous()
        valid_disp_t = torch.from_numpy(valid_disp.astype(np.uint8))[None].contiguous()

        return {
            "image1": image1,
            "image2": image2,
            "disp_gt": disp_t,
            "depth_gt": depth_t,
            "valid_gt": valid_gt_t,
            "valid_depth": valid_depth_t,
            "valid_disp": valid_disp_t,
            "K_left": torch.from_numpy(K_left_arr.astype(np.float32)).contiguous(),
            "baseline_m": torch.tensor(rig["baseline_m"], dtype=torch.float32),
            "ultrasonic": ultrasonic,
            "scene": item.scene,
            "frame_id": item.frame_id,
        }

    # ---- helpers --------------------------------------------------------

    def _cones_from_sensors(self, sensors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Normalise the ultrasonic.json sensor list into model-ready dicts."""
        out: List[Dict[str, Any]] = []
        for s in sensors:
            if not s.get("valid", False):
                continue
            d_meas = s.get(self.meas_key)
            omega = float(s.get("omega", 0.0))
            if d_meas is None or not np.isfinite(d_meas) or omega <= 0:
                continue
            out.append({
                "sensor_id": int(s.get("sensor_id", -1)),
                "center_m": np.asarray(s["center_m"], dtype=np.float32),
                "axis": np.asarray(s.get("axis", [0, 0, 1]), dtype=np.float32),
                "theta_half_deg": float(s.get("theta_half_angle_deg", 6.0)),
                "min_range_m": float(s.get("min_range_m", 0.02)),
                "max_range_m": float(s.get("max_range_m", 3.0)),
                "d_meas": float(d_meas),
                "omega": omega,
            })
        return out

    @staticmethod
    def _augment_image(img: np.ndarray) -> np.ndarray:
        # Placeholder: keep an explicit hook for future colour jitter.
        return img


# ---------------------------------------------------------------------------
# Collate function
# ---------------------------------------------------------------------------


def uw_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Stack fixed-size tensors; keep variable-length lists as Python lists.

    Required because each frame has a different number of valid ultrasonic
    cones. Padding would risk creating fake cones that the differentiable
    BCA loss would still pull on; list-of-list keeps each frame's cone set
    isolated.
    """
    if len(batch) == 0:
        raise RuntimeError("empty batch passed to uw_collate_fn")
    out: Dict[str, Any] = {}
    tensor_keys = {
        "image1", "image2", "disp_gt", "depth_gt",
        "valid_gt", "valid_depth", "valid_disp",
        "K_left", "baseline_m",
    }
    list_keys = {"ultrasonic", "scene", "frame_id"}
    for key in tensor_keys:
        out[key] = torch.stack([b[key] for b in batch], dim=0)
    for key in list_keys:
        out[key] = [b[key] for b in batch]
    return out


__all__ = ["OceanSimUW", "uw_collate_fn"]
