"""Silent-cone prior validator.

Question this script answers, per scene and globally:

    Given an ultrasonic sensor reading marked ``valid=false`` (no echo
    within ``max_range_m``), how likely is the region of the image the
    sensor points at to be *invalid* (semantic_valid == 0, i.e. water) in
    the ground truth?

If P(invalid | silent cone) >> P(invalid | random pixel), the silent
cone carries a real prior that can be used as auxiliary supervision.

The script does not touch any model. It only reads:
    - ultrasonic.json  (silent sensors have valid=false)
    - depth_left.npy   (GT depth, used only to place the cone in the image)
    - semantic_valid_left.png (255=valid, 0=invalid)
    - rig_config.json  (K, baseline)

For every silent cone, we project it into the image using the GT depth
and count how many of the resulting in-cone pixels are labelled invalid.
For comparison we also compute the per-scene invalid pixel ratio as the
baseline.

Run locally (no GPU needed)::

    python tools/validate_silent_cone_prior.py \
        --root "../oceansim_stereo/stereo_oceansim" \
        --out-csv analysis/silent_cone_prior/silent_cone_prior.csv

Or over the Drive-mounted path on Colab. Reports:
    - Per-scene silent-cone count, mean silent-cone pixel count,
      P(invalid | silent cone) (frame-weighted), baseline P(invalid).
    - Global aggregate.

Total runtime on the local mirror: ~1-2 min on ~2600 frames.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Cone -> image mask (pure NumPy, mirrors core.uw.beam_cone.project_beam_cone)
# ---------------------------------------------------------------------------


def _backproject_grid(K: np.ndarray, h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return (uu - cx) / fx, (vv - cy) / fy


def _cone_mask_angular(
    Xn: np.ndarray,
    Yn: np.ndarray,
    center_m: np.ndarray,
    axis: np.ndarray,
    theta_half_deg: float,
    expand_deg: float = 0.0,
) -> np.ndarray:
    """Angular-only cone mask: which pixel *viewing rays* fall inside the cone.

    For silent cones we don't have depth, so we project purely by angle.
    Each pixel (u,v) defines a ray direction (Xn, Yn, 1) from the camera.
    We check if the angle between this ray direction and the cone axis
    (relative to center_m) is within theta_half_deg.

    This is depth-independent and always produces a non-empty mask as long
    as the cone points toward the image.
    """
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    theta = math.radians(float(theta_half_deg) + expand_deg)
    cos_theta = math.cos(theta)
    ray_x = Xn - center_m[0]
    ray_y = Yn - center_m[1]
    ray_z = np.ones_like(Xn) - center_m[2]
    ray_norm = np.sqrt(ray_x**2 + ray_y**2 + ray_z**2 + 1e-12)
    cos_ang = (ray_x * axis[0] + ray_y * axis[1] + ray_z * axis[2]) / ray_norm
    in_front = cos_ang > 0
    return in_front & (cos_ang >= cos_theta)


# ---------------------------------------------------------------------------
# Per-frame check
# ---------------------------------------------------------------------------


def process_frame(
    scene_dir: Path,
    frame_dir: Path,
    K: np.ndarray,
    baseline_m: float,
    expand_deg: float,
) -> List[Dict[str, Any]]:
    """Returns one row per *silent* cone found in this frame.

    Row fields:
        scene, frame_id, sensor_id,
        n_pixels_in_cone, n_invalid_in_cone,
        frame_invalid_ratio (baseline), placement (gt_depth|max_range),
        note (why it was skipped / used).
    """
    us_path = frame_dir / "ultrasonic.json"
    sv_path = frame_dir / "semantic_valid_left.png"
    if not us_path.exists() or not sv_path.exists():
        return []

    try:
        us = json.loads(us_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    sensors = us.get("sensors", [])
    if not sensors:
        return []

    sem_valid = (np.asarray(Image.open(sv_path)) == 255)
    h, w = sem_valid.shape
    frame_invalid_ratio = float((~sem_valid).sum()) / float(sem_valid.size)

    Xn, Yn = _backproject_grid(K, h, w)
    rows: List[Dict[str, Any]] = []
    for s in sensors:
        if s.get("valid", True):
            continue
        try:
            center = np.asarray(s["center_m"], dtype=np.float32)
            axis = np.asarray(s.get("axis", [0, 0, 1]), dtype=np.float32)
            theta = float(s.get("theta_half_angle_deg", 6.0))
            min_r = float(s.get("min_range_m", 0.02))
            max_r = float(s.get("max_range_m", 3.0))
        except Exception:
            continue

        placement = "angular"
        mask = _cone_mask_angular(
            Xn, Yn, center, axis, theta,
            expand_deg=expand_deg,
        )
        n_pix = int(mask.sum())
        if n_pix == 0:
            rows.append({
                "scene": scene_dir.name, "frame_id": frame_dir.name,
                "sensor_id": s.get("sensor_id"),
                "n_pixels_in_cone": 0, "n_invalid_in_cone": 0,
                "frame_invalid_ratio": frame_invalid_ratio,
                "placement": placement, "note": "empty_cone_at_this_placement",
            })
            continue
        n_inv = int((mask & ~sem_valid).sum())
        rows.append({
            "scene": scene_dir.name, "frame_id": frame_dir.name,
            "sensor_id": s.get("sensor_id"),
            "n_pixels_in_cone": n_pix,
            "n_invalid_in_cone": n_inv,
            "frame_invalid_ratio": frame_invalid_ratio,
            "placement": placement, "note": "ok",
        })
    return rows


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute pixel-weighted and cone-weighted invalid rates."""
    n_pix_total = sum(r["n_pixels_in_cone"] for r in rows)
    n_inv_total = sum(r["n_invalid_in_cone"] for r in rows)
    cones_ok = [r for r in rows if r["note"] == "ok" and r["n_pixels_in_cone"] > 0]
    frames = {(r["scene"], r["frame_id"]) for r in rows}
    baseline = (
        float(np.mean([r["frame_invalid_ratio"] for r in rows])) if rows else float("nan")
    )
    return {
        "n_silent_cones": len(rows),
        "n_silent_cones_nonzero": len(cones_ok),
        "n_frames_with_silent": len(frames),
        "pixels_in_silent_cones": n_pix_total,
        "invalid_pixels_in_silent_cones": n_inv_total,
        "P_invalid_given_silent_pixel_weighted": (
            n_inv_total / n_pix_total if n_pix_total else float("nan")
        ),
        "P_invalid_given_silent_cone_weighted": (
            float(np.mean([
                r["n_invalid_in_cone"] / r["n_pixels_in_cone"] for r in cones_ok
            ])) if cones_ok else float("nan")
        ),
        "baseline_P_invalid_per_frame": baseline,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path,
        default=Path(__file__).resolve().parents[2] / "oceansim_stereo/stereo_oceansim",
        help="dataset root (falls back to Colab path if missing)",
    )
    p.add_argument("--out-csv", type=Path, default=Path(__file__).resolve().parents[1] / "analysis/silent_cone_prior/silent_cone_prior.csv",
                   help="per-cone rows (defaults to analysis/silent_cone_prior/)")
    p.add_argument("--out-summary-json", type=Path,
                   default=Path(__file__).resolve().parents[1] / "analysis/silent_cone_prior/silent_cone_prior_summary.json")
    p.add_argument("--expand-deg", type=float, default=0.0,
                   help="widen the cone by this many degrees before masking; "
                        "helpful if you want to check whether a slightly "
                        "larger cone raises P(invalid|silent) further")
    p.add_argument("--scenes", type=str, nargs="+", default=None,
                   help="limit to these scene names (default: all under root)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root
    if not root.exists():
        colab = Path("/content/drive/MyDrive/oceansim_stereo/stereo_oceansim")
        if colab.exists():
            root = colab
        else:
            log(f"dataset not found at {args.root!s} nor at {colab!s}")
            return 2

    log(f"root: {root}")
    scenes = sorted([p for p in root.iterdir() if p.is_dir()])
    if args.scenes:
        scenes = [s for s in scenes if s.name in set(args.scenes)]
    log(f"scenes: {[s.name for s in scenes]}")

    all_rows: List[Dict[str, Any]] = []
    per_scene_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    scene_frame_counts: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total_frames": 0, "frames_with_silent": 0}
    )

    for sd in scenes:
        rig_path = sd / "rig_config.json"
        if not rig_path.exists():
            log(f"skip {sd.name}: no rig_config.json")
            continue
        try:
            rig = json.loads(rig_path.read_text(encoding="utf-8"))
            K = np.asarray(rig["K_left"], dtype=np.float32)
            baseline = float(rig["baseline_m"])
        except Exception as e:
            log(f"skip {sd.name}: unreadable rig ({e})")
            continue

        frame_dirs = sorted([p for p in sd.iterdir()
                              if p.is_dir() and p.name.startswith("frame_")])
        t0 = time.time()
        for fd in frame_dirs:
            scene_frame_counts[sd.name]["total_frames"] += 1
            frame_rows = process_frame(sd, fd, K, baseline, args.expand_deg)
            if frame_rows:
                scene_frame_counts[sd.name]["frames_with_silent"] += 1
                for r in frame_rows:
                    all_rows.append(r)
                    per_scene_rows[sd.name].append(r)
        log(
            f"[{sd.name}] frames={len(frame_dirs)} "
            f"frames_with_silent="
            f"{scene_frame_counts[sd.name]['frames_with_silent']} "
            f"silent_cones={len(per_scene_rows[sd.name])} "
            f"time={time.time()-t0:.1f}s"
        )

    # ------------------------------------------------------------------ csv
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "scene", "frame_id", "sensor_id",
            "n_pixels_in_cone", "n_invalid_in_cone",
            "frame_invalid_ratio", "placement", "note",
        ])
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    log(f"wrote {len(all_rows)} silent-cone rows to {args.out_csv}")

    # -------------------------------------------------------------- summary
    per_scene_summary = {}
    for sc, rows in per_scene_rows.items():
        agg = aggregate(rows)
        agg.update(scene_frame_counts[sc])
        per_scene_summary[sc] = agg
    global_summary = aggregate(all_rows)
    global_summary["total_frames"] = sum(
        c["total_frames"] for c in scene_frame_counts.values()
    )
    global_summary["frames_with_silent"] = sum(
        c["frames_with_silent"] for c in scene_frame_counts.values()
    )
    payload = {
        "root": str(root),
        "expand_deg": args.expand_deg,
        "per_scene": per_scene_summary,
        "global": global_summary,
    }
    args.out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(f"wrote summary to {args.out_summary_json}")

    # ---------------------------------------------------------------- table
    print()
    print("=" * 96)
    print(
        f"{'scene':<20}  {'frames':>7}  {'frms/silent':>12}  {'silent cones':>13}  "
        f"{'P(inv|silent)':>15}  {'baseline':>10}  {'lift':>7}"
    )
    print("-" * 96)
    for sc in sorted(per_scene_summary):
        s = per_scene_summary[sc]
        p_silent = s["P_invalid_given_silent_pixel_weighted"]
        baseline = s["baseline_P_invalid_per_frame"]
        lift = (p_silent / baseline) if (baseline and math.isfinite(baseline)
                                           and baseline > 1e-6) else float("nan")
        print(
            f"{sc:<20}  {s['total_frames']:>7d}  {s['frames_with_silent']:>12d}  "
            f"{s['n_silent_cones']:>13d}  "
            f"{p_silent:>15.4f}  {baseline:>10.4f}  {lift:>7.2f}x"
        )
    print("-" * 96)
    g = global_summary
    p_silent = g["P_invalid_given_silent_pixel_weighted"]
    baseline = g["baseline_P_invalid_per_frame"]
    lift = (p_silent / baseline) if (baseline and math.isfinite(baseline)
                                       and baseline > 1e-6) else float("nan")
    print(
        f"{'GLOBAL':<20}  {g['total_frames']:>7d}  "
        f"{g['frames_with_silent']:>12d}  {g['n_silent_cones']:>13d}  "
        f"{p_silent:>15.4f}  {baseline:>10.4f}  {lift:>7.2f}x"
    )
    print("=" * 96)
    print()
    print("Interpretation guide:")
    print("  P(inv|silent) > baseline * 1.5   -> silent cones carry a usable prior")
    print("  P(inv|silent) > baseline * 3.0   -> strong prior; free-cone loss")
    print("                                       will likely give clear HR gains")
    print("  P(inv|silent) ~= baseline         -> no prior; do NOT add L_free_cone")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
