"""Generate simulated single-beam ultrasonic readings for SQUID resize sets.

The simulation uses the left-camera GT distance map as geometry and computes a
first-return range inside each calibrated beam cone. It is intended for method
plumbing and geometry validation, not as real hardware data.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np


DEFAULT_SQUID_ROOT = Path(__file__).resolve().parents[2] / "SQUID/Katzaaresize"
DEFAULT_SEED = 20260522

SENSOR_COLORS_RGB = {
    "ultra1": np.array([255, 0, 0], dtype=np.uint8),
    "ultra2": np.array([0, 255, 0], dtype=np.uint8),
    "ultra3": np.array([0, 0, 255], dtype=np.uint8),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate three single-beam ultrasonic readings for a SQUID resize directory."
    )
    parser.add_argument("--squid-root", default=DEFAULT_SQUID_ROOT)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--opening-angle-deg", type=float, default=12.0)
    parser.add_argument(
        "--theta-deg",
        type=float,
        default=None,
        help="Optional half angle in degrees. Overrides --opening-angle-deg.",
    )
    parser.add_argument("--sensor-spacing", type=float, default=0.20)
    parser.add_argument(
        "--sensor-y",
        type=float,
        default=0.05,
        help="Sensor offset below camera in OpenCV coordinates, meters.",
    )
    parser.add_argument(
        "--depth-mode",
        choices=["euclidean", "z"],
        default="euclidean",
        help="Interpret dist_map_l as Euclidean camera range or z-depth.",
    )
    parser.add_argument("--quantile", type=float, default=0.01)
    parser.add_argument(
        "--max-range-m",
        type=float,
        default=5.0,
        help="Maximum physical ultrasonic detection range in meters.",
    )
    parser.add_argument(
        "--shell-delta-m",
        type=float,
        default=0.05,
        help="Visualization thickness around the first-return spherical shell.",
    )
    parser.add_argument("--noise-base", type=float, default=0.01)
    parser.add_argument("--noise-scale", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--min-hit-count", type=int, default=20)
    parser.add_argument(
        "--read-timeout-sec",
        type=float,
        default=3.0,
        help="Per-NPZ readability probe timeout. Use <=0 to disable the probe.",
    )
    parser.add_argument("--preview-count", type=int, default=0)
    parser.add_argument("--preview-radius", type=int, default=2)
    parser.add_argument("--overlay-radius", type=int, default=2)
    parser.add_argument("--volume-alpha", type=float, default=0.30)
    parser.add_argument("--shell-alpha", type=float, default=0.88)
    parser.add_argument("--pointcloud-volume-alpha", type=float, default=0.35)
    parser.add_argument("--pointcloud-shell-alpha", type=float, default=0.90)
    parser.add_argument("--skip-overlays", action="store_true")
    parser.add_argument("--skip-pointclouds", action="store_true")
    parser.add_argument("--guide-azimuth-steps", type=int, default=160)
    parser.add_argument("--guide-range-steps", type=int, default=24)
    parser.add_argument("--guide-angle-steps", type=int, default=30)
    return parser.parse_args()


def read_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def imread_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"Could not encode image: {path}")
    encoded.tofile(str(path))


def npz_readable_worker(path_str: str, queue: mp.Queue) -> None:
    try:
        with Path(path_str).open("rb") as handle:
            with np.load(handle) as data:
                _ = data["dist_map_l"].shape
                _ = data["valid_l"].shape
        queue.put({"ok": True, "error": None})
    except Exception as exc:
        queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def check_npz_readable(npz_path: Path, timeout_sec: float) -> str | None:
    if timeout_sec <= 0:
        return None

    context = mp.get_context("spawn")
    queue = context.Queue(maxsize=1)
    process = context.Process(
        target=npz_readable_worker,
        args=(str(npz_path), queue),
    )
    process.start()
    process.join(timeout_sec)
    if process.is_alive():
        process.terminate()
        process.join()
        return f"TimeoutError: NPZ readability probe exceeded {timeout_sec:.1f}s"

    if queue.empty():
        return f"RuntimeError: NPZ readability probe exited with code {process.exitcode}"

    result = queue.get()
    return None if result["ok"] else result["error"]


def load_distance_arrays(
    npz_path: Path,
    read_timeout_sec: float,
) -> Tuple[np.ndarray | None, np.ndarray | None, str | None]:
    probe_error = check_npz_readable(npz_path, read_timeout_sec)
    if probe_error is not None:
        return None, None, probe_error

    try:
        with npz_path.open("rb") as handle:
            with np.load(handle) as data:
                dist_map_l = data["dist_map_l"].astype(np.float32)
                valid_l = data["valid_l"].astype(bool)
        return dist_map_l, valid_l, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def baseline_to_meters(config: Dict) -> float:
    if "baseline" in config:
        baseline = float(config["baseline"])
    else:
        baseline = float(np.linalg.norm(np.array(config["T"], dtype=np.float64)))
    return baseline / 1000.0 if baseline > 10.0 else baseline


def make_sensor_rig(
    baseline_m: float,
    spacing_m: float,
    sensor_y_m: float,
    opening_angle_deg: float,
    theta_deg: float,
) -> List[Dict]:
    mid_x = baseline_m / 2.0
    centers = [
        ("ultra1", [mid_x - spacing_m, sensor_y_m, 0.0]),
        ("ultra2", [mid_x, sensor_y_m, 0.0]),
        ("ultra3", [mid_x + spacing_m, sensor_y_m, 0.0]),
    ]
    return [
        {
            "sensor_id": name,
            "center_m": center,
            "axis_cam": [0.0, 0.0, 1.0],
            "opening_angle_deg": opening_angle_deg,
            "theta_half_angle_deg": theta_deg,
        }
        for name, center in centers
    ]


def image_grid(height: int, width: int) -> Tuple[np.ndarray, np.ndarray]:
    u = np.arange(width, dtype=np.float32)
    v = np.arange(height, dtype=np.float32)
    return np.meshgrid(u, v)


def reconstruct_points(
    dist_map: np.ndarray,
    valid: np.ndarray,
    k1: np.ndarray,
    depth_mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    height, width = dist_map.shape
    uu, vv = image_grid(height, width)
    fx, fy = float(k1[0, 0]), float(k1[1, 1])
    cx, cy = float(k1[0, 2]), float(k1[1, 2])
    x_norm = (uu - cx) / fx
    y_norm = (vv - cy) / fy

    usable = valid.astype(bool) & np.isfinite(dist_map) & (dist_map > 0)
    points = np.full((height, width, 3), np.nan, dtype=np.float32)
    if depth_mode == "euclidean":
        rays = np.stack([x_norm, y_norm, np.ones_like(x_norm)], axis=-1)
        ray_norm = np.linalg.norm(rays, axis=-1, keepdims=True)
        unit = rays / np.maximum(ray_norm, 1e-8)
        points[usable] = unit[usable] * dist_map[usable, None]
    else:
        points[usable, 0] = x_norm[usable] * dist_map[usable]
        points[usable, 1] = y_norm[usable] * dist_map[usable]
        points[usable, 2] = dist_map[usable]
    return points, usable


def cone_reading(
    points: np.ndarray,
    usable: np.ndarray,
    sensor: Dict,
    theta_rad: float,
    max_range_m: float,
    quantile: float,
    min_hit_count: int,
    rng: np.random.Generator,
    noise_base: float,
    noise_scale: float,
) -> Dict:
    center = np.array(sensor["center_m"], dtype=np.float32)
    flat_points = points.reshape(-1, 3)
    flat_usable = usable.reshape(-1)
    valid_points = flat_points[flat_usable]
    if valid_points.size == 0:
        return make_invalid_reading(
            sensor,
            0,
            0,
            "no_valid_gt_points",
            max_range_m,
            0,
        )

    vec = valid_points - center[None, :]
    ranges = np.linalg.norm(vec, axis=1)
    valid_range = np.isfinite(ranges) & (ranges > 1e-6) & (vec[:, 2] > 0)
    cos_angle = np.full(len(ranges), -1.0, dtype=np.float32)
    cos_angle[valid_range] = vec[valid_range, 2] / ranges[valid_range]
    in_cone = valid_range & (cos_angle >= math.cos(theta_rad))
    cone_pixel_count = int(in_cone.sum())
    cone_ranges = ranges[in_cone]
    in_max_range = in_cone & (ranges <= max_range_m)
    candidate_ranges = ranges[in_max_range]
    within_max_range_count = int(in_max_range.sum())

    if within_max_range_count < min_hit_count:
        failure_reason = (
            "no_return_within_max_range"
            if within_max_range_count == 0
            else "insufficient_hits_within_max_range"
        )
        return make_invalid_reading(
            sensor,
            within_max_range_count,
            cone_pixel_count,
            failure_reason,
            max_range_m,
            within_max_range_count,
        )

    d_hard_min = float(np.min(candidate_ranges))
    d_clean = float(np.quantile(candidate_ranges, quantile))
    sigma = float(noise_base + noise_scale * d_clean)
    d_noisy = float(max(0.0, d_clean + rng.normal(0.0, sigma)))
    return {
        "sensor_id": sensor["sensor_id"],
        "center_m": sensor["center_m"],
        "axis_cam": sensor["axis_cam"],
        "opening_angle_deg": sensor["opening_angle_deg"],
        "theta_half_angle_deg": sensor["theta_half_angle_deg"],
        "d_hard_min_m": d_hard_min,
        "d_clean_m": d_clean,
        "d_noisy_m": d_noisy,
        "noise_sigma_m": sigma,
        "max_range_m": max_range_m,
        "hit_count": within_max_range_count,
        "cone_pixel_count": cone_pixel_count,
        "within_max_range_count": within_max_range_count,
        "omega": 1.0,
        "valid": True,
        "failure_reason": None,
        "candidate_range_min_m": d_hard_min,
        "candidate_range_mean_m": float(np.mean(candidate_ranges)),
        "candidate_range_max_m": float(np.max(candidate_ranges)),
        "cone_range_min_m": float(np.min(cone_ranges)) if cone_ranges.size else None,
        "cone_range_mean_m": float(np.mean(cone_ranges)) if cone_ranges.size else None,
        "cone_range_max_m": float(np.max(cone_ranges)) if cone_ranges.size else None,
    }


def make_invalid_reading(
    sensor: Dict,
    hit_count: int,
    cone_pixel_count: int,
    failure_reason: str | None = None,
    max_range_m: float | None = None,
    within_max_range_count: int | None = None,
) -> Dict:
    return {
        "sensor_id": sensor["sensor_id"],
        "center_m": sensor["center_m"],
        "axis_cam": sensor["axis_cam"],
        "opening_angle_deg": sensor["opening_angle_deg"],
        "theta_half_angle_deg": sensor["theta_half_angle_deg"],
        "d_hard_min_m": None,
        "d_clean_m": None,
        "d_noisy_m": None,
        "noise_sigma_m": None,
        "max_range_m": max_range_m,
        "hit_count": int(hit_count),
        "cone_pixel_count": int(cone_pixel_count),
        "within_max_range_count": (
            int(within_max_range_count)
            if within_max_range_count is not None
            else int(hit_count)
        ),
        "omega": 0.0,
        "valid": False,
        "failure_reason": failure_reason,
        "candidate_range_min_m": None,
        "candidate_range_mean_m": None,
        "candidate_range_max_m": None,
        "cone_range_min_m": None,
        "cone_range_mean_m": None,
        "cone_range_max_m": None,
    }


def project_points(points_m: np.ndarray, k1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fx, fy = float(k1[0, 0]), float(k1[1, 1])
    cx, cy = float(k1[0, 2]), float(k1[1, 2])
    z = points_m[:, 2]
    valid = np.isfinite(points_m).all(axis=1) & (z > 1e-6)
    uv = np.full((len(points_m), 2), np.nan, dtype=np.float32)
    uv[valid, 0] = fx * points_m[valid, 0] / z[valid] + cx
    uv[valid, 1] = fy * points_m[valid, 1] / z[valid] + cy
    return uv, valid


def make_guide_points(
    center_m: np.ndarray,
    reading_m: float,
    theta_rad: float,
    azimuth_steps: int,
    range_steps: int,
    angle_steps: int,
) -> np.ndarray:
    phis = np.linspace(0.0, 2.0 * math.pi, max(8, azimuth_steps), endpoint=False)
    boundary_ranges = np.linspace(0.05, reading_m, max(2, range_steps))
    pieces = []
    for radius in boundary_ranges:
        ring = np.stack(
            [
                radius * math.sin(theta_rad) * np.cos(phis),
                radius * math.sin(theta_rad) * np.sin(phis),
                np.full_like(phis, radius * math.cos(theta_rad)),
            ],
            axis=1,
        )
        pieces.append(center_m[None, :] + ring)
    for angle in np.linspace(0.0, theta_rad, max(2, angle_steps)):
        cap = np.stack(
            [
                reading_m * math.sin(angle) * np.cos(phis),
                reading_m * math.sin(angle) * np.sin(phis),
                np.full_like(phis, reading_m * math.cos(angle)),
            ],
            axis=1,
        )
        pieces.append(center_m[None, :] + cap)
    return np.concatenate(pieces, axis=0).astype(np.float32)


def overlay_preview(
    left_path: Path,
    k1: np.ndarray,
    sensors: List[Dict],
    readings: List[Dict],
    theta_rad: float,
    out_path: Path,
    radius: int,
    azimuth_steps: int,
    range_steps: int,
    angle_steps: int,
) -> None:
    image = imread_unicode(left_path, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read preview image: {left_path}")
    height, width = image.shape[:2]
    overlay = image.copy()
    for sensor, reading in zip(sensors, readings):
        if not reading["valid"]:
            continue
        color_rgb = SENSOR_COLORS_RGB[sensor["sensor_id"]]
        color_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))
        guide = make_guide_points(
            np.array(sensor["center_m"], dtype=np.float32),
            float(reading["d_clean_m"]),
            theta_rad,
            azimuth_steps,
            range_steps,
            angle_steps,
        )
        uv, valid = project_points(guide, k1)
        inside = (
            valid
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < height)
        )
        for point_uv in uv[inside]:
            cv2.circle(
                overlay,
                (int(round(point_uv[0])), int(round(point_uv[1]))),
                max(1, radius),
                color_bgr,
                -1,
                cv2.LINE_AA,
            )

    legend = overlay.copy()
    cv2.rectangle(legend, (18, 60), (580, 178), (0, 0, 0), -1)
    overlay = cv2.addWeighted(legend, 0.45, overlay, 0.55, 0)
    cv2.putText(
        overlay,
        "Simulated ultrasonic first-return curved shells",
        (28, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    for idx, reading in enumerate(readings):
        color_rgb = SENSOR_COLORS_RGB[reading["sensor_id"]]
        color_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))
        y = 118 + idx * 25
        label = (
            f"{idx + 1}: {reading['d_clean_m']:.2f}m"
            if reading["valid"]
            else f"{idx + 1}: invalid"
        )
        cv2.rectangle(overlay, (28, y - 15), (50, y + 4), color_bgr, -1)
        cv2.putText(
            overlay,
            label,
            (62, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
    )
    imwrite_unicode(out_path, overlay)


def blend_rgb(base_rgb: np.ndarray, color_rgb: np.ndarray, alpha: float) -> np.ndarray:
    if base_rgb.size == 0:
        return base_rgb
    return np.clip(
        (1.0 - alpha) * base_rgb.astype(np.float32) + alpha * color_rgb.astype(np.float32),
        0.0,
        255.0,
    ).astype(np.uint8)


def points_in_sensor_masks(
    points_flat: np.ndarray,
    sensor_center: np.ndarray,
    theta_rad: float,
    max_range_m: float,
    shell_center_m: float | None,
    shell_delta_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    vec = points_flat - sensor_center[None, :]
    ranges = np.linalg.norm(vec, axis=1)
    valid_range = np.isfinite(ranges) & (ranges > 1e-6) & (vec[:, 2] > 0)
    cos_angle = np.full(len(ranges), -1.0, dtype=np.float32)
    cos_angle[valid_range] = vec[valid_range, 2] / ranges[valid_range]
    cone_mask = valid_range & (cos_angle >= math.cos(theta_rad))
    volume_mask = cone_mask & (ranges <= max_range_m)
    shell_mask = np.zeros_like(volume_mask)
    if shell_center_m is not None:
        shell_mask = cone_mask & (np.abs(ranges - shell_center_m) <= shell_delta_m)
    return cone_mask, volume_mask, shell_mask


def write_binary_ply(path: Path, points_xyz: np.ndarray, colors_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(points_xyz)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    vertex = np.empty(
        len(points_xyz),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertex["x"] = points_xyz[:, 0].astype(np.float32)
    vertex["y"] = points_xyz[:, 1].astype(np.float32)
    vertex["z"] = points_xyz[:, 2].astype(np.float32)
    vertex["red"] = colors_rgb[:, 0]
    vertex["green"] = colors_rgb[:, 1]
    vertex["blue"] = colors_rgb[:, 2]
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(vertex.tobytes())


def overlay_sensor_effects(
    left_path: Path,
    points: np.ndarray,
    usable: np.ndarray,
    k1: np.ndarray,
    sensors: List[Dict],
    readings: List[Dict],
    theta_rad: float,
    max_range_m: float,
    shell_delta_m: float,
    out_path: Path,
    radius: int,
    volume_alpha: float,
    shell_alpha: float,
) -> Dict:
    image = imread_unicode(left_path, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read overlay image: {left_path}")
    height, width = image.shape[:2]
    overlay = image.copy()
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    points_flat = points.reshape(-1, 3)
    usable_flat = usable.reshape(-1)
    valid_points = points_flat[usable_flat]
    stats = {}
    kernel = None
    if radius > 0:
        size = radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    for sensor, reading in zip(sensors, readings):
        center = np.array(sensor["center_m"], dtype=np.float32)
        _, volume_mask, shell_mask = points_in_sensor_masks(
            valid_points,
            center,
            theta_rad,
            max_range_m,
            reading["d_clean_m"],
            shell_delta_m,
        )
        uv, uv_valid = project_points(valid_points, k1)
        inside = (
            uv_valid
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < height)
        )
        volume_inside = inside & volume_mask
        shell_inside = inside & shell_mask
        volume_img = np.zeros((height, width), dtype=np.uint8)
        shell_img = np.zeros((height, width), dtype=np.uint8)
        if np.any(volume_inside):
            volume_uv = np.rint(uv[volume_inside]).astype(np.int32)
            volume_uv[:, 0] = np.clip(volume_uv[:, 0], 0, width - 1)
            volume_uv[:, 1] = np.clip(volume_uv[:, 1], 0, height - 1)
            volume_img[volume_uv[:, 1], volume_uv[:, 0]] = 255
        if np.any(shell_inside):
            shell_uv = np.rint(uv[shell_inside]).astype(np.int32)
            shell_uv[:, 0] = np.clip(shell_uv[:, 0], 0, width - 1)
            shell_uv[:, 1] = np.clip(shell_uv[:, 1], 0, height - 1)
            shell_img[shell_uv[:, 1], shell_uv[:, 0]] = 255
        if kernel is not None:
            volume_img = cv2.dilate(volume_img, kernel)
            shell_img = cv2.dilate(shell_img, kernel)
        color_rgb = SENSOR_COLORS_RGB[sensor["sensor_id"]]
        volume_pixels = volume_img > 0
        shell_pixels = shell_img > 0
        overlay_rgb[volume_pixels] = blend_rgb(
            overlay_rgb[volume_pixels],
            color_rgb,
            volume_alpha,
        )
        overlay_rgb[shell_pixels] = blend_rgb(
            overlay_rgb[shell_pixels],
            color_rgb,
            shell_alpha,
        )
        stats[sensor["sensor_id"]] = {
            "overlay_volume_pixel_count": int(volume_pixels.sum()),
            "overlay_shell_pixel_count": int(shell_pixels.sum()),
        }

    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
    imwrite_unicode(out_path, overlay_bgr)
    return {
        "overlay_path": str(out_path),
        "overlay_shape_hw": [height, width],
        "sensor_overlay_stats": stats,
    }


def write_pointcloud_effects(
    points: np.ndarray,
    usable: np.ndarray,
    sensors: List[Dict],
    readings: List[Dict],
    theta_rad: float,
    max_range_m: float,
    shell_delta_m: float,
    out_path: Path,
    volume_alpha: float,
    shell_alpha: float,
) -> Dict:
    flat_points = points.reshape(-1, 3)
    flat_usable = usable.reshape(-1)
    valid_points = flat_points[flat_usable].astype(np.float32)
    base_colors = np.full((len(valid_points), 3), 180, dtype=np.uint8)
    stats = {}
    for sensor, reading in zip(sensors, readings):
        center = np.array(sensor["center_m"], dtype=np.float32)
        _, volume_mask, shell_mask = points_in_sensor_masks(
            valid_points,
            center,
            theta_rad,
            max_range_m,
            reading["d_clean_m"],
            shell_delta_m,
        )
        color_rgb = SENSOR_COLORS_RGB[sensor["sensor_id"]]
        base_colors[volume_mask] = blend_rgb(
            base_colors[volume_mask],
            color_rgb,
            volume_alpha,
        )
        base_colors[shell_mask] = blend_rgb(
            base_colors[shell_mask],
            color_rgb,
            shell_alpha,
        )
        stats[sensor["sensor_id"]] = {
            "pointcloud_volume_count": int(volume_mask.sum()),
            "pointcloud_shell_count": int(shell_mask.sum()),
        }
    write_binary_ply(out_path, valid_points, base_colors)
    return {
        "pointcloud_path": str(out_path),
        "point_count": int(len(valid_points)),
        "sensor_pointcloud_stats": stats,
    }


def find_left_right_images(image_set_dir: Path) -> Tuple[Path | None, Path | None]:
    left = sorted(image_set_dir.glob("LFT_*resizedUndistort.png"))
    right = sorted(image_set_dir.glob("RGT_*resizedUndistort.png"))
    return (left[0] if left else None, right[0] if right else None)


def summarize(rows: List[Dict], sensors: List[Dict]) -> Dict:
    summary = {
        "sample_count": len(rows),
        "readable_sample_count": sum(1 for row in rows if row.get("status") == "ok"),
        "unreadable_sample_count": sum(
            1 for row in rows if row.get("status") == "distance_npz_unreadable"
        ),
        "unreadable_samples": [
            row["sample_id"]
            for row in rows
            if row.get("status") == "distance_npz_unreadable"
        ],
        "sensors": {},
    }
    for sensor in sensors:
        sid = sensor["sensor_id"]
        values = []
        omega = []
        hit_counts = []
        valid_count = 0
        for row in rows:
            reading = next(r for r in row["readings"] if r["sensor_id"] == sid)
            omega.append(float(reading["omega"]))
            hit_counts.append(int(reading["hit_count"]))
            if reading["valid"]:
                valid_count += 1
                values.append(float(reading["d_clean_m"]))
        arr = np.array(values, dtype=np.float32)
        summary["sensors"][sid] = {
            "valid_count": valid_count,
            "valid_ratio": valid_count / max(1, len(rows)),
            "d_clean_min_m": float(arr.min()) if arr.size else None,
            "d_clean_mean_m": float(arr.mean()) if arr.size else None,
            "d_clean_max_m": float(arr.max()) if arr.size else None,
            "omega_mean": float(np.mean(omega)) if omega else None,
            "hit_count_mean": float(np.mean(hit_counts)) if hit_counts else None,
            "hit_count_min": int(np.min(hit_counts)) if hit_counts else None,
            "hit_count_max": int(np.max(hit_counts)) if hit_counts else None,
        }
    return summary


def default_output_dirs(out_dir: Path) -> Tuple[Path, Path, Path]:
    return out_dir / "previews", out_dir / "overlays", out_dir / "pointclouds"


def main() -> None:
    args = parse_args()
    squid_root = Path(args.squid_root)
    if not squid_root.exists():
        raise FileNotFoundError(f"Missing SQUID root: {squid_root}")
    out_dir = Path(args.out_dir) if args.out_dir else squid_root / "ultrasonic_sim_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir, overlay_dir, pointcloud_dir = default_output_dirs(out_dir)

    config_path = squid_root / "camera_config_1280x720.json"
    config = read_json(config_path)
    k1 = np.array(config["K1"], dtype=np.float32)
    baseline_m = baseline_to_meters(config)
    theta_deg = (
        float(args.theta_deg)
        if args.theta_deg is not None
        else float(args.opening_angle_deg) / 2.0
    )
    opening_angle_deg = theta_deg * 2.0
    theta_rad = math.radians(theta_deg)
    sensors = make_sensor_rig(
        baseline_m,
        args.sensor_spacing,
        args.sensor_y,
        opening_angle_deg,
        theta_deg,
    )

    rig_config = {
        "coordinate_frame": "OpenCV left camera: x right, y down, z forward",
        "unit": "meter",
        "source_camera_config": str(config_path),
        "baseline_m": baseline_m,
        "K1": k1.tolist(),
        "depth_mode": args.depth_mode,
        "opening_angle_deg": opening_angle_deg,
        "theta_half_angle_deg": theta_deg,
        "sensor_spacing_m": args.sensor_spacing,
        "sensor_y_m": args.sensor_y,
        "quantile": args.quantile,
        "max_range_m": args.max_range_m,
        "shell_delta_m": args.shell_delta_m,
        "min_hit_count": args.min_hit_count,
        "read_timeout_sec": args.read_timeout_sec,
        "noise_model": {
            "formula": "d_noisy_m = d_clean_m + normal(0, noise_base + noise_scale * d_clean_m)",
            "noise_base_m": args.noise_base,
            "noise_scale": args.noise_scale,
            "seed": args.seed,
        },
        "confidence_model": "synthetic v1: omega=1.0 when valid else 0.0",
        "sensors": sensors,
    }
    write_json(out_dir / "rig_config.json", rig_config)

    rng = np.random.default_rng(args.seed)
    rows: List[Dict] = []
    preview_written_count = 0
    image_sets = sorted([p for p in squid_root.iterdir() if p.is_dir() and p.name.startswith("image_set_")])
    for idx, image_set_dir in enumerate(image_sets):
        sample_id = image_set_dir.name
        npz_path = image_set_dir / "distanceFromCamera.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing distance map: {npz_path}")
        left_path, right_path = find_left_right_images(image_set_dir)
        dist_map_l, valid_l, read_error = load_distance_arrays(
            npz_path,
            args.read_timeout_sec,
        )
        if read_error is None:
            assert dist_map_l is not None
            assert valid_l is not None
            points, usable = reconstruct_points(dist_map_l, valid_l, k1, args.depth_mode)
            readings = [
                cone_reading(
                    points,
                    usable,
                    sensor,
                    theta_rad,
                    args.max_range_m,
                    args.quantile,
                    args.min_hit_count,
                    rng,
                    args.noise_base,
                    args.noise_scale,
                )
                for sensor in sensors
            ]
            valid_pixel_count = int(usable.sum())
            distance_shape_hw = [int(dist_map_l.shape[0]), int(dist_map_l.shape[1])]
            status = "ok"
        else:
            readings = [
                make_invalid_reading(
                    sensor,
                    0,
                    0,
                    "distance_npz_unreadable",
                    args.max_range_m,
                    0,
                )
                for sensor in sensors
            ]
            valid_pixel_count = 0
            distance_shape_hw = None
            status = "distance_npz_unreadable"

        sample_json = out_dir / f"{sample_id}.json"
        preview_path = preview_dir / f"{sample_id}_ultrasonic_preview.png"
        overlay_path = overlay_dir / f"{sample_id}_ultrasonic_overlay.png"
        pointcloud_path = pointcloud_dir / f"{sample_id}_ultrasonic_pointcloud.ply"
        preview_output = None
        preview_error = None
        overlay_output = None
        overlay_error = None
        overlay_stats = None
        pointcloud_output = None
        pointcloud_error = None
        pointcloud_stats = None
        if preview_written_count < args.preview_count and left_path is not None and status == "ok":
            try:
                overlay_preview(
                    left_path,
                    k1,
                    sensors,
                    readings,
                    theta_rad,
                    preview_path,
                    args.preview_radius,
                    args.guide_azimuth_steps,
                    args.guide_range_steps,
                    args.guide_angle_steps,
                )
                preview_output = str(preview_path)
                preview_written_count += 1
            except Exception as exc:
                preview_error = f"{type(exc).__name__}: {exc}"

        if status == "ok" and left_path is not None and not args.skip_overlays:
            try:
                overlay_stats = overlay_sensor_effects(
                    left_path,
                    points,
                    usable,
                    k1,
                    sensors,
                    readings,
                    theta_rad,
                    args.max_range_m,
                    args.shell_delta_m,
                    overlay_path,
                    args.overlay_radius,
                    args.volume_alpha,
                    args.shell_alpha,
                )
                overlay_output = str(overlay_path)
            except Exception as exc:
                overlay_error = f"{type(exc).__name__}: {exc}"

        if status == "ok" and not args.skip_pointclouds:
            try:
                pointcloud_stats = write_pointcloud_effects(
                    points,
                    usable,
                    sensors,
                    readings,
                    theta_rad,
                    args.max_range_m,
                    args.shell_delta_m,
                    pointcloud_path,
                    args.pointcloud_volume_alpha,
                    args.pointcloud_shell_alpha,
                )
                pointcloud_output = str(pointcloud_path)
            except Exception as exc:
                pointcloud_error = f"{type(exc).__name__}: {exc}"

        sample_record = {
            "sample_id": sample_id,
            "left_image": str(left_path) if left_path else None,
            "right_image": str(right_path) if right_path else None,
            "distance_npz": str(npz_path),
            "camera_config": str(config_path),
            "depth_mode": args.depth_mode,
            "status": status,
            "read_error": read_error,
            "preview": preview_output,
            "preview_error": preview_error,
            "overlay_png": overlay_output,
            "overlay_error": overlay_error,
            "overlay_stats": overlay_stats,
            "pointcloud_ply": pointcloud_output,
            "pointcloud_error": pointcloud_error,
            "pointcloud_stats": pointcloud_stats,
            "valid_pixel_count": valid_pixel_count,
            "distance_shape_hw": distance_shape_hw,
            "readings": readings,
        }
        write_json(sample_json, sample_record)

        rows.append(
            {
                "sample_id": sample_id,
                "status": status,
                "read_error": read_error,
                "ultrasonic_json": str(sample_json),
                "preview": preview_output,
                "preview_error": preview_error,
                "overlay_png": overlay_output,
                "overlay_error": overlay_error,
                "pointcloud_ply": pointcloud_output,
                "pointcloud_error": pointcloud_error,
                "left_image": str(left_path) if left_path else None,
                "right_image": str(right_path) if right_path else None,
                "distance_npz": str(npz_path),
                "readings": readings,
            }
        )

    write_jsonl(out_dir / "manifest.jsonl", rows)
    summary = summarize(rows, sensors)
    summary.update(
        {
            "output_dir": str(out_dir),
            "rig_config": str(out_dir / "rig_config.json"),
            "manifest": str(out_dir / "manifest.jsonl"),
            "overlay_dir": str(overlay_dir),
            "pointcloud_dir": str(pointcloud_dir),
            "preview_dir": str(preview_dir),
            "overlay_count": sum(1 for row in rows if row.get("overlay_png")),
            "pointcloud_count": sum(1 for row in rows if row.get("pointcloud_ply")),
            "preview_count": sum(1 for row in rows if row.get("preview")),
        }
    )
    write_json(out_dir / "summary.json", summary)

    print("SQUID ultrasonic simulation complete.")
    print(f"Samples: {len(rows)}")
    print(
        f"Readable samples: {summary['readable_sample_count']}, "
        f"unreadable samples: {summary['unreadable_sample_count']}"
    )
    print(f"Output dir: {out_dir}")
    for sid, item in summary["sensors"].items():
        print(
            f"{sid}: valid={item['valid_count']}/{len(rows)}, "
            f"mean={item['d_clean_mean_m']}, hit_mean={item['hit_count_mean']:.1f}"
        )


if __name__ == "__main__":
    main()
