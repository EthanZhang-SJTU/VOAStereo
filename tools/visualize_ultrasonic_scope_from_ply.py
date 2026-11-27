"""Visualize three ultrasonic beam cones on an existing stereo point cloud.

This script is intentionally standalone: it does not import or modify UnderwaterStereo.
It reads the PLY exported by the project point-cloud exporter, colors points that fall inside
three ultrasonic beam cones, and projects the marked points back to the
rectified left-image plane for PNG overlays.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np
import yaml


DEFAULT_CAMERA_CONFIG = Path(__file__).resolve().parents[1] / "model_data/configs/camera_config_1.16.yaml"


PLY_TYPE_MAP = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}


SENSOR_RGB = {
    "ultra1_0.5m": np.array([255, 0, 0], dtype=np.float32),
    "ultra2_1.0m": np.array([0, 255, 0], dtype=np.float32),
    "ultra3_1.5m": np.array([0, 0, 255], dtype=np.float32),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Color a stereo point cloud with three ultrasonic cone scopes."
    )
    parser.add_argument("--ply", required=True, help="Input point cloud PLY.")
    parser.add_argument(
        "--camera-config",
        default=DEFAULT_CAMERA_CONFIG,
        help="OpenCV-style stereo calibration YAML.",
    )
    parser.add_argument(
        "--background",
        required=True,
        help="Rectified left image or a combined preview. Usually left image + disparity map.",
    )
    parser.add_argument(
        "--ranges",
        nargs=3,
        type=float,
        default=[0.5, 1.0, 1.5],
        metavar=("D1", "D2", "D3"),
        help="Ultrasonic first-return ranges in meters.",
    )
    parser.add_argument(
        "--opening-angle-deg",
        type=float,
        default=12.0,
        help="Full ultrasonic cone opening angle in degrees. Default is 12 deg.",
    )
    parser.add_argument(
        "--theta-deg",
        type=float,
        default=None,
        help="Optional half angle in degrees. Overrides --opening-angle-deg.",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=0.05,
        help="Shell thickness around each first-return range, in meters.",
    )
    parser.add_argument(
        "--sensor-spacing",
        type=float,
        default=0.20,
        help="Spacing between neighboring ultrasonic sensors, in meters.",
    )
    parser.add_argument(
        "--sensor-y",
        type=float,
        default=0.05,
        help="Sensor vertical offset in OpenCV camera coordinates, positive is down.",
    )
    parser.add_argument(
        "--frustum-alpha",
        type=float,
        default=0.25,
        help="PLY color blend strength for full cone frustum. Use 0 to disable.",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.42,
        help="PNG blend strength for full cone frustum masks.",
    )
    parser.add_argument(
        "--shell-alpha",
        type=float,
        default=0.86,
        help="PNG blend strength for first-return shell masks.",
    )
    parser.add_argument(
        "--mask-radius",
        type=int,
        default=2,
        help="Dilation radius for projected masks in pixels.",
    )
    parser.add_argument(
        "--no-guide-points",
        action="store_true",
        help="Do not append synthetic cone/shell guide points to the output PLY/PNG.",
    )
    parser.add_argument(
        "--guide-azimuth-steps",
        type=int,
        default=160,
        help="Number of azimuth samples for synthetic guide points.",
    )
    parser.add_argument(
        "--guide-range-steps",
        type=int,
        default=24,
        help="Number of range samples for synthetic cone-boundary guide points.",
    )
    parser.add_argument(
        "--guide-angle-steps",
        type=int,
        default=30,
        help="Number of polar-angle samples for the curved first-return shell surface.",
    )
    parser.add_argument(
        "--out-ply",
        default=None,
        help="Output colored PLY. Defaults next to input PLY.",
    )
    parser.add_argument(
        "--out-left-png",
        default=None,
        help="Output overlay on the left rectified image.",
    )
    parser.add_argument(
        "--out-disp-png",
        default=None,
        help="Output overlay on the disparity half of *_img.png.",
    )
    parser.add_argument(
        "--out-stats",
        default=None,
        help="Output JSON stats file. Defaults next to output PLY.",
    )
    return parser.parse_args()


def cv_matrix(node: Dict) -> np.ndarray:
    return np.array(node["data"], dtype=np.float64).reshape(
        int(node["rows"]), int(node["cols"])
    )


def load_rectified_camera(config_path: Path) -> Dict[str, np.ndarray]:
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    camera_matrix_left = cv_matrix(data["camera_matrix_left"])
    camera_matrix_right = cv_matrix(data["camera_matrix_right"])
    dist_coeff_left = cv_matrix(data["dist_coeff_left"]).reshape(1, -1)
    dist_coeff_right = cv_matrix(data["dist_coeff_right"]).reshape(1, -1)
    rotation = cv_matrix(data["R"])
    translation = cv_matrix(data["T"]).reshape(3, 1)
    image_size = tuple(int(v) for v in np.array(data["imgsize"]["data"]).reshape(-1))

    r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
        camera_matrix_left,
        dist_coeff_left,
        camera_matrix_right,
        dist_coeff_right,
        image_size,
        rotation,
        translation,
    )
    baseline_m = float(np.linalg.norm(translation) / 1000.0)
    return {
        "K_left": camera_matrix_left,
        "P1": p1,
        "P2": p2,
        "Q": q,
        "R1": r1,
        "R2": r2,
        "T": translation,
        "baseline_m": baseline_m,
        "image_size": image_size,
    }


def default_output_paths(ply_path: Path, background_path: Path) -> Tuple[Path, Path, Path, Path]:
    ply_stem = ply_path.stem.replace("_pointcloud", "")
    img_stem = background_path.stem.replace("_img", "")
    out_ply = ply_path.with_name(f"{ply_stem}_ultrasonic_scope.ply")
    out_left = background_path.with_name(f"{img_stem}_ultrasonic_scope_on_left.png")
    out_disp = background_path.with_name(f"{img_stem}_ultrasonic_scope_on_disp.png")
    out_stats = out_ply.with_suffix(".json")
    return out_ply, out_left, out_disp, out_stats


def read_ply(path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    with path.open("rb") as handle:
        header_lines: List[str] = []
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"PLY header ended unexpectedly: {path}")
            decoded = line.decode("ascii", errors="replace").strip()
            header_lines.append(decoded)
            if decoded == "end_header":
                break

        fmt = None
        vertex_count = None
        properties: List[Tuple[str, str]] = []
        in_vertex = False
        for line in header_lines:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[:2] == ["element", "vertex"]:
                vertex_count = int(parts[2])
                in_vertex = True
            elif parts[0] == "element" and parts[1] != "vertex":
                in_vertex = False
            elif in_vertex and parts[0] == "property" and len(parts) >= 3:
                if parts[1] == "list":
                    raise ValueError("List properties are not supported for vertex PLY.")
                properties.append((parts[2], parts[1]))

        if fmt is None or vertex_count is None:
            raise ValueError(f"Missing PLY format or vertex count: {path}")

        prop_names = [name for name, _ in properties]
        required = {"x", "y", "z"}
        if not required.issubset(set(prop_names)):
            raise ValueError(f"PLY is missing xyz properties: {path}")

        if fmt == "binary_little_endian":
            dtype = np.dtype([(name, PLY_TYPE_MAP[kind]) for name, kind in properties])
            data = np.fromfile(handle, dtype=dtype, count=vertex_count)
            points = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
            if {"red", "green", "blue"}.issubset(set(prop_names)):
                colors = np.stack([data["red"], data["green"], data["blue"]], axis=1).astype(
                    np.uint8
                )
            else:
                colors = np.full((vertex_count, 3), 180, dtype=np.uint8)
        elif fmt == "ascii":
            table = np.loadtxt(handle, dtype=np.float64, max_rows=vertex_count)
            if table.ndim == 1:
                table = table[None, :]
            col = {name: idx for idx, name in enumerate(prop_names)}
            points = table[:, [col["x"], col["y"], col["z"]]].astype(np.float64)
            if {"red", "green", "blue"}.issubset(set(prop_names)):
                colors = np.clip(
                    table[:, [col["red"], col["green"], col["blue"]]], 0, 255
                ).astype(np.uint8)
            else:
                colors = np.full((len(points), 3), 180, dtype=np.uint8)
        else:
            raise ValueError(f"Unsupported PLY format: {fmt}")

    meta = {
        "format": fmt,
        "vertex_count": int(vertex_count),
        "properties": properties,
        "header": header_lines,
    }
    return points, colors, meta


def write_binary_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite].astype(np.float64)
    colors = np.clip(colors[finite], 0, 255).astype(np.uint8)

    dtype = np.dtype(
        [
            ("x", "<f8"),
            ("y", "<f8"),
            ("z", "<f8"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    data = np.empty(len(points), dtype=dtype)
    data["x"] = points[:, 0]
    data["y"] = points[:, 1]
    data["z"] = points[:, 2]
    data["red"] = colors[:, 0]
    data["green"] = colors[:, 1]
    data["blue"] = colors[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment Created by visualize_ultrasonic_scope_from_ply.py\n"
        f"element vertex {len(points)}\n"
        "property double x\n"
        "property double y\n"
        "property double z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        data.tofile(handle)


def imread_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image from paths containing non-ASCII characters on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    """Write an image to paths containing non-ASCII characters on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"Could not encode image for: {path}")
    encoded.tofile(str(path))


def auto_points_to_meters(points: np.ndarray) -> Tuple[np.ndarray, float, Dict[str, float]]:
    z = points[:, 2]
    finite_z = z[np.isfinite(z)]
    median_abs_z = float(np.median(np.abs(finite_z))) if finite_z.size else float("nan")
    scale = 0.001 if median_abs_z > 20.0 else 1.0
    converted = points * scale
    stats = {
        "median_abs_z_before_unit_check": median_abs_z,
        "unit_scale_applied_to_points": scale,
    }
    return converted, scale, stats


def sensor_centers(baseline_m: float, spacing_m: float, sensor_y_m: float) -> List[Tuple[str, np.ndarray]]:
    mid_x = baseline_m / 2.0
    return [
        ("ultra1_0.5m", np.array([mid_x - spacing_m, sensor_y_m, 0.0], dtype=np.float64)),
        ("ultra2_1.0m", np.array([mid_x, sensor_y_m, 0.0], dtype=np.float64)),
        ("ultra3_1.5m", np.array([mid_x + spacing_m, sensor_y_m, 0.0], dtype=np.float64)),
    ]


def project_points(points_m: np.ndarray, p1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fx = float(p1[0, 0])
    fy = float(p1[1, 1])
    cx = float(p1[0, 2])
    cy = float(p1[1, 2])
    z = points_m[:, 2]
    valid = np.isfinite(points_m).all(axis=1) & (z > 1e-6)
    uv = np.empty((len(points_m), 2), dtype=np.float64)
    uv[:] = np.nan
    uv[valid, 0] = fx * points_m[valid, 0] / z[valid] + cx
    uv[valid, 1] = fy * points_m[valid, 1] / z[valid] + cy
    return uv, valid


def make_guide_points_for_sensor(
    center_m: np.ndarray,
    reading_m: float,
    theta_rad: float,
    color_rgb: np.ndarray,
    azimuth_steps: int,
    range_steps: int,
    angle_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create synthetic colored points showing the cone boundary and curved range shell.

    The reading shell is not a flat disk. It is a spherical cap:
    ||X - sensor_center|| = reading_m, angle(X - sensor_center, +z) <= theta.
    """
    phis = np.linspace(0.0, 2.0 * math.pi, max(8, azimuth_steps), endpoint=False)
    boundary_ranges = np.linspace(0.05, reading_m, max(2, range_steps))
    boundary_points = []
    for r in boundary_ranges:
        sin_t = math.sin(theta_rad)
        cos_t = math.cos(theta_rad)
        ring = np.stack(
            [
                r * sin_t * np.cos(phis),
                r * sin_t * np.sin(phis),
                np.full_like(phis, r * cos_t),
            ],
            axis=1,
        )
        boundary_points.append(center_m[None, :] + ring)

    # Dense spherical cap at the measured first-return range d_i. This is the
    # physical d_i surface; the cone-boundary rings above only show beam extent.
    shell_angles = np.linspace(0.0, theta_rad, max(2, angle_steps))
    shell_points = []
    for angle in shell_angles:
        sin_a = math.sin(angle)
        cos_a = math.cos(angle)
        ring = np.stack(
            [
                reading_m * sin_a * np.cos(phis),
                reading_m * sin_a * np.sin(phis),
                np.full_like(phis, reading_m * cos_a),
            ],
            axis=1,
        )
        shell_points.append(center_m[None, :] + ring)

    centerline = np.stack(
        [
            np.full_like(boundary_ranges, center_m[0]),
            np.full_like(boundary_ranges, center_m[1]),
            center_m[2] + boundary_ranges,
        ],
        axis=1,
    )
    points = np.concatenate(boundary_points + shell_points + [centerline], axis=0)
    colors = np.repeat(color_rgb[None, :], len(points), axis=0)
    return points.astype(np.float64), np.clip(colors, 0, 255).astype(np.uint8)


def make_all_guide_points(
    sensors: List[Tuple[str, np.ndarray]],
    readings: List[float],
    theta_rad: float,
    azimuth_steps: int,
    range_steps: int,
    angle_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    guide_points = []
    guide_colors = []
    for (name, center), reading_m in zip(sensors, readings):
        points, colors = make_guide_points_for_sensor(
            center,
            reading_m,
            theta_rad,
            SENSOR_RGB[name],
            azimuth_steps,
            range_steps,
            angle_steps,
        )
        guide_points.append(points)
        guide_colors.append(colors)
    if not guide_points:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.uint8)
    return np.concatenate(guide_points, axis=0), np.concatenate(guide_colors, axis=0)


def cone_masks(
    points_m: np.ndarray,
    center_m: np.ndarray,
    reading_m: float,
    theta_rad: float,
    delta_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    vec = points_m - center_m[None, :]
    ranges = np.linalg.norm(vec, axis=1)
    valid = np.isfinite(ranges) & (ranges > 1e-6) & (vec[:, 2] > 0.0)
    cos_angle = np.full(len(points_m), -1.0, dtype=np.float64)
    cos_angle[valid] = vec[valid, 2] / ranges[valid]
    in_cone = valid & (cos_angle >= math.cos(theta_rad))
    in_frustum = in_cone & (ranges <= reading_m)
    in_shell = in_cone & (np.abs(ranges - reading_m) <= delta_m)
    return in_cone, in_frustum, in_shell


def blend_colors(
    base_rgb: np.ndarray,
    points_m: np.ndarray,
    sensors: List[Tuple[str, np.ndarray]],
    readings: Iterable[float],
    theta_rad: float,
    delta_m: float,
    frustum_alpha: float,
) -> Tuple[np.ndarray, Dict[str, Dict[str, object]], np.ndarray, np.ndarray]:
    out = base_rgb.astype(np.float32).copy()
    shell_any = np.zeros(len(points_m), dtype=bool)
    frustum_any = np.zeros(len(points_m), dtype=bool)
    shell_rgb_accum = np.zeros_like(out)
    shell_hit_count = np.zeros((len(points_m), 1), dtype=np.float32)
    stats: Dict[str, Dict[str, object]] = {}

    for (name, center), reading_m in zip(sensors, readings):
        color = SENSOR_RGB[name]
        in_cone, in_frustum, in_shell = cone_masks(
            points_m, center, reading_m, theta_rad, delta_m
        )
        ranges = np.linalg.norm(points_m - center[None, :], axis=1)
        if frustum_alpha > 0:
            out[in_frustum] = (1.0 - frustum_alpha) * out[in_frustum] + frustum_alpha * color

        shell_rgb_accum[in_shell] += color
        shell_hit_count[in_shell] += 1.0
        shell_any |= in_shell
        frustum_any |= in_frustum

        projected_placeholder = 0
        cone_ranges = ranges[in_cone]
        shell_ranges = ranges[in_shell]
        stats[name] = {
            "center_m": center.tolist(),
            "reading_m": float(reading_m),
            "cone_count": int(in_cone.sum()),
            "frustum_count": int(in_frustum.sum()),
            "shell_count": int(in_shell.sum()),
            "projected_shell_count": projected_placeholder,
            "cone_range_min_m": float(np.min(cone_ranges)) if cone_ranges.size else None,
            "cone_range_mean_m": float(np.mean(cone_ranges)) if cone_ranges.size else None,
            "cone_range_max_m": float(np.max(cone_ranges)) if cone_ranges.size else None,
            "shell_range_min_m": float(np.min(shell_ranges)) if shell_ranges.size else None,
            "shell_range_mean_m": float(np.mean(shell_ranges)) if shell_ranges.size else None,
            "shell_range_max_m": float(np.max(shell_ranges)) if shell_ranges.size else None,
        }

    shell_multi = shell_hit_count[:, 0] > 0
    out[shell_multi] = shell_rgb_accum[shell_multi] / shell_hit_count[shell_multi]
    return np.clip(out, 0, 255).astype(np.uint8), stats, frustum_any, shell_any


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def apply_overlay(base_bgr: np.ndarray, mask: np.ndarray, color_bgr: Tuple[int, int, int], alpha: float) -> np.ndarray:
    if not np.any(mask):
        return base_bgr
    overlay = base_bgr.copy()
    overlay[mask] = color_bgr
    return np.where(mask[:, :, None], (1.0 - alpha) * base_bgr + alpha * overlay, base_bgr).astype(
        np.uint8
    )


def draw_legend(
    image_bgr: np.ndarray,
    sensors: List[Tuple[str, np.ndarray]],
    readings: List[float],
    opening_angle_deg: float,
) -> None:
    x0, y0 = 18, 92
    box_w = 560
    box_h = 118
    y1 = max(0, y0 - 28)
    x1 = min(image_bgr.shape[1], x0 + box_w)
    y2 = min(image_bgr.shape[0], y1 + box_h)
    roi = image_bgr[y1:y2, x0:x1]
    if roi.size:
        image_bgr[y1:y2, x0:x1] = (0.55 * roi).astype(np.uint8)
    cv2.putText(
        image_bgr,
        f"Ultrasonic cone opening={opening_angle_deg:.1f} deg; d_i shell is curved cap",
        (x0, y0),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    for idx, ((name, _), reading) in enumerate(zip(sensors, readings)):
        rgb = SENSOR_RGB[name].astype(np.uint8)
        bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
        y = y0 + 30 + idx * 28
        cv2.rectangle(image_bgr, (x0, y - 16), (x0 + 22, y + 5), bgr, -1)
        cv2.putText(
            image_bgr,
            f"{idx + 1}: {reading:.2f}m",
            (x0 + 32, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def make_sensor_masks_for_image(
    points_m: np.ndarray,
    p1: np.ndarray,
    image_size: Tuple[int, int],
    sensors: List[Tuple[str, np.ndarray]],
    readings: List[float],
    theta_rad: float,
    delta_m: float,
    radius: int,
    stats: Dict[str, Dict[str, object]],
) -> Dict[str, Dict[str, np.ndarray]]:
    width, height = image_size
    uv, valid_z = project_points(points_m, p1)
    inside = (
        valid_z
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height)
    )
    u = np.zeros(len(points_m), dtype=np.int64)
    v = np.zeros(len(points_m), dtype=np.int64)
    u[inside] = np.round(uv[inside, 0]).astype(np.int64)
    v[inside] = np.round(uv[inside, 1]).astype(np.int64)

    masks: Dict[str, Dict[str, np.ndarray]] = {}
    for (name, center), reading_m in zip(sensors, readings):
        _, in_frustum, in_shell = cone_masks(points_m, center, reading_m, theta_rad, delta_m)
        frustum_pixels = np.zeros((height, width), dtype=bool)
        shell_pixels = np.zeros((height, width), dtype=bool)
        frustum_idx = inside & in_frustum
        shell_idx = inside & in_shell
        frustum_pixels[v[frustum_idx], u[frustum_idx]] = True
        shell_pixels[v[shell_idx], u[shell_idx]] = True
        frustum_pixels = dilate_mask(frustum_pixels, radius)
        shell_pixels = dilate_mask(shell_pixels, max(radius + 1, 1))
        masks[name] = {"frustum": frustum_pixels, "shell": shell_pixels}
        stats[name]["projected_frustum_count"] = int(frustum_idx.sum())
        stats[name]["projected_shell_count"] = int(shell_idx.sum())
    return masks


def overlay_guide_points(
    base_bgr: np.ndarray,
    guide_points_m: np.ndarray,
    guide_colors_rgb: np.ndarray,
    p1: np.ndarray,
    image_size: Tuple[int, int],
    radius: int,
) -> np.ndarray:
    if len(guide_points_m) == 0:
        return base_bgr
    width, height = image_size
    uv, valid_z = project_points(guide_points_m, p1)
    inside = (
        valid_z
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height)
    )
    output = base_bgr.copy()
    for point_uv, rgb in zip(uv[inside], guide_colors_rgb[inside]):
        bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
        cv2.circle(
            output,
            (int(round(point_uv[0])), int(round(point_uv[1]))),
            max(1, radius),
            bgr,
            -1,
            cv2.LINE_AA,
        )
    return output


def overlay_sensor_masks(
    base_bgr: np.ndarray,
    masks: Dict[str, Dict[str, np.ndarray]],
    overlay_alpha: float,
    shell_alpha: float,
) -> np.ndarray:
    output = base_bgr.copy()
    for name, sensor_masks in masks.items():
        rgb = SENSOR_RGB[name].astype(np.uint8)
        bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
        output = apply_overlay(output, sensor_masks["frustum"], bgr, overlay_alpha)
    for name, sensor_masks in masks.items():
        rgb = SENSOR_RGB[name].astype(np.uint8)
        bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
        output = apply_overlay(output, sensor_masks["shell"], bgr, shell_alpha)
    return output


def main() -> None:
    args = parse_args()
    ply_path = Path(args.ply)
    camera_config_path = Path(args.camera_config)
    background_path = Path(args.background)

    if not ply_path.exists():
        raise FileNotFoundError(f"Missing PLY: {ply_path}")
    if not camera_config_path.exists():
        raise FileNotFoundError(f"Missing camera config: {camera_config_path}")
    if not background_path.exists():
        raise FileNotFoundError(f"Missing background image: {background_path}")

    default_out_ply, default_out_left, default_out_disp, default_out_stats = default_output_paths(
        ply_path, background_path
    )
    out_ply = Path(args.out_ply) if args.out_ply else default_out_ply
    out_left_png = Path(args.out_left_png) if args.out_left_png else default_out_left
    out_disp_png = Path(args.out_disp_png) if args.out_disp_png else default_out_disp
    out_stats = Path(args.out_stats) if args.out_stats else default_out_stats

    camera = load_rectified_camera(camera_config_path)
    points_raw, colors_rgb, ply_meta = read_ply(ply_path)
    points_m, unit_scale, unit_stats = auto_points_to_meters(points_raw)

    sensors = sensor_centers(
        camera["baseline_m"], args.sensor_spacing, args.sensor_y
    )
    readings = [float(v) for v in args.ranges]
    theta_deg = float(args.theta_deg) if args.theta_deg is not None else float(args.opening_angle_deg) / 2.0
    opening_angle_deg = theta_deg * 2.0
    theta_rad = math.radians(theta_deg)

    colored_rgb, sensor_stats, frustum_any, shell_any = blend_colors(
        colors_rgb,
        points_m,
        sensors,
        readings,
        theta_rad,
        args.delta,
        args.frustum_alpha,
    )

    if args.no_guide_points:
        guide_points_m = np.empty((0, 3), dtype=np.float64)
        guide_colors_rgb = np.empty((0, 3), dtype=np.uint8)
    else:
        guide_points_m, guide_colors_rgb = make_all_guide_points(
            sensors,
            readings,
            theta_rad,
            args.guide_azimuth_steps,
            args.guide_range_steps,
            args.guide_angle_steps,
        )

    if len(guide_points_m):
        guide_points_raw_units = guide_points_m / unit_scale
        output_points = np.concatenate([points_raw, guide_points_raw_units], axis=0)
        output_colors = np.concatenate([colored_rgb, guide_colors_rgb], axis=0)
    else:
        output_points = points_raw
        output_colors = colored_rgb
    write_binary_ply(out_ply, output_points, output_colors)

    background_bgr = imread_unicode(background_path, cv2.IMREAD_COLOR)
    if background_bgr is None:
        raise RuntimeError(f"Could not read background image: {background_path}")

    width, height = camera["image_size"]
    sensor_masks = make_sensor_masks_for_image(
        points_m,
        camera["P1"],
        camera["image_size"],
        sensors,
        readings,
        theta_rad,
        args.delta,
        args.mask_radius,
        sensor_stats,
    )

    left_base = background_bgr[:height, :width].copy()
    left_overlay = overlay_sensor_masks(
        left_base, sensor_masks, args.overlay_alpha, args.shell_alpha
    )
    left_overlay = overlay_guide_points(
        left_overlay,
        guide_points_m,
        guide_colors_rgb,
        camera["P1"],
        camera["image_size"],
        max(1, args.mask_radius),
    )
    draw_legend(left_overlay, sensors, readings, opening_angle_deg)
    imwrite_unicode(out_left_png, left_overlay)

    disp_overlay = background_bgr.copy()
    if background_bgr.shape[1] >= 2 * width and background_bgr.shape[0] >= height:
        disp_region = background_bgr[:height, width : width + width].copy()
        disp_region = overlay_sensor_masks(
            disp_region, sensor_masks, args.overlay_alpha, args.shell_alpha
        )
        disp_region = overlay_guide_points(
            disp_region,
            guide_points_m,
            guide_colors_rgb,
            camera["P1"],
            camera["image_size"],
            max(1, args.mask_radius),
        )
        draw_legend(disp_region, sensors, readings, opening_angle_deg)
        disp_overlay[:height, width : width + width] = disp_region
    else:
        disp_overlay = overlay_sensor_masks(
            disp_overlay[:height, :width].copy(),
            sensor_masks,
            args.overlay_alpha,
            args.shell_alpha,
        )
        disp_overlay = overlay_guide_points(
            disp_overlay,
            guide_points_m,
            guide_colors_rgb,
            camera["P1"],
            camera["image_size"],
            max(1, args.mask_radius),
        )
        draw_legend(disp_overlay, sensors, readings, opening_angle_deg)
    imwrite_unicode(out_disp_png, disp_overlay)

    stats = {
        "input_ply": str(ply_path),
        "input_background": str(background_path),
        "camera_config": str(camera_config_path),
        "output_ply": str(out_ply),
        "output_left_png": str(out_left_png),
        "output_disp_png": str(out_disp_png),
        "ply_vertex_count": int(ply_meta["vertex_count"]),
        "guide_point_count": int(len(guide_points_m)),
        "output_vertex_count": int(len(output_points)),
        "points_marked_in_any_frustum": int(frustum_any.sum()),
        "points_marked_in_any_shell": int(shell_any.sum()),
        "baseline_m": float(camera["baseline_m"]),
        "image_size": [int(width), int(height)],
        "opening_angle_deg": float(opening_angle_deg),
        "theta_half_angle_deg": float(theta_deg),
        "delta_m": float(args.delta),
        "frustum_alpha": float(args.frustum_alpha),
        "sensor_spacing_m": float(args.sensor_spacing),
        "sensor_y_m": float(args.sensor_y),
        "unit_check": unit_stats,
        "sensors": sensor_stats,
    }
    out_stats.parent.mkdir(parents=True, exist_ok=True)
    with out_stats.open("w", encoding="utf-8-sig") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)

    print("Ultrasonic scope visualization complete.")
    print(f"Input points: {len(points_raw)}")
    print(f"Point unit scale applied for geometry: {unit_scale}")
    print(f"Baseline: {camera['baseline_m']:.6f} m")
    print(f"Output PLY: {out_ply}")
    print(f"Output left overlay: {out_left_png}")
    print(f"Output disparity overlay: {out_disp_png}")
    print(f"Output stats: {out_stats}")
    for name, item in sensor_stats.items():
        print(
            f"{name}: cone={item['cone_count']}, frustum={item['frustum_count']}, "
            f"shell={item['shell_count']}, projected_shell={item['projected_shell_count']}"
        )


if __name__ == "__main__":
    main()
