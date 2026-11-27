from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


@dataclass
class AssetStats:
    source_image_set: str
    output_dir: str
    camera_side: str
    depth_key: str
    valid_key: str
    depth_is_camera_range: bool
    stride: int
    unit_scale: float
    vertex_count: int
    face_count: int
    sampled_valid_ratio: float
    min_depth_m: float
    max_depth_m: float
    max_depth_step_m: float
    max_depth_step_ratio: float
    coordinate_convention: str


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _sanitize_name(name: str) -> str:
    keep = []
    for ch in name:
        if ch.isalnum() or ch in ("-", "_"):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("_") or "scene"


def _find_one(directory: Path, patterns: Iterable[str], label: str) -> Path:
    matches_by_path: dict[Path, Path] = {}
    for pattern in patterns:
        for match in sorted(directory.glob(pattern)):
            matches_by_path[match.resolve()] = match
    matches = list(matches_by_path.values())
    if not matches:
        raise FileNotFoundError(f"Could not find {label} in {directory}")
    if len(matches) > 1:
        names = ", ".join(p.name for p in matches[:5])
        raise RuntimeError(f"Found multiple {label} files in {directory}: {names}")
    return matches[0]


def _resolve_camera_config(image_set_dir: Path, camera_config: Path | None) -> Path:
    if camera_config is not None:
        return camera_config
    candidate = image_set_dir.parent / "camera_config_1280x720.json"
    if candidate.exists():
        return candidate
    matches = sorted(image_set_dir.parent.glob("camera_config*.json"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Could not find camera_config_1280x720.json next to {image_set_dir}"
    )


def _iter_image_sets(input_path: Path) -> list[Path]:
    if input_path.name.startswith("image_set_") and input_path.is_dir():
        return [input_path]
    image_sets = sorted(p for p in input_path.glob("image_set_*") if p.is_dir())
    if image_sets:
        return image_sets
    raise FileNotFoundError(
        f"{input_path} is neither an image_set directory nor a scene directory "
        "containing image_set_* directories"
    )


def _site_name(camera_config: dict, scene_dir: Path) -> str:
    site = camera_config.get("site")
    if isinstance(site, str) and site.strip():
        return _sanitize_name(site.strip())
    name = scene_dir.name
    for suffix in ("resize", "resized"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    return _sanitize_name(name)


def _image_file(image_set_dir: Path, side: str) -> Path:
    if side == "left":
        return _find_one(
            image_set_dir,
            ("LFT_*resizedUndistort.png", "LFT_*.png", "*left*.png", "*Left*.png"),
            "left image",
        )
    return _find_one(
        image_set_dir,
        ("RGT_*resizedUndistort.png", "RGT_*.png", "*right*.png", "*Right*.png"),
        "right image",
    )


def _write_mtl(path: Path, texture_name: str) -> None:
    text = "\n".join(
        [
            "newmtl squid_texture",
            "Ka 1.000000 1.000000 1.000000",
            "Kd 1.000000 1.000000 1.000000",
            "Ks 0.000000 0.000000 0.000000",
            "d 1.000000",
            "illum 2",
            f"map_Kd {texture_name}",
            "",
        ]
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_obj(
    path: Path,
    mtl_name: str,
    vertices: np.ndarray,
    texcoords: np.ndarray,
    faces: np.ndarray,
) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"mtllib {mtl_name}\n")
        f.write("o squid_rgbd_mesh\n")
        f.write("usemtl squid_texture\n")
        for x, y, z in vertices:
            f.write(f"v {x:.7f} {y:.7f} {z:.7f}\n")
        for u, v in texcoords:
            f.write(f"vt {u:.7f} {v:.7f}\n")
        for a, b, c in faces:
            ai, bi, ci = int(a) + 1, int(b) + 1, int(c) + 1
            f.write(f"f {ai}/{ai} {bi}/{bi} {ci}/{ci}\n")


def _write_preview_ply(path: Path, vertices: np.ndarray, colors: np.ndarray, faces: np.ndarray) -> None:
    try:
        import open3d as o3d
    except ImportError:
        return

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices.astype(np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(path), mesh, write_ascii=False)


def _triangle_is_continuous(depths: np.ndarray, max_step_m: float, max_step_ratio: float) -> bool:
    local_min = float(np.min(depths))
    local_max = float(np.max(depths))
    local_mid = float(np.median(depths))
    allowed = max(max_step_m, max_step_ratio * max(local_mid, 1e-6))
    return (local_max - local_min) <= allowed


def build_asset(
    image_set_dir: Path,
    output_dir: Path,
    camera_config_path: Path | None = None,
    side: str = "left",
    stride: int = 4,
    unit_scale: float = 1.0,
    depth_is_camera_range: bool = True,
    min_depth_m: float = 0.05,
    max_depth_m: float | None = None,
    max_depth_step_m: float = 0.5,
    max_depth_step_ratio: float = 0.08,
    write_ply: bool = True,
) -> AssetStats:
    if stride < 1:
        raise ValueError("stride must be >= 1")

    camera_config_path = _resolve_camera_config(image_set_dir, camera_config_path)
    camera_config = _read_json(camera_config_path)
    camera_key = "left_camera" if side == "left" else "right_camera"
    depth_key = "dist_map_l" if side == "left" else "dist_map_r"
    valid_key = "valid_l" if side == "left" else "valid_r"

    camera = camera_config[camera_key]
    fx, fy = float(camera["fx"]), float(camera["fy"])
    cx, cy = float(camera["cx"]), float(camera["cy"])

    image_path = _image_file(image_set_dir, side)
    depth_path = _find_one(image_set_dir, ("distanceFromCamera.npz", "*.npz"), "depth npz")

    image = Image.open(image_path).convert("RGB")
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]

    with np.load(depth_path) as depth_file:
        depth = depth_file[depth_key].astype(np.float32) * float(unit_scale)
        valid = depth_file[valid_key].astype(bool)

    if depth.shape != (height, width):
        raise ValueError(
            f"Depth shape {depth.shape} does not match image shape {(height, width)} "
            f"for {image_set_dir}"
        )

    valid = valid & np.isfinite(depth) & (depth >= min_depth_m)
    if max_depth_m is not None:
        valid = valid & (depth <= max_depth_m)

    rows = np.arange(0, height, stride, dtype=np.int32)
    cols = np.arange(0, width, stride, dtype=np.int32)
    vv, uu = np.meshgrid(rows, cols, indexing="ij")

    sampled_depth = depth[vv, uu]
    sampled_valid = valid[vv, uu]
    xn = (uu.astype(np.float32) - cx) / fx
    yn = (vv.astype(np.float32) - cy) / fy

    if depth_is_camera_range:
        z_cam = sampled_depth / np.sqrt(xn * xn + yn * yn + 1.0)
    else:
        z_cam = sampled_depth

    x_cam = xn * z_cam
    y_cam = yn * z_cam

    # OpenCV camera coords (x right, y down, z forward) -> Isaac-friendly Z-up
    # asset coords (X forward, Y left, Z up).
    asset_x = z_cam
    asset_y = -x_cam
    asset_z = -y_cam

    grid_h, grid_w = sampled_depth.shape
    index_grid = np.full((grid_h, grid_w), -1, dtype=np.int64)
    valid_positions = np.argwhere(sampled_valid)
    index_grid[sampled_valid] = np.arange(valid_positions.shape[0], dtype=np.int64)

    vertices = np.empty((valid_positions.shape[0], 3), dtype=np.float32)
    texcoords = np.empty((valid_positions.shape[0], 2), dtype=np.float32)
    colors = np.empty((valid_positions.shape[0], 3), dtype=np.uint8)

    for vertex_index, (r, c) in enumerate(valid_positions):
        src_row = int(rows[r])
        src_col = int(cols[c])
        vertices[vertex_index] = [asset_x[r, c], asset_y[r, c], asset_z[r, c]]
        texcoords[vertex_index] = [
            src_col / max(width - 1, 1),
            1.0 - src_row / max(height - 1, 1),
        ]
        colors[vertex_index] = rgb[src_row, src_col]

    faces: list[tuple[int, int, int]] = []
    for r in range(grid_h - 1):
        for c in range(grid_w - 1):
            ids = (
                int(index_grid[r, c]),
                int(index_grid[r + 1, c]),
                int(index_grid[r + 1, c + 1]),
                int(index_grid[r, c + 1]),
            )
            depths = (
                float(z_cam[r, c]),
                float(z_cam[r + 1, c]),
                float(z_cam[r + 1, c + 1]),
                float(z_cam[r, c + 1]),
            )

            tri_a = (ids[0], ids[1], ids[2])
            if min(tri_a) >= 0:
                tri_depths = np.array([depths[0], depths[1], depths[2]], dtype=np.float32)
                if _triangle_is_continuous(
                    tri_depths, max_depth_step_m, max_depth_step_ratio
                ):
                    faces.append(tri_a)

            tri_b = (ids[0], ids[2], ids[3])
            if min(tri_b) >= 0:
                tri_depths = np.array([depths[0], depths[2], depths[3]], dtype=np.float32)
                if _triangle_is_continuous(
                    tri_depths, max_depth_step_m, max_depth_step_ratio
                ):
                    faces.append(tri_b)

    faces_array = np.asarray(faces, dtype=np.int32)

    output_dir.mkdir(parents=True, exist_ok=True)
    texture_path = output_dir / "texture.png"
    mtl_path = output_dir / "mesh.mtl"
    obj_path = output_dir / "mesh.obj"
    ply_path = output_dir / "preview_mesh.ply"

    image.save(texture_path)
    _write_mtl(mtl_path, texture_path.name)
    _write_obj(obj_path, mtl_path.name, vertices, texcoords, faces_array)
    if write_ply:
        _write_preview_ply(ply_path, vertices, colors, faces_array)

    shutil.copy2(camera_config_path, output_dir / camera_config_path.name)

    finite_depth = depth[np.isfinite(depth) & (depth > 0)]
    stats = AssetStats(
        source_image_set=str(image_set_dir),
        output_dir=str(output_dir),
        camera_side=side,
        depth_key=depth_key,
        valid_key=valid_key,
        depth_is_camera_range=depth_is_camera_range,
        stride=stride,
        unit_scale=unit_scale,
        vertex_count=int(vertices.shape[0]),
        face_count=int(faces_array.shape[0]),
        sampled_valid_ratio=float(sampled_valid.mean()),
        min_depth_m=float(finite_depth.min()) if finite_depth.size else math.nan,
        max_depth_m=float(finite_depth.max()) if finite_depth.size else math.nan,
        max_depth_step_m=max_depth_step_m,
        max_depth_step_ratio=max_depth_step_ratio,
        coordinate_convention="OpenCV camera coordinates converted to X-forward, Y-left, Z-up meters",
    )
    metadata = {
        "asset_stats": asdict(stats),
        "source_files": {
            "image": str(image_path),
            "depth_npz": str(depth_path),
            "camera_config": str(camera_config_path),
        },
        "outputs": {
            "obj": str(obj_path),
            "mtl": str(mtl_path),
            "texture": str(texture_path),
            "preview_ply": str(ply_path) if write_ply else None,
        },
        "notes": [
            "OBJ vertices are in meters if the NPZ depth maps are meters.",
            "The texture is the selected camera image; default is the left image.",
            "Depth discontinuities are removed by per-triangle depth-step filters.",
        ],
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert SQUID RGB-D stereo image_sets to OBJ/PLY assets for Isaac Sim import."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        type=Path,
        help="One or more image_set directories or scene directories containing image_set_*.",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Directory where scene/image_set asset folders will be written.",
    )
    parser.add_argument("--camera-config", type=Path, default=None)
    parser.add_argument("--side", choices=("left", "right"), default="left")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--unit-scale", type=float, default=1.0)
    parser.add_argument(
        "--depth-kind",
        choices=("camera-range", "z-depth"),
        default="camera-range",
        help="distanceFromCamera.npz is expected to be camera-range by default.",
    )
    parser.add_argument("--min-depth-m", type=float, default=0.05)
    parser.add_argument("--max-depth-m", type=float, default=None)
    parser.add_argument("--max-depth-step-m", type=float, default=0.5)
    parser.add_argument("--max-depth-step-ratio", type=float, default=0.08)
    parser.add_argument("--no-ply", action="store_true")
    args = parser.parse_args()

    all_stats: list[AssetStats] = []
    for input_path in args.input:
        image_sets = _iter_image_sets(input_path)
        for image_set_dir in image_sets:
            camera_config_path = _resolve_camera_config(image_set_dir, args.camera_config)
            camera_config = _read_json(camera_config_path)
            site = _site_name(camera_config, image_set_dir.parent)
            output_dir = args.output_root / site / image_set_dir.name
            stats = build_asset(
                image_set_dir=image_set_dir,
                output_dir=output_dir,
                camera_config_path=camera_config_path,
                side=args.side,
                stride=args.stride,
                unit_scale=args.unit_scale,
                depth_is_camera_range=args.depth_kind == "camera-range",
                min_depth_m=args.min_depth_m,
                max_depth_m=args.max_depth_m,
                max_depth_step_m=args.max_depth_step_m,
                max_depth_step_ratio=args.max_depth_step_ratio,
                write_ply=not args.no_ply,
            )
            all_stats.append(stats)
            print(
                f"[ok] {image_set_dir} -> {output_dir} "
                f"({stats.vertex_count} vertices, {stats.face_count} faces)"
            )

    summary_path = args.output_root / "conversion_summary.json"
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps([asdict(s) for s in all_stats], indent=2, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    print(f"[done] wrote {len(all_stats)} assets")
    print(f"[done] summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
