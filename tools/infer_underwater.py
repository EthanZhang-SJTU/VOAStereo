"""Predict metric depth from synchronized, already rectified stereo pairs.

Both views must share the rectified horizontal focal length and principal point.
Provide calibration at the exact input size in a JSON object, for example
{"width":1280,"height":720,"fx":800,"fy":800,"cx":639.5,"cy":359.5,"baseline_m":0.12}.
Focal lengths and principal points are in pixels, baseline is in metres.
There is no implicit image resizing, rectification, camera model or sonar range.

Images in the two directories are matched by filename stem. To process videos,
provide one synchronized video per view. Sonar uses the real video experiments'
ultrasonic_by_frame.json dictionary, keyed by SEQUENCE/NN (e.g. "06/03").
Numeric image stems and zero-based video frame indices are formatted with at
least two digits. Other image stems are used verbatim. --video-first-index can
align a video clip with its original frame indices. Each key maps to a list of
beams in the rectified LEFT camera coordinate system (X right, Y down, Z forward).
Each beam requires center_m and d_meas (or distance_m). Supply axis,
theta_half_deg, min_range_m, max_range_m and omega for the deployed sensor.
Omitted fields use the recorded video loader's defaults: axis [0,0,1], 6-degree
half angle, 0.02–3 m range and weight 1. Distances are in metres, angles in degrees.

Each output NPZ contains disparity_px, depth_m and validity_prob (float32).
Depth is axial Z. Geometrically invalid disparities/depths are NaN. The
threshold and far clip apply only to optional colored PLYs. PLY vertices
are in the individual frame's left camera coordinates, in metres.
"""

import argparse
import json
import math
import os
import sys
import tempfile
from contextlib import contextmanager
from itertools import chain
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
UW = ROOT / "checkpoints/uw_oceansim/uw_20260629_100021_Wa0.95_lb1.0_lf0.5_lc0.2_pvis_head_complement/uw_step_010000.pth"
PVIS = ROOT / "checkpoints/pvis_invalid_oceansim/pvis_best.pth"
VAS = ROOT / "checkpoints/vas_oceansim/compact_vas_v2/variants/VAS/vas_best.pth"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--left", type=Path, required=True, help="Rectified left image directory or video")
    p.add_argument("--right", type=Path, required=True, help="Rectified right image directory or video")
    p.add_argument("--calibration", type=Path, required=True, help="Rectified calibration JSON")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--sonar", type=Path, help="Frame-keyed ultrasonic_by_frame.json")
    source.add_argument("--without-sonar", action="store_true", help="Explicitly run the optical-only fallback")
    p.add_argument("--sequence", help="Sequence prefix in --sonar, e.g. 06")
    p.add_argument("--video-first-index", type=int, default=0, help="Sonar index corresponding to the first decoded video frame")
    p.add_argument("--output", type=Path, required=True, help="New or existing output directory")
    p.add_argument("--ply", action="store_true", help="Export surface point clouds alongside NPZ arrays")
    p.add_argument("--ply-validity", type=float, default=0.5, help="Minimum predicted validity for PLY export (default 0.5)")
    p.add_argument("--ply-max-depth-m", type=float, default=50.0, help="Maximum exported point depth in metres (default 50)")
    p.add_argument("--full-stereo", type=Path, default=UW, help="Underwater BCA-trained stereo checkpoint")
    p.add_argument("--pvis", type=Path, default=PVIS, help="Trained visual-semantic overlay")
    p.add_argument("--vas", type=Path, default=VAS, help="Trained compact VAS checkpoint")
    p.add_argument("--iters", type=int, default=22, help="Stereo refinement iterations per pass (default 22)")
    args = p.parse_args()
    if args.sonar and not args.sequence:
        p.error("--sonar requires --sequence")
    if args.video_first_index < 0 or args.iters <= 0:
        p.error("frame index must be nonnegative and iterations must be positive")
    if not 0 <= args.ply_validity <= 1 or not math.isfinite(args.ply_max_depth_m) or args.ply_max_depth_m <= 0:
        p.error("expected --ply-validity in [0,1] and a positive finite PLY depth limit")
    return args


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def calibration(path):
    data = read_json(path)
    width, height = data["width"], data["height"]
    if any(type(n) is not int or n <= 0 for n in (width, height)):
        raise ValueError("calibration width and height must be positive integers")
    fx, fy, cx, cy, baseline = (float(data[k]) for k in ("fx", "fy", "cx", "cy", "baseline_m"))
    if not np.isfinite([fx, fy, cx, cy, baseline]).all() or min(fx, fy, baseline) <= 0:
        raise ValueError("calibration needs finite intrinsics and positive focal lengths and baseline_m")
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    return (height, width), K, baseline


def image_index(directory):
    result = {}
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in result:
                raise ValueError(f"duplicate frame stem in {directory}: {path.stem}")
            result[path.stem] = path
    return result


def frames(left, right, first_index):
    if left.is_dir() and right.is_dir():
        if first_index:
            raise ValueError("--video-first-index applies to videos only")
        a, b = image_index(left), image_index(right)
        if a.keys() != b.keys():
            raise ValueError(f"unpaired image stems: {sorted(a.keys() ^ b.keys())[:10]}")
        for stem in sorted(a):
            # imdecode supports Unicode Windows paths with OpenCV builds using narrow APIs.
            pair = [cv2.imdecode(np.fromfile(mapping[stem], dtype=np.uint8), cv2.IMREAD_COLOR)
                    for mapping in (a, b)]
            if any(im is None for im in pair):
                raise ValueError(f"cannot decode stereo pair {stem}")
            yield stem, *pair
        return
    if not (left.is_file() and right.is_file()):
        raise ValueError("provide two image directories or two video files")
    a, b = cv2.VideoCapture(str(left)), cv2.VideoCapture(str(right))
    try:
        if not (a.isOpened() and b.isOpened()):
            raise ValueError("cannot open stereo video pair")
        rates = [c.get(cv2.CAP_PROP_FPS) for c in (a, b)]
        if min(rates) > 0 and not math.isclose(*rates, rel_tol=1e-4):
            raise ValueError(f"video frame rates differ: {rates}")
        index = first_index
        while True:
            ok_a, im_a = a.read()
            ok_b, im_b = b.read()
            if ok_a != ok_b:
                raise ValueError(f"video lengths differ, or a frame failed to decode, at index {index}")
            if not ok_a:
                return
            yield f"{index:06d}", im_a, im_b
            index += 1
    finally:
        a.release()
        b.release()


def sonar_beams(db, sequence, stem):
    suffix = f"{int(stem):02d}" if stem.isascii() and stem.isdigit() else stem
    key = f"{sequence}/{suffix}"
    records = db.get(key)
    if not isinstance(records, list):
        raise ValueError(f"missing beam list for {key}; check --sequence and frame indexing")
    cones = []
    for idx, rec in enumerate(records):
        try:
            if not isinstance(rec, dict):
                raise TypeError("beam must be an object")
            weight = float(rec.get("omega", 1))
            if rec.get("valid") is False or weight == 0:
                continue
            measured = rec.get("d_meas", rec.get("distance_m"))
            if measured is None:
                continue
            center = np.asarray(rec["center_m"], dtype=np.float32)
            axis = np.asarray(rec.get("axis", [0, 0, 1]), dtype=np.float32)
            distance = float(measured)
            angle = float(rec.get("theta_half_deg", 6))
            lo, hi = float(rec.get("min_range_m", 0.02)), float(rec.get("max_range_m", 3))
            if center.shape != (3,) or axis.shape != (3,) or not np.isfinite(np.r_[center, axis, distance, angle, lo, hi, weight]).all():
                raise ValueError("expected finite geometry and range")
            if np.linalg.norm(axis) <= 1e-8 or not 0 < angle <= 90 or not 0 <= lo < hi or not lo <= distance <= hi or distance <= 0 or weight < 0:
                raise ValueError("invalid beam axis, cone angle, range or confidence")
            cones.append(dict(center_m=center, axis=axis, d_meas=distance, theta_half_deg=angle,
                              min_range_m=lo, max_range_m=hi, omega=weight))
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"invalid beam {idx} in {key}: {exc}") from exc
    if not cones:
        raise ValueError(f"no usable sonar observation for {key}; supply synchronized data or use --without-sonar for an optical-only run")
    return [cones]


def load_predictor(args, K, baseline_m):
    for path in (args.full_stereo, args.pvis, args.vas):
        if not path.is_file():
            raise FileNotFoundError(path)
    sys.path.insert(0, str(ROOT))
    import torch
    from core.underwater_stereo import UnderwaterStereo
    from tools import train_vas

    if not torch.cuda.is_available():
        raise RuntimeError("model inference requires a CUDA-enabled PyTorch installation")
    config = train_vas.model_args(argparse.Namespace(
        encoder="vitl", max_disp=192, iters=args.iters, uw_mode=True,
        W_a=0.95, uw_tau=4.0, uw_huber_delta=0.1, uw_irls_iters=2,
    ))
    config.vgci_enabled = True
    model = UnderwaterStereo(config)
    train_vas.load_stereo_checkpoint(torch, model, args.full_stereo)
    overlay = train_vas.torch_load(torch, args.pvis)
    model.semantic_decoder.load_state_dict(overlay["semantic_decoder"], strict=True)
    if "feat_transfer" in overlay:
        model.feat_transfer.load_state_dict(overlay["feat_transfer"], strict=True)
    model.load_compact_vas_checkpoint(args.vas, variant="VAS", strict=True)
    model.cuda().eval()
    K_batch = torch.from_numpy(K).unsqueeze(0).cuda()
    baseline = torch.tensor([baseline_m], dtype=torch.float32, device="cuda")

    @torch.inference_mode()
    def predict(left, right, cones):
        images = [torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).float().cuda()
                  for im in (left, right)]
        padder, im1, im2, shifted_K = train_vas.pad_and_shift_K(*images, K_batch)
        result = model.infer_with_vgci(im1, im2, iters=args.iters, ultrasonic=cones, K_left=shifted_K,
                                       baseline_m=baseline, return_raw=False)
        return tuple(padder.unpad(result[k])[0, 0].detach().float().cpu().numpy()
                     for k in ("disp_vgci", "validity_prob"))

    return predict


def depth_arrays(disp, validity, shape, focal_baseline):
    disp = np.asarray(disp, dtype=np.float32)
    validity = np.asarray(validity, dtype=np.float32)
    if disp.shape != shape or validity.shape != shape:
        raise ValueError("disparity and validity shapes must match the original input images")
    if not np.isfinite(validity).all() or np.any((validity < 0) | (validity > 1)):
        raise ValueError("model validity map contains a nonfinite value or a value outside [0,1]")
    disp = np.where(np.isfinite(disp) & (disp > 0), disp, np.nan)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        depth = (focal_baseline / disp).astype(np.float32)
    depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return disp, depth, validity


def write_ply(stream, depth, validity, image, K, threshold, max_depth):
    v, u = np.nonzero(np.isfinite(depth) & (depth <= max_depth) & (validity >= threshold))
    z = depth[v, u]
    vertices = np.empty(len(z), dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    vertices["xyz"] = np.column_stack(((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z))
    vertices["rgb"] = image[v, u, ::-1]
    header = (f"ply\nformat binary_little_endian 1.0\ncomment rectified left camera; metres\nelement vertex {len(z)}\n"
              "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    stream.write(header.encode("ascii"))
    stream.write(vertices.tobytes())


@contextmanager
def atomic_output(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            yield f
            f.close()
            os.replace(temporary, path)
        finally:
            f.close()
            temporary.unlink(missing_ok=True)


def run(args, predictor_factory=load_predictor):
    shape, K, baseline = calibration(args.calibration)
    db = read_json(args.sonar) if args.sonar else None
    if args.sonar and not isinstance(db, dict):
        raise ValueError("sonar JSON must be a dictionary keyed by sequence/frame")
    if db is None:
        print("Running without sonar. Acoustic observations are unavailable.", file=sys.stderr)
    stream = frames(args.left, args.right, args.video_first_index)
    predict = None
    try:
        first = next(stream, None)
        if first is None:
            raise ValueError("input contains no decodable stereo pairs")
        args.output.mkdir(exist_ok=True, parents=True)
        for stem, left, right in chain((first,), stream):
            if left.shape[:2] != shape or right.shape[:2] != shape:
                raise ValueError(f"{stem}: rectified image sizes must match calibration {shape[::-1]}")
            npz = args.output / f"{stem}.npz"
            ply = args.output / f"{stem}.ply"
            if npz.exists() or (args.ply and ply.exists()):
                raise FileExistsError(f"{stem}: output already exists; choose another directory")
            cones = sonar_beams(db, args.sequence, stem) if db is not None else None
            if predict is None:
                predict = predictor_factory(args, K, baseline)
            disp, validity = predict(left, right, cones)
            disp, depth, validity = depth_arrays(disp, validity, shape, float(K[0, 0]) * baseline)
            with atomic_output(npz) as f:
                np.savez_compressed(f, disparity_px=disp, depth_m=depth, validity_prob=validity)
            if args.ply:
                with atomic_output(ply) as f:
                    write_ply(f, depth, validity, left, K, args.ply_validity, args.ply_max_depth_m)
            print(f"{stem}: {np.isfinite(depth).sum()} finite depths")
    finally:
        stream.close()


if __name__ == "__main__":
    run(arguments())
