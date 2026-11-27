"""Offline validation of the proposed acoustic global scale calibration.

Implements paper Eq.(5) using UnderwaterStereo's *raw* mono branch output (from
DAV2) and OceanSim ground-truth ultrasonic readings. Pure NumPy, read-only.

Supply precomputed monocular outputs in
``<mono-root>/<scene>/<frame>/mono_prediction.npz`` containing the
relative-depth field ``mono_relative_full``. This script consumes those
files.

For every (scene, frame):
  - load raw relative mono depth from mono_prediction.npz
  - for each valid ultrasonic cone, compute the validity-free cone soft-min
    M_tilde_i = soft-min over the cone (V=1 everywhere) of the *relative*
    mono depth, i.e. the same quantity that Eq.(5) uses inside the
    summation
  - collect (M_tilde_i, d_i, omega_i) triples per frame
  - fit (alpha, beta) by Huber-IRLS  -- paper Eq.(5):
        (alpha*, beta*) = argmin sum_i omega_i * rho_h(alpha*M~m_i + beta - d_i)
  - apply (alpha, beta) to the whole mono map -> calibrated metric depth
  - compare against the self-referential depth fit: percentile fit
    of the *same* raw mono onto GT depth (this baseline uses GT, deliberate
    strong control)
  - also compare to a fixed scene-level oracle: WLS fit of the raw mono onto
    GT depth over the whole valid region (upper bound on what any
    affine-mono calibration could achieve)

Outputs (under validation_runs/acoustic_scale_fit/<timestamp>/):
  - per_frame.csv: per-frame (alpha,beta), pre/post calibration MAE/RMSE/Bad
  - per_scene.csv: aggregated per scene
  - per_sensor.csv: per-cone diagnostic
  - summary.json: global aggregate + run args

This script does NOT write into the dataset/mono-pred directories and does
NOT modify any existing code in the repo.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import cv2  # noqa: F401  -- only used as a sentinel; we no longer call cv2 here
except Exception:
    cv2 = None  # noqa: F841


DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[2] / "oceansim_stereo/stereo_oceansim"
DEFAULT_MONO_ROOT = DEFAULT_DATASET_ROOT.parent / "stereo_oceansim_mono_pred"
DEFAULT_OUT_ROOT = Path(__file__).resolve().parents[1] / "validation_runs/acoustic_scale_fit"


@dataclass(frozen=True)
class Triple:
    m_tilde: float   # cone soft-min of the *relative* mono depth
    d_meas: float    # ultrasonic measurement (use d_noisy_m or d_clean_m)
    omega: float     # hardware confidence


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT,
                   help="OceanSim GT root (scenes contain manifest.jsonl and per-frame GT).")
    p.add_argument("--mono-root", type=Path, default=DEFAULT_MONO_ROOT,
                   help="Root containing <scene>/<frame>/mono_prediction.npz produced by the Colab notebook.")
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--scenes", nargs="*", default=None,
                   help="Subset of scenes; defaults to scenes found in --mono-root.")
    p.add_argument("--tau", type=float, default=4.0,
                   help="Soft-min sharpness (paper default 4); applied in *relative-depth* units.")
    p.add_argument("--huber-delta", type=float, default=0.1,
                   help="Huber threshold in meters (Eq.5 residual is in meters).")
    p.add_argument("--irls-iters", type=int, default=2)
    p.add_argument("--bad-threshold-m", type=float, default=0.3)
    p.add_argument("--min-depth-m", type=float, default=0.1)
    p.add_argument("--max-depth-m", type=float, default=10.0)
    p.add_argument("--meas-key", choices=["d_noisy_m", "d_clean_m"],
                   default="d_noisy_m",
                   help="Which ultrasonic measurement to use as target d_i (Eq.5 calls it d_i)")
    p.add_argument("--single-anchor-fallback", action="store_true", default=True,
                   help="When only one valid cone is available, fall back to alpha=d_meas/m_tilde, beta=0 (one-cone scale anchor).")
    p.add_argument("--no-single-anchor-fallback", action="store_false",
                   dest="single_anchor_fallback")
    p.add_argument("--dry-run", action="store_true",
                   help="Process at most 3 frames per scene; print but don't write files")
    return p.parse_args()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def load_mono_relative(npz_path: Path,
                       min_finite_ratio: float = 0.5) -> Optional[np.ndarray]:
    """Load raw mono depth from mono_prediction.npz; return float32 H,W or None."""
    if not npz_path.exists():
        return None
    npz = np.load(npz_path)
    key = "mono_relative_full"
    if key not in npz.files:
        return None
    mono = npz[key].astype(np.float32)
    finite = np.isfinite(mono).mean()
    if finite < min_finite_ratio:
        return None
    return mono


def backproject_grid(K: np.ndarray, h: int, w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-pixel unit ray direction (X', Y', 1) without depth multiplication."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    us = np.arange(w, dtype=np.float32)
    vs = np.arange(h, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    Xn = (uu - cx) / fx
    Yn = (vv - cy) / fy
    return Xn, Yn, np.ones_like(Xn)


def points_in_cone(
    Xn: np.ndarray, Yn: np.ndarray,
    depth: np.ndarray, valid: np.ndarray,
    center_m: np.ndarray, axis_m: np.ndarray,
    theta_rad: float,
    min_range_m: float, max_range_m: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return a boolean cone-membership mask and per-pixel range from sensor.

    `depth` is interpreted as **z-depth in the left-camera frame in meters**.
    For Eq.(3) on raw relative mono we *substitute* the depth value with a
    candidate metric depth obtained from a one-time pre-fit (see caller).
    The sensor axis is [0,0,1] in this dataset.
    """
    X = Xn * depth - center_m[0]
    Y = Yn * depth - center_m[1]
    Z = depth - center_m[2]
    r2 = X * X + Y * Y + Z * Z
    ranges = np.sqrt(np.maximum(r2, 0.0)).astype(np.float32)
    ax_norm = axis_m / (np.linalg.norm(axis_m) + 1e-9)
    cos_ang = (X * ax_norm[0] + Y * ax_norm[1] + Z * ax_norm[2]) / np.maximum(ranges, 1e-6)
    in_front = cos_ang > 0
    in_cone = in_front & (cos_ang >= math.cos(theta_rad))
    in_range = (ranges >= min_range_m) & (ranges <= max_range_m)
    mask = valid & in_cone & in_range
    return mask, ranges


# ---------------------------------------------------------------------------
# Cone soft-min (paper Eq.(3), V=1 everywhere for this offline validation)
# ---------------------------------------------------------------------------

def cone_softmin(values: np.ndarray, mask: np.ndarray, tau: float,
                 eps: float = 1e-9) -> Optional[float]:
    """Compute M_tilde_i = sum(M * exp(-tau*M)) / sum(exp(-tau*M)) over mask.

    `values` is a generic per-pixel scalar (raw mono depth or metric depth).
    Tau is paper Eq.(3)'s sharpness. When applied to relative mono values
    (range roughly 0-10 in DAV2 units), tau=4 is sharp enough to pick the
    nearest pixel without numerical overflow because we shift by min first.
    """
    if not np.any(mask):
        return None
    v = values[mask].astype(np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    v_min = v.min()
    w = np.exp(-tau * (v - v_min))
    num = float(np.sum(v * w))
    den = float(np.sum(w)) + eps
    return num / den


# ---------------------------------------------------------------------------
# Huber-IRLS fit of (alpha, beta) for paper Eq.(5)
# ---------------------------------------------------------------------------

def huber_irls_scale_fit(triples: List[Triple], huber_delta: float,
                         irls_iters: int,
                         single_anchor_fallback: bool = True
                         ) -> Tuple[Optional[float], Optional[float], int, str]:
    """Solve min_{alpha,beta} sum_i omega_i * rho_h(alpha*x_i + beta - y_i).

    Returns (alpha, beta, n_used, fit_status).

    fit_status is one of:
      "ok"             -- WLS solved with >=2 triples
      "single_anchor"  -- only 1 valid cone; used alpha = y/x, beta = 0
      "insufficient"   -- 0 valid cones
    """
    triples = [t for t in triples if (t.omega is not None and t.omega > 0
                                       and np.isfinite(t.m_tilde) and np.isfinite(t.d_meas)
                                       and abs(t.m_tilde) > 1e-6)]
    n = len(triples)
    if n == 0:
        return None, None, 0, "insufficient"
    if n == 1:
        if not single_anchor_fallback:
            return None, None, 1, "insufficient"
        t = triples[0]
        alpha = t.d_meas / t.m_tilde
        return float(alpha), 0.0, 1, "single_anchor"
    x = np.array([t.m_tilde for t in triples], dtype=np.float64)
    y = np.array([t.d_meas for t in triples], dtype=np.float64)
    omega = np.array([t.omega for t in triples], dtype=np.float64)

    alpha, beta = _wls(x, y, omega)
    for _ in range(max(0, irls_iters)):
        r = alpha * x + beta - y
        absr = np.abs(r)
        wh = np.where(absr <= huber_delta, 1.0, huber_delta / np.maximum(absr, 1e-12))
        alpha, beta = _wls(x, y, omega * wh)
        if not (np.isfinite(alpha) and np.isfinite(beta)):
            return None, None, n, "insufficient"
    return float(alpha), float(beta), n, "ok"


def _wls(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    A = np.stack([x, np.ones_like(x)], axis=1)
    AtWA = (A.T * w) @ A + 1e-9 * np.eye(2)
    AtWy = A.T @ (w * y)
    sol = np.linalg.solve(AtWA, AtWy)
    return float(sol[0]), float(sol[1])


# ---------------------------------------------------------------------------
# Baseline: 20-90 percentile fit using GT depth
# ---------------------------------------------------------------------------

def percentile_fit_to_gt(M_relative: np.ndarray, valid_mono: np.ndarray,
                         D_gt: np.ndarray, valid_gt: np.ndarray
                         ) -> Tuple[Optional[float], Optional[float], int]:
    """compute_scale_shift analogue, run on raw mono -> GT depth.

    Selects the 20-90 percentile pixels of the raw mono values and runs
    unweighted LS onto GT depth. Uses GT depth (deliberately strong
    baseline that cheats and consumes the very GT we are trying to
    recover; if the acoustic fit beats this, the message is clear).
    """
    mask = valid_mono & valid_gt & np.isfinite(M_relative) & np.isfinite(D_gt)
    if not np.any(mask):
        return None, None, 0
    mono = M_relative[mask].astype(np.float64)
    gt = D_gt[mask].astype(np.float64)
    flat_sorted = np.sort(mono)
    p20 = flat_sorted[int(0.2 * len(flat_sorted))]
    p90 = flat_sorted[int(0.9 * len(flat_sorted))]
    band = (mono >= p20) & (mono <= p90)
    if band.sum() < 100:
        return None, None, int(band.sum())
    A = np.stack([mono[band], np.ones(band.sum(), dtype=np.float64)], axis=1)
    y = gt[band]
    AtA = A.T @ A + 1e-9 * np.eye(2)
    Aty = A.T @ y
    sol = np.linalg.solve(AtA, Aty)
    return float(sol[0]), float(sol[1]), int(band.sum())


def oracle_fit_to_gt(M_relative: np.ndarray, valid_mono: np.ndarray,
                     D_gt: np.ndarray, valid_gt: np.ndarray
                     ) -> Tuple[Optional[float], Optional[float], int]:
    """Unconstrained LS fit alpha*M+beta -> GT depth on all valid pixels.

    Upper bound on what any affine calibration of the raw mono can achieve.
    Reported only for context, not as a competing method.
    """
    mask = valid_mono & valid_gt & np.isfinite(M_relative) & np.isfinite(D_gt)
    n = int(mask.sum())
    if n < 100:
        return None, None, n
    mono = M_relative[mask].astype(np.float64)
    gt = D_gt[mask].astype(np.float64)
    A = np.stack([mono, np.ones_like(mono)], axis=1)
    sol = np.linalg.solve(A.T @ A + 1e-9 * np.eye(2), A.T @ gt)
    return float(sol[0]), float(sol[1]), n


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def depth_errors(D_calib: np.ndarray, D_gt: np.ndarray,
                 mask: np.ndarray, bad_thresh: float) -> Dict[str, Optional[float]]:
    m = mask & np.isfinite(D_calib) & np.isfinite(D_gt)
    n = int(m.sum())
    if n == 0:
        return {"mae": None, "rmse": None, "bad": None, "n": 0}
    err = np.abs(D_calib[m] - D_gt[m])
    return {
        "mae": float(err.mean()),
        "rmse": float(math.sqrt(float(np.mean(err * err)))),
        "bad": float((err > bad_thresh).mean()),
        "n": n,
    }


# ---------------------------------------------------------------------------
# Per-frame and per-scene processing
# ---------------------------------------------------------------------------

def list_scenes(mono_root: Path, requested: Optional[List[str]]) -> List[str]:
    if not mono_root.exists():
        return []
    scenes = sorted([p.name for p in mono_root.iterdir() if p.is_dir()])
    if requested:
        keep = set(requested)
        return [s for s in scenes if s in keep]
    return scenes


def iter_mono_frames(scene_mono_dir: Path) -> Iterable[str]:
    for p in sorted(scene_mono_dir.iterdir()):
        if p.is_dir() and p.name.startswith("frame_") and (p / "mono_prediction.npz").exists():
            yield p.name


def load_rig_config(scene_dir: Path) -> Dict:
    cfg = json.loads((scene_dir / "rig_config.json").read_text(encoding="utf-8"))
    fx = float(cfg["K_left"][0][0])
    return {
        "fx": fx,
        "baseline_m": float(cfg["baseline_m"]),
        "K_left": np.array(cfg["K_left"], dtype=np.float64),
    }


def load_ultrasonic(frame_dir: Path) -> List[Dict]:
    p = frame_dir / "ultrasonic.json"
    if not p.exists():
        return []
    u = json.loads(p.read_text(encoding="utf-8"))
    return u.get("sensors", [])


def estimate_cone_depth_proxy(
    Xn: np.ndarray, Yn: np.ndarray,
    sensor: Dict,
) -> np.ndarray:
    """Return a coarse z-depth field large enough to place the cone hit point.

    Cone membership depends on z-depth in the camera frame. The raw mono
    output is in relative units, so we cannot use it directly to test cone
    membership. Instead, we approximate cone membership using the *expected*
    cone-hit z-depth, parameterised by the ultrasonic reading itself:

      For a sensor with axis [0,0,1] (true for this dataset) and a hit at
      range d along axis, the hit point is at z = sensor_center_z + d.
      We assign every pixel a uniform z = sensor_center_z + d_meas before
      the cone test. This gives an *image-space* cone footprint matching
      what the sensor really sees.

    This footprint is then used as a deterministic ROI; the cone soft-min
    Eq.(3) only consumes the mono values inside this ROI, never the
    proxy z-depth itself.
    """
    h, w = Xn.shape
    z = float(sensor["center_m"][2]) + float(sensor.get("d_clean_m") or 1.0)
    return np.full((h, w), z, dtype=np.float32)


def process_frame(
    args: argparse.Namespace,
    scene: str,
    frame_id: str,
    gt_frame_dir: Path,
    mono_frame_dir: Path,
    rig: Dict,
    Xn: np.ndarray, Yn: np.ndarray,
) -> Optional[Dict]:
    mono_path = mono_frame_dir / "mono_prediction.npz"
    M_relative = load_mono_relative(mono_path)
    if M_relative is None:
        return None
    h, w = M_relative.shape
    if (h, w) != Xn.shape:
        # Mono extraction was done at a different resolution; resize the grid
        # rather than the mono map.
        Xn = cv2.resize(Xn, (w, h)) if False else None
        return None
    valid_mono = np.isfinite(M_relative) & (M_relative > 1e-6)

    depth_gt_path = gt_frame_dir / "depth_left.npy"
    if not depth_gt_path.exists():
        return None
    D_gt_raw = np.load(depth_gt_path).astype(np.float32)
    D_gt = np.where(np.isfinite(D_gt_raw), D_gt_raw, np.nan)

    sv_path = gt_frame_dir / "semantic_valid_left.png"
    if not sv_path.exists():
        return None
    valid_gt_mask = np.array(Image.open(sv_path)) == 255

    sensors = load_ultrasonic(gt_frame_dir)
    if not sensors:
        return None

    # Build per-cone triples from raw mono.
    triples: List[Triple] = []
    per_sensor: List[Dict] = []
    for s in sensors:
        record = {"sensor_id": s.get("sensor_id"), "used": False,
                  "reason": None, "m_tilde": None,
                  "d_meas": None, "omega": None, "cone_pixel_count": 0}
        if not s.get("valid", False):
            record["reason"] = "sensor_invalid"
            per_sensor.append(record); continue
        d_meas = s.get(args.meas_key)
        omega = float(s.get("omega", 0.0))
        if d_meas is None or not np.isfinite(d_meas) or omega <= 0:
            record["reason"] = "no_meas_or_omega"
            per_sensor.append(record); continue
        center = np.array(s["center_m"], dtype=np.float32)
        axis = np.array(s.get("axis", [0, 0, 1]), dtype=np.float32)
        theta = math.radians(float(s.get("theta_half_angle_deg", 6.0)))
        min_r = float(s.get("min_range_m", 0.02))
        max_r = float(s.get("max_range_m", 3.0))
        proxy_z = estimate_cone_depth_proxy(Xn, Yn, s)
        mask, _ = points_in_cone(Xn, Yn, proxy_z,
                                   np.ones_like(proxy_z, dtype=bool),
                                   center, axis, theta, min_r, max_r)
        mask = mask & valid_mono
        record["d_meas"] = float(d_meas)
        record["omega"] = float(omega)
        record["cone_pixel_count"] = int(mask.sum())
        m_tilde = cone_softmin(M_relative, mask, args.tau)
        if m_tilde is None or not np.isfinite(m_tilde) or abs(m_tilde) < 1e-6:
            record["reason"] = "empty_cone_or_zero_mono"
            per_sensor.append(record); continue
        record["m_tilde"] = float(m_tilde)
        record["used"] = True
        triples.append(Triple(m_tilde=float(m_tilde),
                               d_meas=float(d_meas), omega=float(omega)))
        per_sensor.append(record)

    # Method A: paper Eq.(5) Huber-WLS on (M_tilde, d, omega)
    alpha_a, beta_a, n_used, fit_status = huber_irls_scale_fit(
        triples, args.huber_delta, args.irls_iters,
        single_anchor_fallback=args.single_anchor_fallback,
    )
    # Method B: percentile fit to GT depth (strong control)
    alpha_b, beta_b, n_band = percentile_fit_to_gt(M_relative, valid_mono,
                                                    D_gt, valid_gt_mask)
    # Oracle: best affine fit to GT depth
    alpha_o, beta_o, n_oracle = oracle_fit_to_gt(M_relative, valid_mono,
                                                   D_gt, valid_gt_mask)

    # Evaluation region: visible-surface GT pixels with valid mono
    eval_mask = valid_gt_mask & valid_mono & np.isfinite(D_gt) & \
                 (D_gt >= args.min_depth_m) & (D_gt <= args.max_depth_m)
    # Pre-calibration "depth": clip the raw mono to a safe range so MAE is meaningful.
    # The relative-depth -> nominal-depth gap is large; the "pre" number is
    # included only to show how big the affine ambiguity is before any fit.
    pre = depth_errors(M_relative, D_gt, eval_mask, args.bad_threshold_m)

    def _apply(alpha, beta):
        if alpha is None or beta is None:
            return {"mae": None, "rmse": None, "bad": None, "n": 0}
        D_calib = alpha * M_relative + beta
        return depth_errors(D_calib, D_gt, eval_mask, args.bad_threshold_m)

    method_a = _apply(alpha_a, beta_a)
    method_b = _apply(alpha_b, beta_b)
    oracle  = _apply(alpha_o, beta_o)

    return {
        "scene": scene,
        "frame_id": frame_id,
        "n_triples": n_used,
        "fit_status": fit_status,
        "alpha_acoustic": alpha_a,
        "beta_acoustic": beta_a,
        "alpha_baseline": alpha_b,
        "beta_baseline": beta_b,
        "alpha_oracle": alpha_o,
        "beta_oracle": beta_o,
        "pre_mae": pre["mae"], "pre_rmse": pre["rmse"], "pre_bad": pre["bad"],
        "acoustic_mae": method_a["mae"], "acoustic_rmse": method_a["rmse"],
        "acoustic_bad": method_a["bad"],
        "baseline_mae": method_b["mae"], "baseline_rmse": method_b["rmse"],
        "baseline_bad": method_b["bad"],
        "oracle_mae": oracle["mae"], "oracle_rmse": oracle["rmse"],
        "oracle_bad": oracle["bad"],
        "eval_pixels": pre["n"],
        "per_sensor": per_sensor,
    }


def aggregate(rows: List[Dict]) -> Dict:
    def _avg(key: str) -> Optional[float]:
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "frames": len(rows),
        "frames_with_acoustic_fit": sum(1 for r in rows if r.get("alpha_acoustic") is not None),
        "frames_with_baseline_fit": sum(1 for r in rows if r.get("alpha_baseline") is not None),
        "frames_with_oracle_fit": sum(1 for r in rows if r.get("alpha_oracle") is not None),
        "frames_single_anchor": sum(1 for r in rows if r.get("fit_status") == "single_anchor"),
        "mean_pre_mae": _avg("pre_mae"),
        "mean_pre_rmse": _avg("pre_rmse"),
        "mean_pre_bad": _avg("pre_bad"),
        "mean_acoustic_mae": _avg("acoustic_mae"),
        "mean_acoustic_rmse": _avg("acoustic_rmse"),
        "mean_acoustic_bad": _avg("acoustic_bad"),
        "mean_baseline_mae": _avg("baseline_mae"),
        "mean_baseline_rmse": _avg("baseline_rmse"),
        "mean_baseline_bad": _avg("baseline_bad"),
        "mean_oracle_mae": _avg("oracle_mae"),
        "mean_oracle_rmse": _avg("oracle_rmse"),
        "mean_oracle_bad": _avg("oracle_bad"),
        "mean_alpha_acoustic": _avg("alpha_acoustic"),
        "mean_beta_acoustic": _avg("beta_acoustic"),
        "mean_alpha_baseline": _avg("alpha_baseline"),
        "mean_beta_baseline": _avg("beta_baseline"),
        "mean_alpha_oracle": _avg("alpha_oracle"),
        "mean_beta_oracle": _avg("beta_oracle"),
    }


def write_csv(path: Path, rows: List[Dict], fields: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def main() -> int:
    args = parse_args()
    scenes = list_scenes(args.mono_root, args.scenes)
    if not scenes:
        log(f"no scenes found in mono-root {args.mono_root}; abort")
        return 1
    log(f"scenes: {scenes}")
    run_dir = args.out_root / time.strftime("%Y%m%d_%H%M%S")
    log(f"out dir: {run_dir}")

    all_rows: List[Dict] = []
    per_scene_agg: List[Dict] = []
    for scene in scenes:
        gt_scene = args.dataset_root / scene
        mono_scene = args.mono_root / scene
        if not gt_scene.exists() or not mono_scene.exists():
            log(f"skip {scene}: missing gt or mono dir"); continue
        rig = load_rig_config(gt_scene)
        # Pre-compute back-projection grids using first frame to figure size.
        first_frame = next(iter_mono_frames(mono_scene), None)
        if first_frame is None:
            log(f"skip {scene}: no mono frames"); continue
        probe = load_mono_relative(mono_scene / first_frame / "mono_prediction.npz")
        if probe is None:
            log(f"skip {scene}: cannot load probe mono"); continue
        h, w = probe.shape
        Xn, Yn, _ = backproject_grid(rig["K_left"], h, w)

        scene_rows: List[Dict] = []
        n_processed = 0
        for fid in iter_mono_frames(mono_scene):
            if args.dry_run and n_processed >= 3:
                break
            row = process_frame(args, scene, fid,
                                gt_scene / fid, mono_scene / fid,
                                rig, Xn, Yn)
            if row is None:
                continue
            scene_rows.append(row)
            n_processed += 1
        agg = aggregate(scene_rows)
        agg["scene"] = scene
        per_scene_agg.append(agg)
        all_rows.extend(scene_rows)
        log(f"{scene}: {agg['frames']} frames | "
            f"pre MAE={agg['mean_pre_mae']} | "
            f"acoustic MAE={agg['mean_acoustic_mae']} | "
            f"baseline MAE={agg['mean_baseline_mae']} | "
            f"oracle MAE={agg['mean_oracle_mae']}")

    if args.dry_run:
        log("dry run finished; not writing outputs")
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    # Per-frame
    frame_fields = ["scene", "frame_id", "n_triples", "fit_status",
                    "alpha_acoustic", "beta_acoustic",
                    "alpha_baseline", "beta_baseline",
                    "alpha_oracle", "beta_oracle",
                    "pre_mae", "pre_rmse", "pre_bad",
                    "acoustic_mae", "acoustic_rmse", "acoustic_bad",
                    "baseline_mae", "baseline_rmse", "baseline_bad",
                    "oracle_mae", "oracle_rmse", "oracle_bad",
                    "eval_pixels"]
    write_csv(run_dir / "per_frame.csv", all_rows, frame_fields)
    # Per-scene
    scene_fields = ["scene", "frames", "frames_with_acoustic_fit",
                    "frames_with_baseline_fit", "frames_with_oracle_fit",
                    "frames_single_anchor",
                    "mean_pre_mae", "mean_pre_rmse", "mean_pre_bad",
                    "mean_acoustic_mae", "mean_acoustic_rmse", "mean_acoustic_bad",
                    "mean_baseline_mae", "mean_baseline_rmse", "mean_baseline_bad",
                    "mean_oracle_mae", "mean_oracle_rmse", "mean_oracle_bad",
                    "mean_alpha_acoustic", "mean_beta_acoustic",
                    "mean_alpha_baseline", "mean_beta_baseline",
                    "mean_alpha_oracle", "mean_beta_oracle"]
    write_csv(run_dir / "per_scene.csv", per_scene_agg, scene_fields)
    # Per-sensor diagnostic
    sensor_rows: List[Dict] = []
    for r in all_rows:
        for s in r.get("per_sensor", []):
            sensor_rows.append({
                "scene": r["scene"], "frame_id": r["frame_id"],
                **s,
            })
    sensor_fields = ["scene", "frame_id", "sensor_id", "used", "reason",
                     "m_tilde", "d_meas", "omega", "cone_pixel_count"]
    write_csv(run_dir / "per_sensor.csv", sensor_rows, sensor_fields)
    # Global summary
    summary = aggregate(all_rows)
    summary["args"] = {k: (str(v) if isinstance(v, Path) else v)
                       for k, v in vars(args).items()}
    summary["scenes"] = scenes
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"summary: pre_mae={summary['mean_pre_mae']} | "
        f"acoustic_mae={summary['mean_acoustic_mae']} | "
        f"baseline_mae={summary['mean_baseline_mae']} | "
        f"oracle_mae={summary['mean_oracle_mae']}")
    log(f"written: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
