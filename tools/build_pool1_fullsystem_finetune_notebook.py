"""Build the Colab launcher for the Real06/36 target-frame adaptation audit.

The experiment continues the completed Pool_1 (global step 11k) BCA backbone
on a controlled mixture of Pool_1 and photometrically augmented copies of the
registered Real06/36 stereo pair.  It intentionally does not train VAS and it
stores all outputs in a new directory.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPO_ROOT / "notebooks/training/finetune_vgci_bca_pool1.ipynb"


def _source(text: str) -> list[str]:
    return textwrap.dedent(text).lstrip("\n").splitlines(keepends=True)


def _markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _source(text)}


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _source(text),
    }


cells = [
    _markdown(
        r"""
        # Real06/36 target-frame adaptation from the Pool_1 11k backbone

        This notebook is a **target-frame supervised adaptation / overfitting
        upper-bound experiment**. It continues from the completed Pool_1
        backbone (global step 11k), mixes Pool_1 training frames with 160
        geometry-preserving photometric variants of the registered Real06/36
        stereo pair, and trains for only 200 additional updates.

        Real06/36 is also the frame evaluated later. Therefore an improvement
        on that frame is evidence that supervised target-domain adaptation can
        exploit the registered reference; it is **not** held-out sim-to-real
        generalization evidence.

        The stereo pair remains rectified. Rotation, perspective/radial warp,
        and other geometric distortion are deliberately excluded because a
        scalar horizontal-disparity label is no longer valid after those
        transforms. The implemented variants combine brightness/contrast,
        gamma and colour cast, blur, noise/JPEG degradation, and underwater
        haze/backscatter/vignetting. Both cameras receive the same geometric-
        neutral transform parameters.

        Each training batch contains three Pool_1 samples and one Real06/36
        variant. Pool_1 alone remains the validation set. Checkpoints are
        written at 50, 100, and 200 updates under a new output directory; the
        11k source is never overwritten. VAS is outside this experiment.
        """
    ),
    _markdown(
        """
        ## 1. Colab environment

        Mount Drive, enter the underwater stereo project, and install only missing
        runtime packages.
        """
    ),
    _code(
        r"""
        import gc
        import importlib.util
        import json
        import math
        import os
        import random
        import shutil
        import subprocess
        import sys
        import time
        from argparse import Namespace
        from pathlib import Path

        from google.colab import drive

        drive.mount('/content/drive')

        NOTEBOOK_VERSION = 'Real06/36 target-frame adaptation 2026-09-01a'
        PROJECT_ROOT = Path(os.environ.get('VOASTEREO_ROOT', '/content/drive/MyDrive/VOAStereo'))
        try:
            drive_ready = PROJECT_ROOT.is_dir() and (PROJECT_ROOT / 'core').is_dir()
        except OSError:
            drive_ready = False
        if not drive_ready:
            print('[Drive] stale/disconnected mount detected; forcing remount ...')
            os.chdir('/content')
            drive.mount('/content/drive', force_remount=True)
        if not PROJECT_ROOT.exists():
            raise FileNotFoundError(f'underwater stereo project not found: {PROJECT_ROOT}')
        os.chdir(PROJECT_ROOT)
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        dav2_root = PROJECT_ROOT / 'Depth-Anything-V2-list3'
        if str(dav2_root) not in sys.path:
            sys.path.insert(0, str(dav2_root))

        packages = [
            ('cv2', 'opencv-python-headless'),
            ('PIL', 'pillow'),
            ('timm', 'timm==0.6.13'),
            ('tqdm', 'tqdm'),
            ('yaml', 'PyYAML'),
            ('hydra', 'hydra-core'),
            ('omegaconf', 'omegaconf'),
            ('accelerate', 'accelerate'),
        ]
        missing = [pkg for module, pkg in packages if importlib.util.find_spec(module) is None]
        if missing:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])

        import cv2
        import numpy as np
        import torch
        import torch.nn.functional as F
        import torch.optim as optim
        import yaml
        from torch.utils.data import ConcatDataset, DataLoader, Sampler, Subset

        if not torch.cuda.is_available():
            raise RuntimeError('Select a Colab GPU runtime before continuing.')
        print(NOTEBOOK_VERSION)
        print('cwd:', Path.cwd())
        print('torch:', torch.__version__)
        print('GPU:', torch.cuda.get_device_name(0))
        print('VRAM (free/total GB):', tuple(round(v / 2**30, 2) for v in torch.cuda.mem_get_info()))
        """
    ),
    _markdown(
        """
        ## 2. Configuration

        The output directory is separate from every existing experiment. To
        restart an adaptation from scratch, change `OUTPUT_ROOT`; otherwise the
        notebook resumes `resume_latest.pth` automatically.
        """
    ),
    _code(
        r"""
        # ------------------------------ paths ------------------------------
        DRIVE_DATASET_ROOT = Path('/content/drive/MyDrive/oceansim_stereo/stereo_oceansim')
        POOL_SCENES = ('Pool_1',)
        # Match start_uw_training.ipynb: read Pool_1 directly from Drive. The
        # loader below skips the expensive per-frame stat() index audit and
        # retries transient file reads. Set this True only if you deliberately
        # want to spend time copying about 10 GiB into the ephemeral VM disk.
        USE_LOCAL_DATASET_CACHE = False
        LOCAL_DATASET_ROOT = Path('/content/oceansim_pool1_cache/stereo_oceansim')
        DATASET_ROOT = LOCAL_DATASET_ROOT if USE_LOCAL_DATASET_CACHE else DRIVE_DATASET_ROOT

        DRIVE_SOURCE_BACKBONE_CKPT = PROJECT_ROOT / (
            'checkpoints/pool1_fullsystem_adapt/bca_backbone/'
            'pool1_backbone_final.pth'
        )
        LOCAL_CHECKPOINT_DIR = Path('/content/underwater_stereo_checkpoint_cache')
        SOURCE_BACKBONE_CKPT = LOCAL_CHECKPOINT_DIR / 'pool1_backbone_final_11k.pth'
        LOCAL_BACKBONE_RESUME_CKPT = LOCAL_CHECKPOINT_DIR / 'real36_resume_latest.pth'
        REAL_SOURCE_DIR = PROJECT_ROOT / 'data/real36_adaptation/frame_36'
        CAMERA_CONFIG = PROJECT_ROOT / 'model_data/configs/camera_config_1.16.yaml'
        REAL_RUNTIME_ROOT = Path('/content/real36_target_dataset')
        REAL_SCENE = 'Real06_36_Aug'
        REAL_SCENE_DIR = REAL_RUNTIME_ROOT / REAL_SCENE

        OUTPUT_ROOT = PROJECT_ROOT / 'checkpoints/real36_target_adapt'
        BACKBONE_DIR = OUTPUT_ROOT / 'bca_backbone'
        BACKBONE_RESUME_CKPT = BACKBONE_DIR / 'resume_latest.pth'
        BACKBONE_FINAL_CKPT = BACKBONE_DIR / 'real36_target_final.pth'
        BACKBONE_LOG = BACKBONE_DIR / 'train_log.jsonl'
        BACKBONE_VAL_JSON = BACKBONE_DIR / 'final_metrics.json'
        SOURCE_METRICS_JSON = BACKBONE_DIR / 'source_11k_metrics.json'
        ADAPT_MANIFEST_PATH = OUTPUT_ROOT / 'real36_target_adapt_manifest.json'

        # ------------------------ fixed source contract --------------------
        SOURCE_STEP = 11_000
        ADAPT_STEPS = 200
        REAL_VARIANT_COUNT = 160
        REAL_SAMPLES_PER_BATCH = 1
        POOL_SAMPLES_PER_BATCH = 3
        TRAIN_ITERS = 22
        VALID_ITERS = 22
        MAX_DISP = 192
        TRAIN_CROP_HW = (320, 736)
        VAL_RATIO = 0.2
        BATCH_SIZE = 4
        NUM_WORKERS = 2
        SEED = 666

        # Low-LR continuation, not a new training run.
        LR = 5.0e-6
        LR_FEAT_DECODER = 5.0e-7
        MIN_LR_FACTOR = 0.1
        WEIGHT_DECAY = 1.0e-5
        GRAD_CLIP_NORM = 1.0
        LOG_EVERY = 20
        SAVE_MILESTONES = (50, 100, 200)
        SAVE_EVERY = 50        # overwrites only the new resume_latest.pth
        VAL_EVERY = 50
        PERIODIC_VAL_BATCHES = 20
        FINAL_VAL_BATCHES = 50 # set None for all Pool_1 validation frames

        # HAC / hybrid scale fit and the BCA weights inherited by the 11k source.
        UW = Namespace(mode=True, W_a=0.95, tau=4.0, huber_delta=0.1, irls_iters=2)
        LOSS = Namespace(lambda_disp=1.0, lambda_beam=1.0, lambda_fly=0.5,
                         lambda_cov=0.2, gamma=0.9)

        # Parameter-free VGCI calibration retained for later inference.
        VGCI_STRENGTH = 0.75
        VGCI_GAMMA = 0.5

        for path in (
            DRIVE_DATASET_ROOT / 'Pool_1', DRIVE_SOURCE_BACKBONE_CKPT,
            REAL_SOURCE_DIR / '_rectified/left.png',
            REAL_SOURCE_DIR / '_rectified/right.png',
            REAL_SOURCE_DIR / '_simulation_ground_truth/depth_gt_m.npy',
            REAL_SOURCE_DIR / '_simulation_ground_truth/disparity_gt.npy',
            REAL_SOURCE_DIR / '_simulation_ground_truth/valid_mask.png',
            CAMERA_CONFIG,
        ):
            if not path.exists():
                raise FileNotFoundError(path)
        if not (DRIVE_DATASET_ROOT / 'Pool_1' / 'manifest.jsonl').exists():
            raise FileNotFoundError(DRIVE_DATASET_ROOT / 'Pool_1' / 'manifest.jsonl')
        LOCAL_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        BACKBONE_DIR.mkdir(parents=True, exist_ok=True)

        print('Drive source backbone:', DRIVE_SOURCE_BACKBONE_CKPT)
        print('local source cache   :', SOURCE_BACKBONE_CKPT)
        print('Pool scenes   :', POOL_SCENES)
        print('real source   :', REAL_SOURCE_DIR)
        print('dataset source:', DRIVE_DATASET_ROOT)
        print('training root :', DATASET_ROOT)
        print('new output     :', OUTPUT_ROOT)
        print('global step plan:', SOURCE_STEP, '->', SOURCE_STEP + ADAPT_STEPS)
        """
    ),
    _markdown(
        """
        ## 3. Select the Pool_1 input path

        The default follows `start_uw_training.ipynb` and reads directly from
        Drive. It does **not** scan all frame files in this cell. Optional local
        caching remains available for persistently unstable Drive sessions; the
        copy is resumable and contains only files consumed by `OceanSimUW`.
        """
    ),
    _code(
        r"""
        REQUIRED_POOL_FILES = (
            'left.png',
            'right.png',
            'depth_left.npy',
            'disparity_gt.npy',
            'semantic_valid_left.png',
            'ultrasonic.json',
        )


        def verify_pool1_cache(dataset_root):
            scene_dir = Path(dataset_root) / 'Pool_1'
            manifest_path = scene_dir / 'manifest.jsonl'
            rig_path = scene_dir / 'rig_config.json'
            if not manifest_path.is_file() or not rig_path.is_file():
                raise RuntimeError(f'incomplete Pool_1 metadata under {scene_dir}')
            rows = [
                json.loads(line)
                for line in manifest_path.read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            missing = []
            for index, row in enumerate(rows):
                frame_id = row.get('frame_id') or f'frame_{index + 1:06d}'
                frame_dir = scene_dir / frame_id
                for filename in REQUIRED_POOL_FILES:
                    path = frame_dir / filename
                    if not path.is_file() or path.stat().st_size <= 0:
                        missing.append(str(path))
                        if len(missing) >= 20:
                            break
                if len(missing) >= 20:
                    break
            if missing:
                raise RuntimeError(
                    'Pool_1 cache is incomplete; first missing files:\n' + '\n'.join(missing))
            return len(rows)


        def ensure_rsync():
            if shutil.which('rsync') is None:
                subprocess.check_call(['apt-get', 'update', '-qq'])
                subprocess.check_call(['apt-get', 'install', '-y', '-qq', 'rsync'])


        def reconnect_drive():
            print('[Drive] reconnecting the Colab FUSE mount ...')
            os.chdir('/content')
            drive.mount('/content/drive', force_remount=True)
            if not PROJECT_ROOT.exists():
                raise RuntimeError(f'Drive remounted but project is unavailable: {PROJECT_ROOT}')
            os.chdir(PROJECT_ROOT)


        def copy_file_resumable(source, destination, max_attempts=5, force=False):
            '''Copy one large file through Drive FUSE with local partial resume.'''
            source, destination = Path(source), Path(destination)
            ensure_rsync()
            expected_size = None
            for stat_attempt in range(1, max_attempts + 1):
                try:
                    expected_size = source.stat().st_size
                    break
                except OSError as exc:
                    print(f'[copy] source stat failed ({stat_attempt}/{max_attempts}): {exc}')
                    if stat_attempt < max_attempts:
                        reconnect_drive()
            if expected_size is None:
                raise OSError(f'cannot stat source after {max_attempts} attempts: {source}')
            if (
                not force and destination.is_file()
                and destination.stat().st_size == expected_size
            ):
                print('[copy] reusing verified local file:', destination)
                return destination

            partial = destination.with_name(destination.name + '.partial')
            if force and partial.exists():
                partial.unlink()
            last_error = None
            for attempt in range(1, max_attempts + 1):
                try:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    command = [
                        'rsync', '-a', '--partial', '--append-verify',
                        '--info=progress2', str(source), str(partial),
                    ]
                    print(f'[copy] attempt {attempt}/{max_attempts}: {source.name} '
                          f'({expected_size / 2**30:.2f} GiB)')
                    result = subprocess.run(command)
                    if result.returncode != 0:
                        raise OSError(f'rsync exited with code {result.returncode}')
                    copied_size = partial.stat().st_size
                    if copied_size != expected_size:
                        raise OSError(
                            f'copy size mismatch: {copied_size} != {expected_size}')
                    os.replace(partial, destination)
                    print('[copy] verified:', destination)
                    return destination
                except OSError as exc:
                    last_error = exc
                    print(f'[copy] Drive I/O failed ({attempt}/{max_attempts}): {exc}')
                    if attempt < max_attempts:
                        reconnect_drive()
                        time.sleep(min(2 * attempt, 8))
            raise RuntimeError(
                'Large-file copy failed after Drive remount/retry. In Colab, run '
                "drive.mount('/content/drive', force_remount=True) and rerun this cell."
            ) from last_error


        def cache_pool1_from_drive(max_attempts=5):
            source = DRIVE_DATASET_ROOT / 'Pool_1'
            destination = LOCAL_DATASET_ROOT / 'Pool_1'
            destination.mkdir(parents=True, exist_ok=True)
            ensure_rsync()
            command = [
                'rsync', '-a', '--partial', '--append-verify', '--prune-empty-dirs',
                '--info=progress2',
                '--include=/manifest.jsonl',
                '--include=/rig_config.json',
                '--include=/summary.json',
                '--include=/frame_*/',
                '--include=/frame_*/left.png',
                '--include=/frame_*/right.png',
                '--include=/frame_*/depth_left.npy',
                '--include=/frame_*/disparity_gt.npy',
                '--include=/frame_*/semantic_valid_left.png',
                '--include=/frame_*/ultrasonic.json',
                '--exclude=*',
                str(source) + '/',
                str(destination) + '/',
            ]
            last_error = None
            for attempt in range(1, max_attempts + 1):
                print(f'[cache] rsync attempt {attempt}/{max_attempts}')
                result = subprocess.run(command)
                if result.returncode == 0:
                    try:
                        frame_count = verify_pool1_cache(LOCAL_DATASET_ROOT)
                        print(f'[cache] verified {frame_count} Pool_1 frames at {destination}')
                        return frame_count
                    except Exception as exc:
                        last_error = exc
                        print('[cache] verification not complete:', exc)
                else:
                    last_error = RuntimeError(f'rsync exited with code {result.returncode}')
                    print('[cache] Drive read was interrupted; retrying the resumable copy.')
                if attempt < max_attempts:
                    time.sleep(min(5 * attempt, 20))
            free_gb = shutil.disk_usage('/content').free / 2**30
            raise RuntimeError(
                f'Pool_1 caching failed after {max_attempts} attempts; '
                f'/content free={free_gb:.1f} GiB. '
                'If Drive remains disconnected, rerun the mount cell and then this cell.'
            ) from last_error


        if USE_LOCAL_DATASET_CACHE:
            cache_pool1_from_drive()
        else:
            scene_dir = DATASET_ROOT / 'Pool_1'
            if not (scene_dir / 'manifest.jsonl').is_file():
                raise FileNotFoundError(scene_dir / 'manifest.jsonl')
            if not (scene_dir / 'rig_config.json').is_file():
                raise FileNotFoundError(scene_dir / 'rig_config.json')
            print('[data] direct Drive mode (same strategy as start_uw_training.ipynb)')
            print('[data] per-frame index stat audit is disabled; reads retry in the dataset wrapper')

        # Never deserialize the multi-GB source checkpoint through Drive FUSE.
        # The local partial file survives automatic remounts within this runtime.
        copy_file_resumable(
            DRIVE_SOURCE_BACKBONE_CKPT, SOURCE_BACKBONE_CKPT,
            max_attempts=5, force=False)
        """
    ),
    _markdown(
        """
        ## 4. Build the Real06/36 augmented training scene

        This cell copies the two registered GT arrays only once to `/content`
        and hard-links them into 160 frame directories. Images are generated
        locally, so training does not repeatedly read this target frame from
        Drive. The first variant is the unmodified rectified pair; the others
        are deterministic one-to-five-operation photometric combinations.

        `rotation` and lens/perspective distortion are intentionally absent:
        they would turn horizontal scalar disparity into a two-dimensional or
        curved correspondence field. Such samples would silently pair the
        transformed images with incorrect labels.
        """
    ),
    _code(
        r"""
        AUGMENTATION_VERSION = 'real06_36_photo_v1'


        def read_physical_rig(yaml_path):
            data = yaml.safe_load(Path(yaml_path).read_text(encoding='utf-8'))
            arr = lambda key, shape: np.asarray(data[key]['data'], np.float64).reshape(shape)
            R = arr('R', (3, 3)); T = arr('T', (3, 1))
            KL = arr('camera_matrix_left', (3, 3))
            KR = arr('camera_matrix_right', (3, 3))
            DL = arr('dist_coeff_left', (1, 5))
            DR = arr('dist_coeff_right', (1, 5))
            size = tuple(int(x) for x in arr('imgsize', (1, 2))[0])
            _, _, P1, P2 = cv2.stereoRectify(KL, DL, KR, DR, size, R, T)[:4]
            baseline_raw = float(np.linalg.norm(T))
            baseline_m = baseline_raw / 1000.0 if baseline_raw > 10 else baseline_raw
            return {
                'K_left': P1[:, :3].astype(np.float32),
                'K_right': P2[:, :3].astype(np.float32),
                'baseline_m': baseline_m,
                'image_size': size,
            }


        def motion_kernel(size, angle_deg):
            kernel = np.zeros((size, size), np.float32)
            radius = (size - 1) / 2.0
            angle = np.deg2rad(angle_deg)
            dx, dy = radius * np.cos(angle), radius * np.sin(angle)
            center = radius
            p1 = (int(round(center - dx)), int(round(center - dy)))
            p2 = (int(round(center + dx)), int(round(center + dy)))
            cv2.line(kernel, p1, p2, 1.0, 1)
            return kernel / max(float(kernel.sum()), 1.0)


        def apply_real36_augmentation(left, right, variant_index):
            if variant_index == 0:
                return left.copy(), right.copy(), {'operations': ['identity']}

            rng = np.random.default_rng(SEED * 1009 + variant_index)
            categories = ['tone', 'colour', 'blur', 'degrade', 'water']
            rng.shuffle(categories)
            selected = categories[:1 + ((variant_index - 1) % len(categories))]
            pair = [left.astype(np.float32) / 255.0,
                    right.astype(np.float32) / 255.0]
            record = {'operations': selected.copy()}

            if 'tone' in selected:
                contrast = float(rng.uniform(0.72, 1.28))
                brightness = float(rng.uniform(-0.10, 0.10))
                gamma = float(rng.uniform(0.72, 1.38))
                pair = [np.clip(np.clip((x - 0.5) * contrast + 0.5 + brightness,
                                        0.0, 1.0) ** gamma, 0.0, 1.0)
                        for x in pair]
                record['tone'] = dict(contrast=contrast, brightness=brightness, gamma=gamma)

            if 'colour' in selected:
                gains = rng.uniform(0.78, 1.22, size=3).astype(np.float32)
                saturation = float(rng.uniform(0.65, 1.35))
                coloured = []
                for x in pair:
                    y = x * gains.reshape(1, 1, 3)
                    gray = cv2.cvtColor(np.clip(y, 0, 1), cv2.COLOR_BGR2GRAY)[..., None]
                    coloured.append(np.clip(gray + saturation * (y - gray), 0.0, 1.0))
                pair = coloured
                record['colour'] = dict(gains_bgr=gains.tolist(), saturation=saturation)

            if 'water' in selected:
                height, width = pair[0].shape[:2]
                yy, xx = np.mgrid[-1:1:complex(height), -1:1:complex(width)]
                radius2 = np.clip(xx * xx + yy * yy, 0.0, 1.0)[..., None]
                haze = float(rng.uniform(0.03, 0.16))
                vignette = float(rng.uniform(0.03, 0.16))
                water_bgr = np.array([
                    rng.uniform(0.48, 0.72), rng.uniform(0.30, 0.55),
                    rng.uniform(0.10, 0.30)], np.float32).reshape(1, 1, 3)
                alpha = haze * (0.45 + 0.55 * radius2)
                pair = [np.clip((x * (1.0 - alpha) + water_bgr * alpha)
                                * (1.0 - vignette * radius2), 0.0, 1.0)
                        for x in pair]
                record['water'] = dict(haze=haze, vignette=vignette,
                                       water_bgr=water_bgr.ravel().tolist())

            pair_u8 = [np.rint(x * 255.0).astype(np.uint8) for x in pair]
            if 'blur' in selected:
                kernel_size = int(rng.choice([3, 5, 7]))
                if bool(rng.integers(0, 2)):
                    sigma = float(rng.uniform(0.45, 1.8))
                    pair_u8 = [cv2.GaussianBlur(x, (kernel_size, kernel_size), sigma)
                               for x in pair_u8]
                    record['blur'] = dict(kind='gaussian', kernel=kernel_size, sigma=sigma)
                else:
                    angle = float(rng.uniform(-35.0, 35.0))
                    kernel = motion_kernel(kernel_size, angle)
                    pair_u8 = [cv2.filter2D(x, -1, kernel) for x in pair_u8]
                    record['blur'] = dict(kind='motion', kernel=kernel_size, angle_deg=angle)

            if 'degrade' in selected:
                sigma = float(rng.uniform(1.0, 7.0))
                quality = int(rng.integers(72, 97))
                degraded = []
                for x in pair_u8:
                    noisy = np.clip(x.astype(np.float32) + rng.normal(0, sigma, x.shape),
                                    0, 255).astype(np.uint8)
                    ok, encoded = cv2.imencode('.jpg', noisy,
                                               [cv2.IMWRITE_JPEG_QUALITY, quality])
                    if not ok:
                        raise RuntimeError('JPEG augmentation failed')
                    degraded.append(cv2.imdecode(encoded, cv2.IMREAD_COLOR))
                pair_u8 = degraded
                record['degrade'] = dict(noise_sigma=sigma, jpeg_quality=quality)
            return pair_u8[0], pair_u8[1], record


        def replace_with_hardlink(source, destination):
            source, destination = Path(source), Path(destination)
            if destination.exists() or destination.is_symlink():
                destination.unlink()
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)


        def augmented_scene_is_ready():
            info_path = REAL_SCENE_DIR / 'dataset_info.json'
            manifest_path = REAL_SCENE_DIR / 'manifest.jsonl'
            if not info_path.is_file() or not manifest_path.is_file():
                return False
            try:
                info = json.loads(info_path.read_text(encoding='utf-8'))
                rows = [line for line in manifest_path.read_text(encoding='utf-8').splitlines()
                        if line.strip()]
            except (OSError, ValueError):
                return False
            return (
                info.get('augmentation_version') == AUGMENTATION_VERSION
                and info.get('variant_count') == REAL_VARIANT_COUNT
                and len(rows) == REAL_VARIANT_COUNT
                and all(
                    (REAL_SCENE_DIR / f'frame_{index:06d}/left.png').is_file()
                    and (REAL_SCENE_DIR / f'frame_{index:06d}/right.png').is_file()
                    for index in range(1, REAL_VARIANT_COUNT + 1)
                )
            )


        def build_augmented_real36_scene():
            REAL_SCENE_DIR.mkdir(parents=True, exist_ok=True)
            shared = REAL_SCENE_DIR / '_shared'
            shared.mkdir(parents=True, exist_ok=True)
            rig = read_physical_rig(CAMERA_CONFIG)
            left = cv2.imread(str(REAL_SOURCE_DIR / '_rectified/left.png'), cv2.IMREAD_COLOR)
            right = cv2.imread(str(REAL_SOURCE_DIR / '_rectified/right.png'), cv2.IMREAD_COLOR)
            if left is None or right is None:
                raise RuntimeError('cannot read the rectified Real06/36 stereo pair')
            expected_hw = (rig['image_size'][1], rig['image_size'][0])
            if left.shape[:2] != expected_hw or right.shape[:2] != expected_hw:
                raise ValueError(f'Real06/36 shape mismatch: {left.shape}, {right.shape}, {expected_hw}')

            depth = np.load(REAL_SOURCE_DIR / '_simulation_ground_truth/depth_gt_m.npy').astype(np.float32)
            disparity = np.load(REAL_SOURCE_DIR / '_simulation_ground_truth/disparity_gt.npy').astype(np.float32)
            valid_u8 = cv2.imread(
                str(REAL_SOURCE_DIR / '_simulation_ground_truth/valid_mask.png'),
                cv2.IMREAD_GRAYSCALE)
            if depth.shape != expected_hw or disparity.shape != expected_hw or valid_u8.shape != expected_hw:
                raise ValueError('registered Real06/36 GT arrays do not match the rectified pair')
            valid = ((valid_u8 > 0) & np.isfinite(depth) & np.isfinite(disparity)
                     & (depth > 0) & (disparity > 0))
            depth = np.where(valid, depth, np.nan).astype(np.float32)
            disparity = np.where(valid, disparity, np.nan).astype(np.float32)
            valid_255 = valid.astype(np.uint8) * 255
            np.save(shared / 'depth_left.npy', depth)
            np.save(shared / 'disparity_gt.npy', disparity)
            if not cv2.imwrite(str(shared / 'semantic_valid_left.png'), valid_255):
                raise RuntimeError('failed to write the Real06/36 validity mask')
            (shared / 'ultrasonic.json').write_text(
                json.dumps({'sensors': []}, indent=2), encoding='utf-8')

            rig_json = {
                'K_left': rig['K_left'].tolist(),
                'K_right': rig['K_right'].tolist(),
                'baseline_m': rig['baseline_m'],
                'image_size': list(rig['image_size']),
            }
            (REAL_SCENE_DIR / 'rig_config.json').write_text(
                json.dumps(rig_json, indent=2), encoding='utf-8')

            manifest_rows, preview_tiles = [], []
            for variant_index in range(REAL_VARIANT_COUNT):
                frame_id = f'frame_{variant_index + 1:06d}'
                frame_dir = REAL_SCENE_DIR / frame_id
                frame_dir.mkdir(parents=True, exist_ok=True)
                left_aug, right_aug, aug_record = apply_real36_augmentation(
                    left, right, variant_index)
                if not cv2.imwrite(str(frame_dir / 'left.png'), left_aug):
                    raise RuntimeError(f'failed to write {frame_dir / "left.png"}')
                if not cv2.imwrite(str(frame_dir / 'right.png'), right_aug):
                    raise RuntimeError(f'failed to write {frame_dir / "right.png"}')
                for filename in ('depth_left.npy', 'disparity_gt.npy',
                                 'semantic_valid_left.png', 'ultrasonic.json'):
                    replace_with_hardlink(shared / filename, frame_dir / filename)
                metadata = {
                    'source': 'physical Real06/36 with registered simulation reference',
                    'target_frame_supervision': True,
                    'augmentation_index': variant_index,
                    'augmentation': aug_record,
                }
                (frame_dir / 'metadata.json').write_text(
                    json.dumps(metadata, indent=2), encoding='utf-8')
                manifest_rows.append({'frame_id': frame_id, **metadata})
                if variant_index < 12:
                    thumb = cv2.resize(left_aug, (320, 180), interpolation=cv2.INTER_AREA)
                    cv2.putText(thumb, f'{variant_index:03d}: ' + '+'.join(aug_record['operations']),
                                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                                (255, 255, 255), 1, cv2.LINE_AA)
                    preview_tiles.append(thumb)

            (REAL_SCENE_DIR / 'manifest.jsonl').write_text(
                ''.join(json.dumps(row, ensure_ascii=False) + chr(10)
                        for row in manifest_rows), encoding='utf-8')
            trainable_valid = valid & (np.abs(disparity) < MAX_DISP)
            info = {
                'augmentation_version': AUGMENTATION_VERSION,
                'variant_count': REAL_VARIANT_COUNT,
                'target_frame': 'Real06/36',
                'target_frame_is_in_training_and_evaluation': True,
                'valid_pixels': int(valid.sum()),
                'disparity_supervised_pixels_below_max_disp': int(trainable_valid.sum()),
                'max_disp_px': MAX_DISP,
                'geometric_augmentation': False,
                'reason': 'preserve rectified horizontal-disparity supervision',
                'rig': rig_json,
            }
            (REAL_SCENE_DIR / 'dataset_info.json').write_text(
                json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
            preview = np.vstack([
                np.hstack(preview_tiles[row:row + 4]) for row in range(0, 12, 4)
            ])
            preview_path = OUTPUT_ROOT / 'real36_augmentation_preview.jpg'
            cv2.imwrite(str(preview_path), preview)
            print('[real36] built', REAL_VARIANT_COUNT, 'variants at', REAL_SCENE_DIR)
            print('[real36] preview:', preview_path)
            print(json.dumps(info, indent=2))


        if augmented_scene_is_ready():
            print('[real36] reusing deterministic augmented scene:', REAL_SCENE_DIR)
        else:
            build_augmented_real36_scene()
        """
    ),
    _markdown(
        """
        ## 5. Backbone/BCA helpers

        The validation report uses metric depth (MAE, RMSE, Bad 0.3 m,
        mean signed error, and delta accuracy), not disparity error.
        """
    ),
    _code(
        r"""
        from core.dataset.oceansim_uw import OceanSimUW, uw_collate_fn
        from core.underwater_stereo import UnderwaterStereo
        from core.utils.utils import InputPadder
        from core.uw.losses import loss_beam, loss_cov, loss_fly
        import tools.train_vas as train_vas_utils


        def seed_everything(seed):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)


        def build_model_args():
            return Namespace(
                save_numpy=False,
                mixed_precision=False,
                encoder='vitl',
                hidden_dims=[128, 128, 128],
                corr_implementation='reg',
                shared_backbone=False,
                corr_levels=2,
                corr_radius=4,
                n_downsample=2,
                slow_fast_gru=False,
                n_gru_layers=3,
                max_disp=MAX_DISP,
                valid_iters=VALID_ITERS,
                uw_mode=bool(UW.mode),
                W_a=float(UW.W_a),
                uw_tau=float(UW.tau),
                uw_huber_delta=float(UW.huber_delta),
                uw_irls_iters=int(UW.irls_iters),
                vas_enabled=False,
                vgci_enabled=False,
            )


        def freeze_module(module):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
            module.eval()


        def apply_backbone_freeze_policy(model):
            # Preserve the continuation policy already used for the 11k source.
            for module in (
                model.mono_encoder,
                model.mono_decoder,
                model.semantic_decoder,
                model.feat_transfer,
            ):
                freeze_module(module)


        def set_backbone_train_mode(model):
            model.train()
            # model.train() is recursive, so re-assert eval mode for frozen parts.
            for module in (
                model.mono_encoder,
                model.mono_decoder,
                model.semantic_decoder,
                model.feat_transfer,
            ):
                module.eval()


        def build_optimizer(model):
            feat_ids = {id(p) for p in model.feat_decoder.parameters()}
            feat_params = [p for p in model.feat_decoder.parameters() if p.requires_grad]
            rest_params = [
                p for p in model.parameters()
                if p.requires_grad and id(p) not in feat_ids
            ]
            if not feat_params or not rest_params:
                raise RuntimeError('Unexpected empty optimizer group.')
            return optim.AdamW(
                [
                    {'params': feat_params, 'lr': LR_FEAT_DECODER},
                    {'params': rest_params, 'lr': LR},
                ],
                weight_decay=WEIGHT_DECAY,
                eps=1e-8,
            )


        def pad_and_shift_K(image1, image2, K_left_orig):
            padder = InputPadder(image1.shape, divis_by=32)
            image1_p, image2_p = padder.pad(image1, image2)
            K_left = K_left_orig.clone()
            K_left[:, 0, 2] += float(padder._pad[0])
            K_left[:, 1, 2] += float(padder._pad[2])
            return padder, image1_p, image2_p, K_left


        def to_cuda(batch):
            return {
                key: value.to('cuda', non_blocking=True) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }


        def sequence_disp_loss(disp_preds, init_disp, disp_gt, valid_disp):
            n_pred = max(len(disp_preds), 1)
            valid = (valid_disp >= 0.5) & torch.isfinite(disp_gt) & (disp_gt.abs() < MAX_DISP)
            total = torch.zeros((), device=disp_gt.device, dtype=disp_gt.dtype)
            if init_disp is not None:
                mask = valid & torch.isfinite(init_disp)
                if mask.any():
                    total = total + F.smooth_l1_loss(init_disp[mask], disp_gt[mask])
            epe_last = None
            for index, prediction in enumerate(disp_preds):
                weight = (LOSS.gamma ** (15 / max(n_pred - 1, 1))) ** (n_pred - index - 1)
                error = (prediction - disp_gt).abs()
                mask = valid & torch.isfinite(error)
                if mask.any():
                    total = total + weight * error[mask].mean()
                if index == len(disp_preds) - 1 and mask.any():
                    epe_last = float(error[mask].mean().detach())
            return total, epe_last


        def semantic_validity_support(semantic_logits):
            # Class 0 is invalid water; the complement is valid-surface support.
            return 1.0 - torch.softmax(semantic_logits.float(), dim=1)[:, 0:1]


        @torch.no_grad()
        def validate_depth(model, val_loader, max_batches=None, use_vgci=False):
            model.eval()
            totals = dict(n=0, abs=0.0, sq=0.0, bad03=0.0, signed=0.0,
                          delta1=0.0, delta2=0.0, delta3=0.0)
            fit_status = {}
            for batch_index, batch in enumerate(val_loader):
                if max_batches is not None and batch_index >= max_batches:
                    break
                b = to_cuda(batch)
                padder, image1_p, image2_p, K_left = pad_and_shift_K(
                    b['image1'], b['image2'], b['K_left'])
                forward_kwargs = dict(
                    ultrasonic=b['ultrasonic'], K_left=K_left,
                    baseline_m=b['baseline_m'])
                if use_vgci:
                    validity = F.pad(
                        b['valid_gt'].float(), padder._pad, value=0.0)
                    forward_kwargs.update(
                        apply_vas=False, apply_msc=False,
                        vgci_validity=validity,
                        vgci_strength=VGCI_STRENGTH,
                        vgci_gamma=VGCI_GAMMA,
                    )
                output = model(
                    image1_p, image2_p, iters=VALID_ITERS, test_mode=True,
                    **forward_kwargs,
                )
                for status in output.get('uw_fit_status') or []:
                    fit_status[status] = fit_status.get(status, 0) + 1
                disp = padder.unpad(output['disp_preds'][-1]).float()
                batch_size = disp.shape[0]
                fx = b['K_left'][:, 0, 0].view(batch_size, 1, 1, 1)
                baseline = b['baseline_m'].view(batch_size, 1, 1, 1)
                depth = (fx * baseline) / disp.clamp_min(1.0)
                gt = b['depth_gt'].float()
                valid = b['valid_depth'].bool() & torch.isfinite(depth) & torch.isfinite(gt)
                if not valid.any():
                    continue
                pred_v = depth[valid].clamp_min(1e-6)
                gt_v = gt[valid].clamp_min(1e-6)
                signed = pred_v - gt_v
                absolute = signed.abs()
                ratio = torch.maximum(pred_v / gt_v, gt_v / pred_v)
                count = int(valid.sum())
                totals['n'] += count
                totals['abs'] += float(absolute.sum())
                totals['sq'] += float((signed.square()).sum())
                totals['bad03'] += float((absolute > 0.3).sum())
                totals['signed'] += float(signed.sum())
                totals['delta1'] += float((ratio < 1.25).sum())
                totals['delta2'] += float((ratio < 1.25**2).sum())
                totals['delta3'] += float((ratio < 1.25**3).sum())
            n = max(totals['n'], 1)
            metrics = {
                'MAE_m': totals['abs'] / n,
                'RMSE_m': (totals['sq'] / n) ** 0.5,
                'Bad_0.3_m': totals['bad03'] / n,
                'Mean_signed_m': totals['signed'] / n,
                'delta1': totals['delta1'] / n,
                'delta2': totals['delta2'] / n,
                'delta3': totals['delta3'] / n,
                'valid_pixels': totals['n'],
                'fit_status': fit_status,
            }
            set_backbone_train_mode(model)
            return metrics


        def atomic_torch_save(payload, path):
            path = Path(path)
            is_drive_target = str(path).startswith(str(PROJECT_ROOT) + os.sep)
            if not is_drive_target:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(path.suffix + '.tmp')
                torch.save(payload, temporary)
                os.replace(temporary, path)
                return path

            # Serialize on the VM disk first. If Drive disconnects while rsync
            # writes the remote partial, the complete local file remains usable.
            local_path = (
                LOCAL_BACKBONE_RESUME_CKPT
                if path == BACKBONE_RESUME_CKPT
                else LOCAL_CHECKPOINT_DIR / path.name
            )
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_temporary = local_path.with_suffix(local_path.suffix + '.tmp')
            torch.save(payload, local_temporary)
            os.replace(local_temporary, local_path)
            copy_file_resumable(local_path, path, max_attempts=5, force=True)
            if path != BACKBONE_RESUME_CKPT and local_path.exists():
                local_path.unlink()
            return path


        def append_jsonl(path, row):
            with Path(path).open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + chr(10))


        def move_optimizer_state_to_cuda(optimizer):
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.to('cuda')


        print('backbone helpers ready')
        """
    ),
    _markdown(
        """
        ## 6. Initialize or resume target-frame adaptation

        `PoolRealBatchSampler` makes the mixture explicit: every four-sample
        batch contains three Pool_1 frames and one Real06/36 variant. The real
        scene is opened in `all` mode and then marked as training-only so none
        of its 160 variants is withheld and the normal deterministic crop is
        still applied. Validation contains Pool_1 only.
        """
    ),
    _code(
        r"""
        seed_everything(SEED)
        gc.collect()
        torch.cuda.empty_cache()

        pool_train_ds = OceanSimUW(
            root=DATASET_ROOT, mode='train', val_ratio=VAL_RATIO,
            scenes=POOL_SCENES, seed=SEED, train_crop_hw=TRAIN_CROP_HW,
            verify_frame_paths=False, read_retries=5,
        )
        real_train_ds = OceanSimUW(
            root=REAL_RUNTIME_ROOT, mode='all', val_ratio=VAL_RATIO,
            scenes=(REAL_SCENE,), seed=SEED, train_crop_hw=TRAIN_CROP_HW,
            verify_frame_paths=True, read_retries=2,
        )
        # `all` kept every variant while this switch enables training crops.
        real_train_ds.mode = 'train'
        real_eval_ds = OceanSimUW(
            root=REAL_RUNTIME_ROOT, mode='all', val_ratio=VAL_RATIO,
            scenes=(REAL_SCENE,), seed=SEED,
            verify_frame_paths=True, read_retries=2,
        )
        val_ds = OceanSimUW(
            root=DATASET_ROOT, mode='val', val_ratio=VAL_RATIO,
            scenes=POOL_SCENES, seed=SEED,
            verify_frame_paths=False, read_retries=5,
        )
        assert tuple(pool_train_ds.scene_names) == POOL_SCENES, pool_train_ds.scene_names
        assert tuple(real_train_ds.scene_names) == (REAL_SCENE,), real_train_ds.scene_names
        assert tuple(val_ds.scene_names) == POOL_SCENES, val_ds.scene_names
        assert len(real_train_ds) == REAL_VARIANT_COUNT
        assert BATCH_SIZE == POOL_SAMPLES_PER_BATCH + REAL_SAMPLES_PER_BATCH


        class PoolRealBatchSampler(Sampler):
            def __init__(self, pool_size, real_size, epoch):
                self.pool_size = int(pool_size)
                self.real_size = int(real_size)
                self.epoch = int(epoch)
                self.batch_count = math.ceil(self.pool_size / POOL_SAMPLES_PER_BATCH)

            def __len__(self):
                return self.batch_count

            @staticmethod
            def repeated_permutations(size, count, generator):
                values = []
                while len(values) < count:
                    values.extend(torch.randperm(size, generator=generator).tolist())
                return values[:count]

            def __iter__(self):
                generator = torch.Generator()
                generator.manual_seed(SEED + 1_000_003 * self.epoch)
                pool_count = self.batch_count * POOL_SAMPLES_PER_BATCH
                pool_indices = self.repeated_permutations(
                    self.pool_size, pool_count, generator)
                real_indices = self.repeated_permutations(
                    self.real_size, self.batch_count * REAL_SAMPLES_PER_BATCH, generator)
                real_offset = self.pool_size
                for batch_index in range(self.batch_count):
                    p0 = batch_index * POOL_SAMPLES_PER_BATCH
                    r0 = batch_index * REAL_SAMPLES_PER_BATCH
                    batch = pool_indices[p0:p0 + POOL_SAMPLES_PER_BATCH]
                    batch += [real_offset + index for index in
                              real_indices[r0:r0 + REAL_SAMPLES_PER_BATCH]]
                    order = torch.randperm(len(batch), generator=generator).tolist()
                    yield [batch[index] for index in order]


        mixed_train_ds = ConcatDataset([pool_train_ds, real_train_ds])

        def make_train_loader(epoch):
            pool_train_ds.set_epoch(epoch)
            real_train_ds.set_epoch(epoch)
            batch_sampler = PoolRealBatchSampler(
                len(pool_train_ds), len(real_train_ds), epoch)
            return DataLoader(
                mixed_train_ds, batch_sampler=batch_sampler,
                num_workers=NUM_WORKERS, pin_memory=True,
                collate_fn=uw_collate_fn,
            )

        val_loader = DataLoader(
            val_ds, batch_size=1, shuffle=False, num_workers=2,
            pin_memory=True, drop_last=False, collate_fn=uw_collate_fn,
        )
        # frame_000001 is the unmodified rectified Real06/36 stereo pair.
        real36_eval_loader = DataLoader(
            Subset(real_eval_ds, [0]), batch_size=1, shuffle=False,
            num_workers=0, pin_memory=True, collate_fn=uw_collate_fn,
        )
        steps_per_epoch = len(make_train_loader(0))
        if steps_per_epoch <= 0:
            raise RuntimeError('Pool_1 training split is smaller than one batch.')
        probe = next(iter(make_train_loader(0)))
        probe_real = sum(scene == REAL_SCENE for scene in probe['scene'])
        if probe_real != REAL_SAMPLES_PER_BATCH:
            raise RuntimeError(f'batch mixing audit failed: real samples={probe_real}')
        del probe
        print(f'[data] Pool_1 train={len(pool_train_ds)}; Real06/36 variants={len(real_train_ds)}; '
              f'Pool_1 val={len(val_ds)}; updates/epoch={steps_per_epoch}')
        print(f'[data] exact batch mixture: {POOL_SAMPLES_PER_BATCH} Pool_1 + '
              f'{REAL_SAMPLES_PER_BATCH} Real06/36')

        model_args = build_model_args()
        model = UnderwaterStereo(model_args)
        resume_payload = None
        resume_load_path = None
        if LOCAL_BACKBONE_RESUME_CKPT.exists():
            resume_load_path = LOCAL_BACKBONE_RESUME_CKPT
        elif BACKBONE_RESUME_CKPT.exists():
            resume_load_path = copy_file_resumable(
                BACKBONE_RESUME_CKPT, LOCAL_BACKBONE_RESUME_CKPT,
                max_attempts=5, force=True)
        if resume_load_path is not None:
            print('[resume] loading local cache:', resume_load_path)
            resume_payload = train_vas_utils.torch_load(torch, resume_load_path)
            resume_source = str(resume_payload.get('source_checkpoint', '')).replace(chr(92), '/')
            source_rel = DRIVE_SOURCE_BACKBONE_CKPT.relative_to(PROJECT_ROOT).as_posix()
            # Older runs stored the absolute Drive path. The complete checkpoint
            # path within the project still identifies the original source run.
            matches_drive_source = (resume_source == source_rel or
                                    resume_source.endswith('/' + source_rel))
            matches_cache_source = resume_source == SOURCE_BACKBONE_CKPT.as_posix()
            if not (matches_drive_source or matches_cache_source):
                raise RuntimeError('resume checkpoint belongs to a different source experiment')
            missing, unexpected = model.load_state_dict(
                resume_payload['model_state_dict'], strict=False)
            print(f'[resume] model missing={len(missing)} unexpected={len(unexpected)}')
        else:
            print('[fresh] loading completed Pool_1 11k source:', SOURCE_BACKBONE_CKPT)
            train_vas_utils.load_stereo_checkpoint(torch, model, SOURCE_BACKBONE_CKPT)

        apply_backbone_freeze_policy(model)
        model.to('cuda')
        set_backbone_train_mode(model)
        optimizer = build_optimizer(model)
        def lr_factor(step):
            progress = min(max(float(step) / max(ADAPT_STEPS, 1), 0.0), 1.0)
            return MIN_LR_FACTOR + 0.5 * (1.0 - MIN_LR_FACTOR) * (
                1.0 + math.cos(math.pi * progress))

        # LambdaLR preserves the 10:1 ratio between the main and feature-decoder
        # learning rates throughout the low-LR continuation.
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        scaler_enabled = amp_dtype == torch.float16
        try:
            scaler = torch.amp.GradScaler('cuda', enabled=scaler_enabled)
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

        adapt_step = 0
        if resume_payload is not None:
            optimizer.load_state_dict(resume_payload['optimizer_state_dict'])
            move_optimizer_state_to_cuda(optimizer)
            scheduler.load_state_dict(resume_payload['scheduler_state_dict'])
            if resume_payload.get('scaler_state_dict'):
                scaler.load_state_dict(resume_payload['scaler_state_dict'])
            adapt_step = int(resume_payload['adapt_step'])
            if 'torch_rng' in resume_payload:
                torch.set_rng_state(resume_payload['torch_rng'])
            if 'cuda_rng' in resume_payload:
                torch.cuda.set_rng_state_all(resume_payload['cuda_rng'])
            del resume_payload
            gc.collect()
            print(f'[resume] completed adaptation updates={adapt_step}/{ADAPT_STEPS} '
                  f'(global step={SOURCE_STEP + adapt_step})')
        else:
            print('[fresh] optimizer/scheduler initialized for low-LR continuation')

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(f'[model] trainable={trainable/1e6:.2f}M / total={total_params/1e6:.2f}M')
        print('[amp]', amp_dtype, 'GradScaler enabled:', scaler_enabled)
        """
    ),
    _markdown(
        """
        ## 7. Run the 200-update target-frame adaptation

        The 11k source step remains in every checkpoint. Before update 1, the
        notebook records both the Pool_1 metric and the unmodified Real06/36
        metric with GT-guided VGCI. The same pair is evaluated again at 50,
        100, and 200 updates. This makes target-frame gain and Pool_1 retention
        visible instead of selecting a checkpoint from target error alone.
        """
    ),
    _code(
        r"""
        def backbone_resume_payload():
            return {
                'schema': 'real36_target_adapt_resume_v1',
                'source_checkpoint': str(DRIVE_SOURCE_BACKBONE_CKPT),
                'source_runtime_cache': str(SOURCE_BACKBONE_CKPT),
                'source_step': SOURCE_STEP,
                'adapt_step': adapt_step,
                'global_step': SOURCE_STEP + adapt_step,
                'adapt_steps_planned': ADAPT_STEPS,
                'training_scenes': [*POOL_SCENES, REAL_SCENE],
                'target_frame': 'Real06/36',
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all(),
                'model_args': vars(model_args),
                'training_config': {
                    'train_crop_hw': list(TRAIN_CROP_HW),
                    'batch_size': BATCH_SIZE,
                    'batch_mixture': {
                        'pool1': POOL_SAMPLES_PER_BATCH,
                        'real06_36': REAL_SAMPLES_PER_BATCH,
                    },
                    'real_variant_count': REAL_VARIANT_COUNT,
                    'augmentation_version': AUGMENTATION_VERSION,
                    'geometric_augmentation': False,
                    'lr': LR,
                    'lr_feat_decoder': LR_FEAT_DECODER,
                    'weight_decay': WEIGHT_DECAY,
                    'loss_weights': vars(LOSS),
                    'hac': vars(UW),
                },
            }


        def inference_checkpoint_payload(pool1_metrics, real36_metrics):
            return {
                'schema': 'real36_target_adapt_model_v1',
                'source_checkpoint': str(DRIVE_SOURCE_BACKBONE_CKPT),
                'source_runtime_cache': str(SOURCE_BACKBONE_CKPT),
                'source_step': SOURCE_STEP,
                'adapt_step': adapt_step,
                'global_step': SOURCE_STEP + adapt_step,
                'training_scenes': [*POOL_SCENES, REAL_SCENE],
                'target_frame': 'Real06/36',
                'target_frame_is_in_training_and_evaluation': True,
                'model_state_dict': model.state_dict(),
                'model_args': vars(model_args),
                'pool1_depth_validation': pool1_metrics,
                'real06_36_gt_vgci_depth_evaluation': real36_metrics,
                'vgci': {'strength': VGCI_STRENGTH, 'gamma': VGCI_GAMMA,
                         'validity_source': 'registered GT mask'},
                'training_config': backbone_resume_payload()['training_config'],
            }


        if adapt_step == 0 and not SOURCE_METRICS_JSON.exists():
            print('[baseline] evaluating the unchanged 11k source ...')
            source_metrics = {
                'pool1_bca_depth': validate_depth(
                    model, val_loader, max_batches=PERIODIC_VAL_BATCHES),
                'real06_36_gt_vgci_depth': validate_depth(
                    model, real36_eval_loader, use_vgci=True),
            }
            SOURCE_METRICS_JSON.write_text(
                json.dumps(source_metrics, ensure_ascii=False, indent=2),
                encoding='utf-8')
            append_jsonl(BACKBONE_LOG, {
                'adapt_step': 0, 'global_step': SOURCE_STEP,
                'source_metrics': source_metrics,
            })
            print('[baseline]', json.dumps(source_metrics, indent=2))


        def run_backbone_adaptation():
            global adapt_step
            started = time.time()
            try:
                while adapt_step < ADAPT_STEPS:
                    epoch = adapt_step // steps_per_epoch
                    batch_offset = adapt_step % steps_per_epoch
                    loader = make_train_loader(epoch)
                    iterator = iter(loader)
                    for _ in range(batch_offset):
                        next(iterator)
                    set_backbone_train_mode(model)
                    for batch_index in range(batch_offset, steps_per_epoch):
                        if adapt_step >= ADAPT_STEPS:
                            break
                        batch = next(iterator)
                        b = to_cuda(batch)
                        padder, image1_p, image2_p, K_left = pad_and_shift_K(
                            b['image1'], b['image2'], b['K_left'])
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast('cuda', dtype=amp_dtype):
                            output = model(
                                image1_p, image2_p, iters=TRAIN_ITERS,
                                test_mode=False, ultrasonic=b['ultrasonic'],
                                K_left=K_left, baseline_m=b['baseline_m'],
                            )
                            disp_preds = [padder.unpad(d) for d in output['disp_preds']]
                            init_disp = output.get('init_disp')
                            init_disp = padder.unpad(init_disp) if init_disp is not None else None
                            semantic_logits = padder.unpad(output['semantic_logits'])
                            L_disp, epe = sequence_disp_loss(
                                disp_preds, init_disp, b['disp_gt'], b['valid_disp'].float())

                            disp_final = disp_preds[-1]
                            batch_size = disp_final.shape[0]
                            fx = b['K_left'][:, 0, 0].view(batch_size, 1, 1, 1)
                            baseline = b['baseline_m'].view(batch_size, 1, 1, 1)
                            depth_final = (fx * baseline) / disp_final.clamp_min(1.0)
                            validity = semantic_validity_support(semantic_logits).to(disp_final.dtype)
                            L_beam = loss_beam(
                                D=depth_final, V=validity, K_left=b['K_left'],
                                cones=b['ultrasonic'], cone_proj_depth=depth_final.detach(),
                                tau=UW.tau, huber_delta=UW.huber_delta,
                            )
                            L_fly = loss_fly(
                                D=depth_final, V=validity, K_left=b['K_left'],
                                cones=b['ultrasonic'], cone_proj_depth=depth_final.detach(),
                            )
                            L_cov = loss_cov(
                                V=validity, K_left=b['K_left'],
                                cones=b['ultrasonic'], cone_proj_depth=depth_final.detach(),
                            )
                            total = (
                                LOSS.lambda_disp * L_disp
                                + LOSS.lambda_beam * L_beam
                                + LOSS.lambda_fly * L_fly
                                + LOSS.lambda_cov * L_cov
                            )

                        if not torch.isfinite(total):
                            raise FloatingPointError(
                                f'non-finite loss at adaptation update {adapt_step + 1}')
                        scaler.scale(total).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad],
                            GRAD_CLIP_NORM,
                        )
                        scaler.step(optimizer)
                        scaler.update()
                        scheduler.step()
                        adapt_step += 1
                        global_step = SOURCE_STEP + adapt_step

                        if adapt_step == 1 or adapt_step % LOG_EVERY == 0:
                            row = {
                                'adapt_step': adapt_step,
                                'global_step': global_step,
                                'epoch': epoch,
                                'L_disp': float(L_disp.detach()),
                                'L_beam': float(L_beam.detach()),
                                'L_fly': float(L_fly.detach()),
                                'L_cov': float(L_cov.detach()),
                                'total': float(total.detach()),
                                'train_disp_epe_px': epe,
                                'fit_status': output.get('uw_fit_status'),
                                'lr_feat_decoder': optimizer.param_groups[0]['lr'],
                                'lr_main': optimizer.param_groups[1]['lr'],
                                'elapsed_min': (time.time() - started) / 60.0,
                            }
                            append_jsonl(BACKBONE_LOG, row)
                            print(f"[adapt {adapt_step:4d}/{ADAPT_STEPS}] "
                                  f"disp={row['L_disp']:.4f} beam={row['L_beam']:.4f} "
                                  f"fly={row['L_fly']:.4f} cov={row['L_cov']:.4f} "
                                  f"total={row['total']:.4f} lr={row['lr_main']:.2e}")

                        if adapt_step % SAVE_EVERY == 0:
                            atomic_torch_save(backbone_resume_payload(), BACKBONE_RESUME_CKPT)
                            print('[checkpoint] updated', BACKBONE_RESUME_CKPT)

                        if adapt_step % VAL_EVERY == 0:
                            pool1_metrics = validate_depth(
                                model, val_loader, max_batches=PERIODIC_VAL_BATCHES)
                            real36_metrics = validate_depth(
                                model, real36_eval_loader, use_vgci=True)
                            append_jsonl(BACKBONE_LOG, {
                                'adapt_step': adapt_step,
                                'global_step': global_step,
                                'pool1_bca_depth_validation': pool1_metrics,
                                'real06_36_gt_vgci_depth_evaluation': real36_metrics,
                            })
                            print('[Pool_1 BCA depth validation]',
                                  json.dumps(pool1_metrics, indent=2))
                            print('[Real06/36 GT-VGCI target-frame evaluation]',
                                  json.dumps(real36_metrics, indent=2))
                            if adapt_step in SAVE_MILESTONES:
                                milestone_path = BACKBONE_DIR / (
                                    f'real36_target_step_{global_step:06d}.pth')
                                atomic_torch_save(
                                    inference_checkpoint_payload(
                                        pool1_metrics, real36_metrics),
                                    milestone_path,
                                )
                                print('[milestone checkpoint]', milestone_path)
            except KeyboardInterrupt:
                print('[interrupt] saving an exact resumable checkpoint ...')
                atomic_torch_save(backbone_resume_payload(), BACKBONE_RESUME_CKPT)
                print('[interrupt] saved:', BACKBONE_RESUME_CKPT)
                raise


        if adapt_step < ADAPT_STEPS:
            run_backbone_adaptation()
        else:
            print('[skip] requested backbone adaptation is already complete.')

        atomic_torch_save(backbone_resume_payload(), BACKBONE_RESUME_CKPT)
        final_pool1_metrics = validate_depth(
            model, val_loader, max_batches=FINAL_VAL_BATCHES)
        final_real36_metrics = validate_depth(
            model, real36_eval_loader, use_vgci=True)
        final_metrics = {
            'pool1_bca_depth_validation': final_pool1_metrics,
            'real06_36_gt_vgci_target_frame': final_real36_metrics,
        }
        BACKBONE_VAL_JSON.write_text(
            json.dumps(final_metrics, ensure_ascii=False, indent=2), encoding='utf-8')
        atomic_torch_save(
            inference_checkpoint_payload(final_pool1_metrics, final_real36_metrics),
            BACKBONE_FINAL_CKPT)
        print('[done] backbone:', BACKBONE_FINAL_CKPT)
        print('[done] final metrics:', json.dumps(final_metrics, indent=2))
        """
    ),
    _markdown(
        """
        ## 8. Export the evaluation hand-off manifest

        No VAS is trained here. The later real-scene notebook should load this
        adapted backbone and continue using the registered GT validity mask for
        VGCI, exactly as it does for the existing Pool_1 11k comparison. The
        hand-off explicitly labels the result as target-frame adaptation.
        """
    ),
    _code(
        r"""
        if not BACKBONE_FINAL_CKPT.exists():
            raise FileNotFoundError(BACKBONE_FINAL_CKPT)
        if not BACKBONE_VAL_JSON.exists():
            raise FileNotFoundError(BACKBONE_VAL_JSON)

        manifest = {
            'schema': 'real36_target_adapt_handoff_v1',
            'method': 'HAC + BCA + VGCI (Real06/36 target-frame adapted)',
            'interpretation': 'supervised target-frame adaptation / overfitting upper bound',
            'not_evidence_of': 'held-out sim-to-real generalization',
            'source_global_step': SOURCE_STEP,
            'target_global_step': SOURCE_STEP + ADAPT_STEPS,
            'adaptation_steps': ADAPT_STEPS,
            'training_scenes': [*POOL_SCENES, REAL_SCENE],
            'pool1_runtime_root': str(DATASET_ROOT),
            'real36_runtime_root': str(REAL_RUNTIME_ROOT),
            'target_frame': 'Real06/36',
            'target_frame_is_in_training_and_evaluation': True,
            'real_variant_count': REAL_VARIANT_COUNT,
            'augmentation_version': AUGMENTATION_VERSION,
            'geometric_augmentation': False,
            'batch_mixture': {
                'pool1': POOL_SAMPLES_PER_BATCH,
                'real06_36': REAL_SAMPLES_PER_BATCH,
            },
            'backbone_checkpoint': str(BACKBONE_FINAL_CKPT),
            'milestone_checkpoints': [
                str(BACKBONE_DIR / f'real36_target_step_{SOURCE_STEP + step:06d}.pth')
                for step in SAVE_MILESTONES
            ],
            'source_backbone_checkpoint': str(DRIVE_SOURCE_BACKBONE_CKPT),
            'source_runtime_cache': str(SOURCE_BACKBONE_CKPT),
            'source_metrics_json': str(SOURCE_METRICS_JSON),
            'final_metrics_json': str(BACKBONE_VAL_JSON),
            'vgci': {
                'strength': VGCI_STRENGTH,
                'gamma': VGCI_GAMMA,
                'validity_source': 'registered GT mask',
            },
            'vas': 'not trained or used in this experiment',
        }
        ADAPT_MANIFEST_PATH.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        print('\nHAND-OFF FILE:', ADAPT_MANIFEST_PATH)
        print('After training, rerun the real-scene comparison notebook with this checkpoint:')
        print(BACKBONE_FINAL_CKPT)
        """
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"name": OUTPUT.name, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.x"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes, {len(cells)} cells)")
