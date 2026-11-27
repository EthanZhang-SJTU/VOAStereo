# VOAStereo

**Underwater Stereo Depth Measurement via Validity-Aware Optical-Acoustic Fusion**

Underwater stereo matching can assign disparity to open water. When those matches enter cost aggregation, they can affect estimates on nearby object surfaces. VOAStereo predicts the probability that each pixel belongs to a visible surface and uses that map to limit the influence of water-region matches during aggregation. Sparse single-beam sonar ranges provide metric information about surfaces within the beam footprint.

The full inference path runs the stereo model twice. The first pass supplies features for the compact validity head, which combines visual-semantic, acoustic and stereo cues (VAS). The second pass applies validity-guided cost isolation (VGCI) before aggregating the matching cost volume. The model outputs refined disparity and predicted validity for each stereo pair. [Model implementation](core/underwater_stereo.py) · [Underwater modules](core/uw)

## Environment and model files

Use Python 3.10 or newer with CUDA-enabled PyTorch and a matching torchvision build. The inference code also imports NumPy, SciPy, OpenCV, Matplotlib and opt-einsum. After installing PyTorch and torchvision for your GPU, install these packages in the same environment.

```shell
python -m pip install numpy scipy opencv-python-headless matplotlib opt-einsum
python tools/infer_underwater.py --help
```

For the training and evaluation notebooks, install Jupyter and use the setup cell in the selected notebook. The underwater training launcher also checks for Pillow, `timm==0.6.13`, tqdm, PyYAML, Hydra, OmegaConf, Accelerate and Weights & Biases.

This source release excludes model weights and datasets. Full inference requires four compatible model files. Paths below are relative to the repository root.

| Model file | Location or command-line option |
| --- | --- |
| Depth Anything V2 ViT-L initialization | `pretrained/depth_anything_v2_vitl.pth` |
| Underwater stereo model trained with beam-cone acoustic supervision | `--full-stereo PATH` |
| Trained visual-semantic head | `--pvis PATH` |
| Trained three-cue compact VAS head | `--vas PATH` |

The default underwater model uses `uw_step_010000.pth`, paired with `pvis_best.pth` and the VAS variant's `vas_best.pth`. The default directories are defined in the [inference script](tools/infer_underwater.py). The stereo initialization used when training the underwater model is configured separately in [train_uw.yaml](config/train_uw.yaml).

## Run on a rectified stereo sequence

Supply synchronized left and right videos, or two image directories whose filenames have matching stems. For example, `left_rect/0003.png` pairs with `right_rect/0003.png`. Both inputs must already be horizontally rectified, with a common focal length in the horizontal direction and a common principal point. Use calibration for the exact input resolution.

```json
{"width":1280,"height":720,"fx":800.0,"fy":800.0,"cx":639.5,"cy":359.5,"baseline_m":0.12}
```

These are illustrative values. Save your rig's rectified calibration in `rectified.json`. The focal lengths and principal point are in pixels. The baseline is in metres.

In `ultrasonic_by_frame.json`, each frame key maps to a list of synchronized sonar returns. Beam origin and direction are expressed in the rectified left-camera frame (X right, Y down, Z forward). The example shows frame 3 of sequence `06`. Here `d_meas` is the measured acoustic range in metres and `theta_half_deg` is the cone half-angle in degrees.

```json
{
  "06/03": [
    {"center_m":[0.02,0.0,0.0],"axis":[0.0,0.0,1.0],"theta_half_deg":6.0,
     "min_range_m":0.02,"max_range_m":3.0,"d_meas":1.2,"omega":1.0}
  ]
}
```

Numeric image stems and zero-based video frame indices use at least two digits in the sonar key (`3` becomes `03`). For a clip, `--video-first-index` sets the original frame index of its first decoded frame. Supply a usable return for every processed pair when using `--sonar`.

```shell
python tools/infer_underwater.py --left left_rect --right right_rect --calibration rectified.json --sonar ultrasonic_by_frame.json --sequence 06 --output results/06 --ply
```

For synchronized videos, pass the left and right video filenames to the same command. To examine the model without measured sonar, replace `--sonar ultrasonic_by_frame.json --sequence 06` with `--without-sonar`.

Each frame produces a float32 NPZ with refined `disparity_px`, axial `depth_m` and `validity_prob`. Geometrically invalid depths are stored as NaN. With `--ply`, the script also exports a colored point cloud in that frame's rectified left-camera coordinates, in metres. By default it includes points with predicted validity of at least 0.5 and depth of at most 50 m. Set `--ply-validity` and `--ply-max-depth-m` to change the cloud selection.

## Training and evaluation

The training workflow starts with the visual-semantic head, trains the underwater stereo backbone with beam-cone acoustic supervision, then trains the compact VAS head on the frozen backbone. The OceanSim loader expects a scene manifest and rig calibration plus per-frame stereo images, depth, disparity, visible-surface labels and sonar observations. [Dataset layout](core/dataset/oceansim_uw.py) · [Training, evaluation and export notebooks](notebooks/README.md)

## Attribution and terms

VOAStereo builds on MonSter and includes a customized Depth Anything V2 module. The MonSter materials are licensed for non-commercial research and education. The repository retains the upstream license and component notices. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

MonSter model is licensed under the MonSter Model License, Copyright © Autel Robotics Co., Ltd. and Huazhong University of Science and Technology. All Rights Reserved.
