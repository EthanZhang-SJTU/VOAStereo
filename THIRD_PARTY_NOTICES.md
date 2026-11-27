# Third-party code and licenses

## Stereo backbone

VOAStereo adapts the stereo backbone from *MonSter: Marry Monodepth to Stereo Unleashes Power* by Junda Cheng and colleagues (CVPR 2025). The underwater implementation in `core/underwater_stereo.py` adds validity-aware cost aggregation and acoustic scale fitting. The MonSter Model License v1.0 permits non-commercial research and educational use and sets conditions on redistribution. The complete agreement and the upstream source are available in the [bundled license](LICENSE) and the [MonSter repository](https://github.com/Junda24/MonSter).

> MonSter model is licensed under the MonSter Model License, Copyright © Autel Robotics Co., Ltd. and Huazhong University of Science and Technology. All Rights Reserved.

The stereo implementation includes the following components inherited through the backbone.

| Component | Source in this release | Upstream and bundled terms |
| --- | --- | --- |
| RAFT and RAFT-Stereo | Recurrent update and sampling utilities in `core/update.py` and `core/utils/utils.py` | [RAFT](https://github.com/princeton-vl/RAFT) · [BSD 3-Clause](third_party_licenses/RAFT-BSD-3-Clause.txt) · [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) · [MIT](third_party_licenses/RAFT-Stereo-MIT.txt) |
| IGEV-Stereo | Geometry encoding in `core/geometry.py`, along with cost-volume and update components | [IGEV](https://github.com/gangweiX/IGEV) · [MIT](third_party_licenses/IGEV-MIT.txt) |
| GwcNet | Group-wise correlation and cost-volume construction in `core/submodule.py` | [GwcNet](https://github.com/xy-guo/GwcNet) · [MIT](third_party_licenses/GwcNet-MIT.txt) |
| AANet | Disparity warping in `core/warp.py` and portions of the refinement implementation | [AANet](https://github.com/haofeixu/aanet) · [Apache License 2.0 with AANet attribution](third_party_licenses/AANet-Apache-2.0.txt) |

The MonSter authors also acknowledge GMStereo in their [upstream acknowledgments](https://github.com/Junda24/MonSter#acknowledgements). [GMStereo / UniMatch](https://github.com/autonomousvision/unimatch)

## Monocular depth and vision transformer

`Depth-Anything-V2-list3/depth_anything_v2/` contains the MonSter adaptation of *Depth Anything V2* by Lihe Yang and colleagues. Its `dpt.py` includes the additional `DepthAnythingV2_decoder` used to extract features for stereo inference. This decoder comes from MonSter's integration. The upstream Depth Anything V2 source ships under Apache License 2.0. [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) · [MonSter decoder source](https://github.com/Junda24/MonSter/blob/main/Depth-Anything-V2-list3/depth_anything_v2/dpt.py) · [Apache License 2.0](third_party_licenses/Apache-2.0.txt)

The encoder in `dinov2.py` and the modules in `dinov2_layers/` derive from DINOv2. Copyright © Meta Platforms, Inc. and affiliates. The upstream comments also credit DINO and PyTorch Image Models (`timm`), including the implementation used for layer scaling. The `timm` project carries the attribution “Copyright 2019 Ross Wightman.” The source files retain their original notices. [DINOv2](https://github.com/facebookresearch/dinov2) · [DINO](https://github.com/facebookresearch/dino) · [PyTorch Image Models license](https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE) · [Apache License 2.0](third_party_licenses/Apache-2.0.txt)

The image preprocessing in `util/transform.py` and feature fusion in `util/blocks.py` include code from MiDaS. Copyright © 2019 Intel ISL (Intel Intelligent Systems Lab). [MiDaS](https://github.com/isl-org/MiDaS) · [MIT license](third_party_licenses/MiDaS-MIT.txt)

## Model weights and data

This source release excludes pretrained weights, VOAStereo training checkpoints and experiment data. When obtaining upstream weights separately, consult the terms for the specific model and checkpoint. [MonSter model license](https://github.com/Junda24/MonSter/blob/main/LICENSE) · [Depth Anything V2 model licenses](https://github.com/DepthAnything/Depth-Anything-V2#license)
