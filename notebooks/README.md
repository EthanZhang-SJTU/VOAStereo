# VOAStereo experiments

For **Underwater Stereo Depth Measurement via Validity-Aware Optical-Acoustic Fusion**, the main training sequence is visual-semantic pretraining, underwater stereo training with acoustic supervision, then compact validity-head training. Open the desired notebook in Jupyter or Colab and review its configuration cell before execution. Set `VOASTEREO_ROOT` to the clone and `VOASTEREO_DATASET_ROOT` to your OceanSim scene directory if automatic discovery does not match your layout. The experiments require locally supplied datasets and checkpoints. [Dataset layout](../core/dataset/oceansim_uw.py) · [Inference setup and weights](../README.md)

## Training

| Stage | Notebook |
| --- | --- |
| Train the visual-semantic prior used to predict surface validity | [P_vis training](training/start_pvis_invalid_training.ipynb) |
| Train the underwater stereo backbone with acoustic scale fitting and beam-cone supervision | [Underwater stereo training](training/start_uw_training.ipynb) |
| Train and compare V, VA, VS and VAS heads on the frozen underwater backbone | [Compact validity heads](training/train_compact_vas_heads.ipynb) |

The two target-frame adaptation notebooks fine-tune on registered target-frame data. Interpret their results as supervised adaptation to that target. [Adaptation from the Pool_1 checkpoint](training/finetune_vgci_bca_pool1.ipynb) · [Adaptation from the 10k checkpoint](training/finetune_vgci_bca_10k_real36_100.ipynb)

## Evaluation and checks

| Question | Notebook |
| --- | --- |
| How does the underwater stereo checkpoint perform on the OceanSim validation split? | [Underwater evaluation](evaluation/eval_uw.ipynb) |
| How does disparity error vary near water–surface boundaries? | [Water-boundary evaluation](evaluation/eval_water_boundary.ipynb) |
| How does changing water-region cost evidence affect estimated object depth? | [Cost leakage audit](evaluation/eval_msc_cost_leakage.ipynb) |
| How sensitive is VGCI to its strength and exponent? | [VGCI calibration](evaluation/eval_vgci_calibration.ipynb) |
| Are the validity head and acoustic stereo components connected as expected? | [Compact VAS integration check](checks/verify_compact_vas_integration.ipynb) · [Acoustic training smoke test](checks/integration_uw_smoketest.ipynb) |

## Inference and visualization

Use the command-line entry point for full VOAStereo predictions on synchronized, rectified stereo images or video. It estimates validity on the first pass, runs cost isolation on the second, and exports metric depth and optional colored PLYs. [Inference script](../tools/infer_underwater.py)

For component analysis, one notebook visualizes the inputs to the VAS head and another exports point clouds from the Full-BCA stereo backbone alone. [VAS cue maps](export/export_vas_cue_maps.ipynb) · [Full-BCA backbone point clouds](export/export_fullbca_pointclouds.ipynb)
