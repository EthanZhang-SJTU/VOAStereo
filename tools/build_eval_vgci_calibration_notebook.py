"""Build the one-click VGCI calibration and confirmation notebook."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/evaluation/eval_vgci_calibration.ipynb"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(True),
    }


cells = [
    md(
        """# VGCI Strength/Gamma Calibration

VGCI is **Validity-Guided Cost Isolation**. Pass A runs the unmodified frozen
stereo backbone and compact VAS once to produce a fixed validity map. Pass B
re-runs stereo and applies VGCI before 3-D aggregation. This notebook reuses
each Pass-A result across all pilot configurations, selects a boundary-safe
configuration, and then launches a full causal confirmation audit.
"""
    ),
    md("## Part 1. Environment\n"),
    code(
        """from pathlib import Path
import json, os, subprocess, sys, time

IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')

if IN_COLAB:
    REPO = Path(os.environ.get('VOASTEREO_ROOT', '/content/drive/MyDrive/VOAStereo'))
else:
    working_dir = Path.cwd().resolve()
    for candidate in (working_dir, *working_dir.parents):
        if (candidate / 'core' / 'underwater_stereo.py').is_file():
            REPO = candidate
            break
    else:
        raise FileNotFoundError('Open this notebook from within the underwater stereo project.')
DATASET_ROOT = (Path('/content/drive/MyDrive/oceansim_stereo/stereo_oceansim')
                if IN_COLAB else REPO.parent / 'oceansim_stereo/stereo_oceansim')
os.chdir(REPO)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError('Select a Colab GPU runtime')
print('GPU:', torch.cuda.get_device_name(0))
"""
    ),
    md("## Part 2. Registered paths and grid\n"),
    code(
        """UW_CKPT = REPO / 'checkpoints/uw_oceansim/uw_20260629_100021_Wa0.95_lb1.0_lf0.5_lc0.2_pvis_head_complement/uw_step_010000.pth'
VISUAL_CUE_CKPT = REPO / 'checkpoints/pvis_invalid_oceansim/pvis_best.pth'
COMPACT_VAS_CKPT = REPO / 'checkpoints/vas_oceansim/compact_vas_v2/variants/VAS/vas_best.pth'
CALIBRATION_OUT = REPO / 'eval_out/vgci_calibration_v1_40frames'
CONFIRM_ROOT = REPO / 'eval_out'

STRENGTHS = [0.25, 0.5, 0.75, 1.0]
GAMMAS = [0.5, 1.0, 2.0, 4.0]
RUN_CALIBRATION = True
RUN_FULL_CONFIRMATION = True

for path in [DATASET_ROOT, UW_CKPT, VISUAL_CUE_CKPT, COMPACT_VAS_CKPT,
             REPO / 'tools/eval_vgci_calibration.py',
             REPO / 'tools/eval_msc_cost_leakage.py']:
    if not path.exists():
        raise FileNotFoundError(path)
    print('[ok]', path)
"""
    ),
    md("## Part 3. Streaming runner\n"),
    code(
        """def run_stream(command, check=True):
    command = [str(value) for value in command]
    print('\\n$ ' + ' '.join(command), flush=True)
    started = time.time()
    process = subprocess.Popen(command, cwd=str(REPO), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        print(line, end='', flush=True)
    status = process.wait()
    print(f'[done] code={status} elapsed={(time.time()-started)/60:.1f}m')
    if check and status != 0:
        raise RuntimeError(f'command failed with exit code {status}')
    return status

def base_checkpoints():
    return [
        '--dataset-root', DATASET_ROOT,
        '--uw-ckpt', UW_CKPT,
        '--pvis-ckpt', VISUAL_CUE_CKPT,
        '--vas-ckpt', COMPACT_VAS_CKPT,
    ]
"""
    ),
    md("## Part 4. Preflight\n"),
    code(
        """run_stream([sys.executable, '-m', 'py_compile',
            'core/uw/cost_barrier.py', 'core/underwater_stereo.py',
            'tools/eval_msc_cost_leakage.py', 'tools/eval_vgci_calibration.py'])
run_stream([sys.executable, 'tools/test_msc_cost_barrier.py'])
run_stream([sys.executable, 'tools/test_vas_features.py'])
"""
    ),
    md("## Part 5. Resumable 40-frame grid calibration\n"),
    code(
        """calibration_command = [
    sys.executable, 'tools/eval_vgci_calibration.py',
    *base_checkpoints(), '--out-dir', CALIBRATION_OUT,
    '--sample-frames', '40', '--strengths', *map(str, STRENGTHS),
    '--gammas', *map(str, GAMMAS), '--boundary-tolerance', '0.0',
    '--save-interval', '5', '--progress-interval', '30', '--resume',
]
if RUN_CALIBRATION:
    run_stream(calibration_command)
"""
    ),
    md("## Part 6. Calibration table and selection\n"),
    code(
        """import pandas as pd
import matplotlib.pyplot as plt

selection_path = CALIBRATION_OUT / 'vgci_calibration_selection.json'
metrics_path = CALIBRATION_OUT / 'vgci_calibration_metrics.csv'
if not selection_path.exists() or not metrics_path.exists():
    raise FileNotFoundError('calibration did not produce final selection artifacts')
selection = json.loads(selection_path.read_text())
table = pd.read_csv(metrics_path)
display(table.sort_values(['eligible', 'valid_RMSE_m'], ascending=[False, True]))
print(json.dumps(selection['decision'], indent=2))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
valid_grid = table.pivot(index='gamma', columns='strength', values='delta_valid_RMSE_m')
boundary_grid = table.pivot(index='gamma', columns='strength', values='delta_boundary_valid_RMSE_m')
for ax, grid, title in [
    (axes[0], valid_grid, 'Valid RMSE delta (m)'),
    (axes[1], boundary_grid, 'Boundary RMSE delta (m)'),
]:
    image = ax.imshow(grid.values, cmap='RdYlGn_r', aspect='auto')
    ax.set_xticks(range(len(grid.columns)), [f'{value:g}' for value in grid.columns])
    ax.set_yticks(range(len(grid.index)), [f'{value:g}' for value in grid.index])
    ax.set_xlabel('strength')
    ax.set_ylabel('gamma')
    ax.set_title(title)
    for row in range(grid.shape[0]):
        for column in range(grid.shape[1]):
            ax.text(column, row, f'{grid.iloc[row, column]:+.4f}',
                    ha='center', va='center', fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046)
fig.tight_layout()
grid_figure = CALIBRATION_OUT / 'fig_vgci_strength_gamma_calibration.png'
fig.savefig(grid_figure, dpi=220, bbox_inches='tight')
display(fig)
print('saved:', grid_figure)
"""
    ),
    md("## Part 7. Full 529-frame confirmation with selected setting\n"),
    code(
        """decision = selection['decision']
if decision['status'] != 'BOUNDARY_SAFE_CONFIGURATION_SELECTED':
    raise RuntimeError('No boundary-safe pilot setting; do not launch full confirmation')
selected = decision['selected']
strength = float(selected['strength'])
gamma = float(selected['gamma'])
config_token = f's{strength:g}_g{gamma:g}'.replace('.', 'p')
FULL_OUT = CONFIRM_ROOT / f'vgci_calibrated_v1_{config_token}_full_step10000'
print('selected:', config_token, 'output:', FULL_OUT)

full_command = [
    sys.executable, 'tools/eval_msc_cost_leakage.py',
    *base_checkpoints(), '--out-dir', FULL_OUT,
    '--diagnostic-iters', '1', '4', '8', '12', '16', '22',
    '--iters', '22', '--boundary-radius', '3',
    '--perturbation', 'shuffle', '--barrier-strength', str(strength),
    '--barrier-gamma', str(gamma), '--max-valid-fraction', '0.1',
    '--max-depth-m', '50.0', '--bad-depth-m', '0.3',
    '--save-interval', '10', '--progress-interval', '30', '--resume',
]
if RUN_FULL_CONFIRMATION:
    run_stream(full_command)
"""
    ),
    md("## Part 8. Full confirmation result\n"),
    code(
        """full_metrics_path = FULL_OUT / 'msc_cost_leakage_metrics.json'
if not full_metrics_path.exists():
    raise FileNotFoundError(full_metrics_path)
full_metrics = json.loads(full_metrics_path.read_text())
print(json.dumps(full_metrics['decision'], indent=2))

final_table = pd.read_csv(FULL_OUT / 'msc_cost_depth_final_table.csv')
stage_table = pd.read_csv(FULL_OUT / 'msc_cost_depth_stage_table.csv')
scene_table = pd.read_csv(FULL_OUT / 'msc_cost_depth_scene_table.csv')
display(final_table[[
    'method', 'valid_MAE_m', 'valid_RMSE_m', 'valid_AbsRel', 'valid_bad0.3m',
    'boundary_valid_MAE_m', 'boundary_valid_RMSE_m',
    'boundary_valid_AbsRel', 'boundary_valid_bad0.3m',
    'valid_interior_RMSE_m']])
display(stage_table)
display(scene_table)
print('valid RMSE improved scenes:', int((scene_table.delta_valid_RMSE_m < 0).sum()),
      '/', len(scene_table))
print('boundary RMSE improved scenes:',
      int((scene_table.delta_boundary_valid_RMSE_m < 0).sum()), '/', len(scene_table))
"""
    ),
    md(
        """## Decision rule

The pilot only selects a candidate. The calibrated VGCI becomes paper-facing
only if the independent full audit reports `COMPACT_VAS_COST_MSC_ACCEPTED` and
retains meaningful water-cost sensitivity reduction. Do not replace the
registered strength-1 result until the full confirmation finishes.
"""
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "A100", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(notebook, ensure_ascii=True, indent=1) + "\n", encoding="utf-8")
print(OUTPUT)
