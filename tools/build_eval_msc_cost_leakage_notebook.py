"""Build the one-click compact-VAS MSC depth audit notebook."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/evaluation/eval_msc_cost_leakage.ipynb"


def markdown(source: str) -> dict:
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
    markdown(
        """# Compact-VAS-Guided MSC: Metric-Depth Leakage Audit

This is the single formal notebook for the active cost-space MSC. Pass A runs
the frozen Full-BCA UnderwaterStereo backbone and the selected compact VAS checkpoint.
Pass B uses that frozen validity map before 3-D cost aggregation. No output
filtering is applied, and every reported accuracy metric is computed only on
fixed ground-truth valid surfaces in metres.
"""
    ),
    markdown("## Part 1. Environment and CUDA preflight\n"),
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
print('repo :', REPO)
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError('Select a Colab GPU runtime before running this notebook')
print('GPU  :', torch.cuda.get_device_name(0))
"""
    ),
    markdown("## Part 2. Registered checkpoints and run switches\n"),
    code(
        """UW_CKPT = REPO / 'checkpoints/uw_oceansim/uw_20260629_100021_Wa0.95_lb1.0_lf0.5_lc0.2_pvis_head_complement/uw_step_010000.pth'
VISUAL_CUE_CKPT = REPO / 'checkpoints/pvis_invalid_oceansim/pvis_best.pth'
COMPACT_VAS_CKPT = REPO / 'checkpoints/vas_oceansim/compact_vas_v2/variants/VAS/vas_best.pth'

SMOKE_OUT = REPO / 'eval_out/msc_cost_compact_vas_depth_v1_smoke'
PILOT_OUT = REPO / 'eval_out/msc_cost_compact_vas_depth_v1_pilot'
FULL_OUT = REPO / 'eval_out/msc_cost_compact_vas_depth_v1_full_step10000'

RUN_SMOKE = True
RUN_PILOT = True
RUN_FULL = True

for path in [DATASET_ROOT, UW_CKPT, VISUAL_CUE_CKPT, COMPACT_VAS_CKPT,
             REPO / 'tools/eval_msc_cost_leakage.py']:
    if not path.exists():
        raise FileNotFoundError(path)
    print('[ok]', path)
"""
    ),
    markdown("## Part 3. Streaming runner and formal configuration\n"),
    code(
        """def run_stream(command, check=True):
    command = [str(value) for value in command]
    print('\\n$ ' + ' '.join(command), flush=True)
    started = time.time()
    process = subprocess.Popen(command, cwd=str(REPO), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        print(line, end='', flush=True)
    code_value = process.wait()
    print(f'[done] code={code_value} elapsed={(time.time()-started)/60:.1f}m')
    if check and code_value != 0:
        raise RuntimeError(f'command failed with exit code {code_value}')
    return code_value

def audit_command(out_dir, sample_frames=None, no_resume=False):
    command = [
        sys.executable, 'tools/eval_msc_cost_leakage.py',
        '--dataset-root', DATASET_ROOT,
        '--uw-ckpt', UW_CKPT,
        '--pvis-ckpt', VISUAL_CUE_CKPT,
        '--vas-ckpt', COMPACT_VAS_CKPT,
        '--out-dir', out_dir,
        '--diagnostic-iters', '1', '4', '8', '12', '16', '22',
        '--iters', '22', '--boundary-radius', '3',
        '--perturbation', 'shuffle', '--barrier-gamma', '1.0',
        '--barrier-strength', '1.0', '--max-valid-fraction', '0.1',
        '--max-depth-m', '50.0', '--bad-depth-m', '0.3',
        '--save-interval', '10', '--progress-interval', '30',
        '--num-workers', '2', '--resume',
    ]
    if sample_frames is not None:
        command += ['--sample-frames', str(sample_frames)]
    if no_resume:
        command = [value for value in command if value != '--resume'] + ['--no-resume']
    return command
"""
    ),
    markdown("## Part 4. Static checks, tensor contracts, and checkpoint contract\n"),
    code(
        """run_stream([sys.executable, '-m', 'py_compile',
            'core/uw/cost_barrier.py', 'core/underwater_stereo.py',
            'tools/eval_msc_cost_leakage.py', 'tools/test_msc_cost_barrier.py'])
run_stream([sys.executable, 'tools/test_msc_cost_barrier.py'])
run_stream([sys.executable, 'tools/test_vas_features.py'])

from core.uw.vas_head import validate_compact_vas_checkpoint
payload = torch.load(COMPACT_VAS_CKPT, map_location='cpu', weights_only=False)
validate_compact_vas_checkpoint(payload, variant='VAS')
print('compact VAS contract:', payload['feature_contract'])
print('feature names       :', payload['feature_names'])
print('variant/mask        :', payload['variant'], payload['variant_mask'])
"""
    ),
    markdown("## Part 5. Eight-frame compact-VAS integration smoke\n"),
    code(
        """if RUN_SMOKE:
    run_stream(audit_command(SMOKE_OUT, sample_frames=8))
    smoke = json.loads((SMOKE_OUT / 'msc_cost_leakage_metrics.json').read_text())
    print(json.dumps(smoke['decision'], indent=2))
"""
    ),
    markdown("## Part 6. Scene-stratified 40-frame pilot\n"),
    code(
        """if RUN_PILOT:
    run_stream(audit_command(PILOT_OUT, sample_frames=40))
    pilot = json.loads((PILOT_OUT / 'msc_cost_leakage_metrics.json').read_text())
    print(json.dumps(pilot['decision'], indent=2))
"""
    ),
    markdown("## Part 7. Full 529-frame resumable audit\n"),
    code(
        """if RUN_FULL:
    run_stream(audit_command(FULL_OUT))
"""
    ),
    markdown("## Part 8. Paper tables\n"),
    code(
        """import pandas as pd

required = [
    'msc_cost_depth_stage_table.csv',
    'msc_cost_depth_final_table.csv',
    'msc_cost_depth_scene_table.csv',
    'msc_cost_runtime_table.csv',
    'msc_cost_leakage_metrics.json',
]
for name in required:
    path = FULL_OUT / name
    if not path.exists():
        raise FileNotFoundError(path)

stage_table = pd.read_csv(FULL_OUT / 'msc_cost_depth_stage_table.csv')
final_table = pd.read_csv(FULL_OUT / 'msc_cost_depth_final_table.csv')
scene_table = pd.read_csv(FULL_OUT / 'msc_cost_depth_scene_table.csv')
runtime_table = pd.read_csv(FULL_OUT / 'msc_cost_runtime_table.csv')
metrics = json.loads((FULL_OUT / 'msc_cost_leakage_metrics.json').read_text())

print('TABLE 1 - Causal water-cost leakage through aggregation/refinement (metres)')
display(stage_table[[
    'stage', 'raw_valid_depth_change_m', 'vas_valid_depth_change_m',
    'vas_valid_leakage_reduction', 'raw_boundary_depth_change_m',
    'vas_boundary_depth_change_m', 'raw_interior_depth_change_m',
    'vas_interior_depth_change_m']])

print('TABLE 2 - Final valid-surface metric-depth accuracy')
display(final_table[[
    'method', 'valid_MAE_m', 'valid_RMSE_m', 'valid_AbsRel',
    'valid_bad0.3m', 'valid_coverage', 'boundary_valid_RMSE_m',
    'valid_interior_RMSE_m']])

print('TABLE 3 - Per-scene robustness')
display(scene_table)
print('scenes improving valid RMSE:', int((scene_table.delta_valid_RMSE_m < 0).sum()),
      '/', len(scene_table))
print('scenes improving boundary RMSE:',
      int((scene_table.delta_boundary_valid_RMSE_m < 0).sum()), '/', len(scene_table))

print('TABLE 4 - Runtime and peak memory')
display(runtime_table)
baseline_runtime = float(runtime_table.loc[runtime_table.control == 'raw', 'mean_runtime_ms'].iloc[0])
two_pass_runtime = float(runtime_table.loc[
    runtime_table.control == 'compact_vas_msc_two_pass', 'mean_runtime_ms'].iloc[0])
print(f'two-pass / Pass-A runtime ratio: {two_pass_runtime / baseline_runtime:.3f}x')
print('machine decision:', json.dumps(metrics['decision'], indent=2))
"""
    ),
    markdown("## Part 9. Paper figures\n"),
    code(
        """import matplotlib.pyplot as plt

labels = ['Init', 'GRU-1', 'GRU-4', 'GRU-8', 'GRU-12', 'GRU-16', 'GRU-22', 'REMP']
x = range(len(stage_table))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
axes[0].plot(x, stage_table.raw_valid_depth_change_m, 'o-', label='No barrier')
axes[0].plot(x, stage_table.vas_valid_depth_change_m, 'o-', label='Compact-VAS MSC')
axes[0].plot(x, stage_table.oracle_valid_depth_change_m, 'o-', label='GT oracle')
axes[0].set_ylabel('Valid depth change (m)')
axes[0].set_title('Water-cost counterfactual response')
axes[1].plot(x, stage_table.raw_boundary_depth_change_m, 'o-', label='No barrier')
axes[1].plot(x, stage_table.vas_boundary_depth_change_m, 'o-', label='Compact-VAS MSC')
axes[1].set_ylabel('Boundary-valid depth change (m)')
axes[1].set_title('Boundary leakage response')
for ax in axes:
    ax.set_xticks(list(x), labels, rotation=35, ha='right')
    ax.grid(True, alpha=0.3)
    ax.legend()
fig.tight_layout()
leakage_figure = FULL_OUT / 'fig_msc_depth_leakage_trajectory.png'
fig.savefig(leakage_figure, dpi=220, bbox_inches='tight')
display(fig)
print('saved:', leakage_figure)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
for prefix, label in [('raw', 'Raw'), ('vas', 'Compact-VAS MSC'), ('oracle', 'GT oracle')]:
    axes[0].plot(x, stage_table[f'{prefix}_valid_RMSE_m'], 'o-', label=label)
axes[0].set_ylabel('Valid RMSE (m)')
axes[0].set_title('Valid-surface depth accuracy')
axes[1].plot(x, stage_table.raw_boundary_valid_RMSE_m, 'o-', label='Raw')
axes[1].plot(x, stage_table.vas_boundary_valid_RMSE_m, 'o-', label='Compact-VAS MSC')
axes[1].set_ylabel('Boundary-valid RMSE (m)')
axes[1].set_title('Boundary depth accuracy')
for ax in axes:
    ax.set_xticks(list(x), labels, rotation=35, ha='right')
    ax.grid(True, alpha=0.3)
    ax.legend()
fig.tight_layout()
accuracy_figure = FULL_OUT / 'fig_msc_valid_depth_accuracy_trajectory.png'
fig.savefig(accuracy_figure, dpi=220, bbox_inches='tight')
display(fig)
print('saved:', accuracy_figure)
"""
    ),
    markdown(
        """## Registered paper artifacts

Use the following MSC evidence in the manuscript after the full run passes:

1. `msc_cost_depth_stage_table.csv`: the required GRU/REMP causal-depth table.
2. `msc_cost_depth_final_table.csv`: raw vs compact-VAS MSC vs oracle accuracy.
3. `msc_cost_depth_scene_table.csv`: per-scene robustness evidence.
4. `msc_cost_runtime_table.csv`: two-pass runtime and peak-memory cost.
5. `fig_msc_depth_leakage_trajectory.png`: causal leakage propagation figure.
6. `fig_msc_valid_depth_accuracy_trajectory.png`: accuracy preservation figure.

No output in this notebook applies semantic hard filtering or evaluates water
depth. Compact VAS classification quality remains in the separate VAS ablation.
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
