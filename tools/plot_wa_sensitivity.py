"""Plot the W_a sensitivity curves for the appendix figure.

Read a W_a sweep CSV and plot range-weight sensitivity.

    python tools/plot_wa_sensitivity.py --sweep path/to/sweep_global.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SWEEP = (PROJECT_ROOT.parent / 'oceansim_stereo/stereo_oceansim_validation'
                 / 'acoustic_scale_fit/wa_sweep/resumable/sweep_global.csv')
DEFAULT_OUT = PROJECT_ROOT / 'figures/fig_wa_sensitivity.png'


def load_sweep(path: Path):
    rows = []
    with path.open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                'W_a':        float(row['W_a']),
                'frames':     int(row['frames']),
                'mae':        float(row['mean_hybrid_mae']),
                'bad':        float(row['mean_hybrid_bad']),
                'alpha':      float(row['mean_alpha_hybrid']),
            })
    rows.sort(key=lambda r: r['W_a'])
    return rows


def apply_paper_style():
    # Match the visual look of fig_pvis_training_convergence.png:
    # serif Times-like font, larger axis labels, inward ticks on all sides.
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Nimbus Roman No9 L', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'axes.labelsize': 22,
        'axes.titlesize': 22,
        'xtick.labelsize': 18,
        'ytick.labelsize': 18,
        'legend.fontsize': 16,
        'axes.linewidth': 1.2,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'xtick.minor.size': 3,
        'ytick.minor.size': 3,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
    })


def annotate_min(ax, xs, ys, marker_color, label):
    j = min(range(len(ys)), key=lambda i: ys[i])
    ax.scatter([xs[j]], [ys[j]], s=140, facecolors='none',
               edgecolors=marker_color, linewidths=2.2, zorder=5)
    ax.annotate(f'{label}\n$W_a={xs[j]:.2f}$',
                xy=(xs[j], ys[j]),
                xytext=(xs[j] - 0.18, ys[j] + (max(ys) - min(ys)) * 0.18),
                fontsize=14, color=marker_color, ha='left',
                arrowprops=dict(arrowstyle='-', color=marker_color, lw=1.0))


def plot(rows, out_path: Path) -> None:
    xs    = [r['W_a'] for r in rows]
    mae   = [r['mae'] for r in rows]
    bad   = [r['bad'] for r in rows]

    apply_paper_style()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    # Left: MAE (m) vs W_a
    ax = axes[0]
    ax.plot(xs, mae, color='#1f77b4', linewidth=2.0,
            marker='o', markersize=8, markerfacecolor='white',
            markeredgewidth=2.0, label='Hybrid MAE')
    annotate_min(ax, xs, mae, '#1f77b4', 'Optimum')
    ax.set_xlabel(r'Acoustic trust ratio $W_a$')
    ax.set_ylabel('Hybrid MAE (m)')
    ax.set_xlim(-0.04, 1.04)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.grid(True, color='0.85', linewidth=0.6)
    ax.legend(loc='upper center', frameon=False)

    # Right: Bad_{0.3m} vs W_a
    ax = axes[1]
    ax.plot(xs, bad, color='#d62728', linewidth=2.0,
            marker='s', markersize=8, markerfacecolor='white',
            markeredgewidth=2.0, label=r'Hybrid Bad$_{0.3\,\mathrm{m}}$')
    annotate_min(ax, xs, bad, '#d62728', 'Optimum')
    ax.set_xlabel(r'Acoustic trust ratio $W_a$')
    ax.set_ylabel(r'Hybrid Bad$_{0.3\,\mathrm{m}}$')
    ax.set_xlim(-0.04, 1.04)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.grid(True, color='0.85', linewidth=0.6)
    ax.legend(loc='upper center', frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f'Wrote {out_path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweep', default=DEFAULT_SWEEP,
                    help='Path to sweep_global.csv from Part 10.')
    ap.add_argument('--out', default=DEFAULT_OUT,
                    help='Path of the figure to write.')
    args = ap.parse_args()
    rows = load_sweep(Path(args.sweep))
    if not rows:
        raise SystemExit(f'No rows read from {args.sweep}')
    plot(rows, Path(args.out))


if __name__ == '__main__':
    main()
