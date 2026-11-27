from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
PNG_OUT = OUT_DIR / "fig_pipeline.png"
PDF_OUT = OUT_DIR / "fig_pipeline.pdf"


COLORS = {
    "ink": "#202020",
    "muted": "#666666",
    "existing": "#F2F2F2",
    "existing_edge": "#555555",
    "proposed": "#E8F3FF",
    "proposed_edge": "#1E5B8A",
    "acoustic": "#FFF3D8",
    "acoustic_edge": "#916917",
    "training": "#F8EFFB",
    "training_edge": "#7B4C86",
    "output": "#EAF7ED",
    "output_edge": "#2B6E3B",
}


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    }
)


def panel(ax, x, y, w, h, title, edge, face="#FFFFFF"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.7",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.9,
        zorder=1,
    )
    ax.add_patch(patch)
    ax.add_patch(Rectangle((x + 1.0, y + h - 2.2), w - 2.0, 1.7, fc="white", ec="none", zorder=7))
    ax.text(x + 1.4, y + h - 1.35, title, ha="left", va="center", fontsize=9.0, fontweight="bold", zorder=8)
    return patch


def box(ax, x, y, w, h, text, face, edge, fontsize=7.1, linestyle="-", linewidth=0.95):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.45",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=4,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=COLORS["ink"],
        linespacing=1.08,
        zorder=5,
    )
    return patch


def anchor(patch, side):
    x, y = patch.get_x(), patch.get_y()
    w, h = patch.get_width(), patch.get_height()
    return {
        "left": (x, y + h / 2),
        "right": (x + w, y + h / 2),
        "top": (x + w / 2, y + h),
        "bottom": (x + w / 2, y),
    }[side]


def arrow(ax, points, color=None, linestyle="-", linewidth=1.0, label=None, label_xy=None):
    color = color or COLORS["ink"]
    for start, end in zip(points[:-2], points[1:-1]):
        ax.add_line(
            Line2D(
                [start[0], end[0]],
                [start[1], end[1]],
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                zorder=3,
            )
        )
    ax.add_patch(
        FancyArrowPatch(
            points[-2],
            points[-1],
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=linewidth,
            linestyle=linestyle,
            color=color,
            shrinkA=0,
            shrinkB=3,
            zorder=3,
        )
    )
    if label:
        if label_xy is None:
            label_xy = points[len(points) // 2]
        ax.text(
            label_xy[0],
            label_xy[1],
            label,
            ha="center",
            va="center",
            fontsize=6.3,
            color=color,
            bbox=dict(fc="white", ec="none", alpha=0.92, pad=0.4),
            zorder=6,
        )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.16, 4.15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    panel(ax, 15.5, 34.0, 83.0, 23.5, "Inference path", COLORS["existing_edge"], "#FCFCFC")
    panel(ax, 15.5, 7.0, 53.5, 23.0, "Compact validity estimation", COLORS["proposed_edge"], "#F8FBFF")
    panel(ax, 71.5, 7.0, 27.0, 23.0, "Training-only BCA", COLORS["training_edge"], "#FCF8FD")

    stereo = box(
        ax,
        1.5,
        42.0,
        11.5,
        8.0,
        "Rectified\nstereo pair\n$\\mathbf{I}_L,\\mathbf{I}_R$",
        "#EEF5FC",
        "#5F7893",
        7.3,
    )
    ultrasound = box(
        ax,
        1.5,
        14.0,
        11.5,
        9.0,
        "Three ultrasonic\nreturns\n$\\{d_i,\\theta_i,\\omega_i\\}$",
        COLORS["acoustic"],
        COLORS["acoustic_edge"],
        7.1,
    )

    features = box(ax, 18.0, 41.0, 12.0, 9.0, "Shared stereo\nfeature pyramid", COLORS["existing"], COLORS["existing_edge"])
    cost = box(ax, 33.0, 41.0, 11.0, 9.0, "GWC cost\nvolume $C$", COLORS["existing"], COLORS["existing_edge"])
    vgci = box(
        ax,
        47.0,
        40.0,
        12.0,
        11.0,
        "VGCI\nvalidity-guided\ncost isolation",
        COLORS["proposed"],
        COLORS["proposed_edge"],
        7.2,
        linewidth=1.25,
    )
    aggregate = box(ax, 62.0, 41.0, 12.0, 9.0, "3-D cost\naggregation", COLORS["existing"], COLORS["existing_edge"])
    recurrent = box(ax, 77.0, 41.0, 10.0, 9.0, "ConvGRU $\\times22$\n+ REMP", COLORS["existing"], COLORS["existing_edge"])
    depth = box(ax, 90.0, 41.0, 7.0, 9.0, "Metric\ndepth $D$", COLORS["output"], COLORS["output_edge"], 7.3)

    vsem = box(ax, 18.5, 20.0, 10.5, 6.0, "Visual-semantic\nprior $V_{\\rm sem}$", COLORS["proposed"], COLORS["proposed_edge"], 6.7)
    acoustic = box(ax, 18.5, 11.0, 10.5, 6.0, "Return-shell\nsupport $A$", COLORS["acoustic"], COLORS["acoustic_edge"], 6.7)
    stereo_cue = box(ax, 32.0, 15.5, 10.5, 6.0, "Stereo feature\nresidual $S$", COLORS["proposed"], COLORS["proposed_edge"], 6.7)
    vas = box(
        ax,
        46.0,
        13.0,
        12.0,
        11.0,
        "Compact VAS\n(frozen)\n$[V_{\\rm sem},A,S]\\mapsto V$",
        COLORS["proposed"],
        COLORS["proposed_edge"],
        7.0,
        linewidth=1.2,
    )
    validity = box(ax, 61.0, 14.5, 6.0, 8.0, "Validity\n$V$", COLORS["output"], COLORS["output_edge"], 7.1)

    cone = box(
        ax,
        74.0,
        17.0,
        9.5,
        8.0,
        "Cone projection\n+ first-return\nsoft-min",
        COLORS["acoustic"],
        COLORS["acoustic_edge"],
        6.7,
    )
    losses = box(
        ax,
        86.0,
        15.0,
        10.0,
        12.0,
        "$\\mathcal{L}_{\\mathrm{BCA}}$\n$=\\mathcal{L}_{beam}$\n$+\\mathcal{L}_{fly}$",
        COLORS["training"],
        COLORS["training_edge"],
        7.2,
        linestyle="--",
    )

    arrow(ax, [anchor(stereo, "right"), anchor(features, "left")])
    arrow(ax, [anchor(features, "right"), anchor(cost, "left")])
    arrow(ax, [anchor(cost, "right"), anchor(vgci, "left")])
    arrow(ax, [anchor(vgci, "right"), anchor(aggregate, "left")])
    arrow(ax, [anchor(aggregate, "right"), anchor(recurrent, "left")])
    arrow(ax, [anchor(recurrent, "right"), anchor(depth, "left")])

    arrow(ax, [(24.0, 41.0), anchor(vsem, "top")], color=COLORS["proposed_edge"])
    arrow(ax, [(38.5, 41.0), anchor(stereo_cue, "top")], color=COLORS["proposed_edge"])
    arrow(
        ax,
        [anchor(ultrasound, "right"), (15.0, 18.5), (15.0, 14.0), anchor(acoustic, "left")],
        color=COLORS["acoustic_edge"],
    )
    arrow(ax, [anchor(vsem, "right"), (43.5, 23.0), anchor(vas, "left")], color=COLORS["proposed_edge"])
    arrow(ax, [anchor(acoustic, "right"), (43.5, 14.0), anchor(vas, "left")], color=COLORS["acoustic_edge"])
    arrow(ax, [anchor(stereo_cue, "right"), anchor(vas, "left")], color=COLORS["proposed_edge"])
    arrow(ax, [anchor(vas, "right"), anchor(validity, "left")], color=COLORS["proposed_edge"])
    arrow(
        ax,
        [anchor(vas, "top"), (52.0, 32.0), (53.0, 32.0), anchor(vgci, "bottom")],
        color=COLORS["proposed_edge"],
        linewidth=1.2,
        label="frozen guidance",
        label_xy=(59.0, 32.1),
    )

    arrow(
        ax,
        [
            anchor(ultrasound, "right"),
            (14.5, 18.5),
            (14.5, 5.3),
            (78.8, 5.3),
            anchor(cone, "bottom"),
        ],
        color=COLORS["acoustic_edge"],
    )
    arrow(
        ax,
        [anchor(depth, "bottom"), (93.5, 31.0), (78.8, 31.0), anchor(cone, "top")],
        color=COLORS["training_edge"],
        linestyle="--",
    )
    arrow(ax, [anchor(cone, "right"), anchor(losses, "left")], color=COLORS["training_edge"], linestyle="--")
    arrow(
        ax,
        [anchor(losses, "top"), (91.0, 33.0), (68.0, 33.0), anchor(aggregate, "bottom")],
        color=COLORS["training_edge"],
        linestyle="--",
    )

    legend = [
        (4.0, COLORS["existing"], COLORS["existing_edge"], "Re-used backbone"),
        (28.0, COLORS["proposed"], COLORS["proposed_edge"], "Proposed inference module"),
        (56.0, COLORS["acoustic"], COLORS["acoustic_edge"], "Acoustic observation"),
        (79.0, COLORS["training"], COLORS["training_edge"], "Training-only path"),
    ]
    for x, face, edge, text in legend:
        ax.add_patch(Rectangle((x, 2.5), 2.7, 1.4, fc=face, ec=edge, lw=0.8))
        ax.text(x + 3.4, 3.2, text, ha="left", va="center", fontsize=6.6, color=COLORS["ink"])

    fig.savefig(PNG_OUT, dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(PDF_OUT, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(PNG_OUT)
    print(PDF_OUT)


if __name__ == "__main__":
    main()
