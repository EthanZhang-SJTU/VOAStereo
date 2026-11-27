from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
PNG_OUT = OUT_DIR / "ams_stereo_ieee_pipeline.png"
PDF_OUT = OUT_DIR / "ams_stereo_ieee_pipeline.pdf"


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


C = {
    "ink": "#202020",
    "muted": "#666666",
    "existing": "#F5F5F5",
    "existing_edge": "#555555",
    "prop": "#E8F3FF",
    "prop_edge": "#1E5B8A",
    "acoustic": "#FFF3D8",
    "acoustic_edge": "#916917",
    "out": "#EAF7ED",
    "out_edge": "#2B6E3B",
    "train": "#F8EFFB",
    "train_edge": "#7B4C86",
}


def wrapped(text, width):
    lines = []
    for raw in text.split("\n"):
        if raw.startswith("$") or "\\" in raw:
            lines.append(raw)
        else:
            lines.extend(textwrap.wrap(raw, width=width) or [""])
    return "\n".join(lines)


def group(ax, x, y, w, h, title, edge="#888888", face="#FFFFFF"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.035",
            linewidth=1.0,
            edgecolor=edge,
            facecolor=face,
            zorder=1,
        )
    )
    ax.add_patch(Rectangle((x + 0.45, y + h - 2.45), w - 0.9, 1.95, fc="white", ec="none", zorder=8))
    ax.text(x + 0.95, y + h - 1.48, title, ha="left", va="center", fontsize=10.2, fontweight="bold", zorder=9)


def box(ax, x, y, w, h, text, face, edge, fs=8.0, lw=1.1, ls="-", wrap=22, z=5):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.035",
        linewidth=lw,
        edgecolor=edge,
        facecolor=face,
        linestyle=ls,
        zorder=z,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        wrapped(text, wrap),
        ha="center",
        va="center",
        fontsize=fs,
        color=C["ink"],
        linespacing=1.09,
        zorder=z + 1,
    )
    return patch


def pt(patch, side):
    x, y = patch.get_x(), patch.get_y()
    w, h = patch.get_width(), patch.get_height()
    return {
        "left": (x, y + h / 2),
        "right": (x + w, y + h / 2),
        "top": (x + w / 2, y + h),
        "bottom": (x + w / 2, y),
        "center": (x + w / 2, y + h / 2),
    }[side]


def arr(ax, points, color="#333333", lw=1.15, ls="-", label=None, label_xy=None, fs=6.9, z=4):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=color, linewidth=lw, linestyle=ls, zorder=z))
    arrow = FancyArrowPatch(
        points[-2],
        points[-1],
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=lw,
        color=color,
        linestyle=ls,
        shrinkA=0,
        shrinkB=4,
        zorder=z,
    )
    ax.add_patch(arrow)
    if label:
        if label_xy is None:
            label_xy = points[len(points) // 2]
        ax.text(
            label_xy[0],
            label_xy[1],
            label,
            ha="center",
            va="center",
            fontsize=fs,
            color=color,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9),
            zorder=z + 1,
        )


def number(ax, x, y, n, color):
    ax.add_patch(Circle((x, y), 0.75, fc="white", ec=color, lw=1.0, zorder=9))
    ax.text(x, y - 0.02, str(n), ha="center", va="center", fontsize=7.2, fontweight="bold", color=color, zorder=10)


def stereo_icon(ax, x, y, s=1.0):
    for dx in (0.0, 1.05 * s):
        ax.add_patch(Rectangle((x + dx, y), 2.0 * s, 1.25 * s, fc="#DDEAF8", ec="#777777", lw=0.6, zorder=8))
        ax.add_patch(Circle((x + dx + 0.55 * s, y + 0.62 * s), 0.23 * s, fc="#7EA6C9", ec="#555555", lw=0.45, zorder=9))
        ax.add_line(Line2D([x + dx + 1.05 * s, x + dx + 1.7 * s], [y + 0.85 * s, y + 0.85 * s], lw=0.45, color="#777777", zorder=9))
        ax.add_line(Line2D([x + dx + 1.05 * s, x + dx + 1.7 * s], [y + 0.45 * s, y + 0.45 * s], lw=0.45, color="#777777", zorder=9))


def cone_icon(ax, x, y, s=1.0):
    for dx in (0.0, 1.0 * s, 2.0 * s):
        ax.add_patch(Circle((x + dx, y), 0.12 * s, fc=C["acoustic_edge"], ec="none", zorder=8))
        ax.add_patch(
            Polygon(
                [(x + dx, y), (x + dx + 1.55 * s, y + 0.42 * s), (x + dx + 1.55 * s, y - 0.42 * s)],
                closed=True,
                fc="#FFDFA2",
                ec=C["acoustic_edge"],
                lw=0.45,
                alpha=0.9,
                zorder=7,
            )
        )


def main():
    fig, ax = plt.subplots(figsize=(15.8, 8.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    ax.text(
        50,
        62.0,
        "Validity-Aware Underwater Stereo Depth Estimation with Beam-Cone Acoustic Anchoring",
        ha="center",
        va="center",
        fontsize=15.0,
        fontweight="bold",
    )
    ax.text(50, 59.8, "Overall architecture and training/inference flow", ha="center", va="center", fontsize=10.3, color=C["muted"])

    group(ax, 1.7, 9.8, 14.8, 47.0, "Inputs")
    group(ax, 19.0, 32.0, 50.0, 24.8, "Re-used dual-branch mono-stereo backbone", edge="#777777", face="#FBFBFB")
    group(ax, 19.0, 6.0, 57.0, 23.1, "Proposed acoustic-visual modules", edge=C["prop_edge"], face="#F8FBFF")
    group(ax, 79.0, 9.8, 19.2, 47.0, "Outputs and interfaces")

    stereo = box(ax, 3.4, 44.5, 11.2, 8.0, "Rectified underwater\nstereo pair\n$\\mathbf{I}_L,\\mathbf{I}_R$", "#EEF5FC", "#5F7893", fs=8.4, wrap=17)
    stereo_icon(ax, 4.35, 45.18, 0.72)
    ultra = box(ax, 3.4, 29.0, 11.2, 8.4, "Single-beam\nultrasound\n$\\mathcal{U}=\\{\\mathbf{T}_i,d_i,\\theta_i,\\omega_i\\}$\n$i=1,2,3$", C["acoustic"], C["acoustic_edge"], fs=7.8, wrap=16)
    cone_icon(ax, 4.45, 29.75, 0.62)
    labels = box(ax, 3.4, 15.1, 11.2, 7.6, "Synthetic training labels\n$d_{gt}, V_{gt}$\n(Isaac Sim)", C["train"], C["train_edge"], fs=8.1, wrap=16, ls="--")

    feat = box(ax, 21.0, 46.0, 11.2, 6.4, "Shared 4-scale\nfeature pyramid\n$\\{\\mathbf{F}^{(s)}_L,\\mathbf{F}^{(s)}_R\\}$", C["existing"], C["existing_edge"], fs=7.5, wrap=16)
    mono = box(ax, 35.4, 46.0, 12.5, 6.4, "Frozen DAV2\nmonocular branch\nrelative $\\hat d_{mono}$", C["existing"], C["existing_edge"], fs=7.7, wrap=18)
    ster_branch = box(ax, 21.0, 36.5, 16.0, 6.7, "Stereo branch\ncorrelation volume\n+ 3-D hourglass\ninitial $d^{(0)}$", C["existing"], C["existing_edge"], fs=7.4, wrap=18)
    scale = box(ax, 41.2, 36.5, 11.5, 6.7, "Hybrid acoustic\nscale anchoring\n$(\\alpha^*,\\beta^*)$", C["prop"], C["prop_edge"], fs=7.2, wrap=17)
    refine = box(ax, 56.0, 38.7, 10.5, 11.5, "Coupled ConvGRU\niterative refinement\n$K=22$\nmutual refinement", C["existing"], C["existing_edge"], fs=7.5, wrap=16)
    dstar = box(ax, 58.1, 34.1, 6.4, 2.9, "$d^\\star$", "#FFFFFF", C["existing_edge"], fs=9.2, wrap=8)

    bca = box(ax, 21.0, 17.4, 15.6, 7.5, "Beam-cone acoustic\nobservation model\n$\\Omega_i$, $\\omega_i$\nV-weighted soft-min", C["acoustic"], C["acoustic_edge"], fs=7.4, wrap=20)
    loss = box(ax, 21.0, 8.8, 15.6, 6.3, "Training objective\n$L_{disp},L_V,L_{vis}$\n$L_{beam},L_{fly},L_{cov}$\n$L_{smooth},L_{lrc}$", C["train"], C["train_edge"], fs=6.9, wrap=20, ls="--")
    pvis = box(ax, 40.0, 17.4, 12.3, 7.5, "Visual invalid-region\nprior head\nU-Net decoder\n$P_{vis}^{inv}$", C["prop"], C["prop_edge"], fs=7.3, wrap=17)
    boundary = box(ax, 56.2, 17.4, 15.0, 7.5, "Soft-consensus\nboundary score\n$E_{vis},E_{img},P_{vis}^{inv}$\n$\\rightarrow B$", C["prop"], C["prop_edge"], fs=7.2, wrap=18)
    vhead = box(ax, 40.0, 8.8, 31.2, 6.3, "Visual-acoustic validity head\n$[P_{vis}^{val},B,D_{grad},U_{|r|},U_{r+}]\\rightarrow V$", C["prop"], C["prop_edge"], fs=7.6, wrap=38)

    depth = box(ax, 81.0, 48.0, 15.0, 5.8, "Metric depth\n$D=f_xb/d^\\star$", C["out"], C["out_edge"], fs=8.5, wrap=17)
    valid = box(ax, 81.0, 39.0, 15.0, 5.8, "Geometric validity\n$V\\in[0,1]$", C["out"], C["out_edge"], fs=8.5, wrap=17)
    aux = box(ax, 81.0, 30.0, 15.0, 5.8, "Auxiliary maps\n$P_{vis}^{inv},B$", C["out"], C["out_edge"], fs=8.5, wrap=17)
    downstream = box(ax, 81.0, 15.5, 15.0, 8.3, "Downstream interfaces\nraw $(D,V)$ tensor\nmasked depth $D'$\nvalid point cloud", C["out"], C["out_edge"], fs=7.5, wrap=22)

    # Main visual data path.
    arr(ax, [pt(stereo, "right"), (18.0, 48.5), pt(feat, "left")], label="images", label_xy=(18.5, 49.9))
    arr(ax, [(14.6, 47.2), (17.6, 47.2), (17.6, 39.85), pt(ster_branch, "left")], label="stereo pair", label_xy=(17.2, 43.0))
    arr(ax, [pt(feat, "right"), pt(mono, "left")])
    arr(ax, [pt(feat, "bottom"), (26.6, 44.5), (29.0, 43.2)], label="features", label_xy=(29.7, 44.1), fs=6.6)
    arr(ax, [(29.0, 43.2), (29.0, 43.2), pt(ster_branch, "top")])
    arr(ax, [pt(mono, "bottom"), (41.2, 44.5), (46.9, 44.5), pt(scale, "top")], label="relative mono", label_xy=(43.9, 45.2), fs=6.4)
    arr(ax, [pt(ster_branch, "right"), pt(scale, "left")], label="stereo target", label_xy=(39.0, 41.6), fs=6.4)
    arr(ax, [pt(scale, "right"), pt(refine, "left")], label="scaled prior", label_xy=(54.5, 41.4), fs=6.5)
    arr(ax, [(37.0, 39.85), (54.5, 39.85), (54.5, 44.4), (56.0, 44.4)], label="stereo cue", label_xy=(46.0, 40.9), fs=6.5)
    arr(ax, [pt(refine, "bottom"), pt(dstar, "top")])
    arr(ax, [pt(dstar, "right"), (74.7, 35.55), (74.7, 50.9), pt(depth, "left")], label="disparity-to-depth", label_xy=(76.6, 44.0), fs=6.5)

    # Acoustic constraint path.
    arr(ax, [pt(ultra, "right"), (17.2, 33.2), (17.2, 21.15), pt(bca, "left")], color=C["acoustic_edge"], label="range + cone", label_xy=(17.5, 27.0), fs=6.5)
    arr(ax, [pt(bca, "top"), (28.8, 28.9), (46.9, 28.9), (46.9, 36.5)], color=C["acoustic_edge"])
    number(ax, 41.0, 28.9, 1, C["acoustic_edge"])
    ax.text(42.3, 28.9, "metric anchoring", fontsize=6.7, va="center", color=C["acoustic_edge"], bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.1), zorder=10)
    arr(ax, [pt(bca, "bottom"), pt(loss, "top")], color=C["acoustic_edge"], ls="--")
    number(ax, 29.1, 16.2, 2, C["acoustic_edge"])
    ax.text(30.4, 16.2, "beam / fly / coverage losses", fontsize=6.5, va="center", color=C["acoustic_edge"], bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.1), zorder=8)
    arr(ax, [pt(bca, "right"), (38.0, 21.15), (38.0, 12.0), pt(vhead, "left")], color=C["acoustic_edge"])
    number(ax, 38.0, 15.7, 3, C["acoustic_edge"])
    ax.text(39.3, 15.7, "acoustic residual features", fontsize=6.5, va="center", color=C["acoustic_edge"], bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.1), zorder=8)

    # Proposed visual-validity path.
    arr(ax, [(26.6, 46.0), (26.6, 26.0), (46.15, 26.0), pt(pvis, "top")], color=C["prop_edge"], label="shared features", label_xy=(37.0, 26.15), fs=6.5)
    arr(ax, [pt(pvis, "right"), pt(boundary, "left")], color=C["prop_edge"], label="$P_{vis}^{inv}$", label_xy=(54.2, 21.9), fs=6.6)
    arr(ax, [pt(boundary, "top"), (63.7, 28.0), (63.7, 34.1), (61.3, 34.1)], color=C["prop_edge"], label="boundary-aware update", label_xy=(67.0, 31.0), fs=6.4)
    arr(ax, [(61.3, 34.1), (61.3, 34.1), pt(dstar, "bottom")], color=C["prop_edge"])
    arr(ax, [pt(pvis, "bottom"), (46.2, 15.8), (46.2, 15.1)], color=C["prop_edge"], label="$P_{vis}^{val}$", label_xy=(44.1, 15.7), fs=6.5)
    arr(ax, [pt(boundary, "bottom"), (63.7, 15.8), (63.7, 15.1)], color=C["prop_edge"], label="$B$", label_xy=(65.0, 15.7), fs=6.5)
    arr(ax, [pt(dstar, "bottom"), (61.3, 26.5), (60.0, 26.5), (60.0, 15.1)], color=C["prop_edge"], label="$D_{grad}$", label_xy=(62.2, 25.7), fs=6.5)

    # Training and inference outputs.
    arr(ax, [pt(labels, "right"), (18.1, 18.9), pt(loss, "left")], color=C["train_edge"], ls="--", label="$d_{gt},V_{gt}$", label_xy=(18.1, 20.0), fs=6.5)
    arr(ax, [pt(loss, "top"), (28.8, 30.3), (58.0, 30.3), (58.0, 38.7)], color=C["train_edge"], ls="--", label="training supervision", label_xy=(44.0, 31.2), fs=6.5)
    arr(ax, [pt(vhead, "right"), (77.0, 12.0), (77.0, 41.9), pt(valid, "left")], color=C["prop_edge"], label="continuous validity", label_xy=(77.5, 26.5), fs=6.4)
    arr(ax, [pt(pvis, "right"), (78.0, 21.15), (78.0, 32.9), pt(aux, "left")], color=C["out_edge"], label="diagnostic maps", label_xy=(73.6, 22.0), fs=6.4)
    arr(ax, [pt(boundary, "right"), (78.0, 32.9), pt(aux, "left")], color=C["out_edge"])
    arr(ax, [pt(depth, "bottom"), (88.5, 43.9), (88.5, 23.8)], color=C["out_edge"])
    arr(ax, [pt(valid, "bottom"), (88.5, 32.4), (88.5, 23.8)], color=C["out_edge"])
    arr(ax, [(88.5, 23.8), pt(downstream, "top")], color=C["out_edge"])

    ax.text(
        20.7,
        3.7,
        "Numbered acoustic roles: 1 metricisation of the monocular prior; 2 sparse acoustic supervision and flying-point suppression; 3 residual cues for validity.",
        ha="left",
        va="center",
        fontsize=7.4,
        color=C["muted"],
    )

    legend_y = 1.7
    legend = [
        (4.0, "Existing/re-used backbone", C["existing"], C["existing_edge"], "-"),
        (27.0, "Proposed modules", C["prop"], C["prop_edge"], "-"),
        (45.8, "Acoustic physics", C["acoustic"], C["acoustic_edge"], "-"),
        (61.7, "Training-only supervision", C["train"], C["train_edge"], "--"),
        (83.0, "Inference outputs", C["out"], C["out_edge"], "-"),
    ]
    for x, text, face, edge, ls in legend:
        ax.add_patch(Rectangle((x, legend_y - 0.45), 2.0, 0.9, fc=face, ec=edge, lw=0.9, linestyle=ls, zorder=7))
        ax.text(x + 2.45, legend_y, text, ha="left", va="center", fontsize=7.6, color=C["ink"], zorder=7)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG_OUT, dpi=360, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(PDF_OUT, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(PNG_OUT)
    print(PDF_OUT)


if __name__ == "__main__":
    main()
