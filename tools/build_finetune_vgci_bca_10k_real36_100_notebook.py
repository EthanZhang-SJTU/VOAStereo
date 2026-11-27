"""Build an isolated Real06/36 target-adaptation notebook from the 10k BCA model.

The reference notebook and its generator remain untouched.  This variant uses
the identical data construction and training implementation, but starts from
the 10k full-BCA checkpoint and terminates after 100 additional updates.
"""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_GENERATOR = REPO_ROOT / "tools" / "build_pool1_fullsystem_finetune_notebook.py"


def main() -> None:
    source = BASE_GENERATOR.read_text(encoding="utf-8")
    replacements = (
        (
            'OUTPUT = REPO_ROOT / "notebooks/training/finetune_vgci_bca_pool1.ipynb"',
            'OUTPUT = REPO_ROOT / "notebooks/training/finetune_vgci_bca_10k_real36_100.ipynb"',
        ),
        (
            "# Real06/36 target-frame adaptation from the Pool_1 11k backbone",
            "# Real06/36 target-frame adaptation from the 10k BCA backbone",
        ),
        (
            "This notebook is a **target-frame supervised adaptation / overfitting\n"
            "        upper-bound experiment**. It continues from the completed Pool_1\n"
            "        backbone (global step 11k), mixes Pool_1 training frames with 160\n"
            "        geometry-preserving photometric variants of the registered Real06/36\n"
            "        stereo pair, and trains for only 200 additional updates.",
            "This notebook is a **target-frame supervised adaptation / overfitting\n"
            "        upper-bound experiment**. It continues from the 10k full-BCA\n"
            "        backbone (global step 10k), mixes Pool_1 training frames with 160\n"
            "        geometry-preserving photometric variants of the registered Real06/36\n"
            "        stereo pair, and trains for only 100 additional updates.",
        ),
        (
            "Each training batch contains three Pool_1 samples and one Real06/36\n"
            "        variant. Pool_1 alone remains the validation set. Checkpoints are\n"
            "        written at 50, 100, and 200 updates under a new output directory; the\n"
            "        11k source is never overwritten. VAS is outside this experiment.",
            "Each training batch contains three Pool_1 samples and one Real06/36\n"
            "        variant. Pool_1 alone remains the validation set. Checkpoints are\n"
            "        written at 25, 50, and 100 updates under a new output directory; the\n"
            "        10k source is never overwritten. VAS is outside this experiment.",
        ),
        (
            "NOTEBOOK_VERSION = 'Real06/36 target-frame adaptation 2026-09-01a'",
            "NOTEBOOK_VERSION = 'Real06/36 target-frame adaptation from 10k, 100 updates'",
        ),
        (
            "DRIVE_SOURCE_BACKBONE_CKPT = PROJECT_ROOT / (\n"
            "            'checkpoints/pool1_fullsystem_adapt/bca_backbone/'\n"
            "            'pool1_backbone_final.pth'\n"
            "        )",
            "DRIVE_SOURCE_BACKBONE_CKPT = PROJECT_ROOT / (\n"
            "            'checkpoints/uw_oceansim/'\n"
            "            'uw_20260629_100021_Wa0.95_lb1.0_lf0.5_lc0.2_'\n"
            "            'pvis_head_complement/uw_step_010000.pth'\n"
            "        )",
        ),
        (
            "SOURCE_BACKBONE_CKPT = LOCAL_CHECKPOINT_DIR / 'pool1_backbone_final_11k.pth'",
            "SOURCE_BACKBONE_CKPT = LOCAL_CHECKPOINT_DIR / 'uw_step_010000_10k.pth'",
        ),
        (
            "LOCAL_BACKBONE_RESUME_CKPT = LOCAL_CHECKPOINT_DIR / 'real36_resume_latest.pth'",
            "LOCAL_BACKBONE_RESUME_CKPT = LOCAL_CHECKPOINT_DIR / 'real36_10k_100_resume_latest.pth'",
        ),
        (
            "OUTPUT_ROOT = PROJECT_ROOT / 'checkpoints/real36_target_adapt'",
            "OUTPUT_ROOT = PROJECT_ROOT / 'checkpoints/real36_target_adapt_from_10k_100'",
        ),
        (
            "SOURCE_METRICS_JSON = BACKBONE_DIR / 'source_11k_metrics.json'",
            "SOURCE_METRICS_JSON = BACKBONE_DIR / 'source_10k_metrics.json'",
        ),
        (
            "ADAPT_MANIFEST_PATH = OUTPUT_ROOT / 'real36_target_adapt_manifest.json'",
            "ADAPT_MANIFEST_PATH = OUTPUT_ROOT / 'real36_target_adapt_from_10k_100_manifest.json'",
        ),
        ("SOURCE_STEP = 11_000", "SOURCE_STEP = 10_000"),
        ("ADAPT_STEPS = 200", "ADAPT_STEPS = 100"),
        ("SAVE_MILESTONES = (50, 100, 200)", "SAVE_MILESTONES = (25, 50, 100)"),
        ("SAVE_EVERY = 50", "SAVE_EVERY = 25"),
        ("VAL_EVERY = 50", "VAL_EVERY = 25"),
        ("## 7. Run the 200-update target-frame adaptation", "## 7. Run the 100-update target-frame adaptation"),
        (
            "The 11k source step remains in every checkpoint. Before update 1, the\n"
            "        notebook records both the Pool_1 metric and the unmodified Real06/36\n"
            "        metric with GT-guided VGCI. The same pair is evaluated again at 50,\n"
            "        100, and 200 updates. This makes target-frame gain and Pool_1 retention\n"
            "        visible instead of selecting a checkpoint from target error alone.",
            "The 10k source step remains in every checkpoint. Before update 1, the\n"
            "        notebook records both the Pool_1 metric and the unmodified Real06/36\n"
            "        metric with GT-guided VGCI. The same pair is evaluated again at 25,\n"
            "        50, and 100 updates. This makes target-frame gain and Pool_1 retention\n"
            "        visible instead of selecting a checkpoint from target error alone.",
        ),
        ("[baseline] evaluating the unchanged 11k source ...", "[baseline] evaluating the unchanged 10k source ..."),
        ("[fresh] loading completed Pool_1 11k source:", "[fresh] loading 10k full-BCA source:"),
        (
            "# HAC / hybrid scale fit and the BCA weights inherited by the 11k source.",
            "# HAC / hybrid scale fit and the BCA weights inherited by the 10k source.",
        ),
        (
            "# Preserve the continuation policy already used for the 11k source.",
            "# Preserve the low-LR continuation policy for this short adaptation.",
        ),
        (
            "VGCI, exactly as it does for the existing Pool_1 11k comparison. The",
            "VGCI with the registered GT validity mask. The",
        ),
    )

    for old, new in replacements:
        if old not in source:
            raise RuntimeError(f"expected source fragment was not found:\n{old}")
        source = source.replace(old, new)

    namespace = {"__file__": str(BASE_GENERATOR), "__name__": "__main__"}
    exec(compile(source, str(BASE_GENERATOR), "exec"), namespace)


if __name__ == "__main__":
    main()
