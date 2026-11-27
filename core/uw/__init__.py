"""Validity-aware underwater stereo (UW) framework helpers.

Submodules:
    beam_cone -- differentiable beam-cone primitives (cone membership,
                 soft-min, hybrid acoustic scale fit). Used by both the
                 UnderwaterStereo forward integration (Stage B+) and the BCA loss
                 terms (Stage B).
    losses    -- BCA training losses (loss_beam, loss_fly); the historical
                 coverage helper remains import-compatible but is not part
                 of the paper-facing BCA objective.
    vas       -- compact visual-stereo-acoustic cue maps and validity head.
    cost_barrier -- production VGCI operator and retained audit controls.
"""

from core.uw.beam_cone import (  # noqa: F401
    project_beam_cone,
    cone_softmin,
    hybrid_acoustic_scale_fit,
)
from core.uw.losses import (  # noqa: F401
    loss_beam,
    loss_fly,
    loss_cov,
)
from core.uw.vas_features import (  # noqa: F401
    VAS_FEATURE_NAMES,
    COMPACT_VAS_CONTRACT,
    COMPACT_VAS_FEATURE_NAMES,
    COMPACT_VAS_VARIANT_MASKS,
    pvis_valid_from_logits,
    disparity_to_depth,
    depth_gradient,
    pvis_boundary_score,
    acoustic_residual_maps,
    build_compact_vas_feature_tensor,
    build_vas_feature_tensor,
)
from core.uw.vas_head import (  # noqa: F401
    VASHead,
    COMPACT_VAS_SCHEMA_VERSION,
    validate_compact_vas_checkpoint,
    load_compact_vas_checkpoint,
    vas_loss,
    validity_metrics,
    apply_validity_to_depth,
)
from core.uw.cost_barrier import (  # noqa: F401
    VGCI_DEFAULT_GAMMA,
    VGCI_DEFAULT_STRENGTH,
    apply_vgci,
)
from core.uw.msc import (  # noqa: F401
    MSCRefiner,
    VASMSCRefinement,
    RegionalDisparityAccumulator,
    ValidityAccumulator,
    boundary_band,
    global_disparity_target,
    msc_loss,
)
