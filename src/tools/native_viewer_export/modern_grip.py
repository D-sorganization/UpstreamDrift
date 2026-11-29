"""Modern grip default for native_viewer_export (#14750, #15142).

Upgrades unrevised or legacy-capsule golfer specs to the current golfer model
(``skinned_human`` hands, ``skinned_cc0`` body when supported,
``skinned_hand_wrists`` revision, and ``DEFAULT_GRIP_POSE`` with
``grip_strength_deg=0.0`` and ``lead_v_azimuth_deg=20.0``) unless explicitly
opted out.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from src.shared.python.core.handedness import subject_handedness
from src.shared.python.model_appearance.club_assembly import assembly_from_spec
from src.shared.python.model_appearance.golfer_model_versions import (
    current_golfer_model,
)
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
    apply_skinned_hand_wrists,
)
from src.shared.python.motion_matching.execution.spec_revisions import (
    with_current_golfer_model,
)

logger = logging.getLogger(__name__)


def _is_already_modern(doc: dict[str, Any]) -> bool:
    """Return True when ``doc`` already uses the current golfer model."""
    current = current_golfer_model()
    subject = doc.get("subject")
    if not isinstance(subject, dict):
        return False
    rev = doc.get("spec_revision")
    return (
        subject.get("hand_visual_backend") == current.hand_visual_backend
        and subject.get("body_visual_backend") == current.body_visual_backend
        and isinstance(rev, dict)
        and rev.get("configuration") == current.spec_revision_configuration
    )


def ensure_modern_grip_spec(
    spec_bytes: bytes,
    *,
    allow_legacy: bool = False,
    include_skinned_body: bool = True,
) -> bytes:
    """Upgrade ``spec_bytes`` to the modern skinned grip and body by default.

    Ensures ``hand_visual_backend == "skinned_human"``,
    ``body_visual_backend == "skinned_cc0"`` (when ``include_skinned_body`` is
    True, via ``with_current_golfer_model(..., shaft_model="rigid")``), and
    the ``skinned_hand_wrists`` revision (via ``apply_skinned_hand_wrists``,
    using ``DEFAULT_GRIP_POSE`` with ``grip_strength_deg=0.0`` and
    ``lead_v_azimuth_deg=20.0`` when ``grip_config`` is unset). Already-modern
    specs are returned unchanged.

    Note:
        The spec's existing shaft/DOF layout is preserved (``shaft_model="rigid"``)
        and ``skinned_arm_refit.refit_arms_to_club`` is intentionally not run
        here so pre-fitted ``q`` trajectories in ``InputBundle`` (e.g.
        ``driver_v2_bundle.npz``) can be replayed directly without altering
        joint coordinates or running per-frame IK.

    Args:
        spec_bytes: Raw UTF-8 JSON bytes of the full-body spec document.
        allow_legacy: When True, preserve unrevised or ``capsule`` specs as-is.
        include_skinned_body: When True, also set ``body_visual_backend`` to
            ``skinned_cc0``. Set to False for legacy-body specs lacking
            ``skinned_cc0`` body role frames (e.g. ``thigh_l``).

    Returns:
        Upgraded UTF-8 JSON spec bytes (or ``spec_bytes`` unchanged if already
        modern, opted out, or not a club-bearing golfer spec).
    """
    if allow_legacy:
        return spec_bytes
    doc = json.loads(spec_bytes)
    if not isinstance(doc, dict) or not isinstance(doc.get("subject"), dict):
        return spec_bytes
    if _is_already_modern(doc):
        return spec_bytes

    if doc.get("spec_revision") is None:
        doc.pop("spec_revision", None)

    if assembly_from_spec(doc) is not None and subject_handedness(doc) != "left":
        if include_skinned_body:
            doc, _ = with_current_golfer_model(doc, doc["subject"], shaft_model="rigid")
        else:
            doc = apply_skinned_hand_wrists(doc)
        return json.dumps(doc).encode("utf-8")

    if subject_handedness(doc) == "left":
        logger.warning(
            "Skipping automatic skinned_hand_wrists upgrade for unrevised left-handed spec"
        )
    return spec_bytes
