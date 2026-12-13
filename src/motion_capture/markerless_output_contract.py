"""Output-authority contract for the WP-1 preview and WP-2 coaching seed (#16390).

ADR 0041 makes every markerless output's authority explicit. The quick
preview (WP-1) and the monocular coaching seed (WP-2) are model-conditioned
paths: their outputs are badged ``model_scenario`` and are never
``authoritative``. Each work package also has a closed set of claim scopes, so
an absolute X-factor or an inverse-dynamics claim is refused here instead of
leaking into a coaching report.
"""

from __future__ import annotations

from dataclasses import dataclass

MODEL_SCENARIO = "model_scenario"
WP1_PREVIEW = "wp1_quick_preview"
WP2_COACHING = "wp2_coaching_seed"

#: Scopes each work package may claim under ADR 0041.
ALLOWED_SCOPES: dict[str, frozenset[str]] = {
    WP1_PREVIEW: frozenset({"quick_preview", "visual_coaching"}),
    WP2_COACHING: frozenset(
        {"ik_seed_pose", "two_d_geometry", "tempo", "within_golfer_trend"}
    ),
}

#: Claims a monocular seed can never support, whatever its scope set says.
FORBIDDEN_SCOPES: frozenset[str] = frozenset(
    {"absolute_x_factor", "inverse_dynamics", "joint_kinetics"}
)


class OutputAuthorityError(ValueError):
    """A markerless output claimed more authority than its work package has."""


@dataclass(frozen=True)
class ModelScenarioClaim:
    """One ADR-0041 claim: a work package, a scope and its authority badge.

    Attributes:
        pipeline: Work package identifier, :data:`WP1_PREVIEW` or
            :data:`WP2_COACHING`.
        scope: What the output claims, from that package's allowed set.
        provenance_tag: Always :data:`MODEL_SCENARIO` for these packages.
        authoritative: Always ``False``; a preview or coaching seed is not a
            measurement.
    """

    pipeline: str
    scope: str
    provenance_tag: str = MODEL_SCENARIO
    authoritative: bool = False

    def __post_init__(self) -> None:
        """Refuse an authority badge or scope the work package cannot claim."""
        if self.pipeline not in ALLOWED_SCOPES:
            raise OutputAuthorityError(f"unknown markerless pipeline {self.pipeline!r}")
        if self.provenance_tag != MODEL_SCENARIO:
            raise OutputAuthorityError(
                f"WP-1/WP-2 outputs must be badged {MODEL_SCENARIO!r}, "
                f"got {self.provenance_tag!r}"
            )
        if self.authoritative is not False:
            raise OutputAuthorityError("WP-1/WP-2 outputs are never authoritative")
        if self.scope in FORBIDDEN_SCOPES:
            raise OutputAuthorityError(
                f"scope {self.scope!r} exceeds WP-1/WP-2 authority"
            )
        if self.scope not in ALLOWED_SCOPES[self.pipeline]:
            raise OutputAuthorityError(
                f"scope {self.scope!r} is not allowed for {self.pipeline!r}"
            )
