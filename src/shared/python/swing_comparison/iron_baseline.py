"""Capture-B tour-average target and independent flexible 7-iron runs (#17887)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from src.shared.python.motion_matching.club_models import IRON_7, ClubSpec
from src.shared.python.motion_matching.execution.assets import get_capture_c3d
from src.shared.python.motion_matching.tour_capture_contract import TOUR_CAPTURE_IRON
from src.shared.python.swing_comparison.swing_family import (
    SwingFamilySpec,
    SwingLibraryRecord,
)
from src.shared.python.tour_baselines import (
    MEASUREMENT_MAP_IRON,
    PROVENANCE_IRON,
    SWING_EVENTS_IRON,
    CanonicalTourTarget,
    load_canonical_tour_target,
)

IRON_LADDER = tuple(
    SwingFamilySpec(club="7iron", target_chs_mph=mph)
    for mph in (75.0, 85.0, None, 100.0, 110.0)
)


@dataclass(frozen=True, eq=False)
class IronBaseline:
    """A verified target identity, not a claim of dynamical feasibility."""

    target: CanonicalTourTarget
    shaft_model_id: str
    baseline_id: ClassVar[str] = "capture-B"
    club: ClassVar[ClubSpec] = IRON_7

    def __post_init__(self) -> None:
        if not isinstance(self.shaft_model_id, str) or not self.shaft_model_id.strip():
            raise ValueError("Expected a calibrated flexible shaft model ID")
        ref = self.target
        spec = TOUR_CAPTURE_IRON
        if (
            not isinstance(ref, CanonicalTourTarget)
            or ref.kind != "iron"
            or ref.capture.source_sha256 != spec.sha256
            or ref.frames != spec.frames
            or not math.isclose(ref.rate_hz, spec.rate_hz)
            or ref.labels != spec.labels
            or ref.events != SWING_EVENTS_IRON
            or ref.measurement_map != MEASUREMENT_MAP_IRON
            or ref.provenance != PROVENANCE_IRON
        ):
            raise ValueError(
                "Expected the canonical capture-B target and iron metadata"
            )

    @property
    def unretimed_ref_id(self) -> str:
        """Match all rungs to this capture and the same flexible shaft."""
        return f"{self.baseline_id}:{TOUR_CAPTURE_IRON.sha256}:{self.shaft_model_id}"


def load_iron_baseline(
    *, shaft_model_id: str, path: Path | None = None
) -> IronBaseline:
    """Verify the iron C3D and return its native events and club model.

    Missing or unrelated inputs raise. No driver or generic swing is substituted.
    """
    source = get_capture_c3d("iron", path)
    target = load_canonical_tour_target(source, kind="iron")
    return IronBaseline(target, shaft_model_id)


IronSolver = Callable[[IronBaseline, SwingFamilySpec], SwingLibraryRecord]


def _checked(
    record: SwingLibraryRecord, baseline: IronBaseline, spec: SwingFamilySpec
) -> SwingLibraryRecord:
    if not isinstance(record, SwingLibraryRecord):
        raise TypeError("Expected a Swing Library record")
    row = SwingLibraryRecord.model_validate(record.model_dump())
    if (
        row.requested_params != spec
        or row.shaft_model_id != baseline.shaft_model_id
        or row.unretimed_ref_id != baseline.unretimed_ref_id
        or row.retiming_mode != "uniform"
    ):
        raise ValueError("The solver changed the requested iron path, shaft or timing")
    if row.execution_status == "completed":
        speed = row.achieved_params.achieved_chs_mph if row.achieved_params else None
        if speed is None:
            raise ValueError("A completed rung requires measured pre-impact speed")
        if spec.target_chs_mph is None:
            if row.achieved_retiming_alpha != 1.0:
                raise ValueError("The iron baseline must retain native timing")
        elif abs(speed - spec.target_chs_mph) > 0.1:
            raise ValueError("The solver missed the requested iron speed")
    return row


def run_iron_ladder(
    baseline: IronBaseline, solve: IronSolver
) -> tuple[SwingLibraryRecord, ...]:
    """Solve native timing first, then each target from the original baseline.

    Return 75, 85, base, 100, 110 mph in presentation order. The solver must
    use the iron's own flexible calibration and return failed attempts explicitly.
    Invalid outputs raise. No admission badge or speed is inferred here.
    """
    if not isinstance(baseline, IronBaseline) or not callable(solve):
        raise TypeError("Expected an iron baseline and a coupled solver")
    records: dict[SwingFamilySpec, SwingLibraryRecord] = {}
    ids: set[str] = set()
    for spec in sorted(IRON_LADDER, key=lambda s: s.target_chs_mph is not None):
        row = _checked(solve(baseline, spec), baseline, spec)
        if row.record_id in ids:
            raise ValueError("Each iron rung needs an independent record ID")
        ids.add(row.record_id)
        records[spec] = row
    return tuple(records[spec] for spec in IRON_LADDER)
