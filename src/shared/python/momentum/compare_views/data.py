"""Both swings of a comparison payload, on shared scales and one phase axis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..core import MomentumVisuals

# The v1 loader only reads files; reuse its frame decoder for the nested dicts.
from ..render.payload import _frame
from ..render.context import Context
from ..render.pose import PoseTrack
from ..render.stage import Camera


def cue(difference: float | None, uncertainty: float | None) -> str:
    """Describe subject minus reference against its sensitivity band."""
    if difference is None or uncertainty is None:
        return "not determinable"
    if abs(difference) <= uncertainty:
        return "within uncertainty"
    return "higher" if difference > 0 else "lower"


def _visuals(wire: Mapping[str, Any]) -> MomentumVisuals:
    fields = {k: v for k, v in wire.items() if k != "version"}
    fields["frames"] = tuple(_frame(frame) for frame in wire["frames"])
    return MomentumVisuals(**fields)


@dataclass(frozen=True)
class Pair:
    """Subject and reference contexts with the comparison's traces."""

    subject: Context
    reference: Context
    events: tuple[str, ...]
    phase: NDArray[np.float64]
    subject_rows: tuple[int, ...]
    reference_rows: tuple[int, ...]
    traces: Mapping[str, Mapping[str, Any]]
    limits: tuple[str, ...]
    # Fitted cameras per view, so a clip frames once instead of every frame.
    cameras: dict[tuple[str, tuple[int, int], bool], dict[str, Camera]] = field(
        default_factory=dict, compare=False
    )

    @classmethod
    def build(
        cls, wire: Mapping[str, Any], subject: PoseTrack, reference: PoseTrack
    ) -> Pair:
        """Build from a wire comparison (version 1) and one pose per swing."""
        if wire.get("version") != 1:
            raise ValueError(f"unsupported comparison: {wire.get('version')!r}")
        return cls(
            Context.build(subject, _visuals(wire["subject"])),
            Context.build(reference, _visuals(wire["reference"])),
            tuple(wire["events"]),
            np.asarray(wire["phase"], dtype=float),
            tuple(wire["subject_frame"]),
            tuple(wire["reference_frame"]),
            {t["key"]: t for t in wire["traces"]},
            tuple(wire["limits"]),
        )

    @property
    def groups(self) -> tuple[str, ...]:
        """Group names of the preset, shared by both swings."""
        return self.subject.groups

    def row(self, context: Context, sample: int) -> int:
        """Pose and payload row of ``context`` at phase ``sample``."""
        rows = self.subject_rows if context is self.subject else self.reference_rows
        return rows[sample]

    def event_sample(self, name: str) -> int:
        """Phase sample at the named swing event."""
        if name not in self.events:
            raise ValueError(f"unknown event: {name!r}")
        return int(np.abs(self.phase - self.events.index(name)).argmin())

    def ring_ref(self, mode: str) -> float:
        """|H| at the full ring radius: largest group value of either swing."""
        return max(c.ring_ref(mode) for c in (self.subject, self.reference))

    def whole_ref(self, mode: str) -> float:
        """Scale of the combined ring, so it is also at most full radius."""
        whole = max(
            float(np.linalg.norm(frame.whole.angular[mode].vector))
            for context in (self.subject, self.reference)
            for frame in context.payload.frames
        )
        return max(whole, self.ring_ref(mode))

    def camera(self, context: Context) -> Camera:
        """Reference view direction and scale, centred on ``context``'s golfer."""
        x, y, _ = context.camera.focus
        return Camera((x, y, 0.6), self.reference.camera.direction, 1.7)

    def series(self, key: str, field: str) -> NDArray[np.float64]:
        """One trace column over phase; ``nan`` where not determinable."""
        return np.array(self.traces[key][field], dtype=float)

    def group_cue(self, group: str, quantity: str, sample: int) -> str:
        """Cue for one group's magnitude, from body-size-normalised values."""
        trace = self.traces[f"{group}.{quantity}.magnitude"]
        return cue(
            trace["difference_normalised"][sample],
            trace["uncertainty_normalised"][sample],
        )
