"""Place detected swing events on the wrist read-out axis (#15275).

:mod:`anatomical_angles.swing_wrist_readout` samples the wrist and forearm
series per frame; :class:`anatomical_angles.event_table.AnatomicalEventTable`
carries the frames the caller detected. This module is the single seam between
the two, so a renderer maps events onto its own axis without re-deriving that
mapping.

Events the table did not detect are skipped, never guessed. A detected event
whose frame lies outside the read-out is refused: the table and the read-out
then describe different motions, and drawing one over the other would present
a marker at a frame no one measured.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.shared.python.anatomical_angles.event_table import (
    EVENT_ORDER,
    AnatomicalEventTable,
)
from src.shared.python.anatomical_angles.swing_wrist_readout import SwingWristReadout

#: Events a wrist read-out is marked with unless the caller asks otherwise.
DEFAULT_MARKER_EVENTS: tuple[str, ...] = ("address", "top", "impact")


def event_marker_positions(
    readout: SwingWristReadout,
    events: AnatomicalEventTable,
    *,
    marker_events: Sequence[str] = DEFAULT_MARKER_EVENTS,
) -> dict[str, float]:
    """Return the x-axis position of each requested event, in request order.

    ``marker_events`` selects and orders the events to place; every name must
    be in :data:`anatomical_angles.event_table.EVENT_ORDER`. A position is in
    seconds when ``readout.time_s`` is set, otherwise the frame index, which is
    exactly the axis the read-out plots against.

    Raises:
        ValueError: an unknown event name, or a detected frame outside the
            read-out.
    """
    unknown = [name for name in marker_events if name not in EVENT_ORDER]
    if unknown:
        raise ValueError(
            f"unknown marker event(s) {unknown}; expected a subset of {EVENT_ORDER}"
        )
    n_frames = len(readout.frame_index)
    positions: dict[str, float] = {}
    for name in marker_events:
        if name not in events.events:
            continue
        frame, _ = events.events[name]
        if not 0 <= frame < n_frames:
            raise ValueError(
                f"event {name!r} frame {frame} is outside the read-out "
                f"(0..{n_frames - 1})"
            )
        positions[name] = (
            float(readout.time_s[frame]) if readout.time_s is not None else float(frame)
        )
    return positions


__all__ = ["DEFAULT_MARKER_EVENTS", "event_marker_positions"]
