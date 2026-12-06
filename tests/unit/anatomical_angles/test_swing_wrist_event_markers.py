"""Library tests for event markers on the wrist read-out axis (#15275)."""

from __future__ import annotations

import numpy as np
import pytest

import scripts.plot_swing_wrist_readout as plot_mod
from src.shared.python.anatomical_angles import swing_wrist_readout as swr
from src.shared.python.anatomical_angles.swing_wrist_event_markers import (
    DEFAULT_MARKER_EVENTS,
    event_marker_positions,
)
from tests.unit.anatomical_angles.test_event_table import EVENTS, TIME, _table
from tests.unit.anatomical_angles.test_swing_wrist_readout import _event_readout, _spec

pytestmark = pytest.mark.unit


def _zeros_readout(
    n_frames: int, *, dt_s: float | None = None
) -> swr.SwingWristReadout:
    spec = _spec()
    q = np.zeros((n_frames, len(spec["coordinate_order"])))
    cfg = None if dt_s is None else swr.SwingWristReadoutSettings(dt_s=dt_s)
    return swr.swing_wrist_readout(spec, q, settings=cfg)


def test_positions_land_on_the_readout_time_axis_in_request_order() -> None:
    readout, table = _event_readout(), _table()
    assert tuple(DEFAULT_MARKER_EVENTS) == ("address", "top", "impact")
    positions = event_marker_positions(readout, table)
    assert tuple(positions) == DEFAULT_MARKER_EVENTS
    assert positions == pytest.approx(
        {name: float(TIME[EVENTS[name]]) for name in DEFAULT_MARKER_EVENTS}
    )
    assert tuple(event_marker_positions(readout, table, marker_events=("impact",))) == (
        "impact",
    )


def test_undetected_events_are_skipped_and_never_guessed() -> None:
    readout = _event_readout()
    partial = _table(events={"address": 0, "impact": 4})
    assert tuple(event_marker_positions(readout, partial)) == ("address", "impact")


def test_frame_index_is_the_axis_when_the_readout_has_no_times() -> None:
    readout = _zeros_readout(len(TIME))
    assert readout.time_s is None
    assert event_marker_positions(readout, _table()) == {
        name: float(EVENTS[name]) for name in DEFAULT_MARKER_EVENTS
    }


def test_unknown_marker_event_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown marker event"):
        event_marker_positions(
            _event_readout(), _table(), marker_events=("address", "swing")
        )


def test_event_frame_beyond_the_readout_is_refused() -> None:
    with pytest.raises(ValueError, match="outside the read-out"):
        event_marker_positions(_zeros_readout(3), _table())


def test_the_plot_script_delegates_to_the_library_implementation() -> None:
    readout, table = _event_readout(), _table()
    assert plot_mod.DEFAULT_MARKER_EVENTS is DEFAULT_MARKER_EVENTS
    assert plot_mod.event_marker_positions(readout, table) == event_marker_positions(
        readout, table
    )
    refused = plot_mod.PlotSettings(marker_events=("address", "swing"))
    with pytest.raises(ValueError, match="unknown marker event"):
        plot_mod.event_marker_positions(readout, table, plot_settings=refused)
