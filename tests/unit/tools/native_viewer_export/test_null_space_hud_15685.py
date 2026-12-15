"""The forces render states its null-space note in the HUD (#15685, K4).

A kinetic-match bundle carries one solution in the null space of the closed
arm loop. Its receipt records which controller or objective chose it
(``provenance["kinetic_match"]["null_space"]``); every clip of that bundle
must say so next to the replay-mode label, never only in the receipt.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.motion_matching import kinetic_match as km
from src.tools.native_viewer_export import replay_mode as rm

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

TRACKED_NOTE = (
    "One solution in the null space of the closed arm loop chosen by the "
    "computed-torque controller and its gains, not unique or measured."
)


def _bundle(efforts: np.ndarray, provenance: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        efforts=efforts, hold_efforts=None, provenance=provenance or {}
    )


def _kinetic(mode: str, note: object) -> SimpleNamespace:
    return _bundle(
        np.ones((4, 2)),
        {"replay_mode": mode, "kinetic_match": {"null_space": note}},
    )


def test_tracked_kinetic_match_hud_shows_mode_and_null_space_note() -> None:
    lines = rm.hud_lines_of(_kinetic("feedback_tracked_dynamics", TRACKED_NOTE))
    assert lines == (
        rm.hud_line(rm.ReplayMode.FEEDBACK_TRACKED),
        rm.null_space_prefix() + TRACKED_NOTE,
    )


def test_inverse_dynamics_kinetic_match_hud_shows_its_note() -> None:
    lines = rm.hud_lines_of(_kinetic("inverse_dynamics", km.NULL_SPACE_NOTE))
    assert lines[0] == rm.hud_line(rm.ReplayMode.INVERSE_DYNAMICS)
    assert lines[1].endswith(km.NULL_SPACE_NOTE)


def test_bundle_without_a_kinetic_match_keeps_only_the_mode_line() -> None:
    bundle = _bundle(np.ones((4, 2)), {"controller": "computed-torque"})
    assert rm.hud_lines_of(bundle) == (rm.hud_line_of(bundle),)
    assert rm.null_space_hud_line(bundle) is None


def test_kinematic_replay_shows_no_null_space_note() -> None:
    """Zero efforts show no forces, so no force-solution note applies."""
    bundle = _bundle(np.zeros((4, 2)), {"kinetic_match": {"null_space": TRACKED_NOTE}})
    assert rm.hud_lines_of(bundle) == (rm.hud_line(rm.ReplayMode.KINEMATIC),)


@pytest.mark.parametrize("note", ["", "   ", 3, None])
def test_a_recorded_but_unusable_note_is_refused(note: object) -> None:
    """A receipt that names the null space but leaves the note blank fails
    closed instead of rendering forces without it."""
    with pytest.raises(ValueError, match="null-space note"):
        rm.hud_lines_of(_kinetic("feedback_tracked_dynamics", note))


def test_a_malformed_receipt_is_refused() -> None:
    bundle = _bundle(
        np.ones((4, 2)),
        {"replay_mode": "inverse_dynamics", "kinetic_match": "receipt"},
    )
    with pytest.raises(ValueError, match="kinetic_match"):
        rm.null_space_hud_line(bundle)


def test_null_space_prefix_comes_from_settings() -> None:
    prefix = rm.null_space_prefix()
    assert prefix.strip() and prefix.endswith(" ")


def test_the_export_loop_draws_every_replay_hud_line() -> None:
    """The clip loop's fixed HUD lines come from ``hud_lines_of``, so a forces
    render carries the null-space note on every frame, not only the label."""
    import inspect

    from src.tools.native_viewer_export import core

    source = inspect.getsource(core._export_clip)
    assert "*replay_mode.hud_lines_of(swing.bundle)" in source
    assert "replay_mode.hud_line_of(" not in source
