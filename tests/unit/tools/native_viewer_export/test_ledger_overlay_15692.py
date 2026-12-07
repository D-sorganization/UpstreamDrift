"""The energy ledger linkage reaches the native viewer export HUD (#15692).

``bind_ledger_to_viewer_frames`` had no caller, so no viewer showed a ledger overlay. The
overlay feed now carries one HUD readout per viewer frame, built from the audited bundle.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.shared.python.body_part_viz.viewer_strobe_controls import (
    build_frozen_club_strobes,
    preset_ghost_body,
)
from src.shared.python.physics import energy_ledger_contract as elc
from src.shared.python.physics import energy_ledger_viewer_linkage as elvl
from src.tools.native_viewer_export.ledger_overlay import ledger_hud_lines_fn
from src.tools.native_viewer_export.overlay_feed import OverlayFeed


def _bundle(*, provenance_ok: bool = True, drop_actuator_work: bool = False) -> Any:
    """A bundle bound to the free-fall analytic ledger over three viewer frames."""
    series = elc.build_free_fall_analytic_fixture(duration_s=0.1, dt_s=0.05)
    if drop_actuator_work:
        series = replace(
            series,
            availability=replace(series.availability, actuator_work=False),
            steps=tuple(
                replace(s, actuator_work_j=elc.UNAVAILABLE) for s in series.steps
            ),
        )
    times = tuple(s.time_s for s in series.steps)
    r = range(len(times))
    strobes = build_frozen_club_strobes(
        times,
        [(0.0, 0.0, 1.0 + 0.05 * i) for i in r],
        [(0.2, 0.0, 0.5 + 0.05 * i) for i in r],
        [(0.3, 0.0, 0.4 + 0.05 * i) for i in r],
        stride=1,
    )
    families = (
        elvl.OverlayFamily.WORK_RATE,
        elvl.OverlayFamily.ZTCF_ZVCF_DECOMPOSITION,
    )
    request = elvl.OverlayLinkageRequest(families, provenance_ok)
    return elvl.bind_ledger_to_viewer_frames(
        series, request, preset_ghost_body(), strobes
    )


def _feed(**kwargs: Any) -> OverlayFeed:
    """An overlay feed with no force frames: only the ledger HUD is under test."""
    return OverlayFeed(lambda _i: None, **kwargs)


@pytest.mark.unit
def test_ledger_hud_reads_the_linked_ledger_step_of_each_frame() -> None:
    """Each frame's HUD names that frame's kinetic and potential energy and work rate."""
    bundle = _bundle()
    hud = ledger_hud_lines_fn(bundle)
    for frame in bundle.linked_frames:
        (line, *_rest) = hud(frame.frame_index)
        assert line.startswith("Energy ledger")
        assert f"KE {frame.kinetic_energy_j:.1f} J" in line
        assert f"PE {frame.potential_energy_j:.1f} J" in line
    kinetic = [hud(f.frame_index)[0] for f in bundle.linked_frames]
    assert len(set(kinetic)) > 1, "a free fall changes energy between frames"


@pytest.mark.unit
def test_gated_decomposition_is_named_not_dropped() -> None:
    """Without ZTCF+ZVCF provenance the HUD says the decomposition is gated, with the reason."""
    gated = ledger_hud_lines_fn(_bundle(provenance_ok=False))(0)
    assert any("ZTCF+ZVCF" in line and "gated" in line for line in gated)
    open_ = ledger_hud_lines_fn(_bundle(provenance_ok=True))(0)
    assert not any("gated" in line for line in open_)


@pytest.mark.unit
def test_unavailable_work_rate_reads_na_never_zero() -> None:
    """A channel the ledger could not compute is shown as n/a, not as a zero reading."""
    line = ledger_hud_lines_fn(_bundle(drop_actuator_work=True))(0)[0]
    assert "P n/a" in line
    assert "P 0.0 W" not in line


@pytest.mark.unit
def test_frame_outside_the_bundle_fails_closed() -> None:
    """A viewer frame the bundle does not cover is an error, not a silent blank."""
    bundle = _bundle()
    hud = ledger_hud_lines_fn(bundle)
    with pytest.raises(IndexError, match="frame"):
        hud(len(bundle.linked_frames))
    with pytest.raises(IndexError, match="frame"):
        hud(-1)


@pytest.mark.unit
def test_non_bundle_is_rejected() -> None:
    """The adapter only takes an audited bundle."""
    with pytest.raises(TypeError, match="LedgerViewerLinkageBundle"):
        ledger_hud_lines_fn({"linked_frames": []})  # type: ignore[arg-type]


@pytest.mark.unit
def test_overlay_feed_appends_the_ledger_lines_to_its_hud() -> None:
    """The feed shows the ledger readout after its other HUD lines, and none without a ledger."""
    bundle = _bundle()
    hud = ledger_hud_lines_fn(bundle)
    assert _feed().hud_lines_at(0) == ()
    feed = _feed(ledger_hud=hud, forces_note="replay")
    assert feed.hud_lines_at(1) == ("replay", *hud(1))


@pytest.mark.unit
def test_following_resamples_the_ledger_hud_by_source_state() -> None:
    """A clip frame reads the ledger line of its source state, like the other overlays."""
    bundle = _bundle()
    hud = ledger_hud_lines_fn(bundle)
    feed = _feed(ledger_hud=hud)
    followed = feed.following(object(), lambda i: min(int(i) // 2, 2), smooth=False)
    assert followed.hud_lines_at(0) == hud(0)
    assert followed.hud_lines_at(3) == hud(1)
    assert followed.hud_lines_at(5) == hud(2)


@pytest.mark.unit
def test_held_feed_repeats_the_last_ledger_line() -> None:
    """After the last frame the held feed keeps showing that frame's ledger readout."""
    bundle = _bundle()
    hud = ledger_hud_lines_fn(bundle)
    last = len(bundle.linked_frames) - 1
    held = _feed(ledger_hud=hud).held_after(last)
    assert held.hud_lines_at(last + 7) == hud(last)
