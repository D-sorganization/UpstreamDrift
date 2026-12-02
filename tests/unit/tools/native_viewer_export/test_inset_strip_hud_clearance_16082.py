"""#16082 visual QC: the inset strip clears the HUD rows and the golfer's feet.

The 60 fps MuJoCo QC at 1280x720 found the strip's fixed 52 px clearance cut
through the first bottom-left HUD row ("MuJoCo Renderer | Driver | t = ...")
and covered the feet and the lower GRF arrows. The strip now sits on top of the
HUD block the frame actually draws, and leaves a transparent central corridor
where the camera frames the golfer.

The review of that change (#16110) added two demands pinned here: the panel
layout is a tested rule rather than a side effect of the corridor erase, and a
frame with no band that clears the HUD drops the inset instead of raising in the
middle of an export.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.tools.native_viewer_export import compositor
from src.tools.native_viewer_export.inset_strip import (
    HUD_GAP_PX,
    Curve,
    Panel,
    StripRenderer,
    StripSeries,
    corridor_px,
    render_strip,
    strip_bbox,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

#: width of the strip that a 1280x720 showcase frame gets (strip_size_for)
STRIP_W = 1250
STRIP_H = 144
#: the narrowest panel the layout rule may produce, as a fraction of the strip
MIN_PANEL_FRAC = 0.06

_LEGEND = (
    "Ref Force: 775 N (0.50 m) | Ref Torque: 10 N*m (r=0.01 m) | "
    "Scale: body_weight | Engine: mujoco | Kinds: contact, gravity, joint_actuator"
)


def _series() -> StripSeries:
    t = np.linspace(0.0, 1.65, 50)
    return StripSeries(
        "grf",
        t,
        (
            Panel("Vertical GRF (BW)", (Curve("net", np.ones_like(t), "#ffeb5a"),)),
            Panel("Net CoP (m)", (Curve("X", np.zeros_like(t), "#6fe08a"),)),
        ),
        1.32,
    )


def _hud(extra: tuple[str, ...] = ()) -> compositor.HudInfo:
    return compositor.HudInfo(
        time_s=1.3,
        engine="MuJoCo Renderer",
        club="Driver",
        legend=_LEGEND,
        speed=1.0,
        ms_from_impact=-26.0,
        extra_lines=("Replay: Feedback-Tracked Dynamics (closed loop)", *extra),
    )


def _hud_rows(shape: tuple[int, ...], hud: compositor.HudInfo) -> list:
    size, width = compositor.HUD_SIZE_PX, int(shape[1])
    rows = [r for t in hud.lines() for r in compositor.wrap_hud_line(t, width, size)]
    return compositor.hud_line_boxes(shape, rows, size)


@pytest.mark.parametrize("shape", [(720, 1280, 3), (360, 640, 3)])
@pytest.mark.parametrize("extra", [(), ("Event: impact", "Flight: carry 251 m")])
def test_strip_sits_above_every_hud_row(shape, extra) -> None:
    hud = _hud(extra)
    frame = np.full(shape, 40, np.uint8)
    out = StripRenderer(_series()).draw(frame, 1.3, hud)
    changed = (out != frame).any(axis=2)
    top = min(box[1] for box in _hud_rows(shape, hud))
    assert changed.any()
    assert not changed[top:].any(), "the strip covers a HUD row"


def test_strip_bbox_ends_above_the_given_hud_top() -> None:
    renderer = StripRenderer(_series())
    frame = np.full((720, 1280, 3), 40, np.uint8)
    renderer.draw(frame, 0.2, _hud())
    strip = renderer._rendered[(720, 1280)]
    top = compositor.hud_top_px(frame.shape, _hud())
    box = strip_bbox(frame.shape, strip, top)
    assert box is not None
    _, y0, _, y1 = box
    assert 0 <= y0 < y1 < top


@pytest.mark.parametrize("shape", [(720, 1280, 3), (360, 640, 3)])
def test_central_corridor_stays_clear_for_the_feet_and_grf_arrows(shape) -> None:
    rng = np.random.default_rng(16082)
    frame = rng.integers(0, 255, shape, dtype=np.uint8)
    out = StripRenderer(_series()).draw(frame, 1.3, _hud())
    cx0, cx1 = corridor_px(int(shape[1]))
    assert cx0 < shape[1] // 2 < cx1
    assert cx1 - cx0 >= int(0.3 * shape[1])
    assert (out[:, cx0:cx1] == frame[:, cx0:cx1]).all()


def test_strip_without_a_hud_keeps_the_edge_margin() -> None:
    frame = np.full((360, 640, 3), 40, np.uint8)
    out = StripRenderer(_series()).draw(frame, 0.5)
    changed = (out != frame).any(axis=2)
    assert not changed[360 - compositor.HUD_LAYOUT.edge_margin_px :].any()


# --- panel layout (review blockers F1 and F2) ----------------------------------------


def _series_of(panels: int) -> StripSeries:
    """A strip series with ``panels`` panels, as the builders produce them."""
    t = np.linspace(0.0, 1.65, 50)
    return StripSeries(
        "grf",
        t,
        tuple(
            Panel(f"Series {k} (u)", (Curve(f"c{k}", np.sin(t + k), "#ffffff"),))
            for k in range(panels)
        ),
        1.32,
    )


@pytest.mark.parametrize("panels", [2, 3, 4])
def test_every_panel_is_placed_outside_the_corridor(panels) -> None:
    """Pin the layout rule, not only the corridor erase that hides a broken one."""
    maps = render_strip(_series_of(panels), STRIP_W, STRIP_H).maps
    cx0, cx1 = corridor_px(STRIP_W)
    assert len(maps) == panels
    spans = sorted((m.x0, m.x1) for m in maps)
    for x0, x1 in spans:
        assert x1 - x0 >= int(MIN_PANEL_FRAC * STRIP_W), f"panel is {x1 - x0} px wide"
        assert x1 <= cx0 or x0 >= cx1, f"panel {x0}..{x1} is drawn over the feet"
    assert all(head[1] <= tail[0] for head, tail in zip(spans, spans[1:], strict=False))
    left = [m for m in maps if m.x1 <= cx0]
    assert len(left) == (panels + 1) // 2, "the left side holds ceil(n / 2) panels"


def test_a_single_panel_keeps_the_full_strip_width() -> None:
    """A one-panel GRF or grip strip must not be crushed into the left third."""
    maps = render_strip(_series_of(1), STRIP_W, STRIP_H).maps
    assert len(maps) == 1
    assert maps[0].x0 <= int(0.08 * STRIP_W)
    assert maps[0].x1 >= int(0.92 * STRIP_W)


@pytest.mark.parametrize("panels", [1, 2])
def test_the_corridor_stays_transparent_in_the_strip_image(panels) -> None:
    """The rendered strip carries the corridor hole, not just the compositor."""
    cx0, cx1 = corridor_px(STRIP_W)
    strip = render_strip(_series_of(panels), STRIP_W, STRIP_H)
    assert not strip.rgba[:, cx0:cx1, 3].any()


# --- placement survives a wrapped HUD ------------------------------------------------


def _wrapped_hud(rows: int) -> compositor.HudInfo:
    return _hud(
        tuple(
            f"Wrapped HUD row {k}: with text long enough to need the width"
            for k in range(rows)
        )
    )


@pytest.mark.parametrize("shape", [(720, 1280, 3), (360, 640, 3), (270, 480, 3)])
def test_the_strip_is_anchored_a_small_gap_above_the_hud_block(shape) -> None:
    """HUD_GAP_PX is a clearance, so it stays small enough to read as one block."""
    frame = np.full(shape, 40, np.uint8)
    hud = _hud()
    renderer = StripRenderer(_series())
    renderer.draw(frame, 1.3, hud)
    top = compositor.hud_top_px(shape, hud)
    box = strip_bbox(shape, renderer._rendered[(shape[0], shape[1])], top)
    assert box is not None
    assert box[3] == top - HUD_GAP_PX
    assert HUD_GAP_PX <= 8


@pytest.mark.parametrize("shape", [(720, 1280, 3), (360, 640, 3), (200, 320, 3)])
@pytest.mark.parametrize("rows", [0, 4, 12, 24])
def test_a_wrapped_hud_never_aborts_the_placement(shape, rows) -> None:
    """No frame size may raise: without a clear band the inset is dropped."""
    hud = _wrapped_hud(rows)
    frame = np.full(shape, 40, np.uint8)
    out = StripRenderer(_series()).draw(frame, 1.3, hud)
    changed = (out != frame).any(axis=2)
    assert not changed[max(compositor.hud_top_px(shape, hud), 0) :].any()


def test_strip_bbox_reports_no_room_as_none() -> None:
    renderer = StripRenderer(_series())
    frame = np.full((360, 640, 3), 40, np.uint8)
    renderer.draw(frame, 0.2, _hud())
    strip = renderer._rendered[(360, 640)]
    assert strip_bbox(frame.shape, strip, strip.height + HUD_GAP_PX - 1) is None
    assert strip_bbox(frame.shape, strip, strip.height + HUD_GAP_PX) is not None


def test_the_band_follows_the_hud_rows_of_the_current_frame() -> None:
    """Two frames of one clip whose HUD row counts differ place the band differently.

    The strip is measured per frame on purpose: its contract is to clear the HUD
    block that frame draws, so a frame that adds a row lifts the whole band by
    exactly the row pitch instead of covering the new row.
    """
    shape = (720, 1280, 3)
    renderer = StripRenderer(_series())
    renderer.draw(np.full(shape, 40, np.uint8), 1.3, _hud())
    strip = renderer._rendered[(720, 1280)]
    few = compositor.hud_top_px(shape, _hud())
    many = compositor.hud_top_px(shape, _wrapped_hud(3))
    box_few = strip_bbox(shape, strip, few)
    box_many = strip_bbox(shape, strip, many)
    assert box_few is not None and box_many is not None
    assert many < few
    assert box_many[3] == box_few[3] - (few - many)
