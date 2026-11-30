"""#16082 visual QC: the inset strip clears the HUD rows and the golfer's feet.

The 60 fps MuJoCo QC at 1280x720 found the strip's fixed 52 px clearance cut
through the first bottom-left HUD row ("MuJoCo Renderer | Driver | t = ...")
and covered the feet and the lower GRF arrows. The strip now sits on top of the
HUD block the frame actually draws, and leaves a transparent central corridor
where the camera frames the golfer.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.tools.native_viewer_export import compositor
from src.tools.native_viewer_export.inset_strip import (
    Curve,
    Panel,
    StripRenderer,
    StripSeries,
    corridor_px,
    strip_bbox,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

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
    _, y0, _, y1 = strip_bbox(frame.shape, strip, top)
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
