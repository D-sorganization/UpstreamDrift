"""Readable tilt plot, ring angle readout and tighter crop (synthetic data only)."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pyvista")

from src.shared.python.momentum.render import tilt
from src.shared.python.momentum.render.context import Context
from src.shared.python.momentum.render.pose import synthetic_pose

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def context() -> Context:
    return Context.build(synthetic_pose(21))


def test_unwrap_has_no_false_sweep_at_the_fold() -> None:
    out = tilt.unwrap_tilt(np.array([80.0, 89.0, -89.0, -80.0]))
    assert out == pytest.approx([80.0, 89.0, 91.0, 100.0])


def test_unwrap_keeps_gaps_and_continues_on_the_nearest_turn() -> None:
    out = tilt.unwrap_tilt(np.array([np.nan, 85.0, np.nan, -85.0]))
    assert np.isnan(out[[0, 2]]).all()
    assert out[[1, 3]] == pytest.approx([85.0, 95.0])


@pytest.mark.parametrize(
    ("degrees", "down", "view", "text"),
    [
        (12.4, False, "face_on", "12° toward target"),
        (-30.0, False, "down_the_line", "30° away from ball"),
        (5.0, True, "face_on", "5° toward target (points down)"),
        (np.nan, False, "face_on", "not stable"),
    ],
)
def test_tilt_phrase(degrees: float, down: bool, view: str, text: str) -> None:
    assert tilt.tilt_phrase(degrees, down, view) == text


def test_readout_names_every_ring(context: Context) -> None:
    seen = tilt.two_views([context], (960, 660))[0]["face_on"]
    angles = tilt.ring_angles(seen, 10, "group_com")
    assert list(angles) == list(context.groups)
    assert all(a == "not stable" or "°" in a for a in angles.values())


def test_readout_needs_a_level_view(context: Context) -> None:
    with pytest.raises(ValueError, match="view"):
        tilt.ring_angles(context, 0, "group_com")


def test_stills_are_cropped_tighter_than_the_default(context: Context) -> None:
    size = (1248, 1080)
    seen = tilt.two_views([context], size, still=True)[0]["face_on"]
    row = context.pose.events["top"]
    loose = replace(context, camera=seen.camera).camera_for(row, size)
    assert seen.camera_for(row, size).half_height_m < 0.9 * loose.half_height_m


@pytest.mark.parametrize("across", [False, True])
def test_plot_shades_the_window_and_fits_the_size(
    context: Context, across: bool
) -> None:
    events = {n: float(context.pose.time_s[r]) for n, r in context.pose.events.items()}
    window = (events["top"], events["impact"] + 0.25)
    image = tilt.tilt_plot(
        [context.pose.time_s],
        [context],
        events=events,
        window=window,
        across=across,
        size=(1920, 420),
    )
    assert image.size == (1920, 420)


def test_plot_rejects_an_empty_window(context: Context) -> None:
    with pytest.raises(ValueError, match="window"):
        tilt.tilt_plot([context.pose.time_s], [context], events={}, window=(1.0, 1.0))


def test_every_row_gets_one_phase_without_steps() -> None:
    from src.shared.python.momentum.compare_views.tilt import _phase_of_rows

    out = _phase_of_rows(np.array([0.0, 1.0, 2.0, 3.0]), [1, 1, 3, 3], 5)
    assert np.isnan(out[[0, 4]]).all()
    assert out[1:4] == pytest.approx([0.0, 1.0, 2.0])
