"""Synthetic contracts for a shaft figure that can be composited without pyplot."""

from dataclasses import replace
from itertools import combinations
from typing import Any

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

from src.shared.python.club_fitting.rigid_twin_comparison import (
    RigidTwinComparisonResult,
)
from src.shared.python.clubfitting.shaft_figure import shaft_figure
from src.shared.python.clubfitting.shaft_fit_record import (
    CANONICAL_FLEX_ARCHETYPES,
    FLEX_CLASSES,
    FlexClass,
    ShaftFitRecord,
)
from src.shared.python.clubfitting.shaft_visuals import ShaftFrame

pytestmark = pytest.mark.unit
RECORD = CANONICAL_FLEX_ARCHETYPES["senior_soft"]
POINTS = ((0.0, 0.0, 0.0), (0.5, 0.05, 0.001), (1.0, 0.0, -0.0125))
FRAME = ShaftFrame(POINTS, 2.5, "peak_load")
CONTACT = replace(FRAME, event="first_contact")
PEAK = replace(FRAME, points_m=POINTS[:-1] + ((1.143, -0.115, 0.073),))
IMPACT: dict[FlexClass, RigidTwinComparisonResult] = {
    key: RigidTwinComparisonResult(
        "a" * 64, 1.2, 0.25 * (i - 1), 10.0 + i, 10.0 + i, 0.0, True
    )
    for i, key in enumerate(FLEX_CLASSES)
}


def _texts(fig: Figure) -> list[Text]:
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]


def _labels(fig: Figure) -> str:
    return " ".join(t.get_text() for t in _texts(fig)).replace("−", "-")


@pytest.mark.parametrize("style", ["broadcast-alpha", "print"])
@pytest.mark.parametrize("frame", [None, PEAK, CONTACT])
@pytest.mark.parametrize("dpi", [80, 120])
def test_layout_is_confined_to_lower_dock(
    style: Any, frame: ShaftFrame | None, dpi: int
) -> None:
    fig = shaft_figure(RECORD, style=style, frame=frame, cpm=250, impact=IMPACT)
    assert isinstance(fig, Figure)
    fig.set_dpi(dpi)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba())
    h, w = pixels.shape[:2]
    assert (w, h) == (16 * dpi, 9 * dpi)
    upper = pixels[: int(0.72 * h) - 1]
    if style == "print":
        assert np.all(upper == 255)
    else:
        assert np.all(upper[:, :, 3] == 0)
    assert pixels[-5, 5, 3] == 255
    boxes = []
    for t in _texts(fig):
        box = t.get_window_extent(canvas.get_renderer())
        assert 0 <= box.x0 < box.x1 <= w, t.get_text()
        assert 0 <= box.y0 < box.y1 <= 0.28 * h, t.get_text()
        boxes.append((t.get_text(), box))
    for (a, left), (b, right) in combinations(boxes, 2):
        assert not left.padded(2).overlaps(right), (a, b)
    if frame is PEAK:
        bounds = dict(boxes)
        assert bounds["-115.0 mm"].x0 - bounds["Lead"].x1 > 0.005 * w


def test_sealed_profile_only_has_no_synthetic_motion_or_frequency() -> None:
    fig = shaft_figure(RECORD)
    labels = _labels(fig)
    assert "CPM" in labels and "N·m²" in labels
    for value in (
        RECORD.zone_summary.butt_nm2,
        RECORD.zone_summary.mid_nm2,
        RECORD.zone_summary.tip_nm2,
    ):
        assert f"{value:.1f}" in labels
    assert "Closure" not in labels and "Kick" not in labels
    line = next(line for line in fig.axes[0].lines if line.get_label() == "EI")
    np.testing.assert_allclose(
        np.asarray(line.get_ydata(), dtype=float),
        np.asarray(RECORD.ei_profile.ei_nm2, dtype=float),
    )


def test_signed_curvature_marker_and_units() -> None:
    fig = shaft_figure(RECORD, frame=FRAME, cpm=255.5)
    labels = _labels(fig)
    for text in ("255.5 CPM", "m⁻¹", "Station (m)", "-12.5 mm", "+2.5°", "Peak Load"):
        assert text in labels
    lines = {line.get_label(): line for line in fig.axes[0].lines}
    np.testing.assert_allclose(np.asarray(lines["Zero"].get_ydata(), dtype=float), 0)
    marker = lines["Kick Point"]
    assert tuple(np.asarray(marker.get_xdata(), dtype=float)) == (0.5,)
    assert np.asarray(marker.get_ydata(), dtype=float)[0] == pytest.approx(
        -0.1 / 0.2525
    )


def test_kick_is_at_largest_absolute_curvature_for_uneven_stations() -> None:
    points = (
        (0.0, 0.0, 0.0),
        (0.4, 0.02, -0.005),
        (0.7, 0.06, -0.015),
        (0.8, 0.04, -0.020),
        (1.0, 0.01, -0.025),
    )
    fig = shaft_figure(RECORD, frame=ShaftFrame(points, 0.0))
    lines = {line.get_label(): line for line in fig.axes[0].lines}
    assert tuple(np.asarray(lines["Kick Point"].get_xdata(), dtype=float)) == (0.7,)
    assert np.asarray(lines["Kick Point"].get_ydata(), dtype=float)[0] < 0


@pytest.mark.parametrize("n", [2, 4])
def test_no_kick_is_invented_for_straight_or_sparse_frames(n: int) -> None:
    frame = ShaftFrame(tuple((0.25 * i, 0.0, 0.0) for i in range(n)), 0.0)
    assert "Kick" not in _labels(shaft_figure(RECORD, frame=frame))


def test_only_first_contact_shows_four_flexes_and_verified_quantities() -> None:
    for frame in (None, FRAME, replace(FRAME, event="reversal")):
        assert "m/s" not in _labels(shaft_figure(RECORD, frame=frame, impact=IMPACT))
    labels = _labels(shaft_figure(RECORD, frame=CONTACT, impact=IMPACT))
    for text in (
        "X-Stiff",
        "Stiff",
        "Regular",
        "Senior",
        "-0.25",
        "+0.50",
        "13.0",
        "m/s",
    ):
        assert text in labels
    bad: list[dict[FlexClass, RigidTwinComparisonResult]] = [
        {"regular": IMPACT["regular"]},
        {**IMPACT, "regular": replace(IMPACT["regular"], physical_loft_verified=False)},
        {**IMPACT, "stiff": replace(IMPACT["stiff"], grip_history_sha256="b" * 64)},
    ]
    for invalid in bad:
        with pytest.raises(ValueError):
            shaft_figure(RECORD, frame=CONTACT, impact=invalid)


@pytest.mark.parametrize("cpm", [True, 0, -1, float("nan"), float("inf")])
def test_bad_frequency(cpm: float) -> None:
    with pytest.raises(ValueError):
        shaft_figure(RECORD, cpm=cpm)


def test_invalid_style_and_broken_record_seal() -> None:
    bad_style: Any = "unknown"
    with pytest.raises(ValueError):
        shaft_figure(RECORD, style=bad_style)
    bad = ShaftFitRecord.from_json(RECORD.to_json())
    object.__setattr__(bad, "content_hash", "0" * 64)
    with pytest.raises(ValueError):
        shaft_figure(bad)
