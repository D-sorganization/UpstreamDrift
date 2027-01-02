"""Tests for the momentum render layout and contact sheet."""

import pytest
from PIL import Image

from src.shared.python.momentum.render.layout import (
    MIN_LABEL_PX,
    PanelText,
    compose_view,
    contact_sheet,
)

pytestmark = pytest.mark.unit

TEXT = PanelText(
    title="Torus", mode="Spin of each body part", legend=(("Legs", "#1f77b4"),)
)


def test_view_is_1080p_with_65_35_split() -> None:
    main = Image.new("RGB", (1248, 1080), "red")
    side = Image.new("RGB", (672, 700), "blue")
    out = compose_view(main, side, TEXT)
    assert out.size == (1920, 1080)
    assert out.getpixel((600, 600)) == (255, 0, 0)
    assert out.getpixel((1600, 700)) == (0, 0, 255)


@pytest.mark.parametrize("field", ["title", "mode", "legend"])
def test_missing_legend_or_mode_is_rejected(field: str) -> None:
    values = {"title": "t", "mode": "m", "legend": (("a", "#000000"),)}
    values[field] = () if field == "legend" else ""
    with pytest.raises(ValueError, match=field):
        PanelText(**values)


def test_label_floor_is_24px() -> None:
    assert MIN_LABEL_PX >= 24


def test_contact_sheet_grid(tmp_path) -> None:
    paths = []
    for i in range(5):
        path = tmp_path / f"v{i}.png"
        Image.new("RGB", (1920, 1080)).save(path)
        paths.append(path)
    sheet = contact_sheet(paths, columns=3, thumb_width=480)
    cells = 2 * (270 + MIN_LABEL_PX + 12)
    # plus a blank band on top, where an external stamp can land
    assert sheet.size == (3 * 480, cells + max(40, cells // 30))


def test_contact_sheet_needs_images() -> None:
    with pytest.raises(ValueError, match="paths"):
        contact_sheet([], columns=3)
