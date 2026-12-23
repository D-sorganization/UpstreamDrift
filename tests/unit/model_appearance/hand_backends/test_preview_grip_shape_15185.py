"""The harness frames draw the grip the hands were solved on (issue #15185)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts import render_hand_backend_comparison as sheet
from scripts import render_hand_backend_roll_evidence as roll
from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.hand_backends import comparison
from src.shared.python.model_appearance.hand_backends.golf_grip import load_golf_grip
from src.shared.python.model_appearance.hand_backends.placement import (
    axial_offset_vs_lead_m,
)
from src.shared.python.model_appearance.hand_backends.posing import (
    tapered_grip_obstacle,
)
from src.shared.python.model_appearance.hand_backends.preview import (
    club_context_drawables,
)
from src.shared.python.model_appearance.hand_backends.types import HandVisualResult

pytestmark = pytest.mark.unit

_RADIUS_M = sheet.DEFAULT_VISUAL_GRIP_RADIUS_M


class _Harness:
    """Stands in for the solve and the rasteriser; records what each was given."""

    def __init__(self, taper: float) -> None:
        self.taper = taper
        self.radii: list[tuple[str, float]] = []
        self.scenes: list[list[tuple]] = []

    def build(self, _spec, side, *, grip_radius_m, backend) -> HandVisualResult:
        """A one-triangle hand that says which grip it was solved on."""
        self.radii.append((side, grip_radius_m))
        mesh = Mesh(0.05 * np.eye(3), np.array([[0, 1, 2]]))
        return HandVisualResult(
            backend, side, mesh, (0.8, 0.6, 0.5), grip_radius_m, grip_taper=self.taper
        )

    def render(self, drawables, *, width_px, height_px, **_):
        """Record the scene instead of drawing it."""
        self.scenes.append(list(drawables))
        return np.zeros((height_px, width_px, 3), dtype=np.uint8)


def _harness(monkeypatch: pytest.MonkeyPatch, taper: float) -> _Harness:
    harness = _Harness(taper)
    monkeypatch.setattr(comparison, "build_hand_visual", harness.build)
    monkeypatch.setattr(sheet, "comparison_backend_names", lambda: ("stub",))
    monkeypatch.setattr(sheet, "_metrics_for_backend", lambda *_: {})
    monkeypatch.setattr(sheet, "render_shaded_scene_rgb", harness.render)
    monkeypatch.setattr(roll, "render_shaded_scene_rgb", harness.render)
    monkeypatch.setattr(roll, "ROLLS", (0.0,))
    return harness


def _render(script: str, out: Path) -> None:
    if script == "contact_sheet":
        sheet.render_contact_sheet(out / "sheet.png", out / "metrics.json")
    else:
        roll.render_roll_strip(out, "stub")


def _grip_vertices(scene: list[tuple], hands: int) -> np.ndarray:
    """Outer vertices of the drawn grip: the first club part after the hands."""
    vertices = scene[hands][0].vertices
    return vertices[np.hypot(vertices[:, 0], vertices[:, 1]) > 1e-9]


@pytest.mark.parametrize("script", ["contact_sheet", "roll_strip"])
def test_the_frames_draw_the_tapered_grip_the_hand_was_solved_on(
    script: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every drawn grip vertex, butt cap included, is on the solver's obstacle."""
    grip = load_golf_grip()
    harness = _harness(monkeypatch, grip.taper)
    _render(script, tmp_path)
    spec = GripSpec.legacy()
    offset = axial_offset_vs_lead_m(spec, "trail")
    stations = {
        "lead": spec.lead_below_butt_m,
        "trail": spec.lead_below_butt_m + offset,
    }
    views = len(harness.scenes) // 3
    for idx, scene in enumerate(harness.scenes):
        role = ("lead", "trail", "both")[idx // views]
        below_butt_m = stations.get(role, stations["lead"])
        drawn = _grip_vertices(scene, hands=2 if role == "both" else 1)
        mouth_z = grip.length_m + grip.cap_height_m - below_butt_m
        on_grip = drawn[drawn[:, 2] <= mouth_z + 1e-9]
        obstacle = tapered_grip_obstacle(
            grip.to_tapered_profile(), _RADIUS_M, below_butt_m
        )
        np.testing.assert_allclose(obstacle(on_grip), 0.0, atol=1e-9)
        assert drawn[:, 2].min() == pytest.approx(-below_butt_m)


@pytest.mark.parametrize("script", ["contact_sheet", "roll_strip"])
def test_the_trail_hand_of_a_pair_closes_on_the_thinner_section(
    script: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One club runs under both hands, so the trail hand is solved on its radius."""
    taper = load_golf_grip().taper
    harness = _harness(monkeypatch, taper)
    _render(script, tmp_path)
    offset = axial_offset_vs_lead_m(GripSpec.legacy(), "trail")
    trail_radii = [radius for side, radius in harness.radii if side == "trail"]
    assert min(trail_radii) == pytest.approx(_RADIUS_M + taper * offset)


@pytest.mark.parametrize("script", ["contact_sheet", "roll_strip"])
def test_a_hand_solved_on_a_cylinder_keeps_todays_club(
    script: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Zero taper draws the uniform club exactly as before."""
    harness = _harness(monkeypatch, 0.0)
    _render(script, tmp_path)
    (today, *_), (steel, *_) = club_context_drawables(_RADIUS_M)
    for scene in harness.scenes:
        np.testing.assert_array_equal(scene[-2][0].vertices, today.vertices)
        np.testing.assert_array_equal(scene[-1][0].vertices, steel.vertices)
    assert {radius for _, radius in harness.radii} == {_RADIUS_M}
