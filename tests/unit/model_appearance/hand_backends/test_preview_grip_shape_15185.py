"""The harness frames draw the grip the hands were solved on (issue #15185)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts import render_hand_backend_comparison as sheet
from scripts import render_hand_backend_roll_evidence as roll
from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.grip_pose import Hand
from src.shared.python.model_appearance.hand_backends import comparison
from src.shared.python.model_appearance.hand_backends.golf_grip import load_golf_grip
from src.shared.python.model_appearance.hand_backends.placement import (
    axial_offset_vs_lead_m,
)
from src.shared.python.model_appearance.hand_backends.posing import (
    cylinder_distance,
    tapered_grip_obstacle,
)
from src.shared.python.model_appearance.hand_backends.preview import (
    club_context_drawables,
    tapered_club_drawables,
)
from src.shared.python.model_appearance.hand_backends.tapered_grip import (
    TaperedGripProfile,
    hand_frame_anchor,
)
from src.shared.python.model_appearance.hand_backends.types import HandVisualResult

pytestmark = pytest.mark.unit

_RADIUS_M = sheet.DEFAULT_VISUAL_GRIP_RADIUS_M


class _Harness:
    """Stands in for the solve and the rasteriser; records what each was given."""

    def __init__(self, taper: float, capped: bool = False) -> None:
        self.taper = taper
        self.capped = capped
        self.radii: list[tuple[str, float]] = []
        self.scenes: list[list[tuple]] = []

    def build(self, _spec, side, *, grip_radius_m, backend) -> HandVisualResult:
        """A one-triangle hand that says which grip it was solved on."""
        self.radii.append((side, grip_radius_m))
        mesh = Mesh(0.05 * np.eye(3), np.array([[0, 1, 2]]))
        profile = load_golf_grip().to_tapered_profile() if self.capped else None
        below_butt_m = None
        if profile is not None:
            hand = Hand.LEAD if side == "lead" else Hand.TRAIL
            below_butt_m = _spec.to_grip_pose().distance_below_butt_m(hand)
        return HandVisualResult(
            backend,
            side,
            mesh,
            (0.8, 0.6, 0.5),
            grip_radius_m,
            grip_taper=self.taper,
            grip_profile=profile,
            grip_below_butt_m=below_butt_m,
        )

    def render(self, drawables, *, width_px, height_px, **_):
        """Record the scene instead of drawing it."""
        self.scenes.append(list(drawables))
        return np.zeros((height_px, width_px, 3), dtype=np.uint8)


def _harness(
    monkeypatch: pytest.MonkeyPatch, taper: float, capped: bool = False
) -> _Harness:
    harness = _Harness(taper, capped=capped)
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
    harness = _harness(monkeypatch, grip.taper, capped=True)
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


def test_the_drawn_tapered_grip_is_wound_outward() -> None:
    """Turning the profile into the hand frame keeps the normals outward."""
    grip = load_golf_grip()
    (mesh, *_), _ = tapered_club_drawables(grip.to_tapered_profile(), _RADIUS_M, 0.06)
    tri = mesh.vertices[mesh.faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    side = np.hypot(tri[..., 0], tri[..., 1]).min(axis=1) > 1e-9
    centre = tri.mean(axis=1)
    assert (np.einsum("ij,ij->i", normal[side, :2], centre[side, :2]) > 0.0).all()


def test_a_plain_taper_hand_is_drawn_without_the_butt_cap_flare() -> None:
    """Shipped ``grip.butt_cap`` off: the picture is the plain taper solved on.

    A hand carrying no profile was posed on ``cylinder_distance``; drawing the
    flared cap under it would show a grip the heel then stands inside.
    """
    grip = load_golf_grip()
    spec = GripSpec.legacy()
    hand = _Harness(grip.taper).build(
        spec, "lead", grip_radius_m=_RADIUS_M, backend="stub"
    )
    (mesh, *_), _ = comparison.club_under_hand(hand, spec)
    vertices = mesh.vertices
    ring = vertices[np.hypot(vertices[:, 0], vertices[:, 1]) > 1e-9]
    rho = np.hypot(ring[:, 0], ring[:, 1])
    below_butt_m = spec.lead_below_butt_m
    cap_edge_z = -(below_butt_m - grip.cap_height_m)
    mouth_z = grip.length_m + grip.cap_height_m - below_butt_m
    on_shaft = ring[
        (ring[:, 2] >= cap_edge_z - 1e-12) & (ring[:, 2] <= mouth_z + 1e-12)
    ]
    np.testing.assert_allclose(
        cylinder_distance(_RADIUS_M, grip.taper)(on_shaft), 0.0, atol=1e-9
    )
    _, offset_m = hand_frame_anchor(grip.to_tapered_profile(), _RADIUS_M, below_butt_m)
    butt_radius_m = grip.to_tapered_profile().butt_radius_m + offset_m
    assert float(rho.max()) == pytest.approx(butt_radius_m, abs=1e-9)


def test_a_hand_carrying_its_own_profile_is_drawn_on_that_profile() -> None:
    """The carried profile is authoritative, not the shipped golf grip's."""
    profile = TaperedGripProfile(
        butt_radius_m=0.016,
        tip_radius_m=0.012,
        length_m=0.26,
        butt_cap_height_m=0.012,
        butt_cap_flare_m=0.002,
    )
    mesh = Mesh(0.05 * np.eye(3), np.array([[0, 1, 2]]))
    hand = HandVisualResult(
        "stub",
        "lead",
        mesh,
        (0.8, 0.6, 0.5),
        _RADIUS_M,
        grip_taper=(profile.tip_radius_m - profile.butt_radius_m) / profile.length_m,
        grip_profile=profile,
        grip_below_butt_m=0.06,
    )
    (drawn, *_), _ = comparison.club_under_hand(hand, GripSpec.legacy())
    vertices = drawn.vertices
    ring = vertices[np.hypot(vertices[:, 0], vertices[:, 1]) > 1e-9]
    mouth_z = profile.length_m + profile.butt_cap_height_m - 0.06
    ring = ring[ring[:, 2] <= mouth_z + 1e-12]
    np.testing.assert_allclose(
        tapered_grip_obstacle(profile, _RADIUS_M, 0.06)(ring), 0.0, atol=1e-9
    )


def test_a_hand_on_another_taper_is_refused() -> None:
    """Fail closed rather than draw a grip the hand was not solved on."""
    harness = _Harness(2.0 * load_golf_grip().taper)
    spec = GripSpec.legacy()
    hand = harness.build(spec, "lead", grip_radius_m=_RADIUS_M, backend="stub")
    with pytest.raises(ValueError, match="taper"):
        comparison.club_under_hand(hand, spec)


@pytest.mark.parametrize(
    ("taper", "error", "message"),
    [
        pytest.param(True, TypeError, "grip_taper must be a number", id="bool"),
        pytest.param("0.015", TypeError, "grip_taper must be a number", id="str"),
        pytest.param([0.015], TypeError, "grip_taper must be a number", id="list"),
        pytest.param(float("nan"), ValueError, "grip_taper must be finite", id="nan"),
        pytest.param(float("inf"), ValueError, "grip_taper must be finite", id="inf"),
        pytest.param(
            float("-inf"), ValueError, "grip_taper must be finite", id="minus-inf"
        ),
    ],
)
def test_an_invalid_taper_is_refused_by_the_contract_guard(
    taper: object, error: type[Exception], message: str
) -> None:
    """The guard names the broken field, not a downstream comparison (#17302)."""
    spec = GripSpec.legacy()
    hand = _Harness(taper).build(  # type: ignore[arg-type]
        spec, "lead", grip_radius_m=_RADIUS_M, backend="stub"
    )
    with pytest.raises(error, match=message):
        comparison.club_under_hand(hand, spec)
