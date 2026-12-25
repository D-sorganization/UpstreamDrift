"""The grip contact measure sees the butt cap the solver solved against (#15185).

Issue #15185 asks for one grip definition shared by the solver and the
picture. With ``grip.butt_cap`` on the lead hand's heel seats on the drawn
butt cap, but the taper-cylinder contact measure cannot see the cap and stops
counting that skin, which is what kept the cap off the shipped default.
These tests pin the capped measure, its agreement with the cylinder below
the cap edge, and the solve the cap ships with; the remaining blocker on
flipping the default is the pair's pose ratchets (#15278) — on the capped
pair the little finger gap reads 1.040 mm against max_pair_little_finger_gap_m
1.000 and the trail open space 8.331 mm against max_trail_open_space_median_m
8.100 — not this measure.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.hand_backends.golf_grip import load_golf_grip
from src.shared.python.model_appearance.hand_backends.posing import (
    tapered_grip_obstacle,
)
from src.shared.python.model_appearance.hand_backends.qa import (
    grip_contact_area_m2,
    load_hand_visual_quality,
    median_facing_grip_gap_m,
    min_bone_grip_clearance_m,
    segment_grip_gap_m,
)
from src.shared.python.model_appearance.hand_backends.skinned_human import (
    build_hand_visual,
    load_settings_mapping,
    settings_from_mapping,
)
from src.shared.python.model_appearance.hand_backends.skinned_pair import (
    build_grip_hands,
)
from src.shared.python.model_appearance.hand_backends.tapered_grip import (
    TaperedGripProfile,
    hand_frame_anchor,
    tapered_grip_radius,
)
from src.shared.python.model_appearance.hand_backends.types import HandVisualResult

pytestmark = pytest.mark.unit

_Q = load_hand_visual_quality()
_BAND = float(_Q["contact_band_m"])

_PROFILE = TaperedGripProfile(
    butt_radius_m=0.014,
    tip_radius_m=0.010,
    length_m=0.26,
    butt_cap_height_m=0.012,
    butt_cap_flare_m=0.003,
)
_RADIUS_M = 0.0109
_BELOW_BUTT_M = 0.06
_TAPER = (_PROFILE.tip_radius_m - _PROFILE.butt_radius_m) / _PROFILE.length_m


def _hand_on(points: np.ndarray, **kwargs: object) -> HandVisualResult:
    """A one-triangle stub hand whose skin lies on ``points``."""
    mesh = Mesh(points, np.array([[0, 1, 2]], dtype=np.int64))
    return HandVisualResult(
        "stub",
        "lead",
        mesh,
        (0.8, 0.6, 0.5),
        _RADIUS_M,
        grip_taper=_TAPER,
        **kwargs,  # type: ignore[arg-type]
    )


def _points_at_profile_height(z_profile_m: float) -> np.ndarray:
    """Three points on a section circle of the anchored obstacle, at profile
    height ``z_profile_m``, in the hand frame whose origin sits
    ``below_butt_m`` below the grip section the profile is anchored to."""
    cap_edge_m, radius_offset_m = _anchor()
    radius = (
        float(tapered_grip_radius(np.array([z_profile_m]), _PROFILE)[0])
        + radius_offset_m
    )
    z_hand = -z_profile_m - cap_edge_m
    angles = np.arange(3) * (2.0 * math.pi / 3.0)
    return np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.full(3, z_hand)]
    )


def _anchor() -> tuple[float, float]:
    """The hand-frame cap edge and radius offset the obstacle is built with."""
    return hand_frame_anchor(_PROFILE, _RADIUS_M, _BELOW_BUTT_M)


def _triangle_area(points: np.ndarray) -> float:
    cross = np.cross(points[1] - points[0], points[2] - points[0])
    return float(0.5 * np.linalg.norm(cross))


def test_skin_on_the_butt_cap_counts_as_grip_contact() -> None:
    """The capped measure sees contact the taper-cylinder one cannot."""
    points = _points_at_profile_height(_PROFILE.butt_cap_height_m / 2.0)
    obstacle = tapered_grip_obstacle(_PROFILE, _RADIUS_M, _BELOW_BUTT_M)
    np.testing.assert_allclose(obstacle(points), 0.0, atol=1e-12)
    hand = _hand_on(points, grip_profile=_PROFILE, grip_below_butt_m=_BELOW_BUTT_M)
    assert grip_contact_area_m2(hand, _BAND) == pytest.approx(
        _triangle_area(points), rel=1e-9
    )


def test_the_cylinder_measure_misses_the_butt_cap() -> None:
    """Without a profile the measure stays the taper-cylinder one, cap-blind.

    Pins the artefact the flip must not regress: the same cap-seated skin
    counts as zero against the phantom cylinder above the butt.
    """
    points = _points_at_profile_height(_PROFILE.butt_cap_height_m / 2.0)
    plain = _hand_on(points)
    assert grip_contact_area_m2(plain, _BAND) == 0.0


def test_contact_below_the_cap_edge_is_the_cylinder_measure() -> None:
    """One definition: below the cap edge both measures agree exactly."""
    points = _points_at_profile_height(-0.02)
    obstacle = tapered_grip_obstacle(_PROFILE, _RADIUS_M, _BELOW_BUTT_M)
    np.testing.assert_allclose(obstacle(points), 0.0, atol=1e-12)
    capped = _hand_on(points, grip_profile=_PROFILE, grip_below_butt_m=_BELOW_BUTT_M)
    plain = _hand_on(points)
    assert grip_contact_area_m2(capped, _BAND) == pytest.approx(
        grip_contact_area_m2(plain, _BAND), rel=1e-9
    )
    assert grip_contact_area_m2(capped, _BAND) > 0.0


def test_a_press_counts_like_a_press_against_the_cap() -> None:
    """``max_inside_m`` bounds depth into the capped grip, not the cylinder."""
    sunk = _points_at_profile_height(_PROFILE.butt_cap_height_m / 2.0)
    sunk[:, :2] *= 0.99  # 1% under the cap surface
    hand = _hand_on(sunk, grip_profile=_PROFILE, grip_below_butt_m=_BELOW_BUTT_M)
    obstacle = tapered_grip_obstacle(_PROFILE, _RADIUS_M, _BELOW_BUTT_M)
    depth = float(-obstacle(sunk).max())
    assert 0.0 < depth < _BAND
    assert grip_contact_area_m2(hand, _BAND, max_inside_m=depth + 1e-9) == (
        pytest.approx(_triangle_area(sunk), rel=1e-9)
    )
    assert grip_contact_area_m2(hand, _BAND, max_inside_m=depth / 2.0) == 0.0


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), -0.001, 10.0])
def test_a_hand_cannot_promise_a_cap_it_is_not_on(bad: object) -> None:
    """Forged or impossible cap anchors are refused at construction."""
    points = _points_at_profile_height(_PROFILE.butt_cap_height_m / 2.0)
    with pytest.raises((TypeError, ValueError)):
        _hand_on(points, grip_profile=_PROFILE, grip_below_butt_m=bad)


def test_a_profile_without_its_station_is_refused() -> None:
    """The pair of fields is an invariant: one without the other fails."""
    points = _points_at_profile_height(_PROFILE.butt_cap_height_m / 2.0)
    with pytest.raises(ValueError, match="grip_profile"):
        _hand_on(points, grip_profile=_PROFILE)
    with pytest.raises(ValueError, match="grip_profile"):
        _hand_on(points, grip_below_butt_m=_BELOW_BUTT_M)
    with pytest.raises(TypeError):
        _hand_on(
            points, grip_profile=_PROFILE.length_m, grip_below_butt_m=_BELOW_BUTT_M
        )


def _owner_spec() -> GripSpec:
    """The legacy grip with the owner's hand placements, as the quality gates
    in ``test_skinned_human.py`` build it."""
    base = GripSpec.legacy()
    azimuth = _Q["owner_thumb_azimuth_deg"]
    return dataclasses.replace(
        base,
        lead=dataclasses.replace(
            base.lead,
            pinky_side_palm_depth_m=float(_Q["owner_lead_heel_pad_depth_m"]),
            thumb_azimuth_deg=float(azimuth["lead"]),
        ),
        trail=dataclasses.replace(
            base.trail,
            club_cross_angle_deg=float(_Q["owner_trail_cross_angle_deg"]),
            thumb_azimuth_deg=float(azimuth["trail"]),
        ),
    )


def _capped_settings():
    """The shipped settings with the butt cap switched on, as #15185 asks.

    The default stays off for a pose reason — the pair ratchets of #15278
    need a retune first (measured on origin/main ef319e473d: little finger
    gap 1.040 mm against a 1.000 mm ceiling, trail open space 8.331 mm
    against 8.100 mm); nothing
    here may depend on the flip, so the tests ask for the cap explicitly.
    """
    raw = dict(load_settings_mapping())
    raw["grip"] = {**raw["grip"], "butt_cap": True}
    return settings_from_mapping(raw)


def test_the_capped_solve_meets_the_contact_floor_the_cylinder_missed() -> None:
    """Acceptance (#15185): solving on the capped grip leaves both hands
    clear of the cap, and the capped measure meets the quality floors the
    taper-cylinder one drove under them."""
    spec = _owner_spec()
    radius = float(_Q["grip_radius_m"])
    settings = _capped_settings()
    assert settings.grip_profile == load_golf_grip().to_tapered_profile()
    for side in ("lead", "trail"):
        hand = build_hand_visual(spec, side, grip_radius_m=radius, settings=settings)
        assert hand.grip_profile is not None
        obstacle = tapered_grip_obstacle(
            hand.grip_profile, hand.grip_radius_m, hand.grip_below_butt_m
        )
        tolerance = float(_Q["penetration_tolerance_m"])
        assert float(obstacle(hand.mesh.vertices).min()) >= -tolerance
        band = _BAND
        assert grip_contact_area_m2(hand, band) >= float(_Q["min_grip_contact_area_m2"])
        inside = float(_Q["penetration_tolerance_m"])
        assert grip_contact_area_m2(hand, band, max_inside_m=inside) >= float(
            _Q["min_surface_contact_area_m2"]
        )


def test_a_pair_shares_one_butt_cap_in_its_club_frame() -> None:
    """Both hands of a pair ship the same cap anchor, despite the trail's
    station shift: one club, one definition (#15154 alignment asked in #15185)."""
    spec = _owner_spec()
    pair = build_grip_hands(
        spec, grip_radius_m=float(_Q["grip_radius_m"]), settings=_capped_settings()
    )
    lead, trail = pair["lead"], pair["trail"]
    assert lead.grip_profile is not None and trail.grip_profile is not None
    assert lead.grip_profile == trail.grip_profile
    assert lead.grip_below_butt_m == trail.grip_below_butt_m
    assert lead.grip_below_butt_m == pytest.approx(spec.lead_below_butt_m)
    obstacle = tapered_grip_obstacle(
        trail.grip_profile, trail.grip_radius_m, trail.grip_below_butt_m
    )
    tolerance = float(_Q["penetration_tolerance_m"])
    assert float(obstacle(trail.mesh.vertices).min()) >= -tolerance
    assert float(obstacle(lead.mesh.vertices).min()) >= -tolerance


def _capped_lead() -> HandVisualResult:
    """The owner's lead hand solved on the capped grip."""
    return build_hand_visual(
        _owner_spec(),
        "lead",
        grip_radius_m=float(_Q["grip_radius_m"]),
        settings=_capped_settings(),
    )


def _obstacle_of(hand: HandVisualResult):
    assert hand.grip_profile is not None and hand.grip_below_butt_m is not None
    return tapered_grip_obstacle(
        hand.grip_profile, hand.grip_radius_m, hand.grip_below_butt_m
    )


def test_segment_gap_measures_the_capped_grip() -> None:
    """Recomputed from the obstacle: the least wrist gap is to the cap."""
    hand = _capped_lead()
    asset = hand.rest_asset
    assert asset is not None
    skin = hand.mesh.vertices[asset.dominant_vertex_ids(("wrist",))]
    expected = float(_obstacle_of(hand)(skin).min())
    assert segment_grip_gap_m(hand, "wrist") == pytest.approx(expected, rel=1e-9)


def test_facing_gap_measures_the_capped_grip() -> None:
    """Median facing gap recomputes from the capped obstacle, not radial."""
    hand = _capped_lead()
    asset = hand.rest_asset
    assert asset is not None and hand.vertex_normals is not None
    ids = asset.dominant_vertex_ids(("wrist",))
    v, n = hand.mesh.vertices[ids], hand.vertex_normals[ids]
    rho = np.hypot(v[:, 0], v[:, 1])
    inward = -(n[:, 0] * v[:, 0] + n[:, 1] * v[:, 1]) / np.maximum(rho, 1e-12)
    facing = inward >= 0.3
    assert facing.any()
    expected = float(np.median(_obstacle_of(hand)(v[facing])))
    assert median_facing_grip_gap_m(hand, ("wrist",)) == pytest.approx(
        expected, rel=1e-9
    )


def test_bone_clearance_measures_the_capped_grip() -> None:
    """Bone-axis clearance recomputes against the capped obstacle."""
    hand = _capped_lead()
    asset, transforms, frame = (
        hand.rest_asset,
        hand.bone_transforms,
        hand.frame_from_rest,
    )
    assert asset is not None and transforms is not None and frame is not None
    samples = 5
    least = np.inf
    for i, name in enumerate(asset.bone_names):
        if not name.endswith(("_prox", "_mid", "_dist")):
            continue
        t = np.linspace(0.0, 1.0, samples)[:, None]
        rest = (1.0 - t) * asset.bone_heads[i] + t * asset.bone_tails[i]
        posed = rest @ transforms[i][:3, :3].T + transforms[i][:3, 3]
        club = posed @ frame[:3, :3].T + frame[:3, 3]
        least = min(least, float(_obstacle_of(hand)(club).min()))
    assert min_bone_grip_clearance_m(hand) == pytest.approx(least, rel=1e-9)


def test_a_forged_cap_anchor_is_refused_by_the_gap_measures() -> None:
    """A record forged past construction still fails closed, not silently
    measured against the plain cylinder."""
    hand = _capped_lead()
    object.__setattr__(hand, "grip_below_butt_m", None)
    with pytest.raises(ValueError, match="grip profile"):
        segment_grip_gap_m(hand, "wrist")
