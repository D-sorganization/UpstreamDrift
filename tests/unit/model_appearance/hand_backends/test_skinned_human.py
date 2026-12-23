"""Skinned MakeHuman hand holding the grip (epic #15150, #15148).

Every tolerance comes from ``scripts/config/hand_visual_quality.json``.
"""

from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np
import pytest

from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.model_appearance.hand_backends import (
    build_hand_visual as registry_build,
)
from src.shared.python.model_appearance.hand_backends import (
    list_hand_visual_backends,
)
from src.shared.python.model_appearance.hand_backends.hand_asset import (
    load_hand_cc0_asset,
)
from src.shared.python.model_appearance.hand_backends.joint_angles import (
    FINGERS,
    HandJointAngles,
)
from src.shared.python.model_appearance.hand_backends.qa import (
    anthropometric_ratios,
    finger_side_gaps_m,
    forearm_spread_deg,
    wrist_joint_m,
    grip_contact_area_m2,
    hand_pair_penetration_m,
    hand_to_finger_gaps_m,
    segment_grip_gap_m,
    load_hand_visual_quality,
    max_grip_cylinder_penetration_m,
    median_facing_grip_gap_m,
    min_bone_grip_clearance_m,
    pinched_edge_count,
    skinning_defects,
    skinning_residual_m,
    thumb_gaps_m,
    thumb_pinch_m,
)
from src.shared.python.model_appearance.hand_backends.skinned_human import (
    BACKEND_NAME,
    build_hand_visual,
    default_settings,
    load_settings_mapping,
    settings_from_mapping,
    solve_grip_joint_angles,
)

from src.shared.python.model_appearance.hand_backends.skinned_pair import (
    _LeadObstacle,
    build_grip_hands,
)
from tests.unit.model_appearance.hand_backends._run_shared import run_shared

pytestmark = pytest.mark.unit

_Q = load_hand_visual_quality()
_RADIUS = float(_Q["grip_radius_m"])
_TAPER = default_settings().grip_taper
_SIDES = ("lead", "trail")
#: Hands whose forefinger is a trigger finger, judged in test_trigger_finger.
_TRIGGER = {s for s, d in default_settings().side_close_trigger_spread_deg if d}
_CACHE: dict[tuple, object] = {}


def _owner_thumb_deg(side: str) -> float:
    """The owner's thumb line for ``side``, to its own side of the grip's top."""
    return float(_Q["owner_thumb_azimuth_deg"][side])


def _spec(
    roll_deg: float = 0.0, handedness: str = "right", thumb_deg: float | None = None
) -> GripSpec:
    """The legacy grip with the owner's thumb azimuth on both hands, the club
    under the heel pad of the lead hand and across the trail hand."""
    base = GripSpec.legacy()
    lead_turn, trail_turn = (
        {
            "shaft_roll_deg": roll_deg,
            "thumb_azimuth_deg": _owner_thumb_deg(side)
            if thumb_deg is None
            else thumb_deg,
        }
        for side in _SIDES
    )
    heel = float(_Q["owner_lead_heel_pad_depth_m"])
    return dataclasses.replace(
        base,
        handedness=handedness,
        lead=dataclasses.replace(base.lead, pinky_side_palm_depth_m=heel, **lead_turn),
        trail=dataclasses.replace(
            base.trail,
            club_cross_angle_deg=float(_Q["owner_trail_cross_angle_deg"]),
            **trail_turn,
        ),
    )


def _hand(side: str, roll_deg: float = 0.0, handedness: str = "right"):
    key = (side, roll_deg, handedness)
    if key not in _CACHE:
        _CACHE[key] = build_hand_visual(
            _spec(roll_deg, handedness), side, grip_radius_m=_RADIUS
        )
    return _CACHE[key]


@pytest.mark.parametrize("side", _SIDES)
def test_every_fingertip_and_middle_phalanx_touches_the_grip(side: str) -> None:
    gaps = _hand(side).contact_gaps_m
    tolerance = float(_Q["contact_tolerance_m"])
    for finger in FINGERS:
        for segment in ("mid", "dist"):
            gap = gaps[f"{finger}_{segment}"]
            assert gap <= tolerance, f"{side} {finger}_{segment} {gap * 1e3:.2f} mm"
    assert gaps["thumb_dist"] <= tolerance, f"{side} thumb {gaps['thumb_dist']}"
    assert gaps["palm"] <= tolerance, f"{side} palm {gaps['palm'] * 1e3:.2f} mm"


@pytest.mark.parametrize("side", _SIDES)
def test_the_thumb_lies_on_the_grip_not_on_its_tip(side: str) -> None:
    """Both thumb phalanges seat: the pad is on the grip, not a ramp to it."""
    gaps = _hand(side).contact_gaps_m
    assert gaps["thumb_dist"] <= float(_Q["contact_tolerance_m"])
    limit = float(_Q["thumb_pad_tolerance_m"])
    assert gaps["thumb_prox"] <= limit, f"{side} {gaps['thumb_prox'] * 1e3:.1f} mm"


@pytest.mark.parametrize("side", _SIDES)
def test_no_skin_penetrates_the_grip_beyond_tolerance(side: str) -> None:
    result = _hand(side)
    depth = max_grip_cylinder_penetration_m(result.mesh.vertices, _RADIUS, _TAPER)
    assert depth <= float(_Q["penetration_tolerance_m"]), f"{depth * 1e3:.2f} mm"
    assert result.contact_gaps_m["hand"] >= -float(_Q["penetration_tolerance_m"])


@pytest.mark.parametrize("side", _SIDES)
def test_no_flipped_or_degenerate_triangles_after_skinning(side: str) -> None:
    result = _hand(side)
    defects = skinning_defects(result, min_area_m2=float(_Q["min_triangle_area_m2"]))
    assert defects["degenerate"] == 0
    # Fold relaxation leaves no triangle inside out (it is capped at zero).
    assert defects["flipped"] <= int(_Q["max_crease_fold_faces"]), defects
    assert defects["flipped_area_fraction"] <= float(
        _Q["max_crease_fold_area_fraction"]
    ), defects
    assert result.mesh.volume() > 0.0
    np.testing.assert_allclose(
        np.linalg.norm(result.vertex_normals, axis=1), 1.0, atol=1e-9
    )


def _without_correctives(side: str):
    key = (side, "no correctives")
    if key not in _CACHE:
        raw = load_settings_mapping()
        raw["correctives"] = {
            "fold_relax": {**raw["correctives"]["fold_relax"], "iterations": 0},
            "palm_pad": {**raw["correctives"]["palm_pad"], "reach_m": 0.0},
            "lift_out": {**raw["correctives"]["lift_out"], "max_depth_m": 0.0},
            "crease_relax": {**raw["correctives"]["crease_relax"], "iterations": 0},
        }
        _CACHE[key] = build_hand_visual(
            _spec(), side, grip_radius_m=_RADIUS, settings=settings_from_mapping(raw)
        )
    return _CACHE[key]


def _unsubdivided(side: str):
    key = (side, "no subdivision")
    if key not in _CACHE:
        raw = load_settings_mapping()
        raw["mesh"] = {**raw["mesh"], "subdivision_levels": 0}
        _CACHE[key] = build_hand_visual(
            _spec(), side, grip_radius_m=_RADIUS, settings=settings_from_mapping(raw)
        )
    return _CACHE[key]


def _mean_edge_m(result) -> float:
    v, f = result.mesh.vertices, result.mesh.faces
    sides = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return float(np.linalg.norm(v[sides[:, 0]] - v[sides[:, 1]], axis=1).mean())


_COARSE_FINE_APART = pytest.mark.xfail(
    strict=True,
    reason=(
        "#15181: on the standard 0.900 in grip the coarse and fine skins of the "
        "lead hand solve to poses more than 5 degrees apart (ring_prox 6.3 with "
        "the club under the heel pad). The limit is unchanged. The trail hand "
        "agrees since the club lies across it as the owner has it (#15265)."
    ),
)


@pytest.mark.parametrize(
    "side", [pytest.param("lead", marks=_COARSE_FINE_APART), "trail"]
)
def test_the_skin_is_subdivided_and_the_setting_switches_it_off(side: str) -> None:
    """One Loop level by default (#15150): finer skin, same hand, same grip."""
    fine, coarse = _hand(side), _unsubdivided(side)
    source = load_hand_cc0_asset().asset
    assert len(coarse.mesh.faces) == len(source.faces)
    assert len(fine.mesh.faces) == 4 * len(source.faces)
    assert len(fine.vertex_normals) == len(fine.mesh.vertices)
    assert len(fine.frame_focus) == len(fine.mesh.vertices)
    limit = float(_Q["max_mean_edge_length_m"])
    assert _mean_edge_m(fine) <= limit < _mean_edge_m(coarse)
    # The solved pose barely moves: subdivision is a change of skin, not grip.
    for joint, angle in coarse.joint_angles.as_mapping().items():
        if joint == "thumb_side":
            continue  # a searched turn, held to where the thumb ends up below
        other = fine.joint_angles.as_mapping()[joint]
        assert abs(other - angle) <= math.radians(
            float(_Q["max_subdivision_joint_change_deg"])
        ), joint
    # The thumb is turned until it lies on its line, and that search answers
    # 15 degrees apart on the two skins of the trail hand (#15181): both must
    # still put the thumb on the line.
    want = _owner_thumb_deg(side) * (1.0 if side == "lead" else -1.0)
    for result in (fine, coarse):
        miss = abs(_thumb_azimuth_deg(result) - want)
        assert miss <= float(_Q["max_thumb_azimuth_error_deg"])
    tolerance = float(_Q["contact_tolerance_m"])
    for result in (fine, coarse):
        assert result.contact_gaps_m["index_dist"] <= tolerance


def _built(key: str, change):
    if key not in _CACHE:
        raw = load_settings_mapping()
        change(raw)
        _CACHE[key] = build_hand_visual(
            _spec(), "lead", grip_radius_m=_RADIUS, settings=settings_from_mapping(raw)
        )
    return _CACHE[key]


def test_nail_edges_stay_sharp_through_subdivision() -> None:
    """Nails are sharp edges in MakeHuman's mesh; smoothing them blurs the nail."""
    from src.shared.python.model_appearance.hand_backends.subdivision import (
        sharp_edges,
    )

    settings = default_settings()

    def nail_edges(result) -> int:
        asset = result.rest_asset
        mask = np.zeros(len(asset.rest_vertices), dtype=bool)
        mask[asset.dominant_vertex_ids(settings.crease_bones)] = True
        limit = settings.crease_min_fold_deg
        return len(sharp_edges(asset.rest_vertices, asset.faces, limit, mask))

    blurred = _built("no creases", lambda raw: raw["mesh"]["creases"].update(bones=[]))
    coarse = nail_edges(_unsubdivided("lead"))
    assert coarse > 0
    # The sharp source edges are split, not smoothed away.
    assert nail_edges(_hand("lead")) > coarse
    assert nail_edges(blurred) < 0.5 * coarse
    assert len(blurred.mesh.faces) == len(_hand("lead").mesh.faces)


@pytest.mark.parametrize("side", _SIDES)
def test_creases_pinched_between_the_knuckles_are_relaxed(side: str) -> None:
    settings = default_settings()
    bones, limit = settings.crease_relax_bones, settings.crease_relax_max_added_fold_deg
    plain, shaped = _without_correctives(side), _hand(side)
    most = int(_Q["max_pinched_knuckle_edges"])
    assert pinched_edge_count(shaped, bones, limit) <= most
    assert pinched_edge_count(plain, bones, limit) > most


def _no_squeeze(side: str):
    key = (side, "no squeeze")
    if key not in _CACHE:
        raw = load_settings_mapping()
        raw["squeeze"] = {"finger_depth_m": 0.0, "palm_depth_m": 0.0}
        _CACHE[key] = build_hand_visual(
            _spec(), side, grip_radius_m=_RADIUS, settings=settings_from_mapping(raw)
        )
    return _CACHE[key]


@pytest.mark.parametrize("side", _SIDES)
def test_the_hand_squeezes_the_grip_instead_of_resting_on_it(side: str) -> None:
    """Joints close a pad-compression depth past first touch (#15179)."""
    loose, firm = _no_squeeze(side), _hand(side)
    band = float(_Q["contact_band_m"])
    area = grip_contact_area_m2(firm, band)
    assert area >= float(_Q["min_grip_contact_area_m2"])
    assert area > 1.5 * grip_contact_area_m2(loose, band)
    curl = {
        which: sum(
            math.degrees(result.joint_angles.as_mapping()[f"{f}_{s}"])
            for f in FINGERS
            for s in ("prox", "mid", "dist")
        )
        for which, result in (("loose", loose), ("firm", firm))
    }
    assert curl["firm"] > curl["loose"]
    # Soft tissue gives way, bone does not: no finger bone enters the grip.
    assert min_bone_grip_clearance_m(firm) >= float(_Q["min_bone_grip_clearance_m"])
    assert max_grip_cylinder_penetration_m(
        firm.mesh.vertices, _RADIUS, _TAPER
    ) <= float(_Q["penetration_tolerance_m"])


def _no_press(side: str):
    key = (side, "no press")
    if key not in _CACHE:
        raw = load_settings_mapping()
        lift = raw["correctives"]["lift_out"]
        raw["correctives"]["lift_out"] = {**lift, "max_depth_m": 0.0}
        _CACHE[key] = build_hand_visual(
            _spec(), side, grip_radius_m=_RADIUS, settings=settings_from_mapping(raw)
        )
    return _CACHE[key]


@pytest.mark.parametrize("side", _SIDES)
def test_pressed_pads_lie_on_the_grip_instead_of_passing_into_it(side: str) -> None:
    """The press corrective turns skin inside the grip into surface contact (#15180).

    Only skin on the surface counts: skin inside the grip by more than the
    penetration tolerance is penetration, not contact.
    """
    band, inside = float(_Q["contact_band_m"]), float(_Q["penetration_tolerance_m"])
    pressed = grip_contact_area_m2(_hand(side), band, max_inside_m=inside)
    unpressed = grip_contact_area_m2(_no_press(side), band, max_inside_m=inside)
    assert pressed >= float(_Q["min_surface_contact_area_m2"])
    assert pressed > float(_Q["min_press_contact_gain"]) * unpressed


def test_contact_area_rejects_a_negative_inside_allowance() -> None:
    with pytest.raises(ValueError, match="max_inside_m"):
        grip_contact_area_m2(_hand("lead"), 0.0005, max_inside_m=-1e-4)


def _no_palm_cup(side: str):
    key = (side, "no palm cup")
    if key not in _CACHE:
        raw = load_settings_mapping()
        raw["thumb"] = {**raw["thumb"], "palm_cup_max_deg": 0.0}
        _CACHE[key] = build_hand_visual(
            _spec(), side, grip_radius_m=_RADIUS, settings=settings_from_mapping(raw)
        )
    return _CACHE[key]


@pytest.mark.parametrize("side", _SIDES)
def test_the_palm_cups_so_the_thumb_base_lies_on_the_grip(side: str) -> None:
    """The thumb ray swings toward the grip before the thumb is aimed (#15181)."""
    flat, cupped = _no_palm_cup(side), _hand(side)
    limit = float(_Q["max_thumb_first_segment_median_gap_m"])
    first = ("thumb_prox",)
    assert median_facing_grip_gap_m(cupped, first) <= limit
    # With the club under the lead heel pad (#15150) the lead thumb is already
    # near the grip uncupped, so the cup must bring it closer, not rescue it.
    assert median_facing_grip_gap_m(flat, first) > median_facing_grip_gap_m(
        cupped, first
    ) + float(_Q["min_palm_cup_first_segment_approach_m"])
    base = ("thumb_meta",)
    closer = float(_Q["min_palm_cup_thenar_approach_m"])
    assert (
        median_facing_grip_gap_m(flat, base) - median_facing_grip_gap_m(cupped, base)
        >= closer
    )
    # Only the thumb ray moves: the fingers hold the grip as before.
    for finger in FINGERS:
        for segment in ("prox", "mid", "dist"):
            name = f"{finger}_{segment}"
            np.testing.assert_allclose(
                cupped.joint_angles.as_mapping()[name],
                flat.joint_angles.as_mapping()[name],
            )
    assert max_grip_cylinder_penetration_m(
        cupped.mesh.vertices, _RADIUS, _TAPER
    ) <= float(_Q["penetration_tolerance_m"])


def _index_gaps_m(result) -> dict[str, float]:
    """Skin distance from the forefinger's middle and end segments to the
    middle finger."""
    from scipy.spatial import cKDTree

    asset, v = result.rest_asset, result.mesh.vertices
    middle = asset.dominant_vertex_ids(
        tuple(f"middle_{s}" for s in ("prox", "mid", "dist"))
    )
    tree = cKDTree(v[middle])
    return {
        s: float(np.min(tree.query(v[asset.dominant_vertex_ids((f"index_{s}",))])[0]))
        for s in ("mid", "dist")
    }


@pytest.mark.parametrize("side", _SIDES)
def test_the_forefinger_knuckle_flexes_and_the_finger_lies_on_its_neighbour(
    side: str,
) -> None:
    """The forefinger wraps with the others instead of hooking (#15182)."""
    hand = _hand(side)
    flexion = hand.joint_angles.flexion_deg("index_prox")
    assert flexion >= float(_Q["min_index_knuckle_flexion_deg"]) - 1e-9, flexion
    for segment, gap in ({} if side in _TRIGGER else _index_gaps_m(hand)).items():
        assert gap <= float(_Q["max_index_segment_gap_m"]), (segment, gap)


def test_a_trigger_finger_keeps_the_forefinger_apart() -> None:
    """With ``trigger_finger`` on, the forefinger is not pre-flexed (#15182)."""
    # The option is judged on the legacy lie of the club: laid further across
    # the hand (the owner's trail hand, #15265) the knuckle flexes on its own.
    across = GripSpec.legacy().trail.club_cross_angle_deg
    wraps = _spec()
    wraps = dataclasses.replace(
        wraps, trail=dataclasses.replace(wraps.trail, club_cross_angle_deg=across)
    )
    spec = dataclasses.replace(wraps, trigger_finger=True)
    trigger = build_hand_visual(spec, "trail", grip_radius_m=_RADIUS)
    wrapped = build_hand_visual(wraps, "trail", grip_radius_m=_RADIUS)
    low = trigger.joint_angles.flexion_deg("index_prox")
    assert low < wrapped.joint_angles.flexion_deg("index_prox") - 5.0
    assert low < float(_Q["min_index_knuckle_flexion_deg"])


def _fingers_apart(side: str):
    key = (side, "fingers apart")
    if key not in _CACHE:
        raw = load_settings_mapping()
        raw["side_close"] = {**raw["side_close"], "max_deg": 0.0}
        _CACHE[key] = build_hand_visual(
            _spec(), side, grip_radius_m=_RADIUS, settings=settings_from_mapping(raw)
        )
    return _CACHE[key]


@pytest.mark.parametrize("side", _SIDES)
def test_neighbouring_fingers_touch_along_the_grip(side: str) -> None:
    """Fingers close side to side; the forefinger may keep a slight gap (#15184)."""
    apart, closed = (
        finger_side_gaps_m(_fingers_apart(side)),
        finger_side_gaps_m(_hand(side)),
    )
    limit = float(_Q["max_finger_side_gap_m"])
    index_limit = float(_Q["max_index_side_gap_m"])
    for pair, gap in closed.items():
        if side in _TRIGGER and pair.startswith("index"):
            continue  # held apart on purpose (owner, 2026-11-18)
        most = index_limit if pair.startswith("index") else limit
        assert gap <= most, f"{side} {pair} {gap * 1e3:.1f} mm"
        assert gap > 0.0
    assert apart["middle-ring"] > limit
    assert apart["index-middle"] > index_limit
    # Closing sideways does not lift a finger off the grip.
    tolerance = float(_Q["contact_tolerance_m"])
    for finger in FINGERS:
        for segment in ("mid", "dist"):
            gap = _hand(side).contact_gaps_m[f"{finger}_{segment}"]
            assert gap <= tolerance, f"{side} {finger}_{segment}"


def _palm_contact_count(result) -> int:
    palm = result.rest_asset.dominant_vertex_ids(
        ("wrist",) + tuple(f"meta_{f}" for f in FINGERS)
    )
    xy = result.mesh.vertices[palm, :2]
    gap = np.hypot(xy[:, 0], xy[:, 1]) - _RADIUS
    return int((gap <= float(_Q["contact_tolerance_m"])).sum())


@pytest.mark.parametrize("side", _SIDES)
def test_with_correctives_off_the_pose_is_pure_linear_blend_skinning(
    side: str,
) -> None:
    """Switched off, no vertex is pushed: the mesh is exactly LBS of the pose."""
    plain = _without_correctives(side)
    assert skinning_residual_m(plain) < 1e-12
    for t in plain.bone_transforms:
        np.testing.assert_allclose(t[:3, :3] @ t[:3, :3].T, np.eye(3), atol=1e-9)
        assert np.linalg.det(t[:3, :3]) == pytest.approx(1.0)
    # The correctives change the skin only: the solved pose is the same.
    assert plain.joint_angles == _hand(side).joint_angles
    np.testing.assert_array_equal(plain.bone_transforms, _hand(side).bone_transforms)


@pytest.mark.parametrize("side", _SIDES)
def test_correctives_unfold_the_webs_and_seat_the_palm_pad(side: str) -> None:
    """Owner-approved correctives (#15150): small, local, and they earn it."""
    plain, shaped = _without_correctives(side), _hand(side)
    area = float(_Q["min_triangle_area_m2"])
    assert skinning_defects(plain, min_area_m2=area)["flipped"] > 0
    assert skinning_defects(shaped, min_area_m2=area)["flipped"] == 0
    shift = np.linalg.norm(shaped.mesh.vertices - plain.mesh.vertices, axis=1)
    assert 0.0 < shift.max() <= float(_Q["max_corrective_shift_m"])
    assert (shift > 1e-9).mean() <= float(_Q["max_corrective_vertex_fraction"])
    # Finger skin pressed into the grip is laid on its surface; the skin
    # beside it bulges, by less than the press depth.
    digits = shaped.rest_asset.dominant_vertex_ids(
        [f"{f}_{s}" for f in FINGERS for s in ("mid", "dist")] + ["thumb_dist"]
    )
    assert shift[digits].max() <= default_settings().press.max_depth_m
    radial = np.linalg.norm(shaped.mesh.vertices[digits, :2], axis=1)
    grip = _RADIUS + _TAPER * plain.mesh.vertices[digits, 2]
    inside = np.linalg.norm(plain.mesh.vertices[digits, :2], axis=1) < grip
    assert inside.any()
    on_grip = _RADIUS + _TAPER * shaped.mesh.vertices[digits, 2]
    np.testing.assert_allclose(radial[inside], on_grip[inside], atol=1e-6)
    least = int(_Q["min_palm_contact_vertices"])
    # Without the correctives the squeezed palm sits inside the grip, where
    # more of it is near the surface; shaped, it must lie on the surface.
    assert _palm_contact_count(shaped) >= least
    palm = shaped.rest_asset.dominant_vertex_ids(
        ("wrist",) + tuple(f"meta_{f}" for f in FINGERS)
    )
    grip = _RADIUS + _TAPER * plain.mesh.vertices[palm, 2]
    depth = grip - np.linalg.norm(plain.mesh.vertices[palm, :2], axis=1)
    assert depth.max() > float(_Q["penetration_tolerance_m"])
    # Shaped, the palm is on the surface (gap zero) even when the plain palm
    # sat a hair inside it (a negative gap within the solver's allowance).
    assert (
        shaped.contact_gaps_m["palm"] <= max(plain.contact_gaps_m["palm"], 0.0) + 1e-9
    )


def test_anthropometric_ratios_match_the_references() -> None:
    settings = default_settings()
    ratios = anthropometric_ratios(load_hand_cc0_asset().asset, settings.breadth_band_m)
    tolerance = float(_Q["anthropometric_tolerance"])
    for name, reference in _Q["anthropometric_reference"].items():
        error = abs(ratios[name] - reference) / reference
        assert error <= tolerance, f"{name}: {ratios[name]:.3f} vs {reference}"


def test_hand_is_scaled_to_the_spec_hand_size() -> None:
    spec = _spec()
    asset = _hand("trail").rest_asset
    from src.shared.python.model_appearance.hand_backends.skinned_human import (
        asset_hand_breadth_m,
        asset_hand_length_m,
    )

    assert asset_hand_length_m(asset) == pytest.approx(spec.hand_size.length_m)
    assert asset_hand_breadth_m(
        asset, default_settings().breadth_band_m
    ) == pytest.approx(spec.hand_size.breadth_m)


def test_left_handed_golfer_is_the_exact_mirror_image() -> None:
    """A left-hander's hands are the right-hander's reflected in the swing plane."""
    for side in _SIDES:
        right = _hand(side).mesh
        left = _hand(side, handedness="left").mesh
        mirrored = right.vertices * np.array([1.0, -1.0, 1.0])
        np.testing.assert_allclose(
            left.vertices, mirrored, atol=float(_Q["mirror_error_m"])
        )
        np.testing.assert_array_equal(left.faces, right.faces[:, ::-1])
        assert left.volume() > 0.0


def _chirality(result) -> float:
    """Sign of (index→little knuckle) x (wrist→middle knuckle) . palm normal."""
    asset, frame, t = result.rest_asset, result.frame_from_rest, result.bone_transforms

    def head(bone: str) -> np.ndarray:
        i = asset.bone_index(bone)
        local = t[i][:3, :3] @ asset.bone_heads[i] + t[i][:3, 3]
        return frame[:3, :3] @ local + frame[:3, 3]

    across = head("little_prox") - head("index_prox")
    along = head("middle_prox") - head("wrist")
    palm_centre = 0.5 * (head("index_prox") + head("little_prox"))
    toward_grip = -np.array([palm_centre[0], palm_centre[1], 0.0])
    return float(np.sign(np.cross(across, along) @ toward_grip))


def test_lead_and_trail_are_opposite_hands_on_opposite_sides() -> None:
    lead, trail = _hand("lead"), _hand("trail")
    assert _chirality(lead) == -_chirality(trail) != 0.0
    # Right-handed golfer: the trail (right) hand's palm sits away from the
    # target (+y), the lead (left) hand's toward it.
    # Measured on the palm's own skin: the fingers wrap round to the other
    # side and the forearm hangs clear, so a mean over the whole hand says
    # little about where the palm is.
    palm_bones = ("wrist",) + tuple(f"meta_{finger}" for finger in FINGERS)

    def palm_y(hand) -> float:
        ids = hand.rest_asset.dominant_vertex_ids(palm_bones)
        return float(hand.mesh.vertices[ids, 1].mean())

    assert palm_y(trail) > 0.0 > palm_y(lead)
    assert np.linalg.det(trail.frame_from_rest[:3, :3]) == pytest.approx(1.0)
    assert np.linalg.det(lead.frame_from_rest[:3, :3]) == pytest.approx(-1.0)


@pytest.mark.parametrize("side", _SIDES)
@pytest.mark.parametrize("roll_deg", (-20.0, 20.0))
def test_shaft_roll_turns_the_whole_hand_about_the_shaft(
    side: str, roll_deg: float
) -> None:
    flat = _hand(side, 0.0)
    rolled = _hand(side, roll_deg)
    a = math.radians(roll_deg)
    rot = np.array(
        [[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0, 0, 1]]
    )
    np.testing.assert_allclose(
        rolled.mesh.vertices,
        flat.mesh.vertices @ rot.T,
        atol=float(_Q["shaft_roll_error_m"]),
    )
    # Contact is unchanged: the grip is a surface of revolution.
    depth = max_grip_cylinder_penetration_m(rolled.mesh.vertices, _RADIUS, _TAPER)
    assert depth <= float(_Q["penetration_tolerance_m"])
    assert rolled.joint_angles == flat.joint_angles


def test_left_handed_shaft_roll_is_mirrored() -> None:
    right = _hand("lead", 20.0).mesh.vertices
    left = _hand("lead", 20.0, handedness="left").mesh.vertices
    np.testing.assert_allclose(
        left, right * np.array([1.0, -1.0, 1.0]), atol=float(_Q["mirror_error_m"])
    )


@pytest.mark.parametrize("side", _SIDES)
def test_club_lies_on_the_index_first_segment_and_below_the_pinky_base(
    side: str,
) -> None:
    """Dieter's grip spec, measured on the posed hand."""
    result = _hand(side)
    asset, frame, t = result.rest_asset, result.frame_from_rest, result.bone_transforms

    def joint(bone: str, tail: bool = False) -> np.ndarray:
        i = asset.bone_index(bone)
        rest = asset.bone_tails[i] if tail else asset.bone_heads[i]
        return frame[:3, :3] @ (t[i][:3, :3] @ rest + t[i][:3, 3]) + frame[:3, 3]

    # The index finger's first segment spans the grip axis station.
    mcp, pip = joint("index_prox"), joint("index_mid")
    gaps = result.contact_gaps_m
    assert gaps["index_prox"] <= float(_Q["contact_tolerance_m"])
    # The little-finger knuckle is distal of where the club passes it: the
    # club crosses the palm just below the base of the pinky.
    wrist, little = joint("wrist"), joint("little_prox")
    distal = joint("middle_prox") - wrist
    distal /= np.linalg.norm(distal)
    foot = np.array([0.0, 0.0, little[2]])  # nearest grip-axis point
    depth = float((little - foot) @ distal)
    low, high = _Q["pinky_palm_depth_range_m"]
    assert low <= depth <= high, f"{side} pinky depth {depth * 1e3:.1f} mm"
    # Slight angle: index knuckle and little knuckle are at different heights.
    assert abs(mcp[2] - little[2]) > 0.02
    assert np.isfinite(pip).all()


def test_the_lead_heel_pad_comes_over_the_top_of_the_grip() -> None:
    """Owner (2026-11-16): the underside of the lead palm sits on the shaft.

    The club lies as deep under the heel pad as the pinky-depth contract
    allows, so the heel of the hand is over the top of the grip and near it.
    """
    lead = _hand("lead")
    heel = lead.mesh.vertices[lead.rest_asset.dominant_vertex_ids(("wrist",))]
    gap = np.linalg.norm(heel[:, :2], axis=1) - (_RADIUS + _TAPER * heel[:, 2])
    nearest = int(np.argmin(gap))
    assert gap[nearest] <= float(_Q["max_lead_heel_pad_gap_m"]), (
        f"lead heel pad {gap[nearest] * 1e3:.1f} mm off the grip"
    )
    azimuth = math.degrees(math.atan2(heel[nearest, 1], heel[nearest, 0]))
    limit = float(_Q["max_lead_heel_pad_azimuth_deg"])
    assert abs(azimuth) <= limit, f"heel pad at azimuth {azimuth:.0f}, not on top"


def test_the_butt_of_the_club_stands_proud_of_the_lead_heel() -> None:
    """Hogan's butt cap shows beyond the heel of the lead hand.

    A heel pad that hangs past the end of the grip has nothing to press on,
    so the cap's edge lies beyond the lowest heel skin that is over the grip.
    """
    lead = _hand("lead")
    heel = lead.mesh.vertices[lead.rest_asset.dominant_vertex_ids(("wrist",))]
    gap = np.linalg.norm(heel[:, :2], axis=1) - (_RADIUS + _TAPER * heel[:, 2])
    over_grip = heel[gap <= float(_Q["lead_heel_over_grip_reach_m"])]
    assert len(over_grip) > 0
    cap_edge_z = -float(_Q["owner_lead_below_cap_edge_m"])
    proud = float(over_grip[:, 2].min()) - cap_edge_z
    assert proud >= float(_Q["min_butt_beyond_lead_heel_m"]), (
        f"lead heel hangs {-proud * 1e3:.1f} mm past the butt of the club"
    )


@pytest.mark.parametrize("side", _SIDES)
def test_fingers_wrap_and_the_palm_cups(side: str) -> None:
    angles = _hand(side).joint_angles
    for finger in FINGERS:
        total = sum(
            angles.flexion_deg(f"{finger}_{s}") for s in ("prox", "mid", "dist")
        )
        assert total > float(_Q["min_finger_total_curl_deg"]), (
            f"{side} {finger} only curls {total:.0f} deg"
        )
        for joint, segment in (("mcp", "prox"), ("pip", "mid"), ("dip", "dist")):
            low, high = default_settings().limit_rad(joint, finger)
            bend = math.radians(angles.flexion_deg(f"{finger}_{segment}"))
            assert low - 1e-6 <= bend <= high + 1e-6
    assert angles.flexion_deg("meta_little") > angles.flexion_deg("meta_ring") > 0.0


def _thumb_azimuth_deg(result) -> float:
    """Where the thumb's pad lies about the shaft, from the top of the grip,
    positive away from the target (the club frame of a right-handed golfer)."""
    asset, transforms = result.rest_asset, result.bone_transforms
    i = asset.bone_index("thumb_dist")
    pad = 0.5 * (asset.bone_heads[i] + asset.bone_tails[i])
    pad = transforms[i][:3, :3] @ pad + transforms[i][:3, 3]
    pad = result.frame_from_rest[:3, :3] @ pad + result.frame_from_rest[:3, 3]
    return math.degrees(math.atan2(pad[1], pad[0]))


@pytest.mark.parametrize("side", _SIDES)
def test_the_thumbs_lie_on_their_own_sides_of_the_shaft(side: str) -> None:
    """Owner's grip: the lead thumb about 45 degrees to the away-from-target
    side of the top of the grip, the trail thumb as far to the target side,
    each along the shaft, on the grip and against its own hand (#15181)."""
    want = _owner_thumb_deg(side) * (1.0 if side == "lead" else -1.0)
    slack = float(_Q["max_thumb_azimuth_error_deg"])
    for hand in (_hand(side), _pair()[side]):
        assert abs(_thumb_azimuth_deg(hand) - want) <= slack
        assert thumb_gaps_m(hand)["hand"] <= float(_Q["max_thumb_hand_gap_m"])
    # Single hands only: in the pair the trail palm lies on the lead thumb and
    # cups less, and its thumb's first segment is still 5.5 mm off (#15181).
    limit = float(_Q["max_thumb_first_segment_median_gap_m"])
    assert median_facing_grip_gap_m(_hand(side), ("thumb_prox",)) <= limit
    asset, v = _hand(side).rest_asset, _hand(side).mesh.vertices
    pad = v[asset.dominant_vertex_ids(("thumb_dist",))].mean(axis=0)
    tips = tuple(f"{f}_dist" for f in FINGERS)
    assert pad[2] > v[asset.dominant_vertex_ids(tips)].mean(axis=0)[2]


def test_the_thumb_follows_the_spec_azimuth() -> None:
    """Nothing about 45 degrees is built in: another spec, another thumb."""
    spec = _spec(thumb_deg=20.0)
    slack = float(_Q["max_thumb_azimuth_error_deg"])
    for side, sign in (("lead", 1.0), ("trail", -1.0)):
        hand = build_hand_visual(spec, side, grip_radius_m=_RADIUS)
        assert abs(_thumb_azimuth_deg(hand) - sign * 20.0) <= slack, side


def test_a_joint_limit_can_be_set_for_one_finger() -> None:
    """``limits_deg`` takes ``joint.finger`` keys beside the joint-wide ones."""
    raw = load_settings_mapping()
    limits = {k: v for k, v in raw["curl"]["limits_deg"].items() if "." not in k}
    raw["curl"] = {**raw["curl"], "limits_deg": {**limits, "mcp.little": [0.0, 20.0]}}
    settings = settings_from_mapping(raw)
    assert settings.limit_rad("mcp", "little") == (0.0, math.radians(20.0))
    assert settings.limit_rad("mcp", "ring") == settings.limit_rad("mcp")
    result = build_hand_visual(
        _spec(), "trail", grip_radius_m=_RADIUS, settings=settings
    )
    assert result.joint_angles.flexion_deg("little_prox") <= 20.0 + 1e-6
    assert _hand("trail").joint_angles.flexion_deg("little_prox") > 20.0
    for key in ("mcp.pinky", "elbow", "elbow.little"):
        raw["curl"]["limits_deg"] = {**limits, key: [0.0, 20.0]}
        with pytest.raises(ValueError, match="limits_deg"):
            settings_from_mapping(raw)


def test_settings_drive_the_result() -> None:
    raw = load_settings_mapping()
    raw["skin_rgb"] = [0.4, 0.3, 0.2]
    raw["curl"] = {**raw["curl"], "limits_deg": {**raw["curl"]["limits_deg"]}}
    raw["curl"]["limits_deg"]["pip"] = [0.0, 30.0]
    settings = settings_from_mapping(raw)
    result = build_hand_visual(
        _spec(), "trail", grip_radius_m=_RADIUS, settings=settings
    )
    assert result.skin_rgb == (0.4, 0.3, 0.2)
    for finger in FINGERS:
        assert result.joint_angles.flexion_deg(f"{finger}_mid") <= 30.0 + 1e-6
    thicker = build_hand_visual(_spec(), "trail", grip_radius_m=_RADIUS * 1.3)
    assert thicker.joint_angles != _hand("trail").joint_angles
    assert max_grip_cylinder_penetration_m(
        thicker.mesh.vertices, _RADIUS * 1.3, _TAPER
    ) <= float(_Q["penetration_tolerance_m"])


@pytest.mark.parametrize("side", _SIDES)
def test_the_hand_declares_a_frame_focus_that_leaves_out_the_forearm(
    side: str,
) -> None:
    """A renderer frames on the hand; the forearm stub is context (#15150)."""
    result = _hand(side)
    focus = result.frame_focus
    assert focus.dtype == np.bool_ and focus.shape == (len(result.mesh.vertices),)
    forearm = result.rest_asset.dominant_vertex_ids(("forearm",))
    assert len(forearm) > 0 and not focus[forearm].any()
    assert focus.sum() == len(focus) - len(forearm)
    raw = load_settings_mapping()
    raw["framing"] = {"excluded_bones": []}
    everything = build_hand_visual(
        _spec(), side, grip_radius_m=_RADIUS, settings=settings_from_mapping(raw)
    )
    assert everything.frame_focus.all()
    with pytest.raises(ValueError):
        raw["framing"] = {"excluded_bones": ["no_such_bone"]}
        build_hand_visual(
            _spec(), side, grip_radius_m=_RADIUS, settings=settings_from_mapping(raw)
        )


def test_bad_settings_and_inputs_are_rejected() -> None:
    raw = load_settings_mapping()
    with pytest.raises(ValueError):
        settings_from_mapping({**raw, "skin_rgb": [1.2, 0.5, 0.5]})
    with pytest.raises(ValueError):
        settings_from_mapping({**raw, "curl": {**raw["curl"], "arch_passes": 0}})
    for levels in (-1, 4, 1.5, True):
        with pytest.raises(ValueError):
            mesh = {**raw["mesh"], "subdivision_levels": levels}
            settings_from_mapping({**raw, "mesh": mesh})
    for part, bad in (
        ("lift_out", {"max_depth_m": -0.001}),
        ("lift_out", {"bulge_gain": -0.5}),
        ("crease_relax", {"max_added_fold_deg": 0.0}),
        ("crease_relax", {"bones": ["no_such_bone"]}),
        ("fold_relax", {"step": 0.0}),
        ("fold_relax", {"iterations": -1}),
        ("palm_pad", {"reach_m": -0.01}),
        ("palm_pad", {"bones": ["no_such_bone"]}),
    ):
        changed = {**raw["correctives"]}
        changed[part] = {**changed[part], **bad}
        with pytest.raises(ValueError):
            build_hand_visual(
                _spec(),
                "trail",
                grip_radius_m=_RADIUS,
                settings=settings_from_mapping({**raw, "correctives": changed}),
            )
    for bad in (
        {"palm_cup_max_deg": -1.0},
        {"palm_cup_step_deg": 0.0},
        {"palm_cup_pivot_fraction": -0.1},
    ):
        with pytest.raises(ValueError):
            settings_from_mapping({**raw, "thumb": {**raw["thumb"], **bad}})
    with pytest.raises(ValueError):
        settings_from_mapping(
            {**raw, "preshape": {**raw["preshape"], "index_knuckle_flexion_deg": -1.0}}
        )
    for bad in ({"max_deg": -1.0}, {"gap_m": -0.001}, {"index_gap_m": -0.001}):
        with pytest.raises(ValueError):
            settings_from_mapping({**raw, "side_close": {**raw["side_close"], **bad}})
    for bad in ({"finger_depth_m": -0.001}, {"palm_depth_m": -0.001}):
        with pytest.raises(ValueError):
            settings_from_mapping({**raw, "squeeze": {**raw["squeeze"], **bad}})
    with pytest.raises(ValueError):  # a squeeze as deep as the grip is thick
        deep = {**raw, "squeeze": {**raw["squeeze"], "finger_depth_m": _RADIUS}}
        build_hand_visual(
            _spec(),
            "trail",
            grip_radius_m=_RADIUS,
            settings=settings_from_mapping(deep),
        )
    with pytest.raises(ValueError):
        build_hand_visual(_spec(), "trail", grip_radius_m=0.0)
    with pytest.raises(ValueError):
        build_hand_visual(_spec(), "middle", grip_radius_m=_RADIUS)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_hand_visual(_spec(), "trail", {"a": 1.0}, grip_radius_m=_RADIUS)  # type: ignore[arg-type]


def test_explicit_joint_angles_are_applied_as_given() -> None:
    solved = solve_grip_joint_angles(_spec(), "trail", grip_radius_m=_RADIUS)
    assert solved == _hand("trail").joint_angles
    again = build_hand_visual(_spec(), "trail", solved, grip_radius_m=_RADIUS)
    np.testing.assert_allclose(
        again.mesh.vertices, _hand("trail").mesh.vertices, atol=1e-9
    )
    flat = build_hand_visual(
        _spec(), "trail", HandJointAngles.from_mapping({}), grip_radius_m=_RADIUS
    )
    assert flat.contact_gaps_m["index_dist"] > 0.01, "flat hand must not wrap"


def test_registry_builds_the_default_backend() -> None:
    assert BACKEND_NAME in list_hand_visual_backends()
    result = registry_build(
        _spec(), "lead", grip_radius_m=_RADIUS, backend=BACKEND_NAME
    )
    assert result.backend == BACKEND_NAME
    np.testing.assert_allclose(result.mesh.vertices, _hand("lead").mesh.vertices)


def test_fast_posing_kinematics_match_the_reference_skinning() -> None:
    from src.shared.python.model_appearance.hand_backends import skinned_human as sh
    from src.shared.python.model_appearance.hand_backends.skinning import (
        bone_transforms,
        pose_vertices,
    )

    settings = default_settings()
    size = _spec().hand_size
    hand = sh._GripHand(
        sh._sized_assets(size.length_m, size.breadth_m, settings)[0], settings
    )
    angles = _hand("trail").joint_angles.as_mapping()
    reference = bone_transforms(hand.asset, hand.rotations(angles))
    np.testing.assert_allclose(hand.transforms(angles), reference, atol=1e-12)
    np.testing.assert_allclose(
        hand.points(angles), pose_vertices(hand.asset, reference), atol=1e-12
    )


def _pair(roll_deg: float = 0.0):
    key = ("pair", roll_deg)
    if key not in _CACHE:
        _CACHE[key] = run_shared(
            f"skinned_human_pair_{roll_deg:g}",
            lambda: build_grip_hands(_spec(roll_deg), grip_radius_m=_RADIUS),
        )
    return _CACHE[key]


def test_the_trail_hand_closes_up_against_the_lead_index_finger() -> None:
    """The hands touch: trail little and ring fingers on the lead forefinger (#15183)."""
    pair = _pair()
    gaps = hand_to_finger_gaps_m(pair["trail"], pair["lead"], "index")
    assert gaps["little"] <= float(_Q["max_pair_little_finger_gap_m"]), gaps
    assert gaps["ring"] <= float(_Q["max_pair_ring_finger_gap_m"]), gaps


def test_the_pair_keeps_the_settle_pass_that_holds_best() -> None:
    """Posing the trail hand moves its fingers, so a slide settled on one pose
    can leave the next one off the grip or off the lead hand. With
    ``pair.spacing_pick`` set to ``best`` the pass that holds best is kept
    (#15183); ``last`` keeps the final pass, as before."""
    from src.shared.python.model_appearance.hand_backends.skinned_pair import (
        pair_fault_m,
    )

    settings = settings_from_mapping(load_settings_mapping())
    assert settings.pair_spacing_pick == "best"
    raw = copy.deepcopy(dict(load_settings_mapping()))
    raw["pair"]["spacing_pick"] = "last"
    last_settings = settings_from_mapping(raw)
    last = build_grip_hands(_spec(), grip_radius_m=_RADIUS, settings=last_settings)
    best = _pair()
    assert pair_fault_m(best["trail"], best["lead"], settings) <= pair_fault_m(
        last["trail"], last["lead"], last_settings
    )
    raw["pair"]["spacing_pick"] = "first"
    with pytest.raises(ValueError, match="spacing_pick"):
        settings_from_mapping(raw)
    # Each pass ends with a small slide in the pose it found; zero is off.
    assert settings.pair_final_slide_max_m > 0.0
    raw["pair"].update(spacing_pick="best", final_slide_max_m=-0.001)
    with pytest.raises(ValueError, match="final_slide_max_m"):
        settings_from_mapping(raw)
    # Grip fingers are counted against the grip itself, on its taper.
    for bone in ("index_mid", "middle_dist", "ring_dist"):
        assert segment_grip_gap_m(best["trail"], bone) <= float(
            _Q["contact_tolerance_m"]
        )
    with pytest.raises(ValueError, match="unknown bone|no skin"):
        segment_grip_gap_m(best["trail"], "no_such_bone")


def test_the_overlapped_little_finger_lies_in_the_lead_finger_groove() -> None:
    """Overlap grip: the trail little finger sits in the groove between the
    lead forefinger and middle finger, touching both (#15183)."""
    pair = _pair()
    limit = float(_Q["max_pair_little_groove_gap_m"])
    for finger in ("index", "middle"):
        gap = hand_to_finger_gaps_m(pair["trail"], pair["lead"], finger)["little"]
        assert gap <= limit, f"little finger {gap * 1e3:.1f} mm off the lead {finger}"


def test_the_overlap_and_the_closing_up_can_be_switched_off() -> None:
    raw = copy.deepcopy(dict(load_settings_mapping()))
    raw["pair"].update(overlap_max_swing_deg=0.0, max_spacing_close_m=0.0)
    apart = build_grip_hands(
        _spec(), grip_radius_m=_RADIUS, settings=settings_from_mapping(raw)
    )
    # Laid across the club as the owner has it, the trail hand reaches the
    # lead forefinger without being slid, so the ring finger's gap no longer
    # tells the two apart (#15265); the little finger's overlap still does.
    little = hand_to_finger_gaps_m(apart["trail"], _pair()["lead"], "middle")["little"]
    assert little > 0.01, "the little finger still overlaps the lead hand"
    swing = _pair()["trail"].joint_angles.as_mapping()["little_side"]
    plain = apart["trail"].joint_angles.as_mapping()["little_side"]
    assert abs(swing - plain) > math.radians(10.0), "the overlap swings the finger"
    for key in (
        "overlap_max_swing_deg",
        "max_spacing_close_m",
        "skin_margin_m",
        "yield_max_depth_m",
        "skin_reach_m",
    ):
        bad = copy.deepcopy(raw)
        bad["pair"][key] = -1.0
        with pytest.raises(ValueError):
            settings_from_mapping(bad)
    bad = copy.deepcopy(raw)
    bad["pair"]["obstacle"] = "boxes"
    with pytest.raises(ValueError):
        settings_from_mapping(bad)


def _thumb_settings(**thumb: object):
    raw = copy.deepcopy(dict(load_settings_mapping()))
    raw["thumb"].update(thumb)
    # These thumb alternatives pinch a closed forefinger, not a trigger finger.
    raw["side_close"]["trigger_spread_deg"] = {"lead": 0.0, "trail": 0.0}
    return raw


def _legacy_thumb(side: str, **thumb: object):
    """One hand of the legacy grip with ``thumb`` settings changed."""
    key = f"legacy thumb {side} {sorted(thumb.items())}"
    if key not in _CACHE:
        settings = settings_from_mapping(_thumb_settings(**thumb))
        _CACHE[key] = build_hand_visual(
            GripSpec.legacy(), side, grip_radius_m=_RADIUS, settings=settings
        )
    return _CACHE[key]


_KNUCKLE = {"lead": 35.0, "trail": 75.0}
_UNTURNED = {"lead": 0.0, "trail": 0.0}


@pytest.mark.parametrize("side", ["lead", "trail"])
def test_the_thumb_can_be_pinched_to_the_forefinger_knuckle_instead(side: str) -> None:
    """The earlier request, kept as a setting: the thumb's end joint by the
    forefinger's knuckle, a tight V, the thumb still on the grip (#15181)."""
    hand = _legacy_thumb(
        side, toward_index_target="knuckle", toward_index_max_deg=_KNUCKLE
    )
    plain = _legacy_thumb(
        side, toward_index_target="knuckle", toward_index_max_deg=_UNTURNED
    )
    assert thumb_pinch_m(hand) <= float(_Q["max_thumb_knuckle_distance_m"][side])
    assert thumb_gaps_m(hand)["hand"] <= float(_Q["max_thumb_hand_gap_m"])
    assert thumb_pinch_m(hand) < thumb_pinch_m(plain) - 0.006


def test_the_thumb_can_go_to_the_forefinger_tip_instead() -> None:
    """The earlier request, kept as a setting: thumb skin on the fingertip."""
    tip = _legacy_thumb(
        "trail",
        toward_index_target="fingertip",
        toward_index_max_deg={"lead": 0.0, "trail": 150.0},
    )
    gaps = thumb_gaps_m(tip)
    assert gaps["index_tip"] <= float(_Q["max_trail_thumb_index_tip_gap_m"]), gaps


def test_turning_the_thumb_can_be_switched_off() -> None:
    """Shown on the legacy grip with the knuckle target: with the wrists over
    the shaft (2026-11-17) the owner's thumb lines need no turn at all."""
    turned = _legacy_thumb(
        "trail", toward_index_target="knuckle", toward_index_max_deg=_KNUCKLE
    )
    plain = _legacy_thumb(
        "trail", toward_index_target="knuckle", toward_index_max_deg=_UNTURNED
    )
    assert plain.joint_angles.as_mapping()["thumb_side"] == 0.0
    assert abs(turned.joint_angles.as_mapping()["thumb_side"]) > 0.1
    assert thumb_pinch_m(turned) < thumb_pinch_m(plain)  # the turn does the pinching
    for key, value in (
        ("toward_index_max_deg", {"lead": 0.0, "trail": -1.0}),
        ("toward_index_steps", 0),
        ("toward_index_straightness", 1.5),
        ("index_gap_m", -0.001),
        ("knuckle_distance_m", -0.001),
        ("toward_index_target", "wrist"),
    ):
        with pytest.raises(ValueError):
            settings_from_mapping(_thumb_settings(**{key: value}))


def _pair_spacing_m() -> float:
    trail = _pair()["trail"]
    return float(trail.frame_from_rest[2, 3] - _hand("trail").frame_from_rest[2, 3])


def test_two_hands_share_the_club_without_passing_through_each_other() -> None:
    pair = _pair()
    depth = hand_pair_penetration_m(pair["lead"], pair["trail"])
    assert depth <= float(_Q["pair_penetration_tolerance_m"]), f"{depth * 1e3:.2f} mm"
    for side in _SIDES:
        inside = max_grip_cylinder_penetration_m(
            pair[side].mesh.vertices, _RADIUS, _TAPER
        )
        assert inside <= float(_Q["penetration_tolerance_m"])
        defects = skinning_defects(
            pair[side], min_area_m2=float(_Q["min_triangle_area_m2"])
        )
        assert defects["flipped"] == 0 and defects["degenerate"] == 0, defects
    # On their own the two hands overlap: the pair solve is doing real work.
    alone = _hand("trail")
    shifted = dataclasses.replace(
        alone,
        mesh=type(alone.mesh)(
            alone.mesh.vertices + [0.0, 0.0, _spec().hand_spacing_m],
            alone.mesh.faces,
        ),
    )
    assert hand_pair_penetration_m(pair["lead"], shifted) > depth + 0.002


def test_the_trail_hand_is_not_slid_clear_of_the_lead_thumb() -> None:
    """The lead thumb lies along the grip: no slide along the grip clears it,
    so the spacing settles against the lead hand without its thumb."""
    for obstacle in ("skin", "capsules"):
        mapping = copy.deepcopy(dict(load_settings_mapping()))
        mapping["pair"]["obstacle"] = obstacle
        scene = _LeadObstacle(_spec(), _RADIUS, settings_from_mapping(mapping))
        lead = scene.lead_result
        spacing = _spec().hand_spacing_m
        points = scene.skin_points(spacing)  # the lead skin, as the trail sees it
        whole = scene.hand(spacing)(points)
        without = scene.hand(spacing, thumb=False)(points)
        thumb = lead.rest_asset.dominant_vertex_ids(("thumb_dist",))
        finger = lead.rest_asset.dominant_vertex_ids(("index_mid",))
        assert whole[thumb].max() < 0.004, obstacle
        assert np.median(without[thumb]) > np.median(whole[thumb]) + 0.004, obstacle
        np.testing.assert_allclose(without[finger], whole[finger], atol=1e-9)


def test_trail_hand_of_the_pair_still_wraps_the_grip_or_the_lead_hand() -> None:
    pair = _pair()
    gaps = pair["trail"].contact_gaps_m
    tolerance = float(_Q["contact_tolerance_m"])
    for finger in FINGERS:
        for segment in ("mid", "dist"):
            assert gaps[f"{finger}_{segment}"] <= tolerance, f"{finger}_{segment}"
    assert gaps["hand"] >= -float(_Q["penetration_tolerance_m"])
    np.testing.assert_allclose(
        pair["lead"].mesh.vertices, _hand("lead").mesh.vertices, atol=1e-12
    )
    lead_z = pair["lead"].frame_from_rest[2, 3]
    trail_z = pair["trail"].frame_from_rest[2, 3]
    assert trail_z - lead_z > 0.5 * _spec().hand_spacing_m, "trail is nearer the head"
    # Only the corrective shapes move skin off the skinned pose, and not far.
    for side in _SIDES:
        assert skinning_residual_m(pair[side]) <= float(_Q["max_corrective_shift_m"])


def test_trail_fingers_seat_on_the_grip_and_only_the_little_overlaps() -> None:
    """Overlap grip: the trail little finger rides on the lead hand; the other
    trail fingers reach the grip itself, not the lead index finger."""
    trail = _pair()["trail"]
    tolerance = float(_Q["contact_tolerance_m"])
    for finger in ("index", "middle", "ring"):
        for segment in ("mid", "dist"):
            gap = segment_grip_gap_m(trail, f"{finger}_{segment}")  # on the taper
            assert gap <= tolerance, f"trail {finger}_{segment} {gap * 1e3:.1f} mm"
    # The slide along the grip is bounded (the solo trail hand sits at z = 0).
    moved = _pair_spacing_m() - _spec().hand_spacing_m
    settings = default_settings()
    assert moved >= -settings.pair_max_spacing_close_m - 1e-9
    assert moved <= settings.pair_max_spacing_adjust_m + 1e-9


def test_forearms_leave_the_club_on_the_golfers_side() -> None:
    low, high = (float(v) for v in _Q["forearm_spread_range_deg"])
    pair = _pair()
    spread = forearm_spread_deg(pair["lead"], pair["trail"])
    assert low <= spread <= high, f"forearms {spread:.0f} deg apart"


def test_the_wrists_sit_over_the_shaft_at_address() -> None:
    """Owner, 2026-11-17: the lead wrist joint is almost centred over the
    shaft, the trail wrist slightly to the trail side of it."""
    pair = _pair()
    lead, trail = (wrist_joint_m(pair[side]) for side in _SIDES)
    assert lead[0] > 0.0 and trail[0] > 0.0, "a wrist is under the shaft"
    limit = float(_Q["max_lead_wrist_offset_m"])
    assert abs(lead[1]) <= limit, f"lead wrist {lead[1] * 1e3:.0f} mm off centre"
    low, high = (float(v) for v in _Q["trail_wrist_offset_range_m"])
    assert low <= trail[1] <= high, f"trail wrist {trail[1] * 1e3:.0f} mm to the side"


def test_both_wrists_are_extended_at_address() -> None:
    least = float(_Q["min_wrist_extension_deg"])
    for side, (extension, _) in default_settings().wrist_deg:
        assert extension >= least, f"{side} wrist extended {extension:.0f} deg"


def test_pair_follows_per_hand_shaft_roll() -> None:
    flat, rolled = _pair(), _pair(20.0)
    turn = math.radians(20.0)
    c, s = math.cos(turn), math.sin(turn)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    for side in _SIDES:
        a, b = flat[side].mesh.vertices, rolled[side].mesh.vertices
        direct = np.abs(a @ rot.T - b).max()
        other = np.abs(a @ rot - b).max()
        assert min(direct, other) < float(_Q["shaft_roll_error_m"]) + 1e-6


def test_wrist_bend_turns_the_forearm_and_leaves_the_hand_alone() -> None:
    raw = load_settings_mapping()
    straight = {"extension_deg": 0.0, "ulnar_deviation_deg": 0.0}
    raw["wrist"] = {"lead": straight, "trail": straight}
    unbent = build_hand_visual(
        _spec(), "trail", grip_radius_m=_RADIUS, settings=settings_from_mapping(raw)
    )
    bent = _hand("trail")
    asset = bent.rest_asset
    digits = asset.dominant_vertex_ids(
        tuple(f"{f}_{s}" for f in FINGERS for s in ("prox", "mid", "dist"))
    )
    np.testing.assert_allclose(
        bent.mesh.vertices[digits], unbent.mesh.vertices[digits], atol=1e-9
    )
    stub = asset.dominant_vertex_ids(("forearm",))
    moved = np.abs(bent.mesh.vertices[stub] - unbent.mesh.vertices[stub]).max()
    assert moved > 0.003, "the forearm did not turn"
    assert bent.joint_angles == unbent.joint_angles
