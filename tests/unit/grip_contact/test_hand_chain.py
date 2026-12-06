"""Engine-free flat-hand curl-to-contact chain (HRG-GB2 first slice, #15124)."""

from __future__ import annotations

import ast
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.grip_contact import hand_chain as hand_chain_mod
from src.shared.python.grip_contact.grip_geometry import GripGeometry
from src.shared.python.grip_contact.hand_chain import (
    BONE_TOLERANCE_M,
    DIP_FLEX_LIMIT_RAD,
    MCP_FLEX_LIMIT_RAD,
    PAD_TOLERANCE_M,
    PIP_FLEX_LIMIT_RAD,
    BuildStatus,
    HandChain,
    build_hand_chain,
)
from src.shared.python.grip_spec.types import GripSpec, HandSize
from src.shared.python.model_appearance.grip_hand_mesh import GRIP_RADIUS_RANGE_M

pytestmark = pytest.mark.unit

_LIMITS = {
    "mcp": MCP_FLEX_LIMIT_RAD,
    "pip": PIP_FLEX_LIMIT_RAD,
    "dip": DIP_FLEX_LIMIT_RAD,
}


def _depth(spec: GripSpec, depth: float) -> GripSpec:
    return replace(spec, lead=replace(spec.lead, palm_finger_depth=depth))


def _assert_no_penetration(result) -> None:
    for stage in result.stages:
        assert stage.min_clearance_m >= -stage.target_tolerance_m - 1e-6
        assert 0.0 <= stage.flexion_rad <= _LIMITS[stage.joint] + 1e-9


def test_flat_start_index_proximal_on_club_axis() -> None:
    chain = HandChain.flat(GripSpec.neutral())
    station = chain.index_station_m()
    # The station on the index proximal phalanx sits on the outward ray from
    # the club axis: the flat finger lies over the shaft, not beside it.
    outward = -chain.palmar
    assert float(np.linalg.norm(np.cross(station, outward))) < 1e-6
    assert float(np.dot(station, outward)) > chain.grip_radius_m
    assert chain.joint_angles_rad["index"]["mcp"] == 0.0
    assert chain.joint_angles_rad["index"]["pip"] == 0.0
    assert chain.joint_angles_rad["index"]["dip"] == 0.0


def test_flat_start_club_exits_below_pinky_base() -> None:
    chain = HandChain.flat(GripSpec.neutral())
    # Negative: the shaft is proximal to ("below") the pinky MCP, still in the palm.
    assert -0.12 < chain.pinky_exit_distal_offset_m < 0.0


def test_each_finger_stops_at_contact_within_segment_tolerance() -> None:
    result = build_hand_chain(GripSpec.neutral())
    _assert_no_penetration(result)
    assert result.status in (BuildStatus.OK, BuildStatus.GAP, BuildStatus.JOINT_LIMIT)
    if result.status != BuildStatus.OK:
        assert result.gaps_m


def test_neighbour_capsule_stops_curl_without_penetration() -> None:
    chain = HandChain.flat(GripSpec.neutral())
    zeros = {"mcp": 0.0, "pip": 0.0, "dip": 0.0}
    p0, p1, radius = chain.segment("index", "dip", zeros)
    # A capsule just palmar of the fingertip, clear of the flat skin.
    shift = chain.palmar * (radius + 0.006)
    blocker = (p0 + shift, p1 + shift, 0.002)
    blocked = chain.curl_to_contact(extra_capsules=(blocker,))
    free = chain.curl_to_contact()
    assert (
        blocked.joint_angles_rad["index"]["mcp"] < free.joint_angles_rad["index"]["mcp"]
    )
    stage = next(s for s in blocked.stages if s.finger == "index" and s.joint == "mcp")
    assert stage.min_clearance_m >= -BONE_TOLERANCE_M - 1e-6


def test_joint_limits_never_exceeded() -> None:
    result = build_hand_chain(GripSpec.neutral())
    for joints in result.joint_angles_rad.values():
        assert joints["mcp"] <= MCP_FLEX_LIMIT_RAD + 1e-9
        assert joints["pip"] <= PIP_FLEX_LIMIT_RAD + 1e-9
        assert joints["dip"] <= DIP_FLEX_LIMIT_RAD + 1e-9


def test_dip_pip_coupling_default_and_override() -> None:
    custom = replace(
        GripSpec.neutral(),
        lead=replace(
            GripSpec.neutral().lead, joint_coupling_overrides=(("index", 0.5),)
        ),
    )
    overridden = build_hand_chain(custom)
    index = overridden.joint_angles_rad["index"]
    assert index["dip"] == pytest.approx(min(index["pip"] * 0.5, DIP_FLEX_LIMIT_RAD))
    middle = overridden.joint_angles_rad["middle"]
    assert middle["dip"] == pytest.approx(
        min(middle["pip"] * (2.0 / 3.0), DIP_FLEX_LIMIT_RAD)
    )


def test_build_is_deterministic_bitwise_same_inputs() -> None:
    spec = GripSpec.neutral()
    assert (
        build_hand_chain(spec).receipt.canonical_json()
        == build_hand_chain(spec).receipt.canonical_json()
    )


def test_curl_order_recorded_and_order_change_changes_receipt() -> None:
    default = build_hand_chain(GripSpec.neutral())
    assert default.receipt.curl_order == ("index", "middle", "ring", "little")
    reversed_order = ("little", "ring", "middle", "index")
    other = build_hand_chain(replace(GripSpec.neutral(), curl_order=reversed_order))
    assert other.receipt.curl_order == reversed_order
    assert other.receipt.canonical_json() != default.receipt.canonical_json()


def test_small_hand_reports_status_not_clamp() -> None:
    spec = replace(GripSpec.neutral(), hand_size=HandSize(length_m=0.14))
    result = build_hand_chain(spec)
    assert result.status != BuildStatus.OK
    assert result.gaps_m
    _assert_no_penetration(result)


def test_cross_angle_and_depth_sweep_monotone_wrap() -> None:
    spec = GripSpec.neutral()

    def flexion(depth: float) -> float:
        result = build_hand_chain(_depth(spec, depth))
        _assert_no_penetration(result)
        return sum(
            joints["mcp"] + joints["pip"] + joints["dip"]
            for joints in result.joint_angles_rad.values()
        )

    assert flexion(0.85) < flexion(0.2)
    for angle in (20.0, 60.0):
        tilted = replace(spec, lead=replace(spec.lead, club_cross_angle_deg=angle))
        _assert_no_penetration(build_hand_chain(tilted))


@pytest.mark.parametrize("hand_length_m", (0.16, 0.19, 0.22))
def test_three_hand_sizes_do_not_penetrate(hand_length_m: float) -> None:
    spec = replace(GripSpec.neutral(), hand_size=HandSize(length_m=hand_length_m))
    _assert_no_penetration(build_hand_chain(spec))


@pytest.mark.parametrize("handedness", ("right", "left"))
def test_mirrored_left_hand_case(handedness: str) -> None:
    result = build_hand_chain(GripSpec.neutral(handedness=handedness))  # type: ignore[arg-type]
    assert result.receipt.handedness == handedness
    _assert_no_penetration(result)
    if handedness == "left":
        right = build_hand_chain(GripSpec.neutral())
        assert result.receipt.canonical_json() != right.receipt.canonical_json()


def test_build_rejects_bad_spec_and_radius() -> None:
    with pytest.raises(TypeError):
        build_hand_chain(object())  # type: ignore[arg-type]
    fat = GripGeometry(d_upper_m=0.09, d_lower_m=0.09, preset="custom", taper="zero")
    lo, hi = GRIP_RADIUS_RANGE_M
    assert not lo <= fat.radius_at(0.032) <= hi
    with pytest.raises(ValueError):
        build_hand_chain(GripSpec.neutral(), geometry=fat)


def test_grip_hand_chain_has_no_engine_imports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Scan the imported module, not a path relative to pytest's cwd."""
    monkeypatch.chdir(tmp_path)
    source_path = Path(hand_chain_mod.__file__).resolve()
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "engines" not in alias.name
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("src.engines")
            assert "mujoco" not in node.module
            assert "pinocchio" not in node.module


def test_receipt_schema_versioned() -> None:
    receipt = build_hand_chain(GripSpec.neutral()).receipt
    data = receipt.to_dict()
    version = data["builder_version"]
    assert data["schema_version"] == 1
    assert isinstance(version, str)
    assert version.startswith("hc-")
    assert data["frame"] == "hand_grip"
    assert data["bone_tolerance_m"] == BONE_TOLERANCE_M
    assert data["pad_tolerance_m"] == PAD_TOLERANCE_M
