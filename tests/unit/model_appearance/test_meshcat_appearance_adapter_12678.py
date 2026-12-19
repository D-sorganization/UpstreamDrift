"""Failing-first TDD & DbC tests for Slice R9a MeshCat adapter (Refs #12678, #12688)."""

from __future__ import annotations

import ast
import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.model_appearance import meshcat_appearance_adapter as maa

pytestmark = pytest.mark.unit

ADAPTER_PATH = Path(maa.__file__)
ERR = maa.MeshCatAppearanceContractError


def _v(x: float, y: float, z: float) -> np.ndarray:
    return np.array([x, y, z], dtype=np.float64)


def _slot(path: str, z: float, ch: str) -> dict:
    return {
        "mesh_relpath": path,
        "license_spdx": "CC0-1.0",
        "origin_m": _v(0.0, 0.0, z),
        "sha256": ch * 64,
    }


def _shared_spec() -> dict:
    segs = [
        ("torso", 0.115, 0.1725, 0.245),
        ("pelvis", 0.110, 0.155, 0.115),
        ("thigh_left", 0.072, 0.075, 0.210),
        ("thigh_right", 0.072, 0.075, 0.210),
        ("head", 0.098, 0.079, 0.118),
    ]
    cols = [
        ("skin", 0.80, 0.62, 0.50),
        ("shirt", 0.10, 0.16, 0.34),
        ("trousers", 0.76, 0.72, 0.62),
        ("shoes", 0.15, 0.15, 0.16),
        ("hair", 0.22, 0.15, 0.10),
        ("headwear", 0.92, 0.92, 0.90),
    ]
    return {
        "schema_version": "model-appearance/1",
        "capture_id": "capture-A",
        "axes": "z_up_rh",
        "units": "SI_meters",
        "appearance_only": True,
        "nq": 52,
        "inertial_sha256": "a" * 64,
        "colors_srgb": {k: _v(r, g, b) for k, r, g, b in cols},
        "segments_m": {k: {"semi_axes_m": _v(x, y, z)} for k, x, y, z in segs},
        "cc0_slots": {
            "head": _slot("assets/head_cc0/head_base.obj", 0.0, "b"),
            "hair": _slot("assets/head_cc0/hair_short.obj", 0.0004, "c"),
        },
    }


def test_torso_ml_gt_ap_pelvis_pants_and_drake_pinocchio_parity() -> None:
    spec = _shared_spec()
    drake = maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")
    pin = maa.build_meshcat_scene_descriptor(spec, viewer="pinocchio_meshcat")
    maa.verify_drake_pinocchio_parity(drake, pin, atol=1e-12)
    torso = drake.segments["torso"]
    r_mat = torso.rot_matrix
    assert torso.semi_axes_m.dtype == np.float64
    assert torso.semi_axes_m[1] / torso.semi_axes_m[0] == pytest.approx(1.5, abs=1e-12)
    assert np.linalg.norm(r_mat.T @ r_mat - np.eye(3), ord=np.inf) <= 1e-12
    assert abs(float(np.linalg.det(r_mat)) - 1.0) <= 1e-12
    assert maa.srgb_to_meshcat_hex(spec["colors_srgb"]["trousers"]) == 0xC2B89E
    assert maa.srgb_to_meshcat_hex(spec["colors_srgb"]["shirt"]) == 0x1A2957
    assert drake.segments["pelvis"].color_hex == 0xC2B89E
    assert drake.segments["pelvis"].material_token == "trousers"
    assert drake.segments["torso"].color_hex == 0x1A2957
    exp_r = ((0.76 + 0.055) / 1.055) ** 2.4
    lin_r = maa.srgb_to_linear_rgb(spec["colors_srgb"]["trousers"])[0]
    hair_hex = maa.srgb_to_meshcat_hex(spec["colors_srgb"]["hair"])
    assert drake.segments["pelvis"].linear_rgb[0] == pytest.approx(exp_r, abs=1e-9)
    assert lin_r == pytest.approx(exp_r, abs=1e-9)
    assert drake.cc0_slots["head"].mesh_relpath == "assets/head_cc0/head_base.obj"
    assert drake.cc0_slots["hair"].color_hex == hair_hex
    assert drake.inertial_sha256 == "a" * 64


_CASES = [
    (lambda s: s.update({"capture_id": "real_person_name"}), ERR),
    (lambda s: s["colors_srgb"].update({"trousers": [True, 0.5, 0.5]}), TypeError),
    (lambda s: s["colors_srgb"].update({"trousers": _v(np.nan, 0.5, 0.5)}), ERR),
    (
        lambda s: s["segments_m"]["torso"].update(
            {"semi_axes_m": _v(0.17, 0.12, 0.24)}
        ),
        ERR,
    ),
    (
        lambda s: s["segments_m"]["torso"].update(
            {"semi_axes_m": _v(0.14, 0.14, 0.24)}
        ),
        ERR,
    ),
    (lambda s: s["cc0_slots"]["head"].update({"mesh_relpath": "../secret.obj"}), ERR),
    (lambda s: s["cc0_slots"]["hair"].update({"license_spdx": "GPL-3.0"}), ERR),
    (lambda s: s["cc0_slots"]["head"].update({"origin_m": _v(0.0, 0.0, 0.02)}), ERR),
    (lambda s: s.update({"schema_version": "bogus/999"}), ERR),
    (lambda s: s.pop("schema_version"), ERR),
    (
        lambda s: s["segments_m"]["torso"].update(
            {
                "rot_matrix": [
                    [True, False, False],
                    [False, True, False],
                    [False, False, True],
                ]
            }
        ),
        TypeError,
    ),
    (
        lambda s: s["segments_m"]["torso"].update(
            {"rot_matrix": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]}
        ),
        TypeError,
    ),
    (
        lambda s: (
            s["cc0_slots"].update(
                {"headwear": _slot("assets/head_cc0/cap.obj", 0.0, "d")}
            ),
            s["colors_srgb"].pop("headwear"),
        ),
        ERR,
    ),
    (
        lambda s: s["segments_m"]["head"].update({"semi_axes_m": np.array(0.5)}),
        TypeError,
    ),
    (
        lambda s: s["segments_m"]["head"].update({"rot_matrix": np.array(1.0)}),
        TypeError,
    ),
    (
        lambda s: s["cc0_slots"]["head"].update({"origin_m": np.array(0.0)}),
        TypeError,
    ),
]


@pytest.mark.parametrize(("mutator", "exc_type"), _CASES)
def test_dbc_pre_coercion_and_geometry_guards_fail_closed(
    mutator, exc_type: type[Exception]
) -> None:
    spec = copy.deepcopy(_shared_spec())
    mutator(spec)
    with pytest.raises(exc_type):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")


def test_zero_d_ndarray_inputs_fail_with_sequence_type_message() -> None:
    with pytest.raises(TypeError, match="must be a sequence or ndarray"):
        maa.srgb_to_linear_rgb(np.array(0.5))
    spec = copy.deepcopy(_shared_spec())
    spec["segments_m"]["head"]["rot_matrix"] = np.array(1.0)
    with pytest.raises(TypeError, match="must be a sequence or ndarray"):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")


_STR_GATE_CASES = [
    lambda s: s.update({"schema_version": np.array(["model-appearance/1"])}),
    lambda s: s.update({"schema_version": np.array(["model-appearance/1", "x"])}),
    lambda s: s.update({"axes": np.array(["z_up_rh"])}),
    lambda s: s.update({"axes": np.array(["z_up_rh", "x"])}),
    lambda s: s.update({"units": np.array(["SI_meters"])}),
    lambda s: s.update({"units": np.array(["SI_meters", "m"])}),
    lambda s: s["segments_m"]["torso"].update({"material_token": np.array(["shirt"])}),
    lambda s: s["segments_m"]["torso"].update(
        {"material_token": np.array(["shirt", "x"])}
    ),
    lambda s: s["cc0_slots"]["head"].update({"license_spdx": np.array(["CC0-1.0"])}),
    lambda s: s["cc0_slots"]["head"].update(
        {"license_spdx": np.array(["CC0-1.0", "GPL"])}
    ),
]


@pytest.mark.parametrize("mutator", _STR_GATE_CASES)
def test_string_valued_gates_reject_non_str_entries_before_compare(
    mutator,
) -> None:
    spec = copy.deepcopy(_shared_spec())
    mutator(spec)
    with pytest.raises(ERR):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")


def _descriptor_pair() -> tuple[maa.MeshCatSceneDescriptor, maa.MeshCatSceneDescriptor]:
    spec = _shared_spec()
    return (
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat"),
        maa.build_meshcat_scene_descriptor(spec, viewer="pinocchio_meshcat"),
    )


_OVERFLOW_CASES = [
    lambda s: s["segments_m"]["head"].update({"semi_axes_m": [10**400, 1.0, 1.0]}),
    lambda s: s["colors_srgb"].update({"skin": [10**400, 0.0, 0.0]}),
]


@pytest.mark.parametrize("mutator", _OVERFLOW_CASES)
def test_overflowing_python_ints_fail_closed_as_contract_errors(mutator) -> None:
    spec = copy.deepcopy(_shared_spec())
    mutator(spec)
    with pytest.raises(ERR):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")


@pytest.mark.parametrize("viewer", [[1], {"a": 1}, 7, None])
def test_unhashable_or_non_string_viewer_fails_closed(viewer) -> None:
    with pytest.raises(ERR):
        maa.build_meshcat_scene_descriptor(_shared_spec(), viewer=viewer)


@pytest.mark.parametrize("capture_id", [[1], {"a": 1}, 7, None])
def test_unhashable_or_non_string_capture_id_fails_closed(capture_id) -> None:
    spec = _shared_spec()
    spec["capture_id"] = capture_id
    with pytest.raises(ERR):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")


@pytest.mark.parametrize("bad", [None, "drake_meshcat"])
def test_parity_requires_descriptor_instances(bad) -> None:
    drake, pin = _descriptor_pair()
    with pytest.raises(TypeError):
        maa.verify_drake_pinocchio_parity(bad, pin)
    with pytest.raises(TypeError):
        maa.verify_drake_pinocchio_parity(drake, bad)


@pytest.mark.parametrize(
    "bad_atol",
    [-1.0, float("nan"), float("inf"), True, "1e-12", None, 1e-3, 1e9, 10**400],
)
def test_parity_atol_must_be_finite_non_negative_and_capped(bad_atol) -> None:
    drake, pin = _descriptor_pair()
    with pytest.raises(ERR):
        maa.verify_drake_pinocchio_parity(drake, pin, atol=bad_atol)


def test_parity_accepts_zero_and_contract_tolerance() -> None:
    drake, pin = _descriptor_pair()
    maa.verify_drake_pinocchio_parity(drake, pin, atol=0.0)
    maa.verify_drake_pinocchio_parity(drake, pin, atol=1e-12)


def test_static_viewer_guard_and_src_hygiene() -> None:
    maa.audit_viewer_no_local_constants("d = build_meshcat_scene_descriptor(s)")
    with pytest.raises(ERR):
        maa.audit_viewer_no_local_constants("PELVIS_COLOR = 0x1A2957\n")
    with pytest.raises(ERR):
        maa.audit_viewer_no_local_constants("TORSO_RADII = (0.14, 0.14, 0.25)\n")
    with pytest.raises(ERR):
        maa.audit_viewer_no_local_constants("def (:")
    with pytest.raises(ERR):
        maa.audit_viewer_no_local_constants("x = 1\x00")
    with pytest.raises(ERR):
        maa.audit_viewer_no_local_constants("PELVIS_COLOR = 0x1A29_57\n")
    with pytest.raises(ERR):
        maa.audit_viewer_no_local_constants("COLOR = b'#1A2957'\n")
    with pytest.raises(ERR):
        maa.audit_viewer_no_local_constants("COLOR = '#1A29_57'\n")
    with pytest.raises(ERR):
        maa.audit_viewer_no_local_constants("COLOR = b'#1A29_57'\n")
    with pytest.raises(ERR):
        maa.audit_viewer_no_local_constants("TORSO_RADII = (-0.14, 0.14, 0.25)\n")
    with pytest.raises(ERR):
        maa.audit_viewer_no_local_constants("TORSO_RADII = [+0.14, 0.14, 0.25]\n")
    tree = ast.parse(ADAPTER_PATH.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []
    assert not any(
        isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"
        for n in ast.walk(tree)
    )


def test_valid_rotation_matrices_are_accepted_as_lists_and_arrays() -> None:
    quarter = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    for raw in (quarter, np.array(quarter)):
        spec = copy.deepcopy(_shared_spec())
        spec["segments_m"]["torso"]["rot_matrix"] = raw
        desc = maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")
        assert np.array_equal(desc.segments["torso"].rot_matrix, np.array(quarter))
        assert not desc.segments["torso"].rot_matrix.flags.writeable


def _forged_pair_cases() -> list[dict[str, Any]]:
    return [
        {"nq": 7},
        {"nq": True},
        {"inertial_sha256": "0" * 63},
        {"inertial_sha256": 5},
        {"segments": {}},
        {"cc0_slots": {}},
        {"capture_id": "capture-Z"},
        {"appearance_only": False},
    ]


def test_parity_rejects_the_hand_built_empty_descriptor_pair() -> None:
    drake = maa.MeshCatSceneDescriptor(
        "drake_meshcat", "capture-A", 7, "0" * 64, {}, {}
    )
    pin = maa.MeshCatSceneDescriptor(
        "pinocchio_meshcat", "capture-A", 7, "0" * 64, {}, {}
    )
    with pytest.raises(ERR):
        maa.verify_drake_pinocchio_parity(drake, pin)


@pytest.mark.parametrize("changes", _forged_pair_cases())
def test_parity_reapplies_builder_invariants_to_both_descriptors(
    changes: dict[str, Any],
) -> None:
    drake, pin = _descriptor_pair()
    with pytest.raises(ERR):
        maa.verify_drake_pinocchio_parity(
            replace(drake, **changes), replace(pin, **changes)
        )


def test_parity_checks_appearance_only_on_the_pinocchio_descriptor() -> None:
    drake, pin = _descriptor_pair()
    with pytest.raises(ERR):
        maa.verify_drake_pinocchio_parity(drake, replace(pin, appearance_only=False))


def _with_forged_segment(
    desc: maa.MeshCatSceneDescriptor, key: str, changes: dict[str, Any]
) -> maa.MeshCatSceneDescriptor:
    segs = dict(desc.segments)
    segs[key] = replace(segs[key], **changes)
    return replace(desc, segments=segs)


def _with_forged_slot(
    desc: maa.MeshCatSceneDescriptor, key: str, changes: dict[str, Any]
) -> maa.MeshCatSceneDescriptor:
    slots = dict(desc.cc0_slots)
    slots[key] = replace(slots[key], **changes)
    return replace(desc, cc0_slots=slots)


_FORGED_SEGMENT_CASES: list[tuple[str, dict[str, Any]]] = [
    ("torso", {"semi_axes_m": _v(-1.0, -1.0, -1.0)}),
    ("torso", {"semi_axes_m": _v(0.10, 1.00, 0.25)}),
    ("torso", {"semi_axes_m": _v(np.nan, 0.1725, 0.245)}),
    ("torso", {"semi_axes_m": _v(np.inf, 0.1725, 0.245)}),
    ("torso", {"semi_axes_m": [True, 0.1725, 0.245]}),
    ("torso", {"rot_matrix": np.zeros((3, 3), dtype=np.float64)}),
    ("torso", {"rot_matrix": None}),
    ("torso", {"rot_matrix": np.eye(3, dtype=bool)}),
    ("torso", {"color_hex": 2**40}),
    ("torso", {"color_hex": -1}),
    ("torso", {"color_hex": True}),
    ("torso", {"linear_rgb": (float("nan"), 0.5, 0.5)}),
    ("torso", {"linear_rgb": (float("inf"), 0.5, 0.5)}),
    ("torso", {"linear_rgb": (-0.1, 0.5, 0.5)}),
    ("torso", {"linear_rgb": (1.5, 0.5, 0.5)}),
    ("torso", {"linear_rgb": (True, 0.5, 0.5)}),
    ("torso", {"color_hex": 0xFFFFFF, "linear_rgb": (0.0, 0.0, 0.0)}),
    ("torso", {"segment_name": "pelvis"}),
    ("torso", {"segment_name": np.array(["torso", "x"])}),
    ("torso", {"material_token": np.array(["shirt", "x"])}),
]


@pytest.mark.parametrize(("seg_name", "changes"), _FORGED_SEGMENT_CASES)
def test_parity_rejects_forged_segment_contents_in_both_descriptors(
    seg_name: str, changes: dict[str, Any]
) -> None:
    drake, pin = _descriptor_pair()
    with pytest.raises(ERR) as exc_info:
        maa.verify_drake_pinocchio_parity(
            _with_forged_segment(drake, seg_name, changes),
            _with_forged_segment(pin, seg_name, changes),
        )
    assert "mismatch" not in str(exc_info.value).lower()


_FORGED_CC0_CASES: list[tuple[str, dict[str, Any]]] = [
    ("head", {"mesh_relpath": "assets/head_cc0/../../../etc/passwd"}),
    ("head", {"mesh_relpath": "/etc/passwd"}),
    ("head", {"mesh_relpath": "assets/head_cc0\\head_base.obj"}),
    ("head", {"mesh_relpath": "assets/head_cc0/"}),
    ("head", {"mesh_relpath": np.array(["assets/head_cc0/head_base.obj", "x"])}),
    ("head", {"origin_m": _v(5.0, 0.0, 0.0)}),
    ("head", {"origin_m": _v(np.nan, 0.0, 0.0)}),
    ("head", {"origin_m": _v(np.inf, 0.0, 0.0)}),
    ("head", {"origin_m": [True, 0.0, 0.0]}),
    ("head", {"sha256": "zz"}),
    ("head", {"sha256": np.array(["b" * 64, "x"])}),
    ("head", {"color_hex": 2**40}),
    ("head", {"color_hex": -1}),
    ("head", {"color_hex": True}),
    ("head", {"slot_name": "hair"}),
    ("head", {"slot_name": np.array(["head", "x"])}),
    ("head", {"license_spdx": np.array(["CC0-1.0", "x"])}),
]


@pytest.mark.parametrize(("slot_name", "changes"), _FORGED_CC0_CASES)
def test_parity_rejects_forged_cc0_slot_contents_in_both_descriptors(
    slot_name: str, changes: dict[str, Any]
) -> None:
    drake, pin = _descriptor_pair()
    with pytest.raises(ERR) as exc_info:
        maa.verify_drake_pinocchio_parity(
            _with_forged_slot(drake, slot_name, changes),
            _with_forged_slot(pin, slot_name, changes),
        )
    assert "mismatch" not in str(exc_info.value).lower()


def test_parity_rejects_ndarray_viewer_without_raw_value_error() -> None:
    drake, pin = _descriptor_pair()
    bad_drake: Any = np.array(["drake_meshcat", "x"])
    bad_pin: Any = np.array(["pinocchio_meshcat", "x"])
    with pytest.raises(ERR):
        maa.verify_drake_pinocchio_parity(replace(drake, viewer=bad_drake), pin)
    with pytest.raises(ERR):
        maa.verify_drake_pinocchio_parity(drake, replace(pin, viewer=bad_pin))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.update({"inertial_sha256": "b" * 64 + "\n"}),
        lambda s: s["cc0_slots"]["head"].update({"sha256": "a" * 64 + "\n"}),
    ],
    ids=["inertial_sha256", "cc0_sha256"],
)
def test_builder_rejects_hex64_with_trailing_newline(mutate) -> None:
    spec = _shared_spec()
    mutate(spec)
    with pytest.raises(ERR):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")


def test_parity_rejects_hex64_with_trailing_newline() -> None:
    drake, pin = _descriptor_pair()
    bad = "b" * 64 + "\n"
    with pytest.raises(ERR):
        maa.verify_drake_pinocchio_parity(
            replace(drake, inertial_sha256=bad), replace(pin, inertial_sha256=bad)
        )
    with pytest.raises(ERR):
        maa.verify_drake_pinocchio_parity(
            _with_forged_slot(drake, "head", {"sha256": bad}),
            _with_forged_slot(pin, "head", {"sha256": bad}),
        )


_RED = {"color_hex": 0xFF0000, "linear_rgb": (1.0, 0.0, 0.0)}


def test_parity_rejects_segments_sharing_a_token_with_different_colors() -> None:
    drake, pin = _descriptor_pair()
    with pytest.raises(ERR) as exc_info:
        maa.verify_drake_pinocchio_parity(
            _with_forged_segment(drake, "pelvis", _RED),
            _with_forged_segment(pin, "pelvis", _RED),
        )
    assert "mismatch" not in str(exc_info.value).lower()


def test_parity_rejects_cc0_slot_color_unbound_from_its_segment_token() -> None:
    drake, pin = _descriptor_pair()
    red = {"color_hex": 0xFF0000}
    with pytest.raises(ERR) as exc_info:
        maa.verify_drake_pinocchio_parity(
            _with_forged_slot(drake, "head", red),
            _with_forged_slot(pin, "head", red),
        )
    assert "mismatch" not in str(exc_info.value).lower()
