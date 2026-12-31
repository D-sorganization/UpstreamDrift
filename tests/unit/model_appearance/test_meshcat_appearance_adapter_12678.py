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
    # Fail-closed DTO: invalid hand-built descriptors are rejected at
    # construction (__post_init__), before parity can be consulted.
    with pytest.raises(ERR):
        maa.MeshCatSceneDescriptor("drake_meshcat", "capture-A", 7, "0" * 64, {}, {})
    with pytest.raises(ERR):
        maa.MeshCatSceneDescriptor(
            "pinocchio_meshcat", "capture-A", 7, "0" * 64, {}, {}
        )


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


EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_p0_dto_equality_and_post_init_rejections() -> None:
    spec = _shared_spec()
    d1 = maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")
    d2 = maa.build_meshcat_scene_descriptor(copy.deepcopy(spec), viewer="drake_meshcat")
    assert (d1 == d2) is True
    seg = d1.segments["torso"]
    with pytest.raises((ValueError, TypeError)):
        replace(seg, collision_enabled=True)
    with pytest.raises((ValueError, TypeError)):
        replace(seg, semi_axes_m=np.array([110.0, 165.0, 240.0]))
    with pytest.raises((ValueError, TypeError)):
        replace(seg, semi_axes_m=np.array([0.12, 0.18, 1e-9]))
    slot = d1.cc0_slots["head"]
    with pytest.raises((ValueError, TypeError)):
        replace(slot, collision_enabled=True)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        replace(slot, sha256=EMPTY_SHA256)


def test_p0_rejects_empty_sha256_on_builder() -> None:
    spec = _shared_spec()
    spec["inertial_sha256"] = EMPTY_SHA256
    with pytest.raises(ValueError):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")
    spec = _shared_spec()
    spec["cc0_slots"]["head"]["sha256"] = EMPTY_SHA256
    with pytest.raises(ValueError):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")


def test_p0_parity_rejects_bool_atol_and_same_viewer() -> None:
    drake, pin = _descriptor_pair()
    with pytest.raises((TypeError, ValueError)):
        maa.verify_drake_pinocchio_parity(drake, pin, atol=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        maa.verify_drake_pinocchio_parity(drake, drake)


@pytest.mark.parametrize(
    "bad_rgb",
    [
        (True, 0.2, 0.3),
        (np.bool_(True), 0.2, 0.3),
        (-0.05, 0.2, 0.3),
        (np.nan, 0.2, 0.3),
    ],
)
def test_p1_colorimetry_rejects_bool_nan_and_out_of_gamut(bad_rgb: tuple) -> None:
    with pytest.raises((TypeError, ValueError)):
        maa.srgb_to_linear_rgb(bad_rgb)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        maa.srgb_to_meshcat_hex(bad_rgb)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_torso", [[110.0, 165.0, 240.0], [0.12, 0.18, 1e-9]])
def test_p1_rejects_mm_giant_or_pancake_torso(bad_torso: list) -> None:
    spec = _shared_spec()
    spec["segments_m"]["torso"]["semi_axes_m"] = bad_torso
    with pytest.raises(ValueError):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")


def test_p1_rejects_np_bool_so3_and_extra_keys_and_bad_relpath() -> None:
    spec = _shared_spec()
    spec["segments_m"]["head"]["rot_matrix"] = np.eye(3, dtype=np.bool_)
    with pytest.raises((TypeError, ValueError)):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")
    spec = _shared_spec()
    spec["segments_m"]["thigh_l"] = {"semi_axes_m": _v(0.07, 0.07, 0.21)}
    with pytest.raises(ValueError):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")
    spec = _shared_spec()
    spec["cc0_slots"]["headware"] = _slot("assets/head_cc0/cap.obj", 0.0, "d")
    with pytest.raises(ValueError):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")
    for bad_rel in (
        "assets/head_cc0/%2e%2e/secret.obj",
        "assets/head_cc0/head.txt",
        "assets/head_cc0//head.obj",
    ):
        spec = _shared_spec()
        spec["cc0_slots"]["head"]["mesh_relpath"] = bad_rel
        with pytest.raises(ValueError):
            maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")


@pytest.mark.parametrize(
    "snippet",
    [
        "OFFSET = (0.0, -0.05, 0.12)\n",
        "PURE_BLUE = 0x0000FF\n",
        "DYN_HEX = f\"#{'ff0000'}\"\n",
        "PARSED = int('c89678', 16)\n",
    ],
)
def test_p1_ast_audit_rejects_negative_vec3_low_hex_fstring_and_hex_int(
    snippet: str,
) -> None:
    with pytest.raises(ValueError):
        maa.audit_viewer_no_local_constants(snippet)


@pytest.mark.parametrize(
    "snippet",
    [
        "SKIN_SHORT = '#f00'\n",
        "SKIN_SHORT = b'#ABC'\n",
        "SKIN_RGBA = '#ff0000aa'\n",
        "SKIN_RGBA = b'#FF0000AA'\n",
        "DYN_SHORT = f\"#{'f00'}\"\n",
        "DYN_RGBA = f\"#{'ff0000aa'}\"\n",
    ],
)
def test_p1_ast_audit_rejects_short_and_alpha_hex_string_literals(
    snippet: str,
) -> None:
    with pytest.raises(ValueError):
        maa.audit_viewer_no_local_constants(snippet)


@pytest.mark.parametrize(
    "snippet",
    [
        "SKIN_RGBA_INT = 0xFF0000AA\n",
        "SKIN_ARGB_INT = 0xAAFF0000\n",
        "SKIN_RGBA_INT_ZEROS = 0x00FF0000AA\n",
        "SKIN_RGBA4 = '#f008'\n",
        "SKIN_RGBA4 = b'#F008'\n",
        "DYN_RGBA4 = f\"#{'f008'}\"\n",
    ],
)
def test_ast_audit_rejects_alpha_hex_int_and_short_rgba_literals(
    snippet: str,
) -> None:
    with pytest.raises(ValueError):
        maa.audit_viewer_no_local_constants(snippet)


@pytest.mark.parametrize(
    "snippet",
    [
        "SKIN_RGBA = (0.80, 0.62, 0.50, 1.0)\n",
        "SKIN_RGBA = [0.80, 0.62, 0.50, 1.0]\n",
        "SKIN_RGBA = (255, 0, 0, 255)\n",
        "SKIN_RGBA = (-0.80, 0.62, 0.50, -1.0)\n",
    ],
)
def test_ast_audit_rejects_hardcoded_rgba_4tuple_and_list(snippet: str) -> None:
    with pytest.raises(ValueError):
        maa.audit_viewer_no_local_constants(snippet)


def test_ast_audit_still_accepts_non_color_three_letter_words() -> None:
    maa.audit_viewer_no_local_constants("MSG = 'add'\n")
    maa.audit_viewer_no_local_constants('MSG = f"value: {x}"\n')


def test_p1_canonical_half_lsb_hex_rejected() -> None:
    drake = maa.build_meshcat_scene_descriptor(_shared_spec(), viewer="drake_meshcat")
    seg = drake.segments["torso"]
    # srgb 127.5/255 -> byte round-half-even 128; 0x7f7f7f is 1 LSB off the
    # canonical hex and must not pass via the old +/-0.5 tolerance.
    lin_half = maa.srgb_to_linear_rgb((127.5 / 255.0,) * 3)
    with pytest.raises(ValueError):
        replace(seg, linear_rgb=lin_half, color_hex=0x7F7F7F)
    ok = replace(seg, linear_rgb=lin_half, color_hex=0x808080)
    assert ok.color_hex == 0x808080


def test_p0_descriptor_arrays_and_mappings_not_alias_mutable() -> None:
    spec = _shared_spec()
    drake = maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")
    axes = drake.segments["torso"].semi_axes_m
    assert not axes.flags.writeable
    with pytest.raises(TypeError):
        drake.segments["extra"] = drake.segments["torso"]  # type: ignore[index]


@pytest.mark.parametrize(
    "bad_rel",
    [
        "assets/head_cc0/head\n_base.obj",
        "assets/head_cc0/head\r_base.obj",
        "assets/head_cc0/head\t_base.obj",
        "assets/head_cc0/head\x01_base.obj",
        "assets/head_cc0/head\x7f_base.obj",
    ],
)
def test_cc0_relpath_rejects_control_characters(bad_rel: str) -> None:
    spec = _shared_spec()
    spec["cc0_slots"]["head"]["mesh_relpath"] = bad_rel
    with pytest.raises(ValueError):
        maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")
    drake = maa.build_meshcat_scene_descriptor(_shared_spec(), viewer="drake_meshcat")
    pinocchio = maa.build_meshcat_scene_descriptor(
        _shared_spec(), viewer="pinocchio_meshcat"
    )
    with pytest.raises(ValueError):
        replace(drake.cc0_slots["head"], mesh_relpath=bad_rel)
    forged_slot = replace(drake.cc0_slots["head"])
    object.__setattr__(forged_slot, "mesh_relpath", bad_rel)
    forged_drake = replace(drake)
    forged_pinocchio = replace(pinocchio)
    object.__setattr__(
        forged_drake,
        "cc0_slots",
        {**dict(drake.cc0_slots), "head": forged_slot},
    )
    object.__setattr__(
        forged_pinocchio,
        "cc0_slots",
        {**dict(pinocchio.cc0_slots), "head": forged_slot},
    )
    with pytest.raises(ValueError):
        maa.verify_drake_pinocchio_parity(forged_drake, forged_pinocchio)


@pytest.mark.parametrize(
    "snippet",
    [
        "SKIN = 0x01A2957\n",
        "OFFSET = (~3, 1, 2)\n",
        "OFFSET = (True, 1, 2)\n",
    ],
)
def test_audit_rejects_zero_padded_hex_and_unary_bool_tuples(
    snippet: str,
) -> None:
    with pytest.raises(ValueError):
        maa.audit_viewer_no_local_constants(snippet)


@pytest.mark.parametrize(
    "snippet",
    [
        "v = get_viewer()\n",
        "def init():\n    return MeshCat()\n",
        "cfg = build(plain=True)\n",
    ],
)
def test_audit_accepts_zero_positional_arg_calls(snippet: str) -> None:
    maa.audit_viewer_no_local_constants(snippet)


def test_audit_rejects_int_keyword_base16_hex() -> None:
    with pytest.raises(ERR):
        maa.audit_viewer_no_local_constants("PARSED = int('c89678', base=16)\n")


@pytest.mark.parametrize(
    "snippet",
    [
        "PARSED = bytes.fromhex(b'1A29_57')\n",
        "PARSED = int(b'1A29_57', 16)\n",
        "COLOR = '#1A295' + '7'\n",
        "COLOR = b'#1A295' + b'7'\n",
    ],
)
def test_audit_rejects_bytes_underscore_and_concatenated_hex(snippet: str) -> None:
    with pytest.raises(ERR):
        maa.audit_viewer_no_local_constants(snippet)


def test_audit_accepts_non_hex_concatenated_strings() -> None:
    maa.audit_viewer_no_local_constants("MSG = '#1A295' + 'zz'\n")


def test_parity_rejects_forged_cc0_collision_enabled() -> None:
    drake, pinocchio = _descriptor_pair()
    forged_slot = replace(drake.cc0_slots["head"])
    object.__setattr__(forged_slot, "collision_enabled", True)
    forged_drake = replace(drake)
    forged_pinocchio = replace(pinocchio)
    object.__setattr__(
        forged_drake,
        "cc0_slots",
        {**dict(drake.cc0_slots), "head": forged_slot},
    )
    object.__setattr__(
        forged_pinocchio,
        "cc0_slots",
        {**dict(pinocchio.cc0_slots), "head": forged_slot},
    )
    with pytest.raises(ERR, match="collision"):
        maa.verify_drake_pinocchio_parity(forged_drake, forged_pinocchio)


@pytest.mark.parametrize("even_byte", [0, 2, 128, 254])
def test_even_half_lsb_srgb_round_trips_canonically(even_byte: int) -> None:
    srgb = ((even_byte + 0.5) / 255.0,) * 3
    expected_hex = (even_byte << 16) | (even_byte << 8) | even_byte
    wrong_hex = ((even_byte + 1) << 16) | ((even_byte + 1) << 8) | (even_byte + 1)
    assert maa.srgb_to_meshcat_hex(srgb) == expected_hex

    spec = copy.deepcopy(_shared_spec())
    spec["colors_srgb"]["shirt"] = _v(*srgb)
    desc = maa.build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")
    assert desc.segments["torso"].color_hex == expected_hex

    seg = desc.segments["torso"]
    with pytest.raises(ERR):
        replace(seg, linear_rgb=maa.srgb_to_linear_rgb(srgb), color_hex=wrong_hex)
