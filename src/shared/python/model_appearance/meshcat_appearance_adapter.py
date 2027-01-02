"""MeshCat shared-appearance adapter contract for the Drake/Pinocchio viewers.

Slice R9a (Refs #12678, #12688): builds immutable, offline ``np.float64``
scene descriptors from the shared appearance spec. No pydrake, pinocchio,
meshcat or PyQt6 imports; every gate is an explicit ``if``/``raise`` so the
contract holds under ``python -O``.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Any

import numpy as np

_ALLOWED_VIEWERS = frozenset({"drake_meshcat", "pinocchio_meshcat"})
_ALLOWED_CAPTURES = frozenset({"capture-A", "capture-B", "capture-O"})
_REQUIRED_COLOR_TOKENS = ("skin", "shirt", "trousers", "hair")
_MATERIAL_BY_SEGMENT = {
    "torso": "shirt",
    "pelvis": "trousers",
    "thigh_left": "trousers",
    "thigh_right": "trousers",
    "head": "skin",
}
_COLOR_SLOT_BY_CC0 = {"head": "skin", "hair": "hair", "headwear": "headwear"}
_REQUIRED_CC0_SLOTS = ("head", "hair")
_CC0_ROOT = "assets/head_cc0/"
_NECK_ANCHOR_MAX_M = 1e-3
_ASPECT_MIN = 1.15
_ASPECT_MAX = 1.80
_SO3_ATOL = 1e-12
_HEX64_RE = re.compile(r"[0-9a-fA-F]{64}\Z")
_INLINE_HEX_RE = re.compile(r"0x[0-9a-fA-F]{6}\Z")
_RGB_TEXT_RE = re.compile(r"#[0-9a-fA-F]{6}\Z")


class MeshCatAppearanceContractError(ValueError):
    """Raised when a shared appearance spec or viewer source violates the contract."""


# eq=False: ndarray fields would make the generated __eq__ raise on truth-value.
@dataclass(frozen=True, eq=False)
class MeshCatSegmentVisual:
    """One segment's appearance-only visual in the z_up_rh SI body frame."""

    segment_name: str
    material_token: str
    semi_axes_m: np.ndarray
    rot_matrix: np.ndarray
    color_hex: int
    linear_rgb: tuple[float, float, float]
    collision_enabled: bool = False


@dataclass(frozen=True, eq=False)
class MeshCatCC0Slot:
    """A CC0-1.0 licensed head-region mesh slot with its cervical anchor."""

    slot_name: str
    mesh_relpath: str
    license_spdx: str
    origin_m: np.ndarray
    color_hex: int
    sha256: str


@dataclass(frozen=True, eq=False)
class MeshCatSceneDescriptor:
    """Immutable flat descriptor consumed by the Drake and Pinocchio viewers."""

    viewer: str
    capture_id: str
    nq: int
    inertial_sha256: str
    appearance_only: bool
    segments: Mapping[str, MeshCatSegmentVisual]
    cc0_slots: Mapping[str, MeshCatCC0Slot]


def _require_f64_vec3(value: Any, label: str) -> np.ndarray:
    """Precondition: reject bool components before coercion, then NaN/Inf."""
    elements: Sequence[Any]
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            raise TypeError(f"{label} must be float64, not a bool array")
        elements = value.tolist()
    elif isinstance(value, (list, tuple)):
        elements = value
    else:
        raise TypeError(f"{label} must be a sequence of 3 floats, got {type(value).__name__}")
    if len(elements) != 3:
        raise MeshCatAppearanceContractError(f"{label} must have exactly 3 components")
    for element in elements:
        if isinstance(element, (bool, np.bool_)):
            raise TypeError(f"{label} rejects bool components before np.float64 coercion")
        if not isinstance(element, (int, float, np.integer, np.floating)):
            raise TypeError(f"{label} components must be real numbers, got {type(element).__name__}")
    vector = np.asarray(elements, dtype=np.float64)
    if not np.all(np.isfinite(vector)):
        raise MeshCatAppearanceContractError(f"{label} must be finite; NaN/Inf rejected")
    return vector


def _require_srgb(value: Any, label: str) -> np.ndarray:
    """Precondition: finite sRGB component vector inside [0.0, 1.0]."""
    vector = _require_f64_vec3(value, label)
    if np.any(vector < 0.0) or np.any(vector > 1.0):
        raise MeshCatAppearanceContractError(f"{label} components must lie in [0.0, 1.0]")
    return vector


def srgb_to_linear_rgb(srgb: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Postcondition: IEC 61966-2-1 transfer of a validated sRGB triple."""
    vector = _require_srgb(srgb, "srgb")
    linear = np.where(vector <= 0.04045, vector / 12.92, ((vector + 0.055) / 1.055) ** 2.4)
    return (float(linear[0]), float(linear[1]), float(linear[2]))


def srgb_to_meshcat_hex(srgb: Sequence[float] | np.ndarray) -> int:
    """Postcondition: 0xRRGGBB by rounding each validated sRGB component to 8 bits."""
    vector = _require_srgb(srgb, "srgb")
    channels = [int(round(float(component) * 255.0)) for component in vector]
    return (channels[0] << 16) | (channels[1] << 8) | channels[2]


def _require_torso_aspect(semi_axes_m: np.ndarray) -> None:
    """Invariant: torso cross-section is ML > AP with aspect ratio in [1.15, 1.80]."""
    rx_ap, ry_ml = float(semi_axes_m[0]), float(semi_axes_m[1])
    if ry_ml - rx_ap < 1e-4:
        raise MeshCatAppearanceContractError(
            f"torso semi-axes must be mediolateral > anteroposterior, got [{rx_ap}, {ry_ml}]"
        )
    ratio = ry_ml / rx_ap
    if not (_ASPECT_MIN <= ratio <= _ASPECT_MAX):
        raise MeshCatAppearanceContractError(
            f"torso ML/AP aspect ratio must lie in [{_ASPECT_MIN}, {_ASPECT_MAX}], got {ratio}"
        )


def _require_so3(rotation: Any, label: str) -> np.ndarray:
    """Postcondition: a finite proper orthogonal rotation at the given tolerance."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise MeshCatAppearanceContractError(f"{label} must be a finite 3x3 matrix")
    if np.linalg.norm(matrix.T @ matrix - np.eye(3), ord=np.inf) > _SO3_ATOL:
        raise MeshCatAppearanceContractError(f"{label} must be orthogonal within {_SO3_ATOL}")
    if abs(float(np.linalg.det(matrix)) - 1.0) > _SO3_ATOL:
        raise MeshCatAppearanceContractError(f"{label} must be a proper rotation (det == 1)")
    return matrix


def _require_cc0_relpath(path: Any, label: str) -> str:
    """Invariant: a relative POSIX mesh path strictly under assets/head_cc0/."""
    if not isinstance(path, str) or not path:
        raise MeshCatAppearanceContractError(f"{label} must be a non-empty relative POSIX path")
    posix = PurePosixPath(path)
    if posix.is_absolute() or ".." in posix.parts or "\\" in path:
        raise MeshCatAppearanceContractError(f"{label} must stay inside the checkout, got {path!r}")
    if path != posix.as_posix() or not path.startswith(_CC0_ROOT):
        raise MeshCatAppearanceContractError(f"{label} must live under {_CC0_ROOT}, got {path!r}")
    return path


def _require_hex64(digest: Any, label: str) -> str:
    """Precondition: a 64-digit hex sha256 string."""
    if not isinstance(digest, str) or _HEX64_RE.fullmatch(digest) is None:
        raise MeshCatAppearanceContractError(f"{label} must be a 64-hex sha256 string")
    return digest


def _require_spec_envelope(shared_spec: Any, viewer: Any) -> None:
    """Precondition DBC-12688-PRE-01: schema, viewer, capture, axes and DOF gates."""
    if not isinstance(viewer, str):
        raise TypeError(f"viewer must be str, got {type(viewer).__name__}")
    if viewer not in _ALLOWED_VIEWERS:
        raise MeshCatAppearanceContractError(
            f"viewer must be one of {sorted(_ALLOWED_VIEWERS)}, got {viewer!r}"
        )
    if not isinstance(shared_spec, Mapping):
        raise TypeError(f"shared_spec must be a mapping, got {type(shared_spec).__name__}")
    if shared_spec.get("schema_version") != "model-appearance/1":
        raise MeshCatAppearanceContractError("schema_version must be 'model-appearance/1'")
    if shared_spec.get("capture_id") not in _ALLOWED_CAPTURES:
        raise MeshCatAppearanceContractError(
            f"capture_id must be one of {sorted(_ALLOWED_CAPTURES)}"
        )
    if shared_spec.get("axes") != "z_up_rh":
        raise MeshCatAppearanceContractError("axes must be 'z_up_rh'")
    if shared_spec.get("units") != "SI_meters":
        raise MeshCatAppearanceContractError("units must be 'SI_meters'")
    if shared_spec.get("appearance_only") is not True:
        raise MeshCatAppearanceContractError("appearance_only must be True")
    nq = shared_spec.get("nq")
    if type(nq) is not int or nq != 52:
        raise MeshCatAppearanceContractError("nq must be the int 52 for the physics-isolated model")
    _require_hex64(shared_spec.get("inertial_sha256"), "inertial_sha256")


def _require_colors(raw_colors: Any) -> dict[str, np.ndarray]:
    """Precondition: every sRGB token validates before any token lookup."""
    if not isinstance(raw_colors, Mapping):
        raise TypeError(f"colors_srgb must be a mapping, got {type(raw_colors).__name__}")
    colors = {
        name: _require_srgb(value, f"colors_srgb[{name!r}]")
        for name, value in raw_colors.items()
    }
    for token in _REQUIRED_COLOR_TOKENS:
        if token not in colors:
            raise MeshCatAppearanceContractError(f"colors_srgb is missing required token {token!r}")
    return colors


def _build_segments(raw_segments: Any, colors: Mapping[str, np.ndarray]) -> dict[str, MeshCatSegmentVisual]:
    """Invariant INV-01: explicit material binding per segment, torso ML > AP."""
    if not isinstance(raw_segments, Mapping):
        raise TypeError(f"segments_m must be a mapping, got {type(raw_segments).__name__}")
    for name in _MATERIAL_BY_SEGMENT:
        if name not in raw_segments:
            raise MeshCatAppearanceContractError(f"segments_m is missing required segment {name!r}")
    identity = np.eye(3, dtype=np.float64)
    segments: dict[str, MeshCatSegmentVisual] = {}
    for name, entry in raw_segments.items():
        if not isinstance(entry, Mapping) or "semi_axes_m" not in entry:
            raise MeshCatAppearanceContractError(f"segments_m[{name!r}] must carry semi_axes_m")
        axes = _require_f64_vec3(entry["semi_axes_m"], f"segments_m[{name!r}].semi_axes_m")
        if np.any(axes <= 0.0):
            raise MeshCatAppearanceContractError(f"segments_m[{name!r}].semi_axes_m must be > 0.0")
        if name == "torso":
            _require_torso_aspect(axes)
        if name not in _MATERIAL_BY_SEGMENT:
            raise MeshCatAppearanceContractError(f"no material rule for segment {name!r}")
        token = _MATERIAL_BY_SEGMENT[name]
        rotation = _require_so3(entry.get("rot_matrix", identity), f"segments_m[{name!r}].rot_matrix")
        segments[name] = MeshCatSegmentVisual(
            segment_name=name,
            material_token=token,
            semi_axes_m=axes,
            rot_matrix=rotation,
            color_hex=srgb_to_meshcat_hex(colors[token]),
            linear_rgb=srgb_to_linear_rgb(colors[token]),
            collision_enabled=False,
        )
    return segments


def _build_cc0_slots(raw_slots: Any, colors: Mapping[str, np.ndarray]) -> dict[str, MeshCatCC0Slot]:
    """Invariant INV-02: CC0-only head slots with bounded cervical anchors."""
    if not isinstance(raw_slots, Mapping):
        raise TypeError(f"cc0_slots must be a mapping, got {type(raw_slots).__name__}")
    for name in _REQUIRED_CC0_SLOTS:
        if name not in raw_slots:
            raise MeshCatAppearanceContractError(f"cc0_slots is missing required slot {name!r}")
    slots: dict[str, MeshCatCC0Slot] = {}
    for name, entry in raw_slots.items():
        if not isinstance(entry, Mapping):
            raise MeshCatAppearanceContractError(f"cc0_slots[{name!r}] must be a mapping")
        if entry.get("license_spdx") != "CC0-1.0":
            raise MeshCatAppearanceContractError(
                f"cc0_slots[{name!r}].license_spdx must be 'CC0-1.0'"
            )
        origin = _require_f64_vec3(entry.get("origin_m"), f"cc0_slots[{name!r}].origin_m")
        if float(np.linalg.norm(origin)) > _NECK_ANCHOR_MAX_M:
            raise MeshCatAppearanceContractError(
                f"cc0_slots[{name!r}].origin_m must lie within {_NECK_ANCHOR_MAX_M} m of the anchor"
            )
        if name not in _COLOR_SLOT_BY_CC0:
            raise MeshCatAppearanceContractError(f"no color rule for cc0 slot {name!r}")
        color_token = _COLOR_SLOT_BY_CC0[name]
        if color_token not in colors:
            raise MeshCatAppearanceContractError(f"colors_srgb is missing required token {color_token!r}")
        slots[name] = MeshCatCC0Slot(
            slot_name=name,
            mesh_relpath=_require_cc0_relpath(entry.get("mesh_relpath"), f"cc0_slots[{name!r}].mesh_relpath"),
            license_spdx="CC0-1.0",
            origin_m=origin,
            color_hex=srgb_to_meshcat_hex(colors[color_token]),
            sha256=_require_hex64(entry.get("sha256"), f"cc0_slots[{name!r}].sha256"),
        )
    return slots


def build_meshcat_scene_descriptor(
    shared_spec: Mapping[str, Any], *, viewer: str
) -> MeshCatSceneDescriptor:
    """Build the immutable appearance-only descriptor for one MeshCat viewer.

    Precondition: ``shared_spec`` satisfies DBC-12688-PRE-01/02 — allowed
    viewer and capture ids, ``z_up_rh`` SI envelope, ``nq == 52``, and every
    RGB/semi-axis/origin vector free of bools, NaN and Inf before coercion.
    Postcondition: a ``frozen`` descriptor whose segments bind materials
    explicitly (torso -> shirt, pelvis/thighs -> trousers), whose torso is
    ML > AP in SO(3), and whose CC0 slots stay under ``assets/head_cc0/``.
    """
    _require_spec_envelope(shared_spec, viewer)
    colors = _require_colors(shared_spec.get("colors_srgb"))
    return MeshCatSceneDescriptor(
        viewer=viewer,
        capture_id=shared_spec["capture_id"],
        nq=shared_spec["nq"],
        inertial_sha256=shared_spec["inertial_sha256"],
        appearance_only=True,
        segments=MappingProxyType(_build_segments(shared_spec.get("segments_m"), colors)),
        cc0_slots=MappingProxyType(_build_cc0_slots(shared_spec.get("cc0_slots"), colors)),
    )


def _parity_fail(detail: str) -> None:
    raise MeshCatAppearanceContractError(f"drake/pinocchio parity broken: {detail}")


def verify_drake_pinocchio_parity(
    drake_desc: MeshCatSceneDescriptor,
    pin_desc: MeshCatSceneDescriptor,
    *,
    atol: float = 1e-12,
) -> None:
    """Postcondition DBC-12688-POST-01: cross-viewer descriptors match."""
    if (drake_desc.viewer, pin_desc.viewer) != ("drake_meshcat", "pinocchio_meshcat"):
        _parity_fail(f"viewers must be drake_meshcat/pinocchio_meshcat, got {drake_desc.viewer}/{pin_desc.viewer}")
    if drake_desc.capture_id != pin_desc.capture_id:
        _parity_fail("capture_id differs")
    if drake_desc.nq != pin_desc.nq or drake_desc.inertial_sha256 != pin_desc.inertial_sha256:
        _parity_fail("nq or inertial_sha256 differs")
    if set(drake_desc.segments) != set(pin_desc.segments):
        _parity_fail("segment sets differ")
    for name, left in drake_desc.segments.items():
        right = pin_desc.segments[name]
        if left.material_token != right.material_token or left.color_hex != right.color_hex:
            _parity_fail(f"segment {name!r} material or hex differs")
        if not np.allclose(left.semi_axes_m, right.semi_axes_m, atol=atol, rtol=0.0):
            _parity_fail(f"segment {name!r} semi-axes differ beyond atol={atol}")
        if not np.allclose(left.rot_matrix, right.rot_matrix, atol=atol, rtol=0.0):
            _parity_fail(f"segment {name!r} rotation differs beyond atol={atol}")
        if any(abs(a - b) > atol for a, b in zip(left.linear_rgb, right.linear_rgb, strict=True)):
            _parity_fail(f"segment {name!r} linear RGB differs beyond atol={atol}")
    if set(drake_desc.cc0_slots) != set(pin_desc.cc0_slots):
        _parity_fail("cc0 slot sets differ")
    for name, left in drake_desc.cc0_slots.items():
        right = pin_desc.cc0_slots[name]
        if (left.mesh_relpath, left.license_spdx, left.color_hex, left.sha256) != (
            right.mesh_relpath,
            right.license_spdx,
            right.color_hex,
            right.sha256,
        ):
            _parity_fail(f"cc0 slot {name!r} path, license, hex or digest differs")
        if not np.allclose(left.origin_m, right.origin_m, atol=atol, rtol=0.0):
            _parity_fail(f"cc0 slot {name!r} origin differs beyond atol={atol}")


def _is_numeric_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) in (int, float)


def _reject_local_constant(node: ast.Constant, source: str) -> None:
    value = node.value
    segment = ast.get_source_segment(source, node) or ""
    if type(value) is int and _INLINE_HEX_RE.fullmatch(segment):
        raise MeshCatAppearanceContractError(
            f"inline hex literal {segment!r} must live in model_appearance, not viewer source"
        )
    if isinstance(value, str) and _RGB_TEXT_RE.fullmatch(value):
        raise MeshCatAppearanceContractError(
            f"inline hex text {value!r} must live in model_appearance, not viewer source"
        )


def audit_viewer_no_local_constants(py_source: str) -> None:
    """Postcondition AC-05: viewer source carries no local color or radius constants."""
    if not isinstance(py_source, str):
        raise TypeError(f"py_source must be str, got {type(py_source).__name__}")
    try:
        tree = ast.parse(py_source)
    except SyntaxError as error:
        raise MeshCatAppearanceContractError(f"viewer source does not parse: {error}") from error
    for node in ast.walk(tree):
        if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 3 and all(
            _is_numeric_literal(element) for element in node.elts
        ):
            raise MeshCatAppearanceContractError(
                "hard-coded RGB/radius tuple must live in model_appearance, not viewer source"
            )
        if isinstance(node, ast.Constant):
            _reject_local_constant(node, py_source)
