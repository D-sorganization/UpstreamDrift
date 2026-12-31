"""Offline MeshCat shared-appearance adapter contract for Drake and Pinocchio."""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

_VIEWERS = frozenset({"drake_meshcat", "pinocchio_meshcat"})
_CAPTURES = frozenset({"capture-A", "capture-B", "capture-O"})
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX_STR = re.compile(
    r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$"
)
_HEX_INT = re.compile(r"0[xX](?:0*[0-9a-fA-F]{6}|0*[0-9a-fA-F]{8})")
_SEG_TOKENS = {
    "torso": "shirt",
    "head": "skin",
    **dict.fromkeys(("pelvis", "thigh_left", "thigh_right"), "trousers"),
}
_CC0_TOKENS = {"head": "skin", "hair": "hair", "headwear": "headwear"}
_SCHEMA_VERSION = "model-appearance/1"
_PARITY_ATOL_MAX = 1e-12
_EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_MIN_SEMI_AXIS_M = 0.01
_MAX_SEMI_AXIS_M = 0.60
_CC0_EXTENSIONS = (".glb", ".gltf", ".obj")


class MeshCatAppearanceContractError(ValueError):
    """Raised when a shared-appearance descriptor violates the MeshCat contract."""


@dataclass(frozen=True, eq=False)
class MeshCatSegmentVisual:
    """Immutable visual descriptor for a single MeshCat body segment."""

    segment_name: str
    material_token: str
    semi_axes_m: np.ndarray
    rot_matrix: np.ndarray
    color_hex: int
    linear_rgb: tuple[float, float, float]
    collision_enabled: bool = False

    def __post_init__(self) -> None:
        if self.collision_enabled is not False:
            raise MeshCatAppearanceContractError("collision_enabled must be False")
        name = _require_str(self.segment_name, "segment_name")
        token = _require_str(self.material_token, "material_token")
        if name not in _SEG_TOKENS or token != _SEG_TOKENS[name]:
            raise MeshCatAppearanceContractError(f"Segment {name!r} invalid")
        try:
            axes = _vec3(self.semi_axes_m, f"{name}.semi_axes_m", pos=True)
            _validate_segment_axes(name, axes)
            rot = _so3(self.rot_matrix, f"{name}.rot_matrix", allow_none=False)
        except TypeError as exc:
            raise MeshCatAppearanceContractError(str(exc)) from exc
        c_hex = _validate_color_hex(self.color_hex, f"{name}.color_hex")
        lin = _validate_linear_rgb_matches_hex(self.linear_rgb, c_hex, name)
        object.__setattr__(self, "semi_axes_m", axes)
        object.__setattr__(self, "rot_matrix", rot)
        object.__setattr__(self, "linear_rgb", tuple(float(c) for c in lin))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MeshCatSegmentVisual):
            return NotImplemented
        return (
            self.segment_name == other.segment_name
            and self.material_token == other.material_token
            and np.array_equal(self.semi_axes_m, other.semi_axes_m)
            and np.array_equal(self.rot_matrix, other.rot_matrix)
            and self.color_hex == other.color_hex
            and tuple(self.linear_rgb) == tuple(other.linear_rgb)
            and self.collision_enabled == other.collision_enabled
        )


@dataclass(frozen=True, eq=False)
class MeshCatCC0Slot:
    """Immutable descriptor for a CC0-1.0 head, hair, or headwear mesh slot."""

    slot_name: str
    mesh_relpath: str
    license_spdx: str
    origin_m: np.ndarray
    color_hex: int
    sha256: str
    collision_enabled: bool = False

    def __post_init__(self) -> None:
        if self.collision_enabled is not False:
            raise MeshCatAppearanceContractError("collision_enabled must be False")
        name = _require_str(self.slot_name, "slot_name")
        if name not in _CC0_TOKENS:
            raise MeshCatAppearanceContractError(f"CC0 slot {name!r} invalid")
        if _require_str(self.license_spdx, f"{name}.license_spdx") != "CC0-1.0":
            raise MeshCatAppearanceContractError(f"{name} must be CC0-1.0")
        _validate_cc0_relpath(self.mesh_relpath, name)
        try:
            origin = _validate_cc0_origin(self.origin_m, name)
        except TypeError as exc:
            raise MeshCatAppearanceContractError(str(exc)) from exc
        _validate_color_hex(self.color_hex, f"{name}.color_hex")
        _validate_hex64(self.sha256, f"{name}.sha256")
        object.__setattr__(self, "origin_m", origin)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MeshCatCC0Slot):
            return NotImplemented
        return (
            self.slot_name == other.slot_name
            and self.mesh_relpath == other.mesh_relpath
            and self.license_spdx == other.license_spdx
            and np.array_equal(self.origin_m, other.origin_m)
            and self.color_hex == other.color_hex
            and self.sha256 == other.sha256
            and self.collision_enabled == other.collision_enabled
        )


@dataclass(frozen=True, eq=False)
class MeshCatSceneDescriptor:
    """Immutable cross-viewer MeshCat scene appearance descriptor."""

    viewer: str
    capture_id: str
    nq: int
    inertial_sha256: str
    segments: Mapping[str, MeshCatSegmentVisual]
    cc0_slots: Mapping[str, MeshCatCC0Slot]
    appearance_only: bool = True

    def __post_init__(self) -> None:
        viewer = _require_str(self.viewer, "viewer")
        if viewer not in _VIEWERS:
            raise MeshCatAppearanceContractError("Invalid viewer")
        cid = _require_str(self.capture_id, "capture_id")
        if cid not in _CAPTURES:
            raise MeshCatAppearanceContractError("Invalid capture_id")
        if (
            self.appearance_only is not True
            or type(self.nq) is not int
            or self.nq != 52
        ):
            raise MeshCatAppearanceContractError(
                "appearance_only=True and nq=52 required"
            )
        _validate_hex64(self.inertial_sha256, "inertial_sha256")
        if not isinstance(self.segments, Mapping) or set(self.segments) != set(
            _SEG_TOKENS
        ):
            raise MeshCatAppearanceContractError(
                f"segments must be exactly {sorted(_SEG_TOKENS)}"
            )
        if not isinstance(self.cc0_slots, Mapping) or not (
            {"head", "hair"} <= set(self.cc0_slots) <= set(_CC0_TOKENS)
        ):
            raise MeshCatAppearanceContractError(
                "cc0_slots need head and hair (headwear optional)"
            )
        segs = dict(self.segments)
        for key, seg in segs.items():
            _validate_built_segment(viewer, key, seg)
        slots = dict(self.cc0_slots)
        for key, slot in slots.items():
            _validate_built_cc0_slot(viewer, key, slot)
        object.__setattr__(self, "segments", MappingProxyType(segs))
        object.__setattr__(self, "cc0_slots", MappingProxyType(slots))
        _require_token_color_binding(viewer, segs, slots)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MeshCatSceneDescriptor):
            return NotImplemented
        return (
            self.viewer == other.viewer
            and self.capture_id == other.capture_id
            and self.nq == other.nq
            and self.inertial_sha256 == other.inertial_sha256
            and self.appearance_only == other.appearance_only
            and dict(self.segments) == dict(other.segments)
            and dict(self.cc0_slots) == dict(other.cc0_slots)
        )


def _vec3(raw: Any, name: str, *, unit: bool = False, pos: bool = False) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_:
            raise TypeError(f"{name} must not have bool dtype")
        if raw.ndim == 0:
            raise TypeError(f"{name} must be a sequence or ndarray")
        items = raw.tolist()
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        items = list(raw)
    else:
        raise TypeError(f"{name} must be a sequence or ndarray")
    if any(
        isinstance(x, (bool, np.bool_))
        or not isinstance(x, (int, float, np.integer, np.floating))
        for x in items
    ):
        raise TypeError(f"{name} must contain real non-bool numbers")
    try:
        arr = np.asarray(items, dtype=np.float64)
    except (OverflowError, TypeError, ValueError) as exc:
        raise MeshCatAppearanceContractError(
            f"{name} must be finite shape (3,)"
        ) from exc
    if arr.shape != (3,) or not bool(np.all(np.isfinite(arr))):
        raise MeshCatAppearanceContractError(f"{name} must be finite shape (3,)")
    if pos and not bool(np.all(arr > 0.0)):
        raise MeshCatAppearanceContractError(f"{name} must be > 0")
    if unit and (bool(np.any(arr < 0.0)) or bool(np.any(arr > 1.0))):
        raise MeshCatAppearanceContractError(f"{name} must be in [0, 1]")
    arr.setflags(write=False)
    return arr


def _so3(raw: Any, name: str, *, allow_none: bool = True) -> np.ndarray:
    rot: np.ndarray
    if raw is None:
        if not allow_none:
            raise TypeError(f"{name} must be a sequence or ndarray")
        rot = np.eye(3, dtype=np.float64)
    else:
        if isinstance(raw, np.ndarray):
            if raw.dtype.kind not in "fiu":
                raise TypeError(f"{name} must have a real non-bool dtype")
            if raw.ndim == 0:
                raise TypeError(f"{name} must be a sequence or ndarray")
            rows = raw.tolist()
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            rows = list(raw)
        else:
            raise TypeError(f"{name} must be a sequence or ndarray")
        if len(rows) != 3:
            raise MeshCatAppearanceContractError(f"{name} must be finite (3, 3)")
        rot = np.vstack([_vec3(row, f"{name}[{i}]") for i, row in enumerate(rows)])
        ortho = float(np.linalg.norm(rot.T @ rot - np.eye(3), ord=np.inf))
        if ortho > 1e-12 or abs(float(np.linalg.det(rot)) - 1.0) > 1e-12:
            raise MeshCatAppearanceContractError(f"{name} must be in SO(3)")
    rot.setflags(write=False)
    return rot


def _require_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise MeshCatAppearanceContractError(f"{name} must be a string")
    return value


def _validate_hex64(value: Any, name: str) -> str:
    if (
        not isinstance(value, str)
        or not _HEX64.fullmatch(value)
        or value == _EMPTY_SHA256
    ):
        raise MeshCatAppearanceContractError(f"{name} must be 64-char hex")
    return value


def _validate_segment_axes(name: str, axes: np.ndarray) -> None:
    if bool(np.any(axes < _MIN_SEMI_AXIS_M)) or bool(np.any(axes > _MAX_SEMI_AXIS_M)):
        raise MeshCatAppearanceContractError(
            f"{name}.semi_axes_m must be within "
            f"[{_MIN_SEMI_AXIS_M}, {_MAX_SEMI_AXIS_M}] m"
        )
    if name == "torso":
        ratio = float(axes[1] / axes[0])
        if (
            float(axes[1] - axes[0]) < 1e-4
            or not (1.15 <= ratio <= 1.80)
            or not float(axes[2]) > float(axes[1])
        ):
            raise MeshCatAppearanceContractError("Torso ML/AP ratio out of bounds")


def _validate_color_hex(value: Any, name: str) -> int:
    if type(value) is not int or not (0 <= value <= 0xFFFFFF):
        raise MeshCatAppearanceContractError(f"{name} must be 24-bit 0xRRGGBB int")
    return value


def _linear_to_srgb_channel(lin: float) -> float:
    if lin <= 0.04045 / 12.92:
        return lin * 12.92
    return 1.055 * (lin ** (1.0 / 2.4)) - 0.055


def _validate_linear_rgb_matches_hex(
    linear_rgb: Any, color_hex: int, name: str
) -> np.ndarray:
    if not isinstance(linear_rgb, tuple):
        raise MeshCatAppearanceContractError(f"{name}.linear_rgb must be a 3-tuple")
    try:
        arr = _vec3(linear_rgb, f"{name}.linear_rgb", unit=True)
    except TypeError as exc:
        raise MeshCatAppearanceContractError(str(exc)) from exc
    hex_bytes = ((color_hex >> 16) & 0xFF, (color_hex >> 8) & 0xFF, color_hex & 0xFF)
    for lin, byte_val in zip(arr, hex_bytes, strict=True):
        # Canonical forward round-trip (round-half-even, as in
        # srgb_to_meshcat_hex): snap within float round-trip noise (1e-11)
        # of a half-integer so both even and odd half-LSB ties match round().
        srgb_255 = _linear_to_srgb_channel(float(lin)) * 255.0
        nearest_half = round(srgb_255 * 2.0) / 2.0
        if abs(srgb_255 - nearest_half) <= 1e-11:
            srgb_255 = nearest_half
        if int(round(srgb_255)) != byte_val:
            raise MeshCatAppearanceContractError(
                f"{name}.linear_rgb inconsistent with color_hex"
            )
    return arr


def _validate_cc0_relpath(rel: Any, slot: str) -> str:
    if (
        not isinstance(rel, str)
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in rel)
        or "\\" in rel
        or "%" in rel
        or not rel.startswith("assets/head_cc0/")
        or not rel.endswith(_CC0_EXTENSIONS)
        or any(part in ("", ".", "..") for part in rel.split("/"))
    ):
        raise MeshCatAppearanceContractError(f"{slot} mesh_relpath invalid")
    return rel


def _validate_cc0_origin(raw: Any, slot: str) -> np.ndarray:
    origin = _vec3(raw, f"{slot}.origin_m")
    if float(np.linalg.norm(origin)) > 1e-3:
        raise MeshCatAppearanceContractError(f"{slot} origin_m exceeds 1e-3 m")
    return origin


def srgb_to_linear_rgb(
    srgb: Sequence[float] | np.ndarray,
) -> tuple[float, float, float]:
    """Convert normalized sRGB [0, 1] to IEC 61966-2-1 linear RGB."""
    arr = _vec3(srgb, "srgb", unit=True)
    r, g, b = (
        float(c / 12.92) if c <= 0.04045 else float(((c + 0.055) / 1.055) ** 2.4)
        for c in arr
    )
    return (r, g, b)


def srgb_to_meshcat_hex(srgb: Sequence[float] | np.ndarray) -> int:
    """Convert normalized sRGB [0, 1] to 24-bit MeshCat 0xRRGGBB integer."""
    arr = _vec3(srgb, "srgb", unit=True)
    r, g, b = (int(round(float(c) * 255.0)) for c in arr)
    return (r << 16) | (g << 8) | b


def _require_schema_version(shared_spec: Mapping[str, Any]) -> None:
    version = _require_str(shared_spec.get("schema_version"), "schema_version")
    if version != _SCHEMA_VERSION:
        raise MeshCatAppearanceContractError(
            f"schema_version must be {_SCHEMA_VERSION!r}"
        )


def build_meshcat_scene_descriptor(
    shared_spec: Mapping[str, Any], *, viewer: str
) -> MeshCatSceneDescriptor:
    """Build an immutable MeshCat scene appearance descriptor for Drake or Pinocchio."""
    if not isinstance(shared_spec, Mapping):
        raise TypeError("shared_spec must be a Mapping")
    _require_schema_version(shared_spec)
    cid = shared_spec.get("capture_id")
    nq = shared_spec.get("nq")
    if not isinstance(viewer, str) or not isinstance(cid, str):
        raise MeshCatAppearanceContractError("Invalid viewer or capture_id")
    if viewer not in _VIEWERS or cid not in _CAPTURES:
        raise MeshCatAppearanceContractError("Invalid viewer or capture_id")
    if (
        _require_str(shared_spec.get("axes"), "axes") != "z_up_rh"
        or _require_str(shared_spec.get("units"), "units") != "SI_meters"
    ):
        raise MeshCatAppearanceContractError("Invalid axes or units")
    if (
        shared_spec.get("appearance_only") is not True
        or type(nq) is not int
        or nq != 52
    ):
        raise MeshCatAppearanceContractError("appearance_only=True and nq=52 required")
    sha = _validate_hex64(shared_spec.get("inertial_sha256"), "inertial_sha256")
    colors = shared_spec.get("colors_srgb")
    raw_segs = shared_spec.get("segments_m")
    raw_cc0 = shared_spec.get("cc0_slots")
    if not (
        isinstance(colors, Mapping)
        and isinstance(raw_segs, Mapping)
        and isinstance(raw_cc0, Mapping)
    ):
        raise MeshCatAppearanceContractError(
            "colors_srgb, segments_m, cc0_slots needed"
        )
    palette = {k: _vec3(v, f"colors_srgb[{k!r}]", unit=True) for k, v in colors.items()}
    if not {"skin", "shirt", "trousers", "hair"} <= set(palette):
        raise MeshCatAppearanceContractError("Missing required color tokens")
    if set(raw_segs) != set(_SEG_TOKENS):
        raise MeshCatAppearanceContractError(
            f"segments_m must be exactly {sorted(_SEG_TOKENS)}"
        )
    if not {"head", "hair"} <= set(raw_cc0) <= set(_CC0_TOKENS):
        raise MeshCatAppearanceContractError(
            "cc0_slots need head and hair (headwear optional)"
        )

    segments: dict[str, MeshCatSegmentVisual] = {}
    for name, tok in _SEG_TOKENS.items():
        cfg = raw_segs.get(name)
        if (
            not isinstance(cfg, Mapping)
            or _require_str(cfg.get("material_token", tok), f"{name}.material_token")
            != tok
        ):
            raise MeshCatAppearanceContractError(f"Segment {name!r} invalid")
        axes = _vec3(cfg.get("semi_axes_m"), f"{name}.semi_axes_m", pos=True)
        _validate_segment_axes(name, axes)
        srgb = palette[tok]
        rot = _so3(cfg.get("rot_matrix"), f"{name}.rot_matrix")
        segments[name] = MeshCatSegmentVisual(
            name, tok, axes, rot, srgb_to_meshcat_hex(srgb), srgb_to_linear_rgb(srgb)
        )

    cc0_slots: dict[str, MeshCatCC0Slot] = {}
    for slot in ("head", "hair", "headwear"):
        cfg = raw_cc0.get(slot)
        if cfg is None and slot == "headwear":
            continue
        if (
            not isinstance(cfg, Mapping)
            or _require_str(cfg.get("license_spdx"), f"{slot}.license_spdx")
            != "CC0-1.0"
        ):
            raise MeshCatAppearanceContractError(f"{slot} must be CC0-1.0 mapping")
        rel = _validate_cc0_relpath(cfg.get("mesh_relpath"), slot)
        origin = _validate_cc0_origin(cfg.get("origin_m"), slot)
        s_sha = _validate_hex64(cfg.get("sha256"), f"{slot}.sha256")
        token = _CC0_TOKENS[slot]
        if token not in palette:
            raise MeshCatAppearanceContractError(f"{slot} needs colors_srgb[{token!r}]")
        c_hex = srgb_to_meshcat_hex(palette[token])
        cc0_slots[slot] = MeshCatCC0Slot(slot, rel, "CC0-1.0", origin, c_hex, s_sha)

    return MeshCatSceneDescriptor(
        viewer, cid, nq, sha, MappingProxyType(segments), MappingProxyType(cc0_slots)
    )


def _validated_atol(atol: Any) -> float:
    if isinstance(atol, bool) or not isinstance(
        atol, (int, float, np.integer, np.floating)
    ):
        raise MeshCatAppearanceContractError("atol must be a real non-bool number")
    try:
        value = float(atol)
    except OverflowError as exc:
        raise MeshCatAppearanceContractError(
            f"atol must be finite and within [0, {_PARITY_ATOL_MAX}]"
        ) from exc
    if not math.isfinite(value) or value < 0.0 or value > _PARITY_ATOL_MAX:
        raise MeshCatAppearanceContractError(
            f"atol must be finite and within [0, {_PARITY_ATOL_MAX}]"
        )
    return value


def _validate_built_segment(viewer: str, name: str, seg: Any) -> None:
    if not isinstance(seg, MeshCatSegmentVisual):
        raise MeshCatAppearanceContractError(f"{viewer}: segment {name!r} invalid")
    seg_name = _require_str(seg.segment_name, f"{viewer}.{name}.segment_name")
    token = _require_str(seg.material_token, f"{viewer}.{name}.material_token")
    if seg_name != name or token != _SEG_TOKENS[name]:
        raise MeshCatAppearanceContractError(f"{viewer}: segment {name!r} invalid")
    if seg.collision_enabled is not False:
        raise MeshCatAppearanceContractError(f"Segment {name!r} collision enabled")
    try:
        axes = _vec3(seg.semi_axes_m, f"{name}.semi_axes_m", pos=True)
        _validate_segment_axes(name, axes)
        _so3(seg.rot_matrix, f"{name}.rot_matrix", allow_none=False)
    except TypeError as exc:
        raise MeshCatAppearanceContractError(str(exc)) from exc
    c_hex = _validate_color_hex(seg.color_hex, f"{name}.color_hex")
    _validate_linear_rgb_matches_hex(seg.linear_rgb, c_hex, name)


def _validate_built_cc0_slot(viewer: str, name: str, slot: Any) -> None:
    if not isinstance(slot, MeshCatCC0Slot):
        raise MeshCatAppearanceContractError(f"{viewer}: cc0 slot {name!r} invalid")
    s_name = _require_str(slot.slot_name, f"{viewer}.{name}.slot_name")
    spdx = _require_str(slot.license_spdx, f"{viewer}.{name}.license_spdx")
    if s_name != name or spdx != "CC0-1.0":
        raise MeshCatAppearanceContractError(f"{viewer}: cc0 slot {name!r} invalid")
    if slot.collision_enabled is not False:
        raise MeshCatAppearanceContractError(f"CC0 {name!r} collision enabled")
    _validate_cc0_relpath(slot.mesh_relpath, name)
    try:
        _validate_cc0_origin(slot.origin_m, name)
    except TypeError as exc:
        raise MeshCatAppearanceContractError(str(exc)) from exc
    _validate_color_hex(slot.color_hex, f"{name}.color_hex")
    _validate_hex64(slot.sha256, f"{name}.sha256")


def _require_built_invariants(desc: MeshCatSceneDescriptor) -> None:
    """Re-check the builder's invariants: a descriptor may be constructed by hand."""
    cid = desc.capture_id
    if not isinstance(cid, str) or cid not in _CAPTURES:
        raise MeshCatAppearanceContractError(f"{desc.viewer}: invalid capture_id")
    if desc.appearance_only is not True or type(desc.nq) is not int or desc.nq != 52:
        raise MeshCatAppearanceContractError(
            f"{desc.viewer}: appearance_only=True and nq=52 required"
        )
    _validate_hex64(desc.inertial_sha256, f"{desc.viewer}: inertial_sha256")
    segs, slots = desc.segments, desc.cc0_slots
    if not isinstance(segs, Mapping) or set(segs) != set(_SEG_TOKENS):
        raise MeshCatAppearanceContractError(
            f"{desc.viewer}: segments must be exactly {sorted(_SEG_TOKENS)}"
        )
    if not isinstance(slots, Mapping) or not (
        {"head", "hair"} <= set(slots) <= set(_CC0_TOKENS)
    ):
        raise MeshCatAppearanceContractError(
            f"{desc.viewer}: cc0_slots need head and hair (headwear optional)"
        )
    for name, seg in segs.items():
        _validate_built_segment(desc.viewer, name, seg)
    for name, slot in slots.items():
        _validate_built_cc0_slot(desc.viewer, name, slot)
    _require_token_color_binding(desc.viewer, segs, slots)


def _require_token_color_binding(
    viewer: str, segs: Mapping[str, Any], slots: Mapping[str, Any]
) -> None:
    """AC-03: every segment and CC0 slot sharing a material token shares a colour."""
    bound: dict[str, int] = {}
    pairs = [(_SEG_TOKENS[n], s.color_hex) for n, s in segs.items()]
    pairs += [(_CC0_TOKENS[n], s.color_hex) for n, s in slots.items()]
    for token, c_hex in pairs:
        if bound.setdefault(token, c_hex) != c_hex:
            raise MeshCatAppearanceContractError(
                f"{viewer}: token {token!r} bound to more than one color_hex"
            )


def verify_drake_pinocchio_parity(
    drake_desc: MeshCatSceneDescriptor,
    pin_desc: MeshCatSceneDescriptor,
    *,
    atol: float = 1e-12,
) -> None:
    """Verify cross-viewer parity between Drake and Pinocchio MeshCat descriptors."""
    if not isinstance(drake_desc, MeshCatSceneDescriptor) or not isinstance(
        pin_desc, MeshCatSceneDescriptor
    ):
        raise TypeError("drake_desc and pin_desc must be MeshCatSceneDescriptor")
    atol = _validated_atol(atol)
    if (
        _require_str(drake_desc.viewer, "drake_desc.viewer") != "drake_meshcat"
        or _require_str(pin_desc.viewer, "pin_desc.viewer") != "pinocchio_meshcat"
    ):
        raise MeshCatAppearanceContractError("Expected drake and pinocchio viewers")
    _require_built_invariants(drake_desc)
    _require_built_invariants(pin_desc)
    for attr in ("capture_id", "nq", "inertial_sha256", "appearance_only"):
        if getattr(drake_desc, attr) != getattr(pin_desc, attr):
            raise MeshCatAppearanceContractError(f"Metadata {attr} mismatch")
    for attr in ("segments", "cc0_slots"):
        if set(getattr(drake_desc, attr)) != set(getattr(pin_desc, attr)):
            raise MeshCatAppearanceContractError(f"{attr} key mismatch")
    for k, d in drake_desc.segments.items():
        p = pin_desc.segments[k]
        if d.collision_enabled is not False or p.collision_enabled is not False:
            raise MeshCatAppearanceContractError(f"Segment {k!r} collision enabled")
        for attr in ("material_token", "color_hex"):
            if getattr(d, attr) != getattr(p, attr):
                raise MeshCatAppearanceContractError(f"Segment {k!r} {attr} mismatch")
        for attr in ("semi_axes_m", "rot_matrix", "linear_rgb"):
            if not np.allclose(getattr(d, attr), getattr(p, attr), atol=atol, rtol=0.0):
                raise MeshCatAppearanceContractError(f"Segment {k!r} {attr} mismatch")
    for k, ds in drake_desc.cc0_slots.items():
        ps = pin_desc.cc0_slots[k]
        for attr in ("mesh_relpath", "license_spdx", "color_hex", "sha256"):
            if getattr(ds, attr) != getattr(ps, attr):
                raise MeshCatAppearanceContractError(f"CC0 {k!r} {attr} mismatch")
        if not np.allclose(ds.origin_m, ps.origin_m, atol=atol, rtol=0.0):
            raise MeshCatAppearanceContractError(f"CC0 {k!r} origin_m mismatch")


def audit_viewer_no_local_constants(py_source: str) -> None:
    """Reject inline hex color literals or 3-/4-tuple RGB(A)/radius constants."""
    if not isinstance(py_source, str):
        raise TypeError("py_source must be a string")
    try:
        tree = ast.parse(py_source)
    except (SyntaxError, ValueError) as exc:
        raise MeshCatAppearanceContractError("py_source is not valid Python") from exc

    def _is_number_constant(elt: ast.expr) -> bool:
        if isinstance(elt, ast.UnaryOp) and isinstance(
            elt.op, (ast.UAdd, ast.USub, ast.Invert)
        ):
            return _is_number_constant(elt.operand)
        return isinstance(elt, ast.Constant) and type(elt.value) in (bool, int, float)

    def _joined_constant_text(expr: ast.expr) -> str | None:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes)):
            return (
                expr.value.decode("ascii", errors="ignore")
                if isinstance(expr.value, bytes)
                else expr.value
            )
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            left = _joined_constant_text(expr.left)
            right = _joined_constant_text(expr.right)
            if left is not None and right is not None:
                return left + right
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) and _HEX_STR.match(
                node.value.replace("_", "")
            ):
                raise MeshCatAppearanceContractError(f"Hex forbidden: {node.value!r}")
            if isinstance(node.value, bytes) and _HEX_STR.match(
                node.value.decode("ascii", errors="ignore").replace("_", "")
            ):
                raise MeshCatAppearanceContractError(f"Hex forbidden: {node.value!r}")
            if isinstance(node.value, int) and not isinstance(node.value, bool):
                seg = ast.get_source_segment(py_source, node)
                if seg and _HEX_INT.fullmatch(seg.strip().replace("_", "")):
                    raise MeshCatAppearanceContractError(f"0xRRGGBB forbidden: {seg}")
        elif isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) in (3, 4):
            if all(_is_number_constant(e) for e in node.elts):
                raise MeshCatAppearanceContractError(
                    "Hard-coded 3-tuple/4-tuple forbidden"
                )
        elif isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            for value in node.values:
                expr = value.value if isinstance(value, ast.FormattedValue) else value
                if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
                    parts.append(expr.value.replace("_", ""))
            if any(
                re.fullmatch(r"#?[0-9a-fA-F]{6}", part) for part in parts
            ) or _HEX_STR.match("".join(parts)):
                raise MeshCatAppearanceContractError("Hex forbidden in f-string")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            joined = _joined_constant_text(node)
            if joined is not None and _HEX_STR.match(joined.replace("_", "")):
                raise MeshCatAppearanceContractError("Hex forbidden in concatenation")
        elif isinstance(node, ast.Call) and node.args:
            func_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            first_arg = node.args[0]
            hex_arg = (
                isinstance(first_arg, ast.Constant)
                and isinstance(first_arg.value, (str, bytes))
                and bool(
                    re.fullmatch(
                        r"[0-9a-fA-F]{6}([0-9a-fA-F]{2})?",
                        first_arg.value.decode("ascii", "ignore").replace("_", "")
                        if isinstance(first_arg.value, bytes)
                        else first_arg.value.replace("_", ""),
                    )
                )
            )
            if func_name == "fromhex" and hex_arg:
                raise MeshCatAppearanceContractError("Hex forbidden in fromhex call")
            is_base16 = (
                len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and type(node.args[1].value) is int
                and node.args[1].value == 16
            ) or any(
                kw.arg == "base"
                and isinstance(kw.value, ast.Constant)
                and type(kw.value.value) is int
                and kw.value.value == 16
                for kw in node.keywords
            )
            if func_name == "int" and is_base16 and hex_arg:
                raise MeshCatAppearanceContractError("Hex forbidden in int(..., 16)")
