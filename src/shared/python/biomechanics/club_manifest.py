"""Clubhead unit/axis manifest normalization with canonical driver hold guard (Wave 1C, #16539).

Normalizes clubhead staging and canonical read-only manifests into canonical SI
metres and right-handed Z-up (``z_up_rh``) coordinates with explicit provenance
and real binary STL bounding-box verification. Never infers missing units
heuristically and never modifies ``assets/club_heads/driver-head-460cc.xml``.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import defusedxml.ElementTree as ET
import numpy as np
from numpy.typing import NDArray

from src.shared.python.showcase.mjcf_guard import (
    CANONICAL_DRIVER_HEAD_RELPATH,
    assert_canonical_driver_head_untouched,
)

Array = NDArray[np.float64]

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[4]
PROVENANCE_RELPATH: Final[str] = "assets/club_heads/provenance.json"

UNIT_TO_METERS: Final[dict[str, float]] = {
    "m": 1.0,
    "cm": 1e-2,
    "mm": 1e-3,
    "in": 0.0254,
}
REQUIRED_RAW_FIELDS: Final[tuple[str, ...]] = (
    "length_unit",
    "frame_id",
    "up_axis",
    "target_axis",
    "scale_to_meters",
    "axis_transform_R",
)
ALLOWED_TARGET_AXES: Final[frozenset[str]] = frozenset({"+X", "+Y"})
SUPPORTED_CLUB_IDS: Final[tuple[str, ...]] = (
    "7iron_staging",
    "3wood_staging",
    "driver_460cc_readonly",
)
ORTHO_TOL: Final[float] = 1e-12
SCALE_MATCH_REL_TOL: Final[float] = 1e-9
BBOX_EXTENT_MIN_M: Final[float] = 0.050
BBOX_EXTENT_MAX_M: Final[float] = 0.160

# Rx(+90 deg): maps (x=target, y=up, z=toe) -> (+X=target, +Y=-toe/heel, +Z=up), det=+1.
_Y_UP_TOE_Z_TO_Z_UP_RH: Final[tuple[tuple[float, float, float], ...]] = (
    (1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
)
_IDENTITY_3X3: Final[tuple[tuple[float, float, float], ...]] = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)
_STL_RECORD = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def _require_positive_float(value: Any, label: str) -> float:
    """Validate a finite positive float64 scalar; reject bools."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise ValueError(
            f"{label}: expected numeric float64, got {type(value).__name__}"
        )
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{label}: must be finite and > 0, got {scalar!r}")
    return scalar


def _validate_rotation_matrix(raw_matrix: Any, label: str) -> Array:
    """Validate a 3x3 finite float64 proper rotation matrix in SO(3)."""
    arr = np.asarray(raw_matrix)
    if arr.dtype == np.bool_:
        raise ValueError(f"{label}: boolean rotation matrix forbidden")
    try:
        rot = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: rotation matrix must be numeric") from exc
    if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
        raise ValueError(
            f"{label}: expected finite (3, 3) matrix, got shape {rot.shape}"
        )
    ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
    if ortho_err > ORTHO_TOL:
        raise ValueError(
            f"{label}: non-orthonormal matrix (max |R^T R - I| = {ortho_err:.3e})"
        )
    det_val = float(np.linalg.det(rot))
    if abs(det_val - 1.0) > ORTHO_TOL:
        raise ValueError(
            f"{label}: improper rotation det(R) = {det_val:.12f} (expected +1.0)"
        )
    return rot


def _axis_vector(axis_label: str, field_name: str) -> Array:
    """Map a signed cardinal axis string to a float64 unit vector."""
    table: dict[str, tuple[float, float, float]] = {
        "+X": (1.0, 0.0, 0.0),
        "-X": (-1.0, 0.0, 0.0),
        "+Y": (0.0, 1.0, 0.0),
        "-Y": (0.0, -1.0, 0.0),
        "+Z": (0.0, 0.0, 1.0),
        "-Z": (0.0, 0.0, -1.0),
    }
    if not isinstance(axis_label, str) or axis_label not in table:
        raise ValueError(f"{field_name}: unsupported axis label {axis_label!r}")
    return np.array(table[axis_label], dtype=np.float64)


def _vector_to_axis_label(vec: Array) -> str:
    """Convert an exact signed cardinal unit vector back to its label."""
    candidates: tuple[tuple[str, tuple[float, float, float]], ...] = (
        ("+X", (1.0, 0.0, 0.0)),
        ("-X", (-1.0, 0.0, 0.0)),
        ("+Y", (0.0, 1.0, 0.0)),
        ("-Y", (0.0, -1.0, 0.0)),
        ("+Z", (0.0, 0.0, 1.0)),
        ("-Z", (0.0, 0.0, -1.0)),
    )
    for label, ref in candidates:
        if float(np.max(np.abs(vec - np.array(ref, dtype=np.float64)))) <= ORTHO_TOL:
            return label
    raise ValueError(f"Transformed axis {vec.tolist()} is not a cardinal axis")


def _read_binary_stl_vertices(path: Path) -> Array:
    """Read binary STL triangle vertices as an ``(N, 3)`` float64 array."""
    if not path.is_file():
        raise FileNotFoundError(f"Clubhead STL asset missing: {path}")
    raw = path.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"Truncated binary STL header: {path}")
    count = int(struct.unpack("<I", raw[80:84])[0])
    expected_bytes = 84 + count * _STL_RECORD.itemsize
    if len(raw) != expected_bytes or count == 0:
        raise ValueError(
            f"{path}: invalid binary STL byte length {len(raw)} for {count} triangles"
        )
    tris = np.frombuffer(raw, dtype=_STL_RECORD, count=count, offset=84)["v"]
    verts = np.asarray(tris, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(verts)):
        raise ValueError(f"{path}: non-finite vertex coordinates in STL")
    return verts


def _require_manifest_fields(raw_manifest: Mapping[str, Any]) -> None:
    """Fail closed when a required raw manifest field is missing or null."""
    for field_name in REQUIRED_RAW_FIELDS:
        if field_name not in raw_manifest or raw_manifest[field_name] is None:
            raise ValueError(f"Missing required manifest field: {field_name}")


def _validate_source_unit_scale(raw_manifest: Mapping[str, Any]) -> tuple[str, float]:
    """Validate ``length_unit`` and its consistency with ``scale_to_meters``."""
    source_unit = raw_manifest["length_unit"]
    if not isinstance(source_unit, str) or source_unit not in UNIT_TO_METERS:
        raise ValueError(
            f"length_unit must be one of {sorted(UNIT_TO_METERS)}, got {source_unit!r}"
        )

    scale_to_m = _require_positive_float(
        raw_manifest["scale_to_meters"], "scale_to_meters"
    )
    expected_scale = UNIT_TO_METERS[source_unit]
    if not math.isclose(scale_to_m, expected_scale, rel_tol=SCALE_MATCH_REL_TOL):
        raise ValueError(
            f"scale_to_meters ({scale_to_m}) inconsistent with length_unit "
            f"{source_unit!r} (expected {expected_scale})"
        )
    return source_unit, scale_to_m


def _validate_source_frame_id(raw_manifest: Mapping[str, Any]) -> str:
    """Return the trimmed, non-empty source frame identifier."""
    source_frame_id = str(raw_manifest["frame_id"]).strip()
    if not source_frame_id:
        raise ValueError("frame_id must be a non-empty string")
    return source_frame_id


def _normalized_axis_transform(raw_manifest: Mapping[str, Any]) -> tuple[Array, str]:
    """Validate that ``axis_transform_R`` maps up_axis to +Z and target to an allowed axis."""
    rot = _validate_rotation_matrix(
        raw_manifest["axis_transform_R"], "axis_transform_R"
    )
    up_src = _axis_vector(raw_manifest["up_axis"], "up_axis")
    target_src = _axis_vector(raw_manifest["target_axis"], "target_axis")
    if abs(float(np.dot(up_src, target_src))) > ORTHO_TOL:
        raise ValueError("up_axis and target_axis must be orthogonal")

    norm_up = _vector_to_axis_label(rot @ up_src)
    norm_target = _vector_to_axis_label(rot @ target_src)
    if norm_up != "+Z":
        raise ValueError(f"axis_transform_R must map up_axis to '+Z', got {norm_up!r}")
    if norm_target not in ALLOWED_TARGET_AXES:
        raise ValueError(
            f"axis_transform_R must map target_axis to {sorted(ALLOWED_TARGET_AXES)}, "
            f"got {norm_target!r}"
        )
    return rot, norm_target


def _verified_mesh_fields(
    mesh_path: Path,
    *,
    expected_sha256: str | None,
    scale_to_m: float,
    rot: Array,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Verify clubhead mesh SHA-256 and SI bounding box; return normalized mesh fields."""
    fields: dict[str, Any] = {}
    if expected_sha256 is not None:
        actual_sha = hashlib.sha256(mesh_path.read_bytes()).hexdigest()
        if actual_sha != expected_sha256:
            raise ValueError(
                f"Clubhead mesh SHA-256 mismatch for {mesh_path}: "
                f"expected {expected_sha256}, got {actual_sha}"
            )
        provenance["mesh_sha256"] = actual_sha
    verts_src = _read_binary_stl_vertices(mesh_path)
    verts_norm = (verts_src * scale_to_m) @ rot.T
    bbox_extents = np.ptp(verts_norm, axis=0)
    bbox_max = float(np.max(bbox_extents))
    if not (BBOX_EXTENT_MIN_M <= bbox_max <= BBOX_EXTENT_MAX_M):
        raise ValueError(
            f"Normalized clubhead bbox max extent {bbox_max:.4f} m outside "
            f"physical bounds [{BBOX_EXTENT_MIN_M:.3f}, {BBOX_EXTENT_MAX_M:.3f}] m"
        )
    fields["normalized_bbox_extents_m"] = [float(v) for v in bbox_extents]
    fields["normalized_bbox_max_extent_m"] = bbox_max
    return fields


def normalize_clubhead_manifest(
    raw_manifest: Mapping[str, Any],
    *,
    mesh_path: Path | None = None,
    expected_sha256: str | None = None,
    provenance_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and normalize a raw clubhead manifest to SI metres and ``z_up_rh``.

    Preconditions:
      - All fields in :data:`REQUIRED_RAW_FIELDS` must be present explicitly.
      - ``length_unit`` must be in :data:`UNIT_TO_METERS` and agree with
        ``scale_to_meters``.
      - ``axis_transform_R`` must be a finite float64 proper rotation in SO(3)
        that maps ``up_axis`` to ``+Z`` and ``target_axis`` to ``+X`` or ``+Y``.
      - When ``mesh_path`` is supplied, the transformed SI bounding-box maximum
        extent must lie within ``[0.050, 0.160]`` m.

    Postcondition:
      - Returns a normalized manifest dictionary with ``length_unit == "m"``,
        ``frame_id == "z_up_rh"``, ``up_axis == "+Z"``, ``target_axis`` in
        ``{"+X", "+Y"}``, explicit ``provenance``, and SO(3) ``axis_transform_R``.
    """
    if not isinstance(raw_manifest, Mapping):
        raise ValueError("raw_manifest must be a mapping")
    _require_manifest_fields(raw_manifest)
    source_unit, scale_to_m = _validate_source_unit_scale(raw_manifest)
    source_frame_id = _validate_source_frame_id(raw_manifest)
    rot, norm_target = _normalized_axis_transform(raw_manifest)

    provenance: dict[str, Any] = {
        "source_unit": source_unit,
        "source_frame_id": source_frame_id,
        "source_up_axis": str(raw_manifest["up_axis"]),
        "source_target_axis": str(raw_manifest["target_axis"]),
        "scale_to_meters": scale_to_m,
    }
    if provenance_extra:
        provenance.update(dict(provenance_extra))

    normalized: dict[str, Any] = {
        "length_unit": "m",
        "frame_id": "z_up_rh",
        "up_axis": "+Z",
        "target_axis": norm_target,
        "scale_to_meters": 1.0,
        "axis_transform_R": rot.tolist(),
        "provenance": provenance,
    }

    if mesh_path is not None:
        normalized.update(
            _verified_mesh_fields(
                mesh_path,
                expected_sha256=expected_sha256,
                scale_to_m=scale_to_m,
                rot=rot,
                provenance=provenance,
            )
        )

    return normalized


def _parse_driver_xml_inertial_readonly(xml_path: Path) -> dict[str, Any]:
    """Read mass, CoM, and inertia from canonical driver XML without mutating it."""
    assert_canonical_driver_head_untouched(xml_path)
    root = ET.parse(xml_path).getroot()
    inertial = root.find("./worldbody/body/inertial")
    if inertial is None:
        raise ValueError(f"Canonical driver XML missing <inertial>: {xml_path}")
    mass = _require_positive_float(
        float(inertial.get("mass", "nan")), "driver_head_mass"
    )
    pos = np.fromstring(inertial.get("pos", ""), sep=" ", dtype=np.float64)
    full_i = np.fromstring(inertial.get("fullinertia", ""), sep=" ", dtype=np.float64)
    if pos.shape != (3,) or full_i.shape != (6,):
        raise ValueError(f"Malformed inertial block in {xml_path}")
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(full_i))):
        raise ValueError(f"Non-finite inertial values in {xml_path}")
    assert_canonical_driver_head_untouched(xml_path)
    return {
        "mass_kg": mass,
        "com_m": [float(v) for v in pos],
        "fullinertia_kg_m2": [float(v) for v in full_i],
    }


def _load_provenance_doc(root: Path) -> dict[str, Any]:
    path = root / PROVENANCE_RELPATH
    if not path.is_file():
        raise FileNotFoundError(f"Clubhead provenance manifest missing: {path}")
    doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return doc


def load_and_normalize_clubhead_manifest(
    club_id: str,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Load and normalize a repository clubhead asset manifest by ``club_id``.

    Supported ``club_id`` values:
      - ``"7iron_staging"``: ``assets/club_heads/7-iron.stl`` (mm, y-up -> m, z_up_rh)
      - ``"3wood_staging"``: ``assets/club_heads/3-wood.stl`` (mm, y-up -> m, z_up_rh)
      - ``"driver_460cc_readonly"``: read-only adapter over held
        ``assets/club_heads/driver-head-460cc.xml`` and its visual STL.
    """
    if not isinstance(club_id, str) or club_id not in SUPPORTED_CLUB_IDS:
        raise ValueError(
            f"Unsupported club_id {club_id!r}; expected one of {SUPPORTED_CLUB_IDS}"
        )

    root = REPO_ROOT if repo_root is None else Path(repo_root)
    provenance_doc = _load_provenance_doc(root)

    if club_id in ("7iron_staging", "3wood_staging"):
        library_key = "7-Iron" if club_id == "7iron_staging" else "3-Wood"
        head_entry = provenance_doc["heads"][library_key]
        source_unit = str(provenance_doc["units"])
        raw_manifest: dict[str, Any] = {
            "length_unit": source_unit,
            "frame_id": str(provenance_doc["head_frame"]),
            "up_axis": "+Y",
            "target_axis": "+X",
            "scale_to_meters": UNIT_TO_METERS[source_unit],
            "axis_transform_R": [list(row) for row in _Y_UP_TOE_Z_TO_Z_UP_RH],
        }
        mesh_relpath = str(head_entry["path"])
        manifest = normalize_clubhead_manifest(
            raw_manifest,
            mesh_path=root / mesh_relpath,
            expected_sha256=str(head_entry["sha256"]),
            provenance_extra={
                "club_id": club_id,
                "library_name": library_key,
                "asset_relpath": mesh_relpath,
                "read_only": False,
                "loft_deg": float(head_entry["loft_deg"]),
                "lie_deg": float(head_entry["lie_deg"]),
            },
        )
        manifest["club_id"] = club_id
        return manifest

    canonical_xml = root / CANONICAL_DRIVER_HEAD_RELPATH
    verified_xml_sha = assert_canonical_driver_head_untouched(canonical_xml)
    cad_entry = provenance_doc["cad_pipeline_assets"]["driver-head-460cc"]
    visual_entry = cad_entry["files"]["visual"]
    source_unit = str(cad_entry["units"])
    driver_raw: dict[str, Any] = {
        "length_unit": source_unit,
        "frame_id": "z_up_rh",
        "up_axis": "+Z",
        "target_axis": "+X",
        "scale_to_meters": UNIT_TO_METERS[source_unit],
        "axis_transform_R": [list(row) for row in _IDENTITY_3X3],
    }
    inertial_info = _parse_driver_xml_inertial_readonly(canonical_xml)
    manifest = normalize_clubhead_manifest(
        driver_raw,
        mesh_path=root / str(visual_entry["path"]),
        expected_sha256=str(visual_entry["sha256"]),
        provenance_extra={
            "club_id": club_id,
            "asset_relpath": CANONICAL_DRIVER_HEAD_RELPATH,
            "canonical_xml_sha256": verified_xml_sha,
            "read_only": True,
            "hold_guard": "HELD_DRIVER_HEAD",
            "head_frame_note": str(cad_entry["head_frame"]),
        },
    )
    manifest["club_id"] = club_id
    manifest["inertial"] = inertial_info
    assert_canonical_driver_head_untouched(canonical_xml)
    return manifest
