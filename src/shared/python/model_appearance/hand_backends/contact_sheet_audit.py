"""Adversarial hand geometry audit and 6-view +-45 deg contact-sheet stamp (#15447).

Provides deterministic provenance stamps for 6-view contact-sheet renders at
``(-45.0, 0.0, 45.0)`` degree shaft roll angles, plus pure-NumPy adversarial
geometry gating for shaft penetration, triangle winding, and self-overlap.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.mesh_penetration import (
    count_self_intersections,
)

CONTACT_SHEET_SCHEMA_VERSION = "hand-contact-sheet-v1"
DEFAULT_ROLL_ANGLES_DEG: tuple[float, ...] = (-45.0, 0.0, 45.0)
CONTACT_SHEET_VIEWS: tuple[str, ...] = (
    "axial_down_shaft",
    "palm_cutaway",
    "dorsal",
    "radial",
    "ulnar",
    "oblique_45",
)
_EPS = 1e-12


@dataclass(frozen=True)
class ContactSheetStamp:
    """Provenance stamp for a 6-view +-45 deg hand contact-sheet render."""

    git_sha: str
    settings_digest: str
    renderer_backend: str = "headless_cpu"
    egl_device_info: str = "none"
    schema_version: str = CONTACT_SHEET_SCHEMA_VERSION
    roll_angles_deg: tuple[float, ...] = field(
        default_factory=lambda: DEFAULT_ROLL_ANGLES_DEG
    )
    views: tuple[str, ...] = field(default_factory=lambda: CONTACT_SHEET_VIEWS)

    def __post_init__(self) -> None:
        """Validate stamp invariants."""
        if self.schema_version != CONTACT_SHEET_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {CONTACT_SHEET_SCHEMA_VERSION!r}")
        if not self.git_sha.strip():
            raise ValueError("git_sha must be a non-empty string")
        if len(self.settings_digest) != 64:
            raise ValueError(
                "settings_digest must be a 64-character SHA-256 hex digest"
            )
        if not self.renderer_backend.strip() or not self.egl_device_info.strip():
            raise ValueError("renderer_backend and egl_device_info must be non-empty")
        if not self.roll_angles_deg or not all(
            math.isfinite(a) for a in self.roll_angles_deg
        ):
            raise ValueError("roll_angles_deg must contain finite angles")
        if len(self.views) != len(CONTACT_SHEET_VIEWS) or set(self.views) != set(
            CONTACT_SHEET_VIEWS
        ):
            raise ValueError("views must match the 6 canonical CONTACT_SHEET_VIEWS")


@dataclass(frozen=True)
class AdversarialGeometryVerdict:
    """Result of adversarial geometry gating on a hand visual mesh."""

    passed: bool
    min_signed_shaft_depth_m: float
    shaft_penetration_violations: int
    self_intersection_count: int
    inverted_winding_count: int
    diagnostic_capsule_offset_m: float
    violations: tuple[str, ...] = field(default_factory=tuple)


def build_contact_sheet_spec(
    git_sha: str,
    settings_dict: Mapping[str, Any],
    *,
    renderer_backend: str = "headless_cpu",
    egl_device_info: str = "none",
) -> ContactSheetStamp:
    """Build a deterministic ContactSheetStamp from settings and environment metadata."""
    canonical = json.dumps(
        dict(settings_dict),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return ContactSheetStamp(
        git_sha=git_sha,
        settings_digest=digest,
        renderer_backend=renderer_backend,
        egl_device_info=egl_device_info,
    )


def _validate_mesh_inputs(
    vertices: Any,
    faces: Any,
) -> tuple[NDArray[np.float64], NDArray[np.int64], bool]:
    """Validate mesh array shapes, index bounds, and finiteness."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 3:
        raise ValueError("vertices must have shape (N, 3) with N >= 3")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) < 1:
        raise ValueError("faces must have shape (M, 3) with M >= 1")
    if not np.issubdtype(tris.dtype, np.integer):
        raise ValueError("faces must have an integer dtype")
    tris_i64 = tris.astype(np.int64, copy=False)
    if int(tris_i64.min()) < 0 or int(tris_i64.max()) >= len(verts):
        raise ValueError("face vertex indices out of bounds")
    is_finite = bool(np.all(np.isfinite(verts)))
    return verts, tris_i64, is_finite


def _check_shaft_penetration(
    verts: NDArray[np.float64],
    *,
    shaft_radius_m: float,
    shaft_z_range: tuple[float, float],
    max_penetration_m: float,
) -> tuple[float, int, float]:
    """Compute signed radial depth against the shaft cylinder and capsule diagnostic."""
    z_lo, z_hi = shaft_z_range
    in_z = (verts[:, 2] >= z_lo) & (verts[:, 2] <= z_hi)
    sample = verts[in_z] if np.any(in_z) else verts
    radii = np.hypot(sample[:, 0], sample[:, 1])
    signed_depth = radii - shaft_radius_m
    min_depth = float(np.min(signed_depth))
    violations = int(np.sum(signed_depth < -max_penetration_m))
    capsule_offset = float(np.mean(np.abs(signed_depth)))
    return min_depth, violations, capsule_offset


def _count_inverted_winding(
    verts: NDArray[np.float64],
    faces: NDArray[np.int64],
) -> int:
    """Count shared half-edge orientation conflicts and negative-volume faces."""
    directed_edges: dict[tuple[int, int], int] = {}
    conflicts = 0
    for a, b, c in faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge = (u, v)
            directed_edges[edge] = directed_edges.get(edge, 0) + 1
            if directed_edges[edge] > 1:
                conflicts += 1
    tri = verts[faces]
    signed_vol = float(
        np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
    )
    if signed_vol < -_EPS:
        conflicts += len(faces)
    return conflicts


def audit_adversarial_hand_geometry(
    vertices: Any,
    faces: Any,
    *,
    shaft_radius_m: float,
    shaft_z_range: tuple[float, float],
    max_penetration_m: float = 0.002,
) -> AdversarialGeometryVerdict:
    """Audit hand mesh geometry for shaft penetration, winding, and self-overlap."""
    if not (math.isfinite(shaft_radius_m) and shaft_radius_m > 0.0):
        raise ValueError("shaft_radius_m must be positive and finite")
    if len(shaft_z_range) != 2 or shaft_z_range[0] >= shaft_z_range[1]:
        raise ValueError("shaft_z_range must be (z_min, z_max) with z_min < z_max")
    if not (math.isfinite(max_penetration_m) and max_penetration_m >= 0.0):
        raise ValueError("max_penetration_m must be non-negative and finite")

    verts, tris, is_finite = _validate_mesh_inputs(vertices, faces)
    if not is_finite:
        nan = float("nan")
        return AdversarialGeometryVerdict(
            False, nan, 0, 0, 0, nan, ("non_finite_geometry",)
        )

    min_depth, pen_count, capsule_offset = _check_shaft_penetration(
        verts,
        shaft_radius_m=shaft_radius_m,
        shaft_z_range=shaft_z_range,
        max_penetration_m=max_penetration_m,
    )
    winding_count = _count_inverted_winding(verts, tris)
    self_x_count = count_self_intersections(verts, tris)

    violations = tuple(
        v
        for v in (
            f"shaft_penetration:{pen_count}" if pen_count > 0 else "",
            f"inverted_winding:{winding_count}" if winding_count > 0 else "",
            f"self_intersection:{self_x_count}" if self_x_count > 0 else "",
        )
        if v
    )
    return AdversarialGeometryVerdict(
        not violations,
        min_depth,
        pen_count,
        self_x_count,
        winding_count,
        capsule_offset,
        violations,
    )


__all__ = [
    "CONTACT_SHEET_SCHEMA_VERSION",
    "CONTACT_SHEET_VIEWS",
    "DEFAULT_ROLL_ANGLES_DEG",
    "AdversarialGeometryVerdict",
    "ContactSheetStamp",
    "audit_adversarial_hand_geometry",
    "build_contact_sheet_spec",
]
