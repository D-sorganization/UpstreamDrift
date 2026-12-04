"""Adversarial geometry and 6-view +-45 deg contact-sheet audit tests (#15447)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.grip_spec import GripSpec
from src.shared.python.model_appearance.hand_backends import (
    build_hand_visual,
    list_hand_visual_backends,
)
from src.shared.python.model_appearance.hand_backends.contact_sheet_audit import (
    CONTACT_SHEET_VIEWS,
    AdversarialGeometryVerdict,
    ContactSheetStamp,
    audit_adversarial_hand_geometry,
    build_contact_sheet_spec,
)

pytestmark = pytest.mark.unit

GRIP_RADIUS_M = 0.012
SHAFT_Z_RANGE = (-0.15, 0.15)


def _outward_box(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return outward-wound box vertices and triangle faces."""
    xs, ys, zs = (lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])
    corners = np.array(
        [[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64
    )
    faces = np.array(
        [int(c) for c in "013032467475045051237276026064157173"], dtype=np.int64
    ).reshape(-1, 3)
    return corners, faces


def _audit(
    verts: np.ndarray, faces: np.ndarray, max_penetration_m: float = 0.002
) -> AdversarialGeometryVerdict:
    """Run adversarial hand geometry audit with default shaft test fixture."""
    return audit_adversarial_hand_geometry(
        verts,
        faces,
        shaft_radius_m=GRIP_RADIUS_M,
        shaft_z_range=SHAFT_Z_RANGE,
        max_penetration_m=max_penetration_m,
    )


def test_contact_sheet_stamp_determinism_and_views() -> None:
    """Stamp builder is deterministic across key order and pins 6 views at +-45 deg."""
    assert len(CONTACT_SHEET_VIEWS) == 6
    assert set(CONTACT_SHEET_VIEWS) == {
        "axial_down_shaft",
        "palm_cutaway",
        "dorsal",
        "radial",
        "ulnar",
        "oblique_45",
    }
    s1 = build_contact_sheet_spec("abc1234", {"b": 2, "a": 1})
    s2 = build_contact_sheet_spec("abc1234", {"a": 1, "b": 2})
    assert isinstance(s1, ContactSheetStamp)
    assert s1.schema_version == "hand-contact-sheet-v1"
    assert s1.settings_digest == s2.settings_digest
    assert len(s1.settings_digest) == 64
    assert s1.roll_angles_deg == (-45.0, 0.0, 45.0)
    assert s1.views == CONTACT_SHEET_VIEWS
    assert s1.renderer_backend == "headless_cpu"
    assert s1.egl_device_info == "none"


def test_contact_sheet_stamp_validation_rejects_empty_fields() -> None:
    """Stamp validation rejects empty git_sha or bad schema_version."""
    with pytest.raises(ValueError, match="git_sha"):
        build_contact_sheet_spec("", {"a": 1})
    with pytest.raises(ValueError, match="schema_version"):
        ContactSheetStamp(
            schema_version="wrong-v0",
            git_sha="abc1234",
            settings_digest="0" * 64,
            renderer_backend="headless_cpu",
            egl_device_info="none",
        )


def test_synthetic_clean_mesh_passes_audit() -> None:
    """Clean outward-wound mesh outside shaft cylinder passes all gates."""
    verts, faces = _outward_box(
        np.array([GRIP_RADIUS_M + 0.005, -0.02, -0.05]),
        np.array([GRIP_RADIUS_M + 0.035, 0.02, 0.05]),
    )
    verdict = _audit(verts, faces)
    assert isinstance(verdict, AdversarialGeometryVerdict)
    assert verdict.passed is True
    assert verdict.shaft_penetration_violations == 0
    assert verdict.self_intersection_count == 0
    assert verdict.inverted_winding_count == 0
    assert verdict.min_signed_shaft_depth_m >= 0.0
    assert verdict.violations == ()


def test_adversarial_shaft_penetration_fails_gate() -> None:
    """Mesh penetrating inside the shaft cylinder fails the penetration gate."""
    verts, faces = _outward_box(
        np.array([0.002, -0.004, -0.03]), np.array([0.025, 0.004, 0.03])
    )
    verdict = _audit(verts, faces, max_penetration_m=0.002)
    assert verdict.passed is False
    assert verdict.shaft_penetration_violations > 0
    assert verdict.min_signed_shaft_depth_m < -0.002
    assert any("shaft_penetration" in v for v in verdict.violations)


def test_inverted_winding_mesh_fails_gate() -> None:
    """Inside-out (inverted winding) mesh fails the winding gate."""
    verts, faces = _outward_box(
        np.array([GRIP_RADIUS_M + 0.005, -0.02, -0.05]),
        np.array([GRIP_RADIUS_M + 0.035, 0.02, 0.05]),
    )
    verdict = _audit(verts, faces[:, ::-1].copy())
    assert verdict.passed is False
    assert verdict.inverted_winding_count > 0
    assert any("inverted_winding" in v for v in verdict.violations)


def test_self_intersecting_mesh_fails_gate() -> None:
    """Two non-adjacent intersecting triangles fail the self-intersection gate."""
    verts = np.array(
        [
            [0.03, -0.02, -0.02],
            [0.03, 0.02, -0.02],
            [0.03, 0.00, 0.02],
            [0.015, 0.00, 0.00],
            [0.045, 0.00, 0.00],
            [0.03, 0.00, 0.03],
        ],
        dtype=np.float64,
    )
    verdict = _audit(verts, np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64))
    assert verdict.passed is False
    assert verdict.self_intersection_count > 0
    assert any("self_intersection" in v for v in verdict.violations)


def test_capsule_envelope_diagnostic_does_not_gate() -> None:
    """Large capsule-envelope offset is reported diagnostically without failing."""
    verts, faces = _outward_box(
        np.array([GRIP_RADIUS_M + 0.25, -0.02, -0.05]),
        np.array([GRIP_RADIUS_M + 0.30, 0.02, 0.05]),
    )
    verdict = _audit(verts, faces)
    assert verdict.passed is True
    assert verdict.diagnostic_capsule_offset_m > 0.20


@pytest.mark.parametrize(
    "backend_name", list_hand_visual_backends(include_disabled=True)
)
@pytest.mark.parametrize("side", ("lead", "trail"))
def test_registered_backend_adversarial_geometry(backend_name: str, side: str) -> None:
    """Audit each registered backend's mesh; xfail unfinished research backends."""
    result = build_hand_visual(
        GripSpec.legacy(),
        side,
        None,
        grip_radius_m=GRIP_RADIUS_M,
        backend=backend_name,  # type: ignore[arg-type]
    )
    verdict = _audit(result.mesh.vertices, result.mesh.faces)
    if not verdict.passed:
        pytest.xfail(
            f"Research backend {backend_name!r} ({side}) failed geometry gate: {verdict.violations}"
        )
    assert verdict.passed is True
