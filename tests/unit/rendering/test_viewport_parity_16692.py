"""Failing-first TDD & DbC camera frustum and mesh-normal parity tests (UpstreamDrift #16692)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.rendering.viewport_parity import (
    CameraFrustumSpec,
    RenderingParityError,
    sanitize_mesh_vertex_normals,
    verify_camera_frustum_parity,
)

pytestmark = pytest.mark.unit

_QUAD_VERTS = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]],
    dtype=np.float64,
)
_QUAD_FACES = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)


def _spec(**overrides: object) -> CameraFrustumSpec:
    fields: dict[str, object] = {
        "width_px": 1280,
        "height_px": 720,
        "fov_y_deg": 45.0,
        "near_plane": 0.1,
        "far_plane": 250.0,
    }
    fields.update(overrides)
    return CameraFrustumSpec(**fields)  # type: ignore[arg-type]


def test_camera_frustum_aspect_and_projection_parity() -> None:
    cam_h = _spec()
    cam_i = _spec()
    verify_camera_frustum_parity(cam_h, cam_i)

    cam_squashed = _spec(width_px=640)
    with pytest.raises(RenderingParityError):
        verify_camera_frustum_parity(cam_h, cam_squashed)

    with pytest.raises(RenderingParityError):
        _spec(fov_y_deg=0.0)


def test_camera_frustum_derived_contract_values() -> None:
    cam = _spec()
    assert cam.aspect == pytest.approx(1280.0 / 720.0)
    half = np.tan(np.radians(45.0) / 2.0)
    expected_fov_x = 2.0 * np.arctan(half * cam.aspect)
    assert cam.fov_x_rad == pytest.approx(expected_fov_x)
    assert cam.projection_matrix.shape == (4, 4)
    assert np.all(np.isfinite(cam.projection_matrix))


def test_camera_frustum_rejects_invalid_views() -> None:
    with pytest.raises(RenderingParityError):
        _spec(width_px=32)
    with pytest.raises(RenderingParityError):
        _spec(near_plane=-0.1)
    with pytest.raises(RenderingParityError):
        _spec(near_plane=250.0, far_plane=0.1)
    with pytest.raises(RenderingParityError):
        _spec(near_plane=1.0, far_plane=1.0e9)
    with pytest.raises(TypeError):
        _spec(width_px=True)
    with pytest.raises(TypeError):
        _spec(fov_y_deg=True)


def test_verify_camera_frustum_parity_rejects_foreign_types() -> None:
    with pytest.raises(TypeError):
        verify_camera_frustum_parity({"width_px": 1280}, _spec())  # type: ignore[arg-type]


def test_verify_camera_frustum_parity_scales_tolerance_with_value() -> None:
    far = _spec(far_plane=1000.0)
    verify_camera_frustum_parity(
        far, _spec(far_plane=1000.0 * (1.0 + 1.0e-7)), rel_tol=1.0e-6
    )
    near = _spec(near_plane=0.001)
    with pytest.raises(RenderingParityError):
        verify_camera_frustum_parity(
            near, _spec(near_plane=0.001 * (1.0 + 9.0e-4)), rel_tol=1.0e-6
        )


def test_camera_frustum_accepts_numpy_integers_and_checks_rel_tol() -> None:
    spec = CameraFrustumSpec(np.int64(640), np.int32(480), 45.0, 0.1, 250.0)
    assert isinstance(spec.width_px, int) and spec.width_px == 640
    verify_camera_frustum_parity(spec, _spec(width_px=640, height_px=480))
    with pytest.raises(TypeError):
        verify_camera_frustum_parity(spec, spec, rel_tol="1e-6")  # type: ignore[arg-type]
    for bad_tol in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            verify_camera_frustum_parity(spec, spec, rel_tol=bad_tol)


def test_contracts_delegate_to_canonical_geometry_helpers() -> None:
    from src.shared.python.rendering.geometry import (
        area_weighted_vertex_normals,
        perspective_projection,
    )

    spec = _spec()
    assert np.array_equal(
        spec.projection_matrix,
        perspective_projection(45.0, spec.aspect, 0.1, 250.0),
    )
    assert np.array_equal(
        sanitize_mesh_vertex_normals(_QUAD_VERTS, _QUAD_FACES),
        area_weighted_vertex_normals(
            _QUAD_VERTS, _QUAD_FACES, degenerate_fallback=(0.0, 0.0, 1.0)
        ),
    )


def test_mesh_vertex_normals_nan_free_and_degenerate_safe() -> None:
    # Includes a valid triangle and a zero-area degenerate triangle (vertex 3 collinear)
    normals = sanitize_mesh_vertex_normals(_QUAD_VERTS, _QUAD_FACES)
    assert normals.shape == (4, 3)
    assert np.all(np.isfinite(normals))
    norms = np.linalg.norm(normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert np.allclose(normals[3], [0.0, 0.0, 1.0], atol=1e-6)
    assert np.allclose(normals[2], [0.0, 0.0, 1.0], atol=1e-6)

    bad_verts = _QUAD_VERTS.copy()
    bad_verts[1, 0] = np.nan
    with pytest.raises(RenderingParityError):
        sanitize_mesh_vertex_normals(bad_verts, _QUAD_FACES)


def test_mesh_vertex_normals_rejects_invalid_topology() -> None:
    verts = np.zeros((3, 3), dtype=np.float64)
    with pytest.raises(RenderingParityError):
        sanitize_mesh_vertex_normals(verts, np.zeros((0, 3), dtype=np.int64))
    with pytest.raises(RenderingParityError):
        sanitize_mesh_vertex_normals(
            _QUAD_VERTS[:3].copy(), np.array([[0, 1, 3]], dtype=np.int64)
        )
    with pytest.raises(RenderingParityError):
        sanitize_mesh_vertex_normals(
            verts[:, :2], np.array([[0, 1, 2]], dtype=np.int64)
        )


def test_frustum_spec_validates_through_canonical_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DRY: FOV/plane preconditions live once, in ``geometry.perspective_projection``."""
    import src.shared.python.rendering.viewport_parity as parity

    calls: list[tuple[float, float, float, float]] = []

    def _spy(fov: float, aspect: float, near: float, far: float) -> np.ndarray:
        calls.append((fov, aspect, near, far))
        raise ValueError("canonical precondition rejected")

    monkeypatch.setattr(parity, "perspective_projection", _spy)
    with pytest.raises(RenderingParityError, match="canonical precondition"):
        _spec()
    assert calls == [(45.0, 1280.0 / 720.0, 0.1, 250.0)]


def test_vertex_normals_reuse_shared_row_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    """DRY: per-row norms come from ``core.vector_math.row_euclidean_norm``."""
    import src.shared.python.rendering.geometry as geometry

    seen: list[tuple[int, ...]] = []
    real = geometry.row_euclidean_norm

    def _spy(values: object) -> np.ndarray:
        seen.append(np.shape(values))
        return real(values)

    monkeypatch.setattr(geometry, "row_euclidean_norm", _spy)
    geometry.area_weighted_vertex_normals(_QUAD_VERTS, _QUAD_FACES)
    assert seen == [(4, 3)]
