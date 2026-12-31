"""Geometry and face budgets through the mesh entry points (#18261)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.humanoid_character_builder.mesh import (
    MeshInertiaCalculator,
    MeshProcessor,
)
from src.shared.python.humanoid_character_builder.mesh.collision_generator import (
    CollisionGeometryGenerator,
)

trimesh = pytest.importorskip("trimesh")
pytestmark = pytest.mark.unit


@pytest.fixture
def placed(tmp_path: Path) -> Path:
    scene = trimesh.Scene()
    scene.add_geometry(
        trimesh.creation.box(extents=[2, 4, 6]),
        geom_name="box",
        transform=trimesh.transformations.translation_matrix([4, -2, 7]),
    )
    scene.graph.update(
        frame_to="instance",
        geometry="box",
        matrix=trimesh.transformations.translation_matrix([8, -2, 7]),
    )
    path = tmp_path / "placed.glb"
    scene.export(path)
    return path


def test_glb_loader_bakes_every_instance(placed: Path) -> None:
    mesh = MeshProcessor().load_mesh(placed)
    np.testing.assert_allclose(mesh.bounds, [[3, -4, 4], [9, 0, 10]])
    np.testing.assert_allclose(mesh.center_mass, [6, -2, 7])
    assert mesh.volume == pytest.approx(96)


def test_glb_inertia_and_collision_share_world_coordinates(placed: Path) -> None:
    pytest.importorskip("rtree")
    inertia = MeshInertiaCalculator().compute_from_mesh(placed, mass=3.0)
    np.testing.assert_allclose(inertia.center_of_mass, [6, -2, 7])
    result = CollisionGeometryGenerator().generate(
        placed, method="decimation", max_triangles=24
    )
    assert result.success and result.final_triangles == 24
    np.testing.assert_allclose(result.components[0].center_mass, [6, -2, 7])


def test_visual_face_count_is_not_a_percentage() -> None:
    pytest.importorskip("fast_simplification")
    sphere = trimesh.creation.icosphere(subdivisions=2)
    control = sphere.copy().simplify_quadric_decimation(face_count=20)
    assert len(control.faces) == 20
    assert len(MeshProcessor().simplify_mesh(sphere, target_faces=20).faces) == 20


def test_collision_respects_the_same_face_count() -> None:
    pytest.importorskip("fast_simplification")
    pytest.importorskip("rtree")
    sphere = trimesh.creation.icosphere(subdivisions=2)
    result = CollisionGeometryGenerator().generate(
        sphere, method="decimation", max_triangles=20
    )
    assert result.success and not result.errors
    assert result.final_triangles == len(result.components[0].faces) == 20


@pytest.mark.parametrize("count", [None, 0, 21])
def test_unmet_budget_is_never_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int | None
) -> None:
    sphere = trimesh.creation.icosphere(subdivisions=2)

    def backend(*, face_count: int) -> Any:
        assert face_count == 20
        if count is None:
            raise ImportError("optional backend unavailable")
        return trimesh.Trimesh(vertices=sphere.vertices, faces=sphere.faces[:count])

    monkeypatch.setattr(sphere, "simplify_quadric_decimation", backend)
    path = tmp_path / "oversized.stl"
    with pytest.raises(ValueError, match="faces"):
        MeshProcessor().simplify_mesh(sphere, target_faces=20, output_path=path)
    assert not path.exists()
    result = CollisionGeometryGenerator().generate(
        sphere, method="decimation", max_triangles=20
    )
    assert not result.success and result.errors and not result.components


@pytest.mark.parametrize("bad", [False, True, 0, -1, 1.5, np.inf, np.nan])
def test_invalid_face_budgets_are_not_presets(bad: Any) -> None:
    box = trimesh.creation.box()
    with pytest.raises(ValueError, match="positive integer"):
        MeshProcessor().simplify_mesh(box, target_faces=bad)
    result = CollisionGeometryGenerator().generate(
        box, method="decimation", max_triangles=bad
    )
    assert not result.success and result.errors


def test_cube_keeps_all_corners_and_volume() -> None:
    pytest.importorskip("rtree")
    cube = trimesh.creation.box()
    result = CollisionGeometryGenerator().generate(cube, method="primitives")
    assert result.success
    fit = result.primitive_fits[0]
    assert fit.primitive_type == "box"
    assert fit.error_metric == pytest.approx(0)
    assert result.components[0].volume == pytest.approx(1)
    distances, _ = result.components[0].kdtree.query(cube.vertices)
    np.testing.assert_allclose(distances, 0, atol=1e-12)
