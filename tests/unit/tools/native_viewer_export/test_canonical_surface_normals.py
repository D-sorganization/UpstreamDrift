"""Canonical surface shading preserves geometry, frames and club edges (#18346)."""

from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance.body_meshes import BodyMesh, ResolvedAppearance
from src.shared.python.model_appearance.club_assembly import ClubAssembly
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance import library
from src.shared.python.model_appearance.head import HeadPart
from src.shared.python.model_appearance.schema import AppearanceDocument, Material
from src.tools.native_viewer_export.backends import _body, _club, _head, _meshcat_scene

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture
def octahedron() -> Mesh:
    """An analytic closed surface translated into a synthetic body frame."""
    vertices = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ]
    )
    return Mesh(vertices * 0.1 + [0.2, -0.3, 0.4], faces)


def _check_obj(path: Path, mesh: Mesh, *, smooth: bool) -> None:
    lines = path.read_text().splitlines()
    points = np.array([s.split()[1:] for s in lines if s.startswith("v ")], float)
    np.testing.assert_allclose(points, mesh.vertices, atol=5.1e-7, rtol=0)
    faces = [s.split()[1:] for s in lines if s.startswith("f ")]
    normals = [s.split()[1:] for s in lines if s.startswith("vn ")]
    if smooth:
        # At each vertex of this regular octahedron the outward normal is radial.
        expected = (mesh.vertices - [0.2, -0.3, 0.4]) / 0.1
        np.testing.assert_allclose(np.array(normals, float), expected, atol=1e-6)
        assert faces == [[f"{i + 1}//{i + 1}" for i in face] for face in mesh.faces]
        assert "s 1" in lines
    else:
        assert not normals
        assert faces == [[str(i + 1) for i in face] for face in mesh.faces]


@pytest.mark.parametrize(
    "label,smooth",
    [
        ("skin0", True),
        ("garment0", True),
        ("blend0", True),
        ("ankle0", True),
        ("lead_hand", True),
        ("trail_hand", True),
        ("head", False),
        ("head_face", False),
        ("face_lines", False),
    ],
)
def test_resolved_surfaces_keep_shape_and_material(
    tmp_path: Path, octahedron: Mesh, label: str, smooth: bool
) -> None:
    material = Material((0.4, 0.5, 0.6, 1.0), 0.8)
    resolved = ResolvedAppearance(
        (BodyMesh("synthetic/body", label, octahedron, "synthetic"),),
        {"synthetic": material},
    )
    (exported,) = _body.body_mesh_files(resolved, tmp_path)
    assert exported.body == "synthetic/body"
    assert exported.rgba == material.rgba
    assert exported.material_name == "synthetic"
    _check_obj(exported.path, octahedron, smooth=smooth)


@pytest.mark.parametrize("part", ["club_lead_hand", "club_trail_hand", "club_head"])
def test_plain_club_export_keeps_grip_hands_smooth_and_head_edges_crisp(
    tmp_path: Path, octahedron: Mesh, part: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        _meshcat_scene,
        "club_parts_by_body",
        lambda spec: {
            "synthetic/club": [_club.ClubPart(part, octahedron, (1, 1, 1, 1))]
        },
    )
    (exported,) = _meshcat_scene._club_items({}, tmp_path)
    assert exported.mesh_path is not None
    _check_obj(exported.mesh_path, octahedron, smooth=part != "club_head")


@pytest.mark.parametrize("finish", [None, "graphite"])
def test_club_finish_comes_from_the_appearance_unless_explicitly_overridden(
    octahedron: Mesh, finish: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        _club,
        "assembly_from_spec",
        lambda spec: ClubAssembly("iron7", 1.0, 0.265, 0.006),
    )
    monkeypatch.setattr(_club, "club_body_name", lambda spec: "synthetic/club")
    monkeypatch.setattr(
        _club,
        "club_meshes_by_body",
        lambda spec, club, selected, doc: {
            "synthetic/club": [("head", octahedron, selected)]
        },
    )
    appearance = AppearanceDocument(club_finish="chrome")
    exported = (
        _club.club_parts_by_body({}, appearance=appearance)
        if finish is None
        else _club.club_parts_by_body({}, finish=finish, appearance=appearance)
    )
    expected = library.MATERIALS[finish or "chrome"].rgba
    assert exported["synthetic/club"][0].rgba == expected


def test_head_skin_and_both_hair_backends_export_smooth_normals(
    tmp_path: Path, octahedron: Mesh, monkeypatch: pytest.MonkeyPatch
) -> None:
    parts = [
        HeadPart("skin_mesh", octahedron, "skin"),
        HeadPart("hair_mesh", octahedron, "headwear"),
        HeadPart("hair", octahedron, "headwear"),
        HeadPart("visor", octahedron, "headwear"),
    ]
    monkeypatch.setattr(_head, "build_head_parts", lambda length, settings: parts)
    spec = {"bodies": [{"name": "synthetic/Head"}], "subject": {"stature_m": 1.8}}
    exported = _head.head_mesh_files(spec, tmp_path)
    assert len(exported) == len(parts)
    for item in exported:
        # Default head axes are canonical, so the analytic frame is unchanged.
        _check_obj(item.path, octahedron, smooth=item.name != "visor")
