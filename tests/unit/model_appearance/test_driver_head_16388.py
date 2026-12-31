"""Canonical driver geometry, export, provenance and physics contracts (#16387)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from defusedxml import ElementTree as ET

from scripts import build_driver_head_460cc as pipeline
from tests.fixtures.club_head_meshes import (
    BRAND_RE,
    is_closed,
    read_stl_triangles,
    welded,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "assets" / "club_heads"
STEM = "driver-head-460cc"
SOURCE = ROOT / "scripts" / "cad" / "driver_head_460cc.py"
MJCF = ASSETS / f"{STEM}.xml"
GLB = ASSETS / f"{STEM}.glb"
MATERIALS = ("body_satin", "crown_matte", "grooves_dark")


def _stl(name: str) -> np.ndarray:
    return read_stl_triangles(ASSETS / f"{name}.stl")


def test_clean_room_source_reproduces_committed_mesh() -> None:
    for path in (SOURCE, Path(pipeline.__file__)):
        source = path.read_text(encoding="utf-8")
        assert "http" not in source.lower()
        assert BRAND_RE.search(source) is None
    shell, labels = pipeline.design.build_shell()
    np.testing.assert_array_equal(shell.astype("<f4"), _stl(STEM))
    for i, name in enumerate(MATERIALS):
        np.testing.assert_array_equal(
            shell[labels == i].astype("<f4"), _stl(f"{STEM}-{name}")
        )


def test_visual_mesh_is_watertight_genus_zero_and_within_budget() -> None:
    tris = _stl(STEM)
    verts, faces = welded(tris)
    assert 8000 <= len(tris) <= 14000
    assert is_closed(faces)
    assert len(verts) - len(faces) // 2 == 2
    assert 455 <= np.linalg.det(tris).sum() * 1e6 / 6 <= 460
    assert np.all(
        np.linalg.norm(
            np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
        )
        > 1e-12
    )
    pipeline.validate(tris)


def test_bore_and_sweet_spot_are_in_the_shaft_frame() -> None:
    vertices, _ = welded(_stl(STEM))
    for z, radii in ((0.036, [0.0046, 0.0059]), (0.020, [0.0072])):
        ring = vertices[np.isclose(vertices[:, 2], z, atol=1e-8), :2]
        assert len(ring) >= 48
        np.testing.assert_array_equal(
            np.unique(np.linalg.norm(ring, axis=1).round(6)), radii
        )
    assert vertices[:, 0].max() > 0.0077 > 0.0072
    assert np.linalg.norm(vertices - [0.0077, 0.036, -0.015], axis=1).min() < 1e-7


def _address(points: np.ndarray) -> np.ndarray:
    angle = np.deg2rad(32)
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) * 1000


def test_horizontal_scorelines_follow_the_lofted_face() -> None:
    origin = _address(np.array([0.0077, 0.036, -0.015]))
    grooves = _address(_stl(f"{STEM}-grooves_dark").reshape(-1, 3)) - origin
    x, y, z = grooves.T
    assert np.all(abs(y) > 8)
    for centre in (-15, -9, -3, 3, 9, 15):
        row = abs(z - centre) < 0.33
        assert y[row].min() < -20 and y[row].max() > 40
    np.testing.assert_allclose(abs((z % 6) - 3), 0.32, atol=1e-4)
    loft = np.deg2rad(10.5)
    bulge = np.sqrt(275**2 - y**2) - 275
    roll = np.sqrt(275**2 - (z + 275 * np.sin(loft)) ** 2) - 275 * np.cos(loft)
    depths = bulge + roll - x
    # Only the closed ends of the slots return to the uncut face.
    ends = np.isclose((y + origin[1])[:, None], [14, 29.6, 47, 84.6], atol=1e-4).any(
        axis=1
    )
    np.testing.assert_allclose(depths, np.where(ends, 0, 0.4), atol=1e-4)
    face = _address(_stl(STEM).reshape(-1, 3)) - origin
    strip = face[(abs(face[:, 1]) < 7) & (abs(face[:, 2]) < 16) & (face[:, 0] > -6)]
    x, y, z = strip.T
    assert len(strip) > 100
    np.testing.assert_allclose(
        x,
        np.sqrt(275**2 - y**2)
        - 275
        + np.sqrt(275**2 - (z + 275 * np.sin(loft)) ** 2)
        - 275 * np.cos(loft),
        atol=1e-4,
    )


def test_material_shells_partition_the_visual_mesh() -> None:
    full = _stl(STEM)
    parts = [_stl(f"{STEM}-{name}") for name in MATERIALS]
    assert sum(len(part) for part in parts) == len(full)
    assert all(len(part) for part in parts)
    crown = _address(parts[1].reshape(-1, 3))
    assert crown[:, 2].max() > 30
    assert crown[:, 0].min() < -108
    assert crown[:, 0].max() > 0


def test_collision_hull_is_convex_groove_free_and_under_64_vertices() -> None:
    tris = _stl(f"{STEM}-collision")
    verts, faces = welded(tris)
    assert len(verts) <= 64
    assert is_closed(faces)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    for tri, normal in zip(tris, normals, strict=True):
        assert float(np.max((verts - tri[0]) @ normal)) <= 1e-9
    full = _stl(STEM).reshape(-1, 3)
    assert np.allclose(verts.min(axis=0), full.min(axis=0), atol=1e-6)
    assert np.allclose(verts.max(axis=0), full.max(axis=0), atol=1e-6)
    # Convex support points never include a recessed scoreline floor.
    floor = _address(_stl(f"{STEM}-grooves_dark").reshape(-1, 3))
    inside = ~np.isclose(floor[:, 1, None], [14, 29.6, 47, 84.6], atol=1e-4).any(axis=1)
    assert np.linalg.norm(_address(verts)[:, None] - floor[inside], axis=2).min() > 0.2


def _glb_json() -> dict:
    raw = GLB.read_bytes()
    assert raw[:4] == b"glTF"
    length = int.from_bytes(raw[12:16], "little")
    return json.loads(raw[20 : 20 + length])


def test_glb_has_three_neutral_pbr_materials_and_no_textures() -> None:
    doc = _glb_json()
    assert BRAND_RE.search(json.dumps(doc)) is None
    assert doc.get("textures", []) == [] and doc.get("images", []) == []
    materials = doc.get("materials", [])
    assert {material["name"] for material in materials} == set(MATERIALS)
    assert len(materials) == 3
    for material in materials:
        pbr = material.get("pbrMetallicRoughness", {})
        assert "baseColorTexture" not in pbr and "metallicRoughnessTexture" not in pbr
    assert "uri" not in doc["buffers"][0]
    assert doc["nodes"] == [{"mesh": 0}]
    raw = GLB.read_bytes()
    start = 28 + int.from_bytes(raw[12:16], "little")

    def read(index: int) -> np.ndarray:
        accessor = doc["accessors"][index]
        view = doc["bufferViews"][accessor["bufferView"]]
        return np.frombuffer(
            raw, "<f4", accessor["count"] * 3, start + view["byteOffset"]
        ).reshape(-1, 3, 3)

    for name, primitive in zip(MATERIALS, doc["meshes"][0]["primitives"], strict=True):
        attrs = primitive["attributes"]
        tris = _stl(f"{STEM}-{name}")
        np.testing.assert_array_equal(read(attrs["POSITION"]), tris)
        normals = read(attrs["NORMAL"])
        np.testing.assert_allclose(np.linalg.norm(normals, axis=2), 1, atol=1e-6)
        np.testing.assert_allclose(normals, pipeline.split_normals(tris, 30), atol=1e-6)


def test_mjcf_locks_inertia_sites_and_visual_collision_classes() -> None:
    root = ET.parse(MJCF).getroot()
    defaults = {node.get("class"): node for node in root.findall(".//default")}
    visual = defaults["visual"].find("geom")
    assert (visual.get("contype"), visual.get("conaffinity")) == ("0", "0")
    assert defaults["collision"].find("geom").get("contype") == "1"
    assert root.find(".//texture") is None and root.find(".//image") is None
    materials = {m.get("name") for m in root.findall(".//asset/material")}
    assert materials == set(MATERIALS)
    inertial = root.find(".//body/inertial")
    assert inertial is not None and inertial.get("fullinertia")
    assert float(inertial.get("mass")) == pytest.approx(pipeline.HEAD_MASS_KG, abs=1e-9)
    pos = np.fromstring(inertial.get("pos"), sep=" ")
    assert np.allclose(pos, pipeline.HEAD_COM, atol=1e-6)
    inertia = np.fromstring(inertial.get("fullinertia"), sep=" ")
    assert np.allclose(inertia, pipeline.HEAD_INERTIA, atol=1e-9)
    sites = {site.get("name"): site for site in root.findall(".//site")}
    for name, expected in pipeline.SITE_POSITIONS.items():
        pos = np.fromstring(sites[name].get("pos"), sep=" ")
        assert np.allclose(pos, expected, atol=1e-6), name
    geoms = root.findall(".//geom")
    assert sum(g.get("class") == "visual" for g in geoms) == 3
    assert sum(g.get("class") == "collision" for g in geoms) == 1
    assert BRAND_RE.search(MJCF.read_text(encoding="utf-8")) is None


def test_provenance_pins_every_binary_asset() -> None:
    manifest = json.loads((ASSETS / "provenance.json").read_text(encoding="utf-8"))
    entry = manifest["cad_pipeline_assets"][STEM]
    assert entry["units"] == "m"
    assert "hosel_origin" in entry["head_frame"]
    assert entry["triangle_count"] == len(_stl(STEM))
    assert entry["materials"] == list(MATERIALS)
    for name, meta in entry["files"].items():
        path = ROOT / meta["path"]
        assert path.is_file(), name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == meta["sha256"], name


def test_provenance_formatting_is_reproducible() -> None:
    text = (ASSETS / "provenance.json").read_text(encoding="utf-8")
    manifest = json.loads(text)
    assert pipeline.manifest_text(manifest) == text


def test_split_normal_obj_writer_emits_smooth_and_hard_normals(tmp_path: Path) -> None:
    tris = _stl(STEM)[:200]
    out = tmp_path / "sample.obj"
    pipeline.write_split_normal_obj(tris, out, angle_deg=30.0)
    lines = out.read_text(encoding="utf-8").splitlines()
    vertices = [line for line in lines if line.startswith("v ")]
    normals = [line for line in lines if line.startswith("vn ")]
    faces = [line for line in lines if line.startswith("f ")]
    assert len(vertices) == len(welded(tris)[0])
    assert len(normals) > 0 and len(faces) == len(tris)
    assert all(line.count("//") == 3 for line in faces)
    for line in faces:
        for corner in line.split()[1:]:
            v_index, n_index = (int(part) for part in corner.split("//"))
            assert 1 <= v_index <= len(vertices)
            assert 1 <= n_index <= len(normals)
