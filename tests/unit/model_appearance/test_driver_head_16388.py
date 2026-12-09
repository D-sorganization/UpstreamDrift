"""Contract tests for the offline Forma -> trimesh 460 cc driver head (UD #16388).

The pipeline is offline and brand-free: ``scripts/cad/driver_head_460cc.forma``
is evaluated by the external GPL-3.0 ``forma`` binary, and this repository only
consumes the resulting mesh.  All committed artefacts are binary, so the tests
read them directly with numpy and the standard library.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
from defusedxml import ElementTree as ET

from scripts import build_driver_head_460cc as pipeline

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "assets" / "club_heads"
STEM = "driver-head-460cc"
FORMA = ROOT / "scripts" / "cad" / "driver_head_460cc.forma"
MJCF = ASSETS / f"{STEM}.xml"
GLB = ASSETS / f"{STEM}.glb"
MATERIALS = ("body_satin", "crown_matte", "grooves_dark")
BRAND_RE = re.compile(
    r"callaway|taylormade|titleist|ping|cobra|mizuno|srixon|cleveland|wilson|"
    r"pxg|honma|xxio|nike|adidas|yonex|bridgestone",
    re.IGNORECASE,
)


def _stl(name: str) -> np.ndarray:
    raw = (ASSETS / f"{name}.stl").read_bytes()
    count = int(np.frombuffer(raw[80:84], dtype="<u4")[0])
    record = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    assert len(raw) == 84 + count * record.itemsize
    return np.asarray(np.frombuffer(raw, record, count, 84)["v"], float)


def _welded(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    verts, inverse = np.unique(
        tris.reshape(-1, 3).round(9), axis=0, return_inverse=True
    )
    return verts, inverse.reshape(-1, 3)


def _is_closed(faces: np.ndarray) -> bool:
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def test_forma_source_is_reusable_offline_and_brand_free() -> None:
    source = FORMA.read_text(encoding="utf-8")
    assert "loft(" in source and "bisect(" in source and "cyl(" in source
    assert "http" not in source.lower()
    assert "texture" not in source.lower()
    assert BRAND_RE.search(source) is None
    script = pipeline.__file__
    assert script is not None
    text = Path(script).read_text(encoding="utf-8")
    assert '"--unit"' in text and '"m"' in text and '"--no-fs"' in text
    assert "import forma" not in text and "from forma" not in text


def test_visual_mesh_is_watertight_and_within_triangle_budget() -> None:
    tris = _stl(STEM)
    verts, faces = _welded(tris)
    assert 8000 <= len(tris) <= 15000
    assert _is_closed(faces)
    size = np.ptp(verts, axis=0)
    # ~460 cc modern pro-line envelope in metres, hosel-to-face depth dominant.
    assert 0.08 < size[0] < 0.13 and 0.08 < size[1] < 0.12
    assert 0.06 < size[2] < 0.10


def test_face_is_zero_offset_and_flush_with_hosel_tangent() -> None:
    tris = _stl(STEM)
    verts, _ = _welded(tris)
    face_x = float(tris[:, :, 0].max())
    assert face_x == pytest.approx(pipeline.FACE_X, abs=1e-6)
    hosel = verts[verts[:, 2] > 0.020]
    radius = float(np.hypot(hosel[:, 0], hosel[:, 1]).max())
    assert radius == pytest.approx(pipeline.HOSEL_RADIUS, abs=1e-5)
    assert np.all(np.abs(hosel[:, :2].mean(axis=0)) < 1e-4)  # bore centred on origin
    offset = face_x - (0.0 + radius)
    assert 0.0 <= offset <= 0.002  # flush or slightly proud, never rearward


def test_peripheral_scorelines_are_geometric_and_three_tenths_deep() -> None:
    tris = _stl(STEM)
    verts, _ = _welded(tris)
    dy = verts[:, 1] - pipeline.SWEET_SPOT[0]
    dz = verts[:, 2] - pipeline.SWEET_SPOT[1]
    rho = np.hypot(dy, dz)
    in_tubes = (rho > 0.0115) & (rho < 0.0205)
    near_face = (verts[:, 0] > pipeline.FACE_X - 1e-3) & (
        verts[:, 0] < pipeline.FACE_X - 1e-5
    )
    wall = verts[in_tubes & near_face]
    assert wall.size
    depth = pipeline.FACE_X - float(wall[:, 0].min())
    assert 0.0003 <= depth <= 0.0007
    # Scorelines are cut geometry, not a texture/UV sheet.
    assert "vt " not in FORMA.read_text(encoding="utf-8")


def test_material_shells_partition_the_visual_mesh() -> None:
    full = _stl(STEM)
    parts = [_stl(f"{STEM}-{name}") for name in MATERIALS]
    assert sum(len(part) for part in parts) == len(full)
    assert all(len(part) for part in parts)
    grooves = np.concatenate(parts[MATERIALS.index("grooves_dark")]).reshape(-1, 3, 3)
    centres = grooves.mean(axis=1)
    rho = np.hypot(
        centres[:, 1] - pipeline.SWEET_SPOT[0], centres[:, 2] - pipeline.SWEET_SPOT[1]
    )
    assert float(rho.max()) < 0.026
    assert float(centres[:, 0].max()) < pipeline.FACE_X - 1e-5
    crown = np.concatenate([parts[MATERIALS.index("crown_matte")]]).reshape(-1, 3, 3)
    assert float(crown.mean(axis=1)[:, 2].min()) > 0.0


def test_collision_hull_is_convex_groove_free_and_under_64_vertices() -> None:
    tris = _stl(f"{STEM}-collision")
    verts, faces = _welded(tris)
    assert len(verts) <= 64
    assert _is_closed(faces)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    for tri, normal in zip(tris, normals, strict=True):
        assert float(np.max((verts - tri[0]) @ normal)) <= 1e-9
    full = _stl(STEM).reshape(-1, 3)
    assert np.allclose(verts.min(axis=0), full.min(axis=0), atol=1e-6)
    assert np.allclose(verts.max(axis=0), full.max(axis=0), atol=1e-6)
    # The hull's face plates are flat: no scoreline dents survive on the face plane.
    face = verts[verts[:, 0] > pipeline.FACE_X - 1e-4]
    assert len(face) >= 3
    assert np.allclose(face[:, 0], pipeline.FACE_X, atol=1e-6)


def _glb_json() -> dict:
    raw = GLB.read_bytes()
    assert raw[:4] == b"glTF"
    length = int.from_bytes(raw[12:16], "little")
    return json.loads(raw[20 : 20 + length])


def test_glb_has_three_neutral_pbr_materials_and_no_textures() -> None:
    doc = _glb_json()
    assert doc.get("textures", []) == [] and doc.get("images", []) == []
    materials = doc.get("materials", [])
    assert {material["name"] for material in materials} == set(MATERIALS)
    assert len(materials) == 3
    for material in materials:
        pbr = material.get("pbrMetallicRoughness", {})
        assert "baseColorTexture" not in pbr and "metallicRoughnessTexture" not in pbr
    assert "uri" not in doc["buffers"][0]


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
    assert len(vertices) == len(_welded(tris)[0])
    assert len(normals) > 0 and len(faces) == len(tris)
    assert all(line.count("//") == 3 for line in faces)
    for line in faces:
        for corner in line.split()[1:]:
            v_index, n_index = (int(part) for part in corner.split("//"))
            assert 1 <= v_index <= len(vertices)
            assert 1 <= n_index <= len(normals)
