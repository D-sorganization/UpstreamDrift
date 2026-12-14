"""Contract tests for the Ben Hogan ``rev9_hm08_face_refinement`` drop (#16704).

Appearance-only delivery (Refs #16432, #15920): byte-pinned ``MANIFEST.json``,
``appearance.json`` simulation contract, watertight triangular head meshes
(cap_on/cap_off), texture-free materials, SI-meter head bounds, and the
no-executable rule. Text files are CRLF, so the tree must stay opted out of
line-ending and formatter rewrites or the pinned SHA-256 values stop
reproducing on checkout.
"""

from __future__ import annotations

import collections
import hashlib
import json
import struct
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
DROP_REL = (
    Path("assets")
    / "player_models"
    / "gemini_tasks"
    / "ben_hogan"
    / "rev9_hm08_face_refinement"
)
DROP = ROOT / DROP_REL
MANIFEST = DROP / "MANIFEST.json"
APPEARANCE = DROP / "appearance.json"
ALLOWED_SUFFIXES = {".glb", ".json", ".mtl", ".obj", ".png", ".stl"}
VARIANT_NAMES = ("cap_on", "cap_off")
EXPECTED_TRIANGLES = {"cap_on": 11938, "cap_off": 11362}


def _manifest() -> dict:
    assert MANIFEST.is_file(), f"Gemini Tasks drop manifest is missing: {MANIFEST}"
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _appearance() -> dict:
    assert APPEARANCE.is_file(), (
        f"Gemini Tasks appearance contract is missing: {APPEARANCE}"
    )
    return json.loads(APPEARANCE.read_text(encoding="utf-8"))


def _resolve(relative: str) -> Path:
    return DROP / Path(relative.replace("\\", "/"))


def _variant(name: str) -> dict:
    return _appearance()["variants"][name]


def _obj_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _obj_vertices(path: Path) -> list[tuple[float, float, float]]:
    vertices = []
    for line in _obj_lines(path):
        if line.startswith("v "):
            x, y, z = (float(part) for part in line.split()[1:4])
            vertices.append((x, y, z))
    return vertices


def test_drop_matches_its_byte_pinned_manifest() -> None:
    manifest = _manifest()
    assert manifest["contract_version"] == "1.0"
    assert manifest["issue"] == 16432
    assert manifest["golfer_slug"] == "ben_hogan"
    assert manifest["rev"] == "rev3_hm08"
    assert manifest["clean_room_attestation"]
    provenance = manifest["upstream_provenance"]
    assert provenance["license"] == "CC0 1.0 Universal"
    assert provenance["gplv3_code_used"] is False
    pinned = {entry["path"].replace("\\", "/"): entry for entry in manifest["files"]}
    for relative, entry in pinned.items():
        path = _resolve(relative)
        assert path.is_file(), f"pinned drop file is missing: {relative}"
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"], relative
        assert len(raw) == entry["bytes"], relative
    on_disk = {
        path.relative_to(DROP).as_posix() for path in DROP.rglob("*") if path.is_file()
    }
    assert on_disk == set(pinned) | {"MANIFEST.json"}


def test_appearance_contract_is_appearance_only() -> None:
    appearance = _appearance()
    assert appearance["schema_version"] == "2.0.0"
    assert appearance["issue"] == "UpstreamDrift #16432 / Necromatcher"
    assert appearance["character_id"] == "ben_hogan"
    assert appearance["display_name"] == "Ben Hogan"
    assert appearance["version"] == "rev3_hm08"
    assert appearance["target_rig"] == "full_body_skinned_flex_v2"
    contract = appearance["simulation_contract"]
    assert contract["appearance_only"] is True
    assert contract["modifies_joints"] is False
    assert contract["modifies_masses"] is False
    assert contract["modifies_inertia"] is False
    assert contract["units"] == "SI_meters"
    assert contract["coordinate_frame"] == {"up": "+Z", "forward": "+X", "left": "+Y"}
    assert contract["image_textures_count"] == 0
    assert contract["brand_logos_count"] == 0
    assert contract["third_party_media_count"] == 0


def test_variants_reference_existing_files_with_cap_on_default() -> None:
    variants = _appearance()["variants"]
    assert set(variants) == set(VARIANT_NAMES)
    assert [name for name, variant in variants.items() if variant["default"]] == [
        "cap_on"
    ]
    for name, variant in variants.items():
        assert variant["total_triangles"] == EXPECTED_TRIANGLES[name]
        assert variant["total_triangles"] < 12000
        assert set(variant["files"]) == {"glb", "obj", "mtl", "stl"}
        for kind, relative in variant["files"].items():
            assert _resolve(relative).is_file(), f"{name}.{kind} is missing"
    assert "flat_cap" in variants["cap_on"]["submeshes"]
    assert "flat_cap" not in variants["cap_off"]["submeshes"]
    assert (
        variants["cap_on"]["total_triangles"] > variants["cap_off"]["total_triangles"]
    )
    assert _resolve(_appearance()["qc_preview"]).is_file()


@pytest.mark.parametrize("variant_name", VARIANT_NAMES)
def test_head_bounds_are_head_scale_meters_in_z_up_frame(
    variant_name: str,
) -> None:
    vertices = _obj_vertices(_resolve(_variant(variant_name)["files"]["obj"]))
    assert vertices, "OBJ declares no vertices"
    mins = tuple(min(v[i] for v in vertices) for i in range(3))
    maxs = tuple(max(v[i] for v in vertices) for i in range(3))
    sizes = tuple(maxs[i] - mins[i] for i in range(3))
    # +Z up: a head-height extent anchored near the neck plane.
    assert 0.20 < sizes[2] < 0.35
    assert mins[2] >= -0.01
    # +Y left: the head is laterally symmetric about Y=0 within a millimetre.
    assert abs(mins[1] + maxs[1]) < 0.01
    assert 0.12 < sizes[1] < 0.28
    # +X forward: depth is head-scale and extends forward of the origin.
    assert 0.15 < sizes[0] < 0.40
    assert maxs[0] > 0.10


@pytest.mark.parametrize("variant_name", VARIANT_NAMES)
def test_obj_topology_is_watertight_and_matches_the_declared_audit(
    variant_name: str,
) -> None:
    variant = _variant(variant_name)
    audit = _appearance()["submesh_topology_audit"]
    lines = _obj_lines(_resolve(variant["files"]["obj"]))
    group_faces: collections.Counter[str] = collections.Counter()
    current = None
    faces: list[tuple[int, int, int]] = []
    for line in lines:
        if line.startswith("g "):
            current = line.split()[1]
        elif line.startswith("f "):
            parts = line.split()[1:]
            assert len(parts) == 3, "OBJ face is not triangular"
            assert current is not None
            group_faces[current] += 1
            a, b, c = (int(part.split("/")[0]) for part in parts)
            faces.append((a, b, c))
    assert group_faces == {name: audit[name]["faces"] for name in variant["submeshes"]}
    vertices = {index for face in faces for index in face}
    assert len(vertices) == sum(
        audit[name]["vertices"] for name in variant["submeshes"]
    )
    assert len(faces) == variant["total_triangles"]
    edges: collections.Counter[frozenset[int]] = collections.Counter()
    for a, b, c in faces:
        edges[frozenset((a, b))] += 1
        edges[frozenset((b, c))] += 1
        edges[frozenset((c, a))] += 1
    assert set(edges.values()) == {2}, "OBJ is not a closed 2-manifold"
    components = sum(audit[name]["components"] for name in variant["submeshes"])
    assert len(vertices) - len(edges) + len(faces) == 2 * components
    for name in variant["submeshes"]:
        assert audit[name]["boundary_edges"] == 0
        assert audit[name]["nonmanifold_edges"] == 0


@pytest.mark.parametrize("variant_name", VARIANT_NAMES)
def test_binary_exports_are_consistent_gltf_and_stl(variant_name: str) -> None:
    variant = _variant(variant_name)
    glb = _resolve(variant["files"]["glb"]).read_bytes()
    magic, version, length = struct.unpack("<4sII", glb[:12])
    assert magic == b"glTF" and version == 2 and length == len(glb)
    chunk_length, chunk_type = struct.unpack("<I4s", glb[12:20])
    assert chunk_type == b"JSON"
    document = json.loads(glb[20 : 20 + chunk_length])
    assert [mesh.get("name") for mesh in document["meshes"]] == list(
        variant["submeshes"]
    )
    assert "images" not in document and "textures" not in document
    stl = _resolve(variant["files"]["stl"]).read_bytes()
    triangles = struct.unpack("<I", stl[80:84])[0]
    assert len(stl) == 84 + triangles * 50
    assert triangles == variant["total_triangles"]


@pytest.mark.parametrize("variant_name", VARIANT_NAMES)
def test_material_library_is_texture_free_and_complete(variant_name: str) -> None:
    variant = _variant(variant_name)
    mtl = _resolve(variant["files"]["mtl"]).read_text(encoding="utf-8")
    assert "map_" not in mtl
    assert "ben hogan" in mtl.splitlines()[0].lower()
    assert "rev3_hm08" in mtl.splitlines()[0].lower()
    declared = {
        line.split()[1] for line in mtl.splitlines() if line.startswith("newmtl ")
    }
    used = {
        line.split()[1]
        for line in _obj_lines(_resolve(variant["files"]["obj"]))
        if line.startswith("usemtl ")
    }
    assert used == declared


def test_preview_is_a_multi_view_png_with_the_recorded_digest() -> None:
    entry = {item["path"].replace("\\", "/"): item for item in _manifest()["files"]}[
        "previews/ben_hogan_hm08_qc.png"
    ]
    raw = _resolve("previews/ben_hogan_hm08_qc.png").read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", raw[16:24])
    assert width > height > 0, "QC preview is not a landscape multi-view sheet"
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
    assert len(raw) == entry["bytes"]


def test_drop_contains_no_executable_payload() -> None:
    files = [path for path in DROP.rglob("*") if path.is_file()]
    assert files
    for path in files:
        assert path.suffix.lower() in ALLOWED_SUFFIXES, path
        if path.suffix.lower() in {".json", ".mtl", ".obj"}:
            text = path.read_text(encoding="utf-8")
            assert not text.startswith("#!"), path
            assert "subprocess" not in text and "os.system" not in text, path


def test_drop_bytes_are_pinned_against_reformatting() -> None:
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    rules = [
        line.split()
        for line in attributes.splitlines()
        if line.startswith("assets/player_models/gemini_tasks/")
    ]
    assert any("-text" in rule for rule in rules), (
        "drop is not marked -text; CRLF byte pins would break on checkout"
    )
    prettier = (ROOT / ".prettierignore").read_text(encoding="utf-8")
    assert any(
        line.strip().startswith("assets/player_models/gemini_tasks/")
        for line in prettier.splitlines()
    ), "drop is not excluded from Prettier"
