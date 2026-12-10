"""Contract tests for the tiger_woods rev2_hm08 Gemini Tasks drop (UD #16432).

The drop lives verbatim under ``assets/player_models/gemini_tasks``. These
tests are its acceptance gate: manifest hashes and provenance, the Z-up metre
bounds shared by every mesh encoding, watertight topology cross-checked
against the appearance document's own audit, and appearance-only invariance
(no joint, mass or inertia data reaches the golfer model).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DROP = _REPO_ROOT / "assets/player_models/gemini_tasks/tiger_woods/rev2_hm08"
_MANIFEST = _DROP / "MANIFEST.json"
_APPEARANCE = _DROP / "appearance.json"
_PREVIEW = _DROP / "previews/tiger_woods_hm08_qc.png"

_VARIANT_STEMS = {
    "cap_on": "tiger_woods_head",
    "cap_off": "tiger_woods_head_cap_off",
}

# The neck-base disc sits on Z = 0 and the crown below 0.29 m, so this is a
# head in metres. A span near 300 would mean millimetres, and a Y-up encoding
# would put the height in Y.
_MIN_HEAD_HEIGHT_M = 0.2
_MAX_HEAD_HEIGHT_M = 0.35
_MAX_LATERAL_M = 0.12
_MAX_FORWARD_M = 0.22
_MIN_BACKWARD_M = -0.12

_PHYSICS_KEY_TOKENS = ("joint", "mass", "inertia", "qpos", "actuator", "dof")
# The appearance contract declares these three flags (all false); nothing else
# in the document may carry a physics-shaped key.
_DECLARED_PHYSICS_KEYS = {"modifies_joints", "modifies_masses", "modifies_inertia"}
_ALLOWED_SUFFIXES = {".json", ".obj", ".mtl", ".stl", ".glb", ".png"}
_BRAND_TOKENS = (
    "nike",
    "titleist",
    "taylormade",
    "callaway",
    "ping",
    "cobra",
    "adidas",
    "under armour",
    "ralph lauren",
    "slazenger",
    "wilson",
    "ben hogan",
)
_GLB_JSON_CHUNK = 0x4E4F534A
_GLB_BIN_CHUNK = 0x004E4942
_COMPONENT_FORMATS = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}
_ACCESSOR_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _require(path: Path) -> Path:
    assert path.is_file(), f"missing drop file: {path}"
    return path


def _manifest() -> dict[str, Any]:
    return json.loads(_require(_MANIFEST).read_text(encoding="utf-8"))


def _appearance() -> dict[str, Any]:
    return json.loads(_require(_APPEARANCE).read_text(encoding="utf-8"))


def _manifest_paths(manifest: dict[str, Any]) -> set[str]:
    """Manifest entries as POSIX paths; the drop writes Windows separators."""
    return {entry["path"].replace("\\", "/") for entry in manifest["files"]}


def _present_paths() -> set[str]:
    return {
        path.relative_to(_DROP).as_posix()
        for path in _DROP.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }


def _variant_files(variant: dict[str, Any]) -> dict[str, Path]:
    return {kind: _DROP / rel for kind, rel in variant["files"].items()}


def _read_obj(
    stem: str,
) -> tuple[
    list[tuple[float, float, float]], list[tuple[int, ...]], str | None, set[str]
]:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    mtllib: str | None = None
    materials: set[str] = set()
    path = _require(_DROP / "meshes" / f"{stem}.obj")
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "mtllib":
            mtllib = parts[1]
        elif parts[0] == "usemtl":
            materials.add(parts[1])
        elif parts[0] == "v":
            vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == "f":
            faces.append(tuple(int(token.split("/")[0]) - 1 for token in parts[1:]))
    return vertices, faces, mtllib, materials


def _read_mtl(stem: str) -> tuple[dict[str, tuple[float, float, float]], list[str]]:
    materials: dict[str, tuple[float, float, float]] = {}
    lines: list[str] = []
    name = ""
    for line in (
        _require(_DROP / "meshes" / f"{stem}.mtl")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        parts = line.split()
        if not parts:
            continue
        lines.append(line)
        if parts[0] == "newmtl":
            name = parts[1]
        elif parts[0] == "Kd":
            materials[name] = (float(parts[1]), float(parts[2]), float(parts[3]))
    return materials, lines


def _read_stl_triangles(
    stem: str,
) -> list[
    tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
]:
    data = _require(_DROP / "meshes" / f"{stem}.stl").read_bytes()
    (count,) = struct.unpack_from("<I", data, 80)
    assert len(data) == 84 + 50 * count, "truncated binary STL"
    triangles: list[
        tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
        ]
    ] = []
    for index in range(count):
        values = struct.unpack_from("<12f", data, 84 + 50 * index)
        triangles.append(
            (
                (values[3], values[4], values[5]),
                (values[6], values[7], values[8]),
                (values[9], values[10], values[11]),
            )
        )
    return triangles


def _welded(
    triangles: Sequence[
        tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
        ]
    ],
    digits: int = 6,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    vertices: list[tuple[float, float, float]] = []
    index_of: dict[tuple[float, float, float], int] = {}
    faces: list[tuple[int, int, int]] = []
    for triangle in triangles:
        face: list[int] = []
        for point in triangle:
            key = (
                round(point[0], digits),
                round(point[1], digits),
                round(point[2], digits),
            )
            if key not in index_of:
                index_of[key] = len(vertices)
                vertices.append(key)
            face.append(index_of[key])
        faces.append((face[0], face[1], face[2]))
    return vertices, faces


def _read_glb(stem: str) -> tuple[dict[str, Any], bytes]:
    data = _require(_DROP / "meshes" / f"{stem}.glb").read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    assert (magic, version, length) == (b"glTF", 2, len(data))
    offset, document, binary = 12, None, b""
    while offset < length:
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        payload = data[offset + 8 : offset + 8 + chunk_length]
        if chunk_type == _GLB_JSON_CHUNK:
            document = json.loads(payload)
        elif chunk_type == _GLB_BIN_CHUNK:
            binary = payload
        offset += 8 + chunk_length
    assert document is not None, "GLB lacks a JSON chunk"
    return document, binary


def _accessor(
    document: dict[str, Any], binary: bytes, index: int
) -> list[tuple[Any, ...]]:
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    width = _ACCESSOR_WIDTHS[accessor["type"]]
    fmt = "<" + _COMPONENT_FORMATS[accessor["componentType"]] * width
    size = struct.calcsize(fmt)
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride", size)
    return [
        struct.unpack_from(fmt, binary, start + item * stride)
        for item in range(accessor["count"])
    ]


def _glb_submeshes(
    stem: str,
) -> list[
    tuple[
        str,
        list[tuple[float, float, float]],
        list[tuple[int, int, int]],
    ]
]:
    document, binary = _read_glb(stem)
    out = []
    for node in document["nodes"]:
        mesh = document["meshes"][node["mesh"]]
        (primitive,) = mesh["primitives"]
        positions = [
            (float(p[0]), float(p[1]), float(p[2]))
            for p in _accessor(document, binary, primitive["attributes"]["POSITION"])
        ]
        flat = [
            int(value[0]) for value in _accessor(document, binary, primitive["indices"])
        ]
        faces = [
            (flat[index], flat[index + 1], flat[index + 2])
            for index in range(0, len(flat), 3)
        ]
        out.append((node["name"], positions, faces))
    return out


def _bounds(
    points: Sequence[tuple[float, float, float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    columns = list(zip(*points, strict=True))
    return (
        (min(columns[0]), min(columns[1]), min(columns[2])),
        (max(columns[0]), max(columns[1]), max(columns[2])),
    )


def _flatten(
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
) -> list[float]:
    return [value for point in bounds for value in point]


def _span(
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
) -> tuple[float, float, float]:
    low, high = bounds
    return (high[0] - low[0], high[1] - low[1], high[2] - low[2])


def _edges(faces: Sequence[Sequence[int]]) -> Counter[tuple[int, int]]:
    edges: Counter[tuple[int, int]] = Counter()
    for face in faces:
        ring = tuple(face)
        for start, end in zip(ring, ring[1:] + ring[:1], strict=True):
            edges[(start, end) if start < end else (end, start)] += 1
    return edges


def _components(vertex_count: int, faces: Sequence[Sequence[int]]) -> int:
    parent = list(range(vertex_count))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for face in faces:
        for other in face[1:]:
            root_a, root_b = find(face[0]), find(other)
            if root_a != root_b:
                parent[root_b] = root_a
    return len({find(index) for index in range(vertex_count)})


def _topology(vertex_count: int, faces: Sequence[Sequence[int]]) -> dict[str, int]:
    edges = _edges(faces)
    return {
        "vertices": vertex_count,
        "edges": len(edges),
        "faces": len(faces),
        "components": _components(vertex_count, faces),
        "chi": vertex_count - len(edges) + len(faces),
        "boundary_edges": sum(1 for count in edges.values() if count == 1),
        "nonmanifold_edges": sum(1 for count in edges.values() if count > 2),
    }


def _assert_closed(
    vertices: Sequence[Sequence[float]], faces: Sequence[Sequence[int]]
) -> None:
    edges = _edges(faces)
    assert edges
    assert set(edges.values()) == {2}, "mesh is not a closed 2-manifold"
    used = {vertex for edge in edges for vertex in edge}
    assert used == set(range(len(vertices))), "mesh has orphan vertices"
    for face in faces:
        ring = tuple(face)
        assert len(ring) == 3
        assert len(set(ring)) == 3, "degenerate face repeats a vertex"
        a, b, c = (vertices[index] for index in ring)
        ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        ac = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
        cross = (
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        )
        assert sum(component * component for component in cross) > 0.0, "zero-area face"


def _nested_keys(node: Any) -> Iterator[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _nested_keys(value)
    elif isinstance(node, list):
        for item in node:
            yield from _nested_keys(item)


# --------------------------------------------------------------------------- #
# Drop integration and provenance.                                            #
# --------------------------------------------------------------------------- #
def test_manifest_pins_the_drop_and_its_provenance() -> None:
    manifest = _manifest()
    assert manifest["golfer_slug"] == "tiger_woods"
    assert manifest["rev"] == "rev2_hm08"
    assert manifest["contract_version"] == "1.0"
    assert int(manifest["issue"]) == 16432
    assert manifest["clean_room_attestation"].strip()
    provenance = manifest["upstream_provenance"]
    assert provenance["license"] == "CC0 1.0 Universal"
    assert provenance["license_url"].startswith("https://")
    assert provenance["gplv3_code_used"] is False
    assert len(provenance["commit_sha"]) == 40
    assert provenance["targets_used"]
    listed = {entry["path"].replace("\\", "/"): entry for entry in manifest["files"]}
    for name, entry in listed.items():
        payload = _require(_DROP / name).read_bytes()
        assert len(payload) == entry["bytes"], name
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"], name


def test_drop_tree_is_exactly_the_manifest_and_its_files() -> None:
    assert _present_paths() == _manifest_paths(_manifest()) | {"MANIFEST.json"}


def test_preview_is_a_decodable_png() -> None:
    data = _require(_PREVIEW).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    assert width > 0 and height > 0


# --------------------------------------------------------------------------- #
# Appearance-only invariance.                                                 #
# --------------------------------------------------------------------------- #
def test_appearance_declares_appearance_only_on_the_current_rig() -> None:
    appearance = _appearance()
    versions = json.loads(
        (_REPO_ROOT / "src/config/golfer_model_versions.json").read_text(
            encoding="utf-8"
        )
    )
    assert appearance["character_id"] == "tiger_woods"
    assert appearance["display_name"] == "Tiger Woods"
    assert appearance["version"] == "hm08"
    assert "16432" in str(appearance["issue"])
    assert appearance["target_rig"] == versions["current"]["version"]
    assert appearance["target_rig"] == "full_body_skinned_flex_v2"
    contract = appearance["simulation_contract"]
    assert contract["appearance_only"] is True
    assert contract["modifies_joints"] is False
    assert contract["modifies_masses"] is False
    assert contract["modifies_inertia"] is False
    assert contract["units"] == "SI_meters"
    assert contract["image_textures_count"] == 0
    assert contract["brand_logos_count"] == 0
    assert contract["third_party_media_count"] == 0


def test_appearance_frame_matches_the_head_frame_contract() -> None:
    # ``model_appearance.head`` builds the head x forward, y left, z up.
    frame = _appearance()["simulation_contract"]["coordinate_frame"]
    assert frame == {"up": "+Z", "forward": "+X", "left": "+Y"}


def test_appearance_has_no_physics_payload() -> None:
    appearance = _appearance()
    offenders = {
        key
        for key in _nested_keys(appearance)
        if any(token in key.lower() for token in _PHYSICS_KEY_TOKENS)
    }
    assert offenders == _DECLARED_PHYSICS_KEYS
    for key in _DECLARED_PHYSICS_KEYS:
        assert appearance["simulation_contract"][key] is False


def test_drop_contains_no_executable_or_physics_model_files() -> None:
    suffixes = {Path(name).suffix for name in _present_paths()}
    assert suffixes == _ALLOWED_SUFFIXES
    assert not [name for name in _present_paths() if name.endswith(".py")]


def test_variants_bind_existing_files_and_declared_triangle_counts() -> None:
    appearance = _appearance()
    variants = appearance["variants"]
    assert set(variants) == set(_VARIANT_STEMS)
    assert sum(1 for variant in variants.values() if variant["default"]) == 1
    for name, variant in variants.items():
        stem = _VARIANT_STEMS[name]
        files = _variant_files(variant)
        assert set(files) == {"glb", "obj", "mtl", "stl"}
        for kind, path in files.items():
            assert path.is_file(), f"{name}: missing {kind} file {path}"
            assert path.stem == stem
        _vertices, faces, _mtllib, _materials = _read_obj(stem)
        assert len(faces) == variant["total_triangles"]
        submeshes = [sub for sub, _pos, _faces in _glb_submeshes(stem)]
        assert submeshes == variant["submeshes"]


# --------------------------------------------------------------------------- #
# Materials and colour-only appearance.                                       #
# --------------------------------------------------------------------------- #
def test_materials_match_the_mtl_and_carry_no_texture_maps() -> None:
    for stem in _VARIANT_STEMS.values():
        _vertices, _faces, mtllib, used = _read_obj(stem)
        materials, lines = _read_mtl(stem)
        assert mtllib == f"{stem}.mtl"
        assert used <= set(materials)
        document, _binary = _read_glb(stem)
        assert [entry["name"] for entry in document["materials"]] == list(materials)
        texture_lines = [
            line
            for line in lines
            if line.split()[0]
            in {
                "map_Kd",
                "map_Ka",
                "map_Ks",
                "map_Ns",
                "map_d",
                "map_bump",
                "bump",
                "disp",
                "decal",
                "refl",
                "norm",
            }
        ]
        assert texture_lines == []
        # Material names, not free-text comments: the pinned drop's MTL header
        # still names its generator's earlier subject.
        lowered = " ".join(materials).lower()
        assert not [token for token in _BRAND_TOKENS if token in lowered]


def test_glb_is_appearance_only() -> None:
    for stem in _VARIANT_STEMS.values():
        document, _binary = _read_glb(stem)
        assert "skins" not in document
        assert "textures" not in document
        assert "images" not in document
        assert "samplers" not in document
        assert "animations" not in document
        for node in document["nodes"]:
            assert set(node) == {"name", "mesh"}
        for mesh in document["meshes"]:
            (primitive,) = mesh["primitives"]
            assert primitive["mode"] == 4
            assert set(primitive["attributes"]) == {"POSITION", "NORMAL", "COLOR_0"}
            assert primitive["material"] < len(document["materials"])


def test_clean_room_provenance_has_no_media_or_branding() -> None:
    present = _present_paths()
    media_suffixes = {".jpg", ".jpeg", ".mp4", ".mov", ".webm", ".wav", ".tif", ".tiff"}
    assert not [name for name in present if Path(name).suffix in media_suffixes]
    appearance_text = _APPEARANCE.read_text(encoding="utf-8").lower()
    manifest_text = _MANIFEST.read_text(encoding="utf-8").lower()
    for text in (appearance_text, manifest_text):
        assert not [token for token in _BRAND_TOKENS if token in text]
    variants = _appearance()["variants"]
    referenced = {
        rel for variant in variants.values() for rel in variant["files"].values()
    }
    assert _PREVIEW.relative_to(_DROP).as_posix() not in referenced


# --------------------------------------------------------------------------- #
# Z-up metre bounds.                                                          #
# --------------------------------------------------------------------------- #
def test_mesh_bounds_are_z_up_metres_in_every_encoding() -> None:
    for stem in _VARIANT_STEMS.values():
        obj_vertices, _faces, _mtllib, _used = _read_obj(stem)
        stl_vertices, _stl_faces = _welded(_read_stl_triangles(stem))
        glb_positions = [
            position
            for _name, positions, _faces in _glb_submeshes(stem)
            for position in positions
        ]
        obj_bounds = _bounds(obj_vertices)
        for name, bounds in (
            ("obj", obj_bounds),
            ("stl", _bounds(stl_vertices)),
            ("glb", _bounds(glb_positions)),
        ):
            expected = _flatten(obj_bounds)
            assert _flatten(bounds) == pytest.approx(expected, abs=1e-5), name
            low, high = bounds
            span = _span(bounds)
            assert low[2] == pytest.approx(0.0, abs=1e-6), name
            assert _MIN_HEAD_HEIGHT_M < span[2] < _MAX_HEAD_HEIGHT_M, name
            assert abs(low[1]) < _MAX_LATERAL_M and abs(high[1]) < _MAX_LATERAL_M
            assert low[0] > _MIN_BACKWARD_M and high[0] < _MAX_FORWARD_M


# --------------------------------------------------------------------------- #
# Watertightness.                                                             #
# --------------------------------------------------------------------------- #
def test_obj_mesh_is_watertight_and_matches_the_audit() -> None:
    appearance = _appearance()
    for name, stem in _VARIANT_STEMS.items():
        vertices, faces, _mtllib, _used = _read_obj(stem)
        _assert_closed(vertices, faces)
        audit = appearance["submesh_topology_audit"]
        submeshes = appearance["variants"][name]["submeshes"]
        assert len(faces) == sum(audit[sub]["faces"] for sub in submeshes)
        assert _components(len(vertices), faces) == sum(
            audit[sub]["components"] for sub in submeshes
        )
        assert len(vertices) - len(_edges(faces)) + len(faces) == sum(
            audit[sub]["chi"] for sub in submeshes
        )


def test_glb_submeshes_match_the_topology_audit() -> None:
    appearance = _appearance()
    for name, stem in _VARIANT_STEMS.items():
        submeshes = appearance["variants"][name]["submeshes"]
        audit = appearance["submesh_topology_audit"]
        measured = _glb_submeshes(stem)
        assert [sub for sub, _positions, _faces in measured] == submeshes
        for sub, positions, faces in measured:
            assert _topology(len(positions), faces) == audit[sub], sub
            _assert_closed(positions, faces)


def test_stl_encodes_the_same_surface() -> None:
    # The binary STL is triangle soup: welding merges vertices the OBJ keeps
    # apart (two shells meet at a coincident point), so the STL is checked for
    # edge-watertightness and identical triangle/bounds content, not for the
    # OBJ's vertex-level component count.
    for stem in _VARIANT_STEMS.values():
        obj_vertices, obj_faces, _mtllib, _used = _read_obj(stem)
        vertices, faces = _welded(_read_stl_triangles(stem))
        assert len(faces) == len(obj_faces)
        assert _flatten(_bounds(vertices)) == pytest.approx(
            _flatten(_bounds(obj_vertices)), abs=1e-5
        )
        assert set(_edges(faces).values()) == {2}
        assert len(vertices) <= len(obj_vertices)
        assert {tuple(round(c, 4) for c in v) for v in vertices} <= {
            tuple(round(c, 4) for c in v) for v in obj_vertices
        }


def test_mesh_files_are_git_binary_so_the_drop_is_not_line_counted() -> None:
    # PR #16438 review (WP-1 @ a4655b4d): the OBJ encodings alone were
    # ~43.9k of the ~44.9k counted additions. Mesh/preview payloads are
    # byte-pinned artifacts (MANIFEST.json hashes over exact bytes), so
    # .gitattributes must mark them binary: ``-diff`` keeps them out of
    # line counts and text conversion, while ``-text`` preserves bytes.
    if shutil.which("git") is None:
        pytest.skip("git not available to query attributes")
    payloads = sorted(
        path
        for path in _DROP.rglob("*")
        if path.is_file() and path.suffix.lower() in {".obj", ".stl", ".glb", ".png"}
    )
    assert payloads, "drop carries no mesh payloads to attribute-check"
    rel_paths = [path.relative_to(_REPO_ROOT).as_posix() for path in payloads]
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(_REPO_ROOT),
            "check-attr",
            "binary",
            "diff",
            "--",
            *rel_paths,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    attrs: dict[str, dict[str, str]] = {}
    for line in proc.stdout.splitlines():
        # "<path>: <attr>: <value>"
        path_part, _, attr_part = line.rpartition(": ")
        path, _, attr_name = path_part.rpartition(": ")
        attrs.setdefault(path, {})[attr_name] = attr_part
    for rel_path in rel_paths:
        assert attrs[rel_path]["binary"] == "set", rel_path
        assert attrs[rel_path]["diff"] == "unset", rel_path
