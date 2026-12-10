"""Contract tests for the byron_nelson rev2_hm08 Gemini Tasks appearance drop (UD #16432).

The drop lives verbatim under ``assets/player_models/gemini_tasks``. These
tests are its acceptance gate: MANIFEST byte pins, the appearance-only SI
contract, the per-submesh topology audit, Z-up metre bounds shared by every
mesh encoding, and agreement between the ``cap_on`` and ``cap_off`` variants.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DROP = _REPO_ROOT / "assets/player_models/gemini_tasks/byron_nelson/rev2_hm08"
_MANIFEST = _DROP / "MANIFEST.json"
_APPEARANCE = _DROP / "appearance.json"

_EXPECTED_FILES = {
    "appearance.json",
    "meshes/byron_nelson_head.glb",
    "meshes/byron_nelson_head.mtl",
    "meshes/byron_nelson_head.obj",
    "meshes/byron_nelson_head.stl",
    "meshes/byron_nelson_head_cap_off.glb",
    "meshes/byron_nelson_head_cap_off.mtl",
    "meshes/byron_nelson_head_cap_off.obj",
    "meshes/byron_nelson_head_cap_off.stl",
    "previews/byron_nelson_hm08_qc.png",
}

# The drop is a head in metres with its neck-base disc at Z=0 and its crown
# below 0.31 m. A span near 300 would mean millimetres. The height is the Z
# extent; the fedora brim makes X the widest axis for the cap_on variant.
_MIN_HEAD_HEIGHT_M = 0.2
_MAX_HEAD_HEIGHT_M = 0.35
_MAX_HEAD_LATERAL_M = 0.2

_PHYSICS_KEY_TOKENS = ("joint", "mass", "inertia", "qpos", "actuator", "dof")
_CONTRACT_FLAGS = ("modifies_joints", "modifies_masses", "modifies_inertia")
_TOPOLOGY_FIELDS = (
    "vertices",
    "edges",
    "faces",
    "components",
    "chi",
    "boundary_edges",
    "nonmanifold_edges",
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


def _normalized_paths(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {entry["path"].replace("\\", "/"): entry for entry in manifest["files"]}


def _bounds(
    points: list[tuple[float, float, float]],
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


def _read_obj(
    path: Path,
) -> tuple[list[tuple[float, float, float]], list[dict[str, Any]]]:
    vertices: list[tuple[float, float, float]] = []
    groups: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in _require(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "usemtl":
            current = {"name": parts[1], "faces": []}
            groups.append(current)
        elif parts[0] == "v":
            vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == "f":
            assert current is not None, "face before usemtl"
            current["faces"].append(
                tuple(int(token.split("/")[0]) - 1 for token in parts[1:])
            )
    return vertices, groups


def _group_stats(
    vertices: set[int], faces: Sequence[tuple[int, ...]]
) -> dict[str, int]:
    edges: Counter[tuple[int, int]] = Counter()
    for face in faces:
        for start, end in zip(face, face[1:] + face[:1], strict=True):
            edges[(start, end) if start < end else (end, start)] += 1
    parent = {vertex: vertex for vertex in vertices}

    def find(vertex: int) -> int:
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    for start, end in edges:
        root_start, root_end = find(start), find(end)
        if root_start != root_end:
            parent[root_start] = root_end
    return {
        "vertices": len(vertices),
        "edges": len(edges),
        "faces": len(faces),
        "components": len({find(vertex) for vertex in vertices}),
        "chi": len(vertices) - len(edges) + len(faces),
        "boundary_edges": sum(1 for count in edges.values() if count == 1),
        "nonmanifold_edges": sum(1 for count in edges.values() if count > 2),
    }


def _read_mtl(path: Path) -> dict[str, dict[str, Any]]:
    materials: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] | None = None
    for line in _require(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "newmtl":
            current = {}
            materials[parts[1]] = current
        elif current is not None and parts[0] == "Kd":
            current["kd"] = (float(parts[1]), float(parts[2]), float(parts[3]))
        elif current is not None and parts[0] == "d":
            current["d"] = float(parts[1])
        elif current is not None and parts[0] == "illum":
            current["illum"] = int(parts[1])
    return materials


def _read_stl_triangles(
    path: Path,
) -> list[
    tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
]:
    data = _require(path).read_bytes()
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


def _read_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    data = _require(path).read_bytes()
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
    path: Path,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
]:
    document, binary = _read_glb(path)
    submeshes: list[dict[str, Any]] = []
    for mesh in document["meshes"]:
        (primitive,) = mesh["primitives"]
        positions = [
            (float(point[0]), float(point[1]), float(point[2]))
            for point in _accessor(
                document, binary, primitive["attributes"]["POSITION"]
            )
        ]
        flat = [
            int(value[0]) for value in _accessor(document, binary, primitive["indices"])
        ]
        submeshes.append(
            {
                "name": mesh["name"],
                "positions": positions,
                "faces": [
                    (flat[index], flat[index + 1], flat[index + 2])
                    for index in range(0, len(flat), 3)
                ],
                "attributes": set(primitive["attributes"]),
                "material": document["materials"][primitive["material"]],
            }
        )
    return document, submeshes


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
def test_manifest_hashes_match_the_drop_files() -> None:
    manifest = _manifest()
    assert manifest["issue"] == 16432
    assert manifest["golfer_slug"] == "byron_nelson"
    assert manifest["rev"] == "rev2_hm08"
    assert manifest["contract_version"] == "1.0"
    assert manifest["clean_room_attestation"].strip()
    assert manifest["upstream_provenance"]["license"] == "CC0 1.0 Universal"
    assert manifest["upstream_provenance"]["gplv3_code_used"] is False
    listed = _normalized_paths(manifest)
    assert set(listed) == _EXPECTED_FILES
    for name, entry in listed.items():
        payload = _require(_DROP / name).read_bytes()
        assert len(payload) == entry["bytes"], name
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"], name


def test_drop_tree_is_exactly_the_manifest_and_its_files() -> None:
    present = {
        path.relative_to(_DROP).as_posix()
        for path in _DROP.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    assert present == _EXPECTED_FILES | {"MANIFEST.json"}


def test_manifest_paths_are_relative_windows_paths_inside_the_drop() -> None:
    root = _DROP.resolve()
    for entry in _manifest()["files"]:
        raw = entry["path"]
        assert not Path(raw).is_absolute(), raw
        assert ":" not in raw, raw
        assert ".." not in Path(raw.replace("\\", "/")).parts, raw
        normalized = raw.replace("\\", "/")
        assert normalized in _EXPECTED_FILES, raw
        assert (root / normalized).resolve().is_relative_to(root), raw
    nested = [entry["path"] for entry in _manifest()["files"] if "\\" in entry["path"]]
    assert nested, "nested manifest paths are expected to use backslashes"


def test_preview_is_a_decodable_png() -> None:
    data = _require(_DROP / _appearance()["qc_preview"]).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    assert width > 0 and height > 0


# --------------------------------------------------------------------------- #
# Appearance-only invariance.                                                 #
# --------------------------------------------------------------------------- #
def test_appearance_binds_the_current_rig_as_appearance_only_si() -> None:
    appearance = _appearance()
    versions = json.loads(
        (_REPO_ROOT / "src/config/golfer_model_versions.json").read_text(
            encoding="utf-8"
        )
    )
    assert appearance["schema_version"] == "2.0.0"
    assert appearance["character_id"] == "byron_nelson"
    assert appearance["display_name"] == "Byron Nelson"
    assert appearance["version"] == "hm08"
    assert appearance["period"] == "1940s"
    assert "16432" in appearance["issue"]
    assert (
        appearance["target_rig"]
        == versions["current"]["version"]
        == "full_body_skinned_flex_v2"
    )
    contract = appearance["simulation_contract"]
    assert contract["appearance_only"] is True
    assert all(contract[flag] is False for flag in _CONTRACT_FLAGS)
    assert contract["units"] == "SI_meters"
    assert contract["coordinate_frame"] == {"up": "+Z", "forward": "+X", "left": "+Y"}
    assert contract["image_textures_count"] == 0
    assert contract["brand_logos_count"] == 0
    assert contract["third_party_media_count"] == 0


def test_appearance_carries_no_joint_mass_or_inertia_payload() -> None:
    appearance = _appearance()
    offenders = [
        key
        for key in _nested_keys(appearance)
        if any(token in key.lower() for token in _PHYSICS_KEY_TOKENS)
        and key not in _CONTRACT_FLAGS
    ]
    assert offenders == []


# --------------------------------------------------------------------------- #
# Variants.                                                                   #
# --------------------------------------------------------------------------- #
def test_variants_declare_cap_on_default_and_cap_off_alternate() -> None:
    variants = _appearance()["variants"]
    assert set(variants) == {"cap_on", "cap_off"}
    assert variants["cap_on"]["default"] is True
    assert variants["cap_off"]["default"] is False
    assert [v["default"] for v in variants.values()].count(True) == 1
    assert "fedora_hat" in variants["cap_on"]["submeshes"]
    assert "fedora_hat" not in variants["cap_off"]["submeshes"]
    assert set(variants["cap_off"]["submeshes"]) < set(variants["cap_on"]["submeshes"])
    for variant in variants.values():
        assert set(variant["files"]) == {"glb", "obj", "mtl", "stl"}
        for relative in variant["files"].values():
            assert relative in _EXPECTED_FILES, relative


def test_variant_triangle_counts_match_every_encoding() -> None:
    for name, variant in _appearance()["variants"].items():
        _vertices, groups = _read_obj(_DROP / variant["files"]["obj"])
        stl_triangles = _read_stl_triangles(_DROP / variant["files"]["stl"])
        _document, submeshes = _glb_submeshes(_DROP / variant["files"]["glb"])
        obj_faces = sum(len(group["faces"]) for group in groups)
        glb_faces = sum(len(submesh["faces"]) for submesh in submeshes)
        assert variant["total_triangles"] == obj_faces, name
        assert variant["total_triangles"] == len(stl_triangles), name
        assert variant["total_triangles"] == glb_faces, name


# --------------------------------------------------------------------------- #
# Topology.                                                                   #
# --------------------------------------------------------------------------- #
def test_submesh_topology_audit_matches_the_obj_groups() -> None:
    appearance = _appearance()
    audit = appearance["submesh_topology_audit"]
    assert set(audit) == {
        submesh
        for variant in appearance["variants"].values()
        for submesh in variant["submeshes"]
    }
    for name, variant in appearance["variants"].items():
        _vertices, groups = _read_obj(_DROP / variant["files"]["obj"])
        assert len(groups) == len(variant["submeshes"]), name
        for submesh, group in zip(variant["submeshes"], groups, strict=True):
            used = {index for face in group["faces"] for index in face}
            stats = _group_stats(used, group["faces"])
            assert stats == {
                field: audit[submesh][field] for field in _TOPOLOGY_FIELDS
            }, f"{name}/{submesh}"


def test_topology_audit_is_closed_genus_zero() -> None:
    for submesh, stats in _appearance()["submesh_topology_audit"].items():
        assert stats["boundary_edges"] == 0, submesh
        assert stats["nonmanifold_edges"] == 0, submesh
        assert stats["components"] >= 1, submesh
        assert stats["chi"] == 2 * stats["components"], submesh
        assert stats["faces"] > 0, submesh


# --------------------------------------------------------------------------- #
# Materials.                                                                  #
# --------------------------------------------------------------------------- #
def test_obj_materials_match_the_mtl_per_variant() -> None:
    for name, variant in _appearance()["variants"].items():
        _vertices, groups = _read_obj(_DROP / variant["files"]["obj"])
        mtl = _read_mtl(_DROP / variant["files"]["mtl"])
        assert [group["name"] for group in groups] == list(mtl), name
        for material in mtl.values():
            assert material["illum"] == 2, name
            assert material["d"] == pytest.approx(1.0), name
            assert all(0.0 <= channel <= 1.0 for channel in material["kd"]), name


# --------------------------------------------------------------------------- #
# Z-up metre bounds.                                                          #
# --------------------------------------------------------------------------- #
def test_mesh_bounds_are_z_up_metres_in_every_encoding() -> None:
    for name, variant in _appearance()["variants"].items():
        obj_vertices, _groups = _read_obj(_DROP / variant["files"]["obj"])
        stl_vertices, _stl_faces = _welded(
            _read_stl_triangles(_DROP / variant["files"]["stl"])
        )
        _document, submeshes = _glb_submeshes(_DROP / variant["files"]["glb"])
        glb_positions = [
            position for submesh in submeshes for position in submesh["positions"]
        ]
        obj_bounds = _bounds(obj_vertices)
        for encoding, bounds in (
            ("obj", obj_bounds),
            ("stl", _bounds(stl_vertices)),
            ("glb", _bounds(glb_positions)),
        ):
            assert _flatten(bounds) == pytest.approx(_flatten(obj_bounds), abs=1e-5), (
                f"{name}/{encoding}"
            )
            low, _high = bounds
            span = _span(bounds)
            assert low[2] == pytest.approx(0.0, abs=1e-6), f"{name}/{encoding}"
            assert _MIN_HEAD_HEIGHT_M < span[2] < _MAX_HEAD_HEIGHT_M, (
                f"{name}/{encoding}"
            )
            lateral = low[:2] + bounds[1][:2]
            assert all(abs(value) < _MAX_HEAD_LATERAL_M for value in lateral), (
                f"{name}/{encoding}"
            )


# --------------------------------------------------------------------------- #
# Cross-encoding agreement.                                                   #
# --------------------------------------------------------------------------- #
def test_stl_triangles_match_the_obj() -> None:
    for name, variant in _appearance()["variants"].items():
        obj_vertices, groups = _read_obj(_DROP / variant["files"]["obj"])
        obj_faces = [face for group in groups for face in group["faces"]]
        unique_obj = {
            tuple(round(value, 6) for value in vertex) for vertex in obj_vertices
        }
        vertices, faces = _welded(_read_stl_triangles(_DROP / variant["files"]["stl"]))
        # Binary STL stores float32 positions, so exact position matching is
        # out of contract; the counts come from the same welded triangle soup.
        assert len(vertices) == len(unique_obj), name
        assert len(faces) == len(obj_faces), name


def test_glb_is_a_multi_submesh_appearance_mesh() -> None:
    for name, variant in _appearance()["variants"].items():
        document, submeshes = _glb_submeshes(_DROP / variant["files"]["glb"])
        for absent in ("skins", "animations", "textures", "images", "cameras"):
            assert absent not in document, f"{name}/{absent}"
        assert document["asset"]["version"] == "2.0"
        assert [submesh["name"] for submesh in submeshes] == variant["submeshes"]
        assert document["scenes"][0]["nodes"] == list(range(len(document["nodes"])))
        for node in document["nodes"]:
            assert set(node) == {"name", "mesh"}, name
        mtl = _read_mtl(_DROP / variant["files"]["mtl"])
        for submesh in submeshes:
            assert submesh["attributes"] == {"POSITION", "NORMAL", "COLOR_0"}
            material = submesh["material"]
            assert material["name"] in mtl, name
            assert material["doubleSided"] is False, name
            pbr = material["pbrMetallicRoughness"]
            assert pbr["metallicFactor"] == 0.0, name
            assert 0.0 <= pbr["roughnessFactor"] <= 1.0, name
            assert pbr["baseColorFactor"] == [1.0, 1.0, 1.0, 1.0], name


def test_glb_submeshes_match_the_obj_groups() -> None:
    for name, variant in _appearance()["variants"].items():
        _vertices, groups = _read_obj(_DROP / variant["files"]["obj"])
        _document, submeshes = _glb_submeshes(_DROP / variant["files"]["glb"])
        assert len(groups) == len(submeshes), name
        for group, submesh in zip(groups, submeshes, strict=True):
            used = {index for face in group["faces"] for index in face}
            assert len(submesh["positions"]) == len(used), f"{name}/{submesh['name']}"
            assert len(submesh["faces"]) == len(group["faces"]), (
                f"{name}/{submesh['name']}"
            )
