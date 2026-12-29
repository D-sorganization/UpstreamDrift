"""Rebuild the canonical 460 cc driver (#16387) with Python, NumPy and SciPy.

Run python scripts/build_driver_head_460cc.py from the repository root.
The authored XML owns the finishes, explicit inertia and fixed sites.
All output coordinates are metres in the shaft frame.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
from pathlib import Path

import numpy as np
from defusedxml import ElementTree as ET

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cad import driver_head_460cc as design

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "club_heads"
STEM = "driver-head-460cc"
MATERIALS = ("body_satin", "crown_matte", "grooves_dark")

FACE_X = 0.0077
HOSEL_RADIUS = 0.0072
SWEET_SPOT = (0.036, -0.015)
GROOVE_DEPTH = design.DEPTH / 1000
TRIANGLES_MIN, TRIANGLES_MAX = 8000, 14000

# Locked physics identity and site transforms (UD #16386): the visual mesh is
# cosmetic only, and changing either side of these contracts needs a new issue.
HEAD_MASS_KG = 0.2
HEAD_COM = (-0.035, 0.040, -0.005)
HEAD_INERTIA = (0.0002393, 0.0002262, 0.0003203, 0.0, 0.0, 0.0)
SITE_POSITIONS = {
    "sweet_spot_site": (FACE_X, *SWEET_SPOT),
    "club_sole_site": (-0.032, 0.040, -0.047967),
}
_STL_RECORD = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


class ContractError(ValueError):
    """The generated mesh violates the zero-offset driver-head contract."""


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ContractError(message)


def read_stl(path: Path | str) -> np.ndarray:
    """Read a binary STL as ``(n, 3, 3)`` float triangles."""
    raw = Path(path).read_bytes()
    count = int(np.frombuffer(raw[80:84], dtype="<u4")[0])
    if len(raw) != 84 + count * _STL_RECORD.itemsize:
        raise ContractError(f"{path} is not a binary STL of {count} triangles")
    return np.asarray(np.frombuffer(raw, _STL_RECORD, count, 84)["v"], float)


def write_stl(triangles: np.ndarray, path: Path | str) -> None:
    """Write ``(n, 3, 3)`` triangles as a binary STL."""
    tris = np.asarray(triangles, float).reshape(-1, 3, 3)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    records = np.zeros(len(tris), _STL_RECORD)
    records["n"], records["v"] = normals, tris
    Path(path).write_bytes(
        b"\0" * 80 + np.uint32(len(tris)).tobytes() + records.tobytes()
    )


def _welded(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vertices, inverse = np.unique(
        tris.reshape(-1, 3).round(9), axis=0, return_inverse=True
    )
    return vertices, inverse.reshape(-1, 3)


def volume_cc(tris: np.ndarray) -> float:
    """Return the signed enclosed volume of ``tris`` in cubic centimetres."""
    return float(
        np.einsum("ij,ij->", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])) * 1e6 / 6
    )


def validate(triangles: np.ndarray) -> np.ndarray:
    """Check the actual single-precision export before replacing any files."""
    tris = np.asarray(triangles, dtype="<f4").astype(float)
    vertices, faces = _welded(tris)
    _require(TRIANGLES_MIN <= len(tris) <= TRIANGLES_MAX, "visual triangle budget")
    _require(455 <= volume_cc(tris) <= 460, "volume or winding outside contract")
    edges = np.vstack([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    directed = np.unique(edges, axis=0)
    _require(
        len(edges) == len(directed)
        and np.array_equal(directed, np.unique(edges[:, ::-1], axis=0)),
        "open or inconsistent seam",
    )
    _require(len(vertices) - len(edges) // 2 + len(tris) == 2, "unexpected genus")
    _require(
        np.min(np.linalg.norm(vertices - SITE_POSITIONS["sweet_spot_site"], axis=1))
        < 1e-7,
        "face centre",
    )
    rim = vertices[np.isclose(vertices[:, 2], 0.036)]
    _require(
        len(rim) > 0
        and np.allclose(np.mean([rim.min(0), rim.max(0)], axis=0)[:2], 0, atol=2e-5),
        "bore alignment",
    )
    _require(vertices[:, 0].max() > HOSEL_RADIUS, "hosel leads face")
    return tris


def collision_hull(vertices: np.ndarray) -> np.ndarray:
    """Refine the support polytope at the largest remaining plane error."""
    from scipy.spatial import ConvexHull

    points = np.unique(vertices.reshape(-1, 3), axis=0)
    points = points[ConvexHull(points).vertices]
    chosen = list(np.unique([points.argmin(0), points.argmax(0)]))
    while len(chosen) < 64:
        planes = ConvexHull(points[chosen]).equations
        distance = (points @ planes[:, :3].T + planes[:, 3]).max(axis=1)
        if distance.max() < 1e-8:
            break
        chosen.append(int(distance.argmax()))
    support = points[chosen]
    hull = ConvexHull(support)
    tris = support[hull.simplices]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    inward = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
    tris[inward] = tris[inward, ::-1]
    return tris


def split_normals(tris: np.ndarray, angle_deg: float = 30) -> np.ndarray:
    """Join corners only across edges below the crease angle, weighting by angle."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _, faces = _welded(tris)
    a = np.roll(tris, -1, axis=1) - tris
    b = np.roll(tris, 1, axis=1) - tris
    cross = np.cross(a, b)
    areas = np.linalg.norm(cross, axis=2)
    normal = cross[:, 0] / areas[:, 0, None]
    weights = np.arctan2(areas, np.sum(a * b, axis=2))
    ends = np.roll(faces, -1, axis=1)
    _, edge = np.unique(
        np.sort(np.stack((faces, ends), axis=2).reshape(-1, 2), axis=1),
        axis=0,
        return_inverse=True,
    )
    order = np.argsort(edge.ravel())
    left, right = order[:-1], order[1:]
    join = (edge.ravel()[left] == edge.ravel()[right]) & (
        np.sum(normal[left // 3] * normal[right // 3], axis=1)
        >= math.cos(math.radians(angle_deg))
    )
    left, right = left[join], right[join]

    def following(idx: np.ndarray) -> np.ndarray:
        return 3 * (idx // 3) + (idx + 1) % 3

    rows = np.r_[left, right]
    cols = following(np.r_[right, left])
    graph = coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(faces.size, faces.size)
    )
    count, labels = connected_components(graph, directed=False)
    smooth = np.zeros((count, 3))
    np.add.at(smooth, labels, (weights[:, :, None] * normal[:, None, :]).reshape(-1, 3))
    smooth /= np.linalg.norm(smooth, axis=1, keepdims=True)
    return smooth[labels].reshape(tris.shape)


def export_glb(parts: dict[str, np.ndarray], path: Path) -> None:
    """Write one embedded mesh with three triangle primitives and split normals."""
    materials = []
    views: list[dict[str, int]] = []
    accessors = []
    primitives = []
    data = bytearray()
    root = ET.parse(ASSETS / f"{STEM}.xml")

    def attribute(values: np.ndarray, position: bool) -> int:
        a = values.reshape(-1, 3).astype("<f4")
        index = len(views)
        views.append(
            {
                "buffer": 0,
                "byteOffset": len(data),
                "byteLength": a.nbytes,
                "target": 34962,
            }
        )
        data.extend(a.tobytes())
        entry: dict[str, object] = {
            "bufferView": index,
            "componentType": 5126,
            "count": len(a),
            "type": "VEC3",
        }
        if position:
            entry.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        accessors.append(entry)
        return index

    for i, name in enumerate(MATERIALS):
        mat = root.find(f"./asset/material[@name='{name}']")
        # Display RGB in the scene XML, linear light in the binary material.
        *rgb, alpha = map(float, mat.attrib["rgba"].split())
        linear = [
            v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb
        ]
        pbr = {
            "baseColorFactor": [*linear, alpha],
            "metallicFactor": float(mat.attrib["metallic"]),
            "roughnessFactor": float(mat.attrib["roughness"]),
        }
        materials.append({"name": name, "pbrMetallicRoughness": pbr})
        tris = parts[name]
        attributes = {
            "POSITION": attribute(tris, True),
            "NORMAL": attribute(split_normals(tris), False),
        }
        primitives.append({"attributes": attributes, "material": i})
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": primitives}],
        "materials": materials,
        "buffers": [{"byteLength": len(data)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    path.write_bytes(
        struct.pack(
            "<4sIII4s", b"glTF", 2, 28 + len(header) + len(data), len(header), b"JSON"
        )
        + header
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )


def write_split_normal_obj(
    triangles: np.ndarray, path: Path | str, angle_deg: float = 30.0
) -> None:
    """Write an OBJ whose normals split where adjacent faces exceed ``angle_deg``."""
    tris = np.asarray(triangles, float).reshape(-1, 3, 3)
    vertices, faces = _welded(tris)
    corners_by_face = split_normals(tris, angle_deg)
    normals: list[np.ndarray] = []
    keys: dict[tuple[int, tuple[float, ...]], int] = {}
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in vertices]
    face_lines = []
    for face, per_corner in zip(faces, corners_by_face, strict=True):
        corners = []
        for vertex, normal in zip(face, per_corner, strict=True):
            key = (int(vertex), tuple(np.round(normal, 9)))
            if key not in keys:
                normals.append(normal)
                keys[key] = len(normals)
            corners.append(f"{vertex + 1}//{keys[key]}")
        face_lines.append("f " + " ".join(corners))
    lines += [f"vn {x:.9g} {y:.9g} {z:.9g}" for x, y, z in normals]
    Path(path).write_text("\n".join(lines + face_lines) + "\n", encoding="utf-8")


_STRING_LIST = re.compile(r'\[\n((?:[ ]+"[^"\n]*",\n)+[ ]+"[^"\n]*")\n[ ]+\]')


def _collapse_short_lists(text: str, width: int = 80) -> str:
    """Inline scalar-only lists that fit ``width``, matching prettier's layout."""

    def collapse(match: re.Match[str]) -> str:
        items = [line.strip().removesuffix(",") for line in match.group(1).splitlines()]
        inline = "[" + ", ".join(items) + "]"
        column = match.start() - (text.rfind("\n", 0, match.start()) + 1)
        return inline if column + len(inline) <= width else match.group(0)

    return _STRING_LIST.sub(collapse, text)


def manifest_text(manifest: dict[str, object]) -> str:
    """Serialise a provenance manifest exactly as the committed file is stored."""
    dumped = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    return _collapse_short_lists(dumped)


def update_provenance(files: dict[str, Path], tris: np.ndarray) -> None:
    """Pin every generated binary asset by SHA-256 in the shared manifest."""
    manifest_path = ASSETS / "provenance.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.setdefault("cad_pipeline_assets", {})[STEM] = {
        "generator": "scripts/build_driver_head_460cc.py",
        "source": "scripts/cad/driver_head_460cc.py",
        "revision": 5,
        "loft_deg": design.LOFT,
        "lie_deg": design.LIE,
        "bulge_radius_m": design.RADIUS / 1000,
        "roll_radius_m": design.RADIUS / 1000,
        "volume_cm3": round(volume_cc(tris), 4),
        "split_angle_deg": 30,
        "bore_top_m": 0.036,
        "bore_floor_m": 0.019,
        "sole_to_origin_m": round(
            -float((tris @ design.ADDRESS_TO_SHAFT)[:, :, 2].min()) / design.SIN, 9
        ),
        "units": "m",
        "normalized_units": "m",
        "unit_scale_to_m": 1.0,
        "head_frame": (
            "hosel_origin (0,0,0), +Z shaft bore up, +X face target-ward, +Y toe-ward"
        ),
        "normalized_head_frame": "x=target,y=up,z=toe",
        "axis_map_to_normalized": {"target": "+X", "up": "+Z", "toe": "+Y"},
        "address_rotation_x_deg": 90 - design.LIE,
        "face_x_m": FACE_X,
        "leading_edge_m": round(float(tris[:, :, 0].max()), 8),
        "hosel_radius_m": HOSEL_RADIUS,
        "face_proud_m": round(FACE_X - HOSEL_RADIUS, 8),
        "rearward_offset_m": 0.0,
        "groove_depth_m": GROOVE_DEPTH,
        "triangle_count": len(tris),
        "materials": list(MATERIALS),
        "files": {
            name: {
                "path": Path(path).relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            }
            for name, path in files.items()
        },
    }
    manifest_path.write_text(manifest_text(manifest), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    """Build and validate the zero-offset 460cc driver head assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--obj-dir", type=Path, help="also write ~30 degree split-normal OBJ shells"
    )
    args = parser.parse_args(argv)
    ASSETS.mkdir(parents=True, exist_ok=True)
    visual = ASSETS / f"{STEM}.stl"
    shell, labels = design.build_shell()
    tris = validate(shell)
    parts = {name: tris[labels == i] for i, name in enumerate(MATERIALS)}
    write_stl(tris, visual)
    files: dict[str, Path] = {"visual": visual}
    for name, part in parts.items():
        files[name] = ASSETS / f"{STEM}-{name}.stl"
        write_stl(part, files[name])
    hull = collision_hull(tris)
    files["collision"] = ASSETS / f"{STEM}-collision.stl"
    write_stl(hull, files["collision"])
    files["glb"] = ASSETS / f"{STEM}.glb"
    export_glb(parts, files["glb"])
    files["mjcf"] = ASSETS / f"{STEM}.xml"
    update_provenance(files, tris)
    if args.obj_dir:
        args.obj_dir.mkdir(parents=True, exist_ok=True)
        for name, part in parts.items():
            write_split_normal_obj(part, args.obj_dir / f"{STEM}-{name}.obj")
        write_split_normal_obj(hull, args.obj_dir / f"{STEM}-collision.obj")
    hull_vertices = len(np.unique(hull.reshape(-1, 3).round(9), axis=0))
    print(f"{STEM}: {len(tris)} triangles; collision hull {hull_vertices} vertices")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
