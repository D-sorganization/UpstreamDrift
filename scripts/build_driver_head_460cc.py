"""Offline Forma -> trimesh pipeline for the brand-free 460 cc driver head (#16388).

Forma is an external GPL-3.0 executable: this module never imports or vendors
it. ``scripts/cad/driver_head_460cc.forma`` is evaluated by the CLI, then the
mesh is validated (watertight, zero hosel offset, geometric scorelines), split
into three neutral PBR materials, and given a <=64-vertex collision hull plus
SHA-256 provenance.  Assets are written in metres in the frame
``hosel_origin (0,0,0)``, +Z shaft bore up, +X face target-ward, +Y toe-ward.

Usage::

    python scripts/build_driver_head_460cc.py --skip-forma
    python scripts/build_driver_head_460cc.py --obj-dir build/driver_head_obj
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "club_heads"
FORMA_SOURCE = ROOT / "scripts" / "cad" / "driver_head_460cc.forma"
STEM = "driver-head-460cc"
MATERIALS = ("body_satin", "crown_matte", "grooves_dark")

FACE_X = 0.0077
HOSEL_RADIUS = 0.0072
GROOVE_X = 0.0076
GROOVE_RINGS = (0.012, 0.016, 0.020)
SWEET_SPOT = (0.036, -0.015)
GROOVE_DEPTH = 0.0005
CROWN_Z = 0.004
TRIANGLES_MIN, TRIANGLES_MAX = 8000, 15000

# Locked physics identity and site transforms (UD #16386): the visual mesh is
# cosmetic only, and changing either side of these contracts needs a new issue.
HEAD_MASS_KG = 0.2
HEAD_COM = (-0.035, 0.040, -0.005)
HEAD_INERTIA = (0.0002393, 0.0002262, 0.0003203, 0.0, 0.0, 0.0)
SITE_POSITIONS = {
    "sweet_spot_site": (FACE_X, *SWEET_SPOT),
    "club_sole_site": (-0.032, 0.040, -0.047967),
}
_COLOURS = {
    "body_satin": (0.62, 0.63, 0.65, 1.0),
    "crown_matte": (0.24, 0.25, 0.27, 1.0),
    "grooves_dark": (0.10, 0.10, 0.11, 1.0),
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


def _is_closed(faces: np.ndarray) -> bool:
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def validate(triangles: np.ndarray) -> np.ndarray:
    """Assert the zero-offset, scorelined, watertight driver-head contract."""
    tris = np.asarray(triangles, float).reshape(-1, 3, 3)
    vertices, faces = _welded(tris)
    _require(
        TRIANGLES_MIN <= len(tris) <= TRIANGLES_MAX,
        f"visual triangle budget {len(tris)} outside {TRIANGLES_MIN}-{TRIANGLES_MAX}",
    )
    _require(_is_closed(faces), "visual mesh is not watertight")
    face_x = float(tris[:, :, 0].max())
    _require(abs(face_x - FACE_X) < 1e-6, f"face plane at {face_x} != {FACE_X}")
    hosel = vertices[vertices[:, 2] > 0.020]
    _require(len(hosel) > 0, "no hosel vertices above the crown")
    radius = float(np.hypot(hosel[:, 0], hosel[:, 1]).max())
    _require(abs(radius - HOSEL_RADIUS) < 1e-5, f"hosel radius {radius}")
    _require(np.all(np.abs(hosel[:, :2].mean(axis=0)) < 1e-4), "hosel not on origin")
    offset = face_x - (0.0 + radius)
    _require(0.0 <= offset <= 0.002, f"rearward hosel offset {offset} m")
    rho = np.hypot(vertices[:, 1] - SWEET_SPOT[0], vertices[:, 2] - SWEET_SPOT[1])
    walls = vertices[
        (rho > 0.0115)
        & (rho < 0.0205)
        & (vertices[:, 0] > FACE_X - 1e-3)
        & (vertices[:, 0] < FACE_X - 1e-5)
    ]
    _require(len(walls) > 0, "no geometric scoreline walls found")
    depth = FACE_X - float(walls[:, 0].min())
    _require(0.0003 <= depth <= 0.0007, f"scoreline depth {depth} m")
    return tris


def material_masks(tris: np.ndarray) -> dict[str, np.ndarray]:
    """Partition triangles into the three neutral material shells."""
    centres = tris.mean(axis=1)
    rho = np.hypot(centres[:, 1] - SWEET_SPOT[0], centres[:, 2] - SWEET_SPOT[1])
    tube_distance = np.min(
        np.stack(
            [np.hypot(rho - ring, centres[:, 0] - GROOVE_X) for ring in GROOVE_RINGS]
        ),
        axis=0,
    )
    grooves = (tube_distance < 0.0006) & (centres[:, 0] < FACE_X - 1e-5)
    crown = (~grooves) & (centres[:, 2] > CROWN_Z)
    return {
        "body_satin": ~(grooves | crown),
        "crown_matte": crown,
        "grooves_dark": grooves,
    }


def collision_hull(vertices: np.ndarray, count: int = 48) -> np.ndarray:
    """Convex, scoreline-free hull from <=64 support-sampled vertices."""
    from trimesh.convex import convex_hull

    points = np.asarray(vertices, float)
    index = np.arange(count) + 0.5
    polar = np.arccos(1 - 2 * index / count)
    azimuth = np.pi * (1 + math.sqrt(5)) * index
    directions = np.column_stack(
        [
            np.cos(azimuth) * np.sin(polar),
            np.sin(azimuth) * np.sin(polar),
            np.cos(polar),
        ]
    )
    directions = np.vstack([directions, np.eye(3), -np.eye(3)])
    support = points[(points @ directions.T).argmax(axis=0)]
    return np.asarray(convex_hull(support).triangles, float)


def export_glb(parts: dict[str, np.ndarray], path: Path | str) -> None:
    """Write a texture-free, three-material GLB scene."""
    import trimesh
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    scene = trimesh.Scene()
    for name in MATERIALS:
        tris = parts[name]
        mesh = trimesh.Trimesh(
            vertices=tris.reshape(-1, 3),
            faces=np.arange(len(tris) * 3).reshape(-1, 3),
            process=False,
        )
        metal, rough = (0.15, 0.8) if name == "crown_matte" else (0.65, 0.28)
        material = PBRMaterial(
            name=name,
            baseColorFactor=list(_COLOURS[name]),
            metallicFactor=metal,
            roughnessFactor=rough,
            doubleSided=False,
        )
        mesh.visual = TextureVisuals(material=material)
        scene.add_geometry(mesh, geom_name=name, node_name=name)
    scene.export(path, file_type="glb")


def write_split_normal_obj(
    triangles: np.ndarray, path: Path | str, angle_deg: float = 30.0
) -> None:
    """Write an OBJ whose normals split where adjacent faces exceed ``angle_deg``."""
    tris = np.asarray(triangles, float).reshape(-1, 3, 3)
    vertices, faces = _welded(tris)
    face_normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    face_normals /= np.maximum(
        np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-20
    )
    smooth = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(smooth, faces[:, corner], face_normals)
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-20)
    limit = math.cos(math.radians(angle_deg))
    normals: list[np.ndarray] = []
    keys: dict[tuple[int, tuple[float, ...]], int] = {}
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in vertices]
    face_lines = []
    for face, hard in zip(faces, face_normals, strict=True):
        corners = []
        for vertex in face:
            normal = smooth[vertex] if smooth[vertex] @ hard >= limit else hard
            key = (int(vertex), tuple(np.round(normal, 9)))
            if key not in keys:
                normals.append(normal)
                keys[key] = len(normals)
            corners.append(f"{vertex + 1}//{keys[key]}")
        face_lines.append("f " + " ".join(corners))
    lines += [f"vn {x:.9g} {y:.9g} {z:.9g}" for x, y, z in normals]
    Path(path).write_text("\n".join(lines + face_lines) + "\n", encoding="utf-8")


def _wsl_path(path: Path) -> str:
    resolved = path.resolve()
    return f"/mnt/{resolved.drive[0].lower()}{resolved.as_posix()[2:]}"


def run_forma(out_stl: Path) -> None:
    """Evaluate the Forma source through the external GPL-3.0 CLI."""
    command = [
        "forma",
        "eval",
        str(FORMA_SOURCE),
        "--unit",
        "m",
        "--strict",
        "--no-fs",
        "--json",
        "--out",
        str(out_stl),
    ]
    if sys.platform == "win32":
        source = shlex.quote(_wsl_path(FORMA_SOURCE))
        output = shlex.quote(_wsl_path(out_stl))
        source_dir = shlex.quote(_wsl_path(FORMA_SOURCE.parent))
        shell = (
            f"cd {source_dir} && ~/.local/bin/forma eval "
            f"{source.rsplit('/', 1)[-1]} --unit m --strict --no-fs --json --out {output}"
        )
        command = ["wsl", "bash", "-lc", shell]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    report = json.loads(result.stdout.strip().splitlines()[-1])
    if not report.get("ok"):
        raise ContractError(f"forma rejected the source: {report}")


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


def update_provenance(files: dict[str, Path], triangle_count: int) -> None:
    """Pin every generated binary asset by SHA-256 in the shared manifest."""
    manifest_path = ASSETS / "provenance.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.setdefault("cad_pipeline_assets", {})[STEM] = {
        "generator": "scripts/build_driver_head_460cc.py",
        "source": "scripts/cad/driver_head_460cc.forma",
        "units": "m",
        "normalized_units": "m",
        "unit_scale_to_m": 1.0,
        "head_frame": (
            "hosel_origin (0,0,0), +Z shaft bore up, +X face target-ward, +Y toe-ward"
        ),
        "normalized_head_frame": "x=target,y=up,z=toe",
        "axis_map_to_normalized": {"target": "+X", "up": "+Z", "toe": "+Y"},
        "face_x_m": FACE_X,
        "hosel_radius_m": HOSEL_RADIUS,
        "face_proud_m": FACE_X - HOSEL_RADIUS,
        "rearward_offset_m": 0.0,
        "groove_depth_m": GROOVE_DEPTH,
        "triangle_count": triangle_count,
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
        "--skip-forma", action="store_true", help="reuse the committed visual STL"
    )
    parser.add_argument(
        "--obj-dir", type=Path, help="also write ~30 degree split-normal OBJ shells"
    )
    args = parser.parse_args(argv)
    ASSETS.mkdir(parents=True, exist_ok=True)
    visual = ASSETS / f"{STEM}.stl"
    if not args.skip_forma:
        run_forma(visual)
    tris = validate(read_stl(visual))
    masks = material_masks(tris)
    parts = {name: tris[masks[name]] for name in MATERIALS}
    files: dict[str, Path] = {"visual": visual}
    for name, part in parts.items():
        files[name] = ASSETS / f"{STEM}-{name}.stl"
        write_stl(part, files[name])
    hull = collision_hull(np.unique(tris.reshape(-1, 3).round(9), axis=0))
    files["collision"] = ASSETS / f"{STEM}-collision.stl"
    write_stl(hull, files["collision"])
    files["glb"] = ASSETS / f"{STEM}.glb"
    export_glb(parts, files["glb"])
    update_provenance(files, len(tris))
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
