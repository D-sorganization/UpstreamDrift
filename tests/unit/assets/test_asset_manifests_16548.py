"""Offline CI asset-integrity validator for UpstreamDrift #16548.

Closes #16548
Panel: th_5bd525af6bbb
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path, PurePosixPath
from typing import Iterable

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
BODY_PART_DIR = REPO_ROOT / "assets" / "body_part_shapes" / "default"
GEMINI_TASKS_DIR = REPO_ROOT / "assets" / "player_models" / "gemini_tasks"

REV2_HM08_GOLFERS: dict[str, str] = {
    "bobby_jones": "Bobby Jones",
    "byron_nelson": "Byron Nelson",
    "jack_nicklaus": "Jack Nicklaus",
    "tiger_woods": "Tiger Woods",
}

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _assert_posix_relpath(raw_path: str, *, context: str) -> PurePosixPath:
    assert isinstance(raw_path, str) and raw_path.strip(), f"{context}: empty path"
    assert "\\" not in raw_path, f"{context}: Windows backslash in path {raw_path!r}"
    assert not raw_path.startswith("/"), (
        f"{context}: absolute path forbidden {raw_path!r}"
    )
    posix = PurePosixPath(raw_path)
    assert ".." not in posix.parts, f"{context}: path traversal forbidden {raw_path!r}"
    return posix


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _aabb_from_vertices(
    verts: Iterable[tuple[float, float, float]],
) -> tuple[float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for x, y, z in verts:
        xs.append(x)
        ys.append(y)
        zs.append(z)
    assert xs, "Mesh contains zero vertices"
    return (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))


def _mesh_extents(path: Path) -> tuple[float, float, float]:
    suffix = path.suffix.lower()
    if suffix == ".obj":
        verts = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        return _aabb_from_vertices(verts)

    if suffix == ".stl":
        data = path.read_bytes()
        # Binary STL check: 80-byte header + 4-byte uint32 tri count + 50 bytes/tri
        if len(data) >= 84:
            tri_count = struct.unpack("<I", data[80:84])[0]
            if len(data) == 84 + tri_count * 50:
                verts = []
                offset = 84
                for _ in range(tri_count):
                    # skip 12-byte normal, read 3 vertices (9 floats), skip 2-byte attr
                    v = struct.unpack_from("<9f", data, offset + 12)
                    verts.append((v[0], v[1], v[2]))
                    verts.append((v[3], v[4], v[5]))
                    verts.append((v[6], v[7], v[8]))
                    offset += 50
                return _aabb_from_vertices(verts)
        # ASCII STL fallback
        verts = []
        for line in data.decode("utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("vertex "):
                parts = s.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        return _aabb_from_vertices(verts)

    if suffix == ".glb":
        data = path.read_bytes()
        assert len(data) >= 20, f"{path}: truncated GLB header"
        magic, _version, _length = struct.unpack_from("<4sII", data, 0)
        assert magic == b"glTF", f"{path}: invalid GLB magic"
        json_len, json_type = struct.unpack_from("<II", data, 12)
        assert json_type == 0x4E4F534A, f"{path}: first GLB chunk is not JSON"
        gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
        mins = [float("inf")] * 3
        maxs = [float("-inf")] * 3
        for mesh in gltf.get("meshes", []):
            for prim in mesh.get("primitives", []):
                pos_idx = prim.get("attributes", {}).get("POSITION")
                if pos_idx is None:
                    continue
                acc = gltf["accessors"][pos_idx]
                if "min" in acc and "max" in acc:
                    for i in range(3):
                        mins[i] = min(mins[i], float(acc["min"][i]))
                        maxs[i] = max(maxs[i], float(acc["max"][i]))
        assert all(m < float("inf") for m in mins), (
            f"{path}: missing POSITION min/max in GLB"
        )
        return (maxs[0] - mins[0], maxs[1] - mins[1], maxs[2] - mins[2])

    raise AssertionError(f"Unsupported mesh format: {path}")


# ---------------------------------------------------------------------------
# 1. rev2_hm08 Golfer Drops: POSIX paths, SHA-256/bytes, and MTL provenance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slug", sorted(REV2_HM08_GOLFERS))
def test_rev2_hm08_manifest_paths_are_posix_and_exist(slug: str) -> None:
    drop_dir = GEMINI_TASKS_DIR / slug / "rev2_hm08"
    manifest_path = drop_dir / "MANIFEST.json"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    files = manifest.get("files", [])
    assert files, f"{manifest_path}: files list is empty"

    manifest_paths: set[str] = set()
    for entry in files:
        raw_path = entry["path"]
        posix = _assert_posix_relpath(raw_path, context=f"{slug}/MANIFEST.json")
        manifest_paths.add(raw_path)

        target = (drop_dir / posix).resolve()
        assert target.is_relative_to(drop_dir.resolve()), (
            f"{slug}: {raw_path} escapes drop dir"
        )
        assert target.is_file(), f"{slug}: declared file missing on disk: {raw_path}"

        expected_sha = entry.get("sha256", "")
        assert SHA256_RE.match(expected_sha), (
            f"{slug}:{raw_path} invalid sha256 {expected_sha!r}"
        )
        assert _sha256_file(target) == expected_sha, (
            f"{slug}:{raw_path} SHA-256 mismatch"
        )

        expected_bytes = entry.get("bytes")
        assert isinstance(expected_bytes, int) and expected_bytes > 0, (
            f"{slug}:{raw_path} invalid bytes {expected_bytes!r}"
        )
        assert target.stat().st_size == expected_bytes, (
            f"{slug}:{raw_path} byte-size mismatch"
        )

    # Cross-check appearance.json paths use POSIX and are tracked in MANIFEST.json
    appearance_path = drop_dir / "appearance.json"
    if appearance_path.is_file():
        appearance_text = appearance_path.read_text(encoding="utf-8")
        assert "\\" not in appearance_text, (
            f"{slug}/appearance.json contains Windows backslashes"
        )


@pytest.mark.parametrize(("slug", "display_name"), sorted(REV2_HM08_GOLFERS.items()))
def test_rev2_hm08_mtl_headers_match_golfer_and_no_ben_hogan_leak(
    slug: str, display_name: str
) -> None:
    meshes_dir = GEMINI_TASKS_DIR / slug / "rev2_hm08" / "meshes"
    mtl_files = [
        meshes_dir / f"{slug}_head.mtl",
        meshes_dir / f"{slug}_head_cap_off.mtl",
    ]
    for mtl_path in mtl_files:
        assert mtl_path.is_file(), f"Missing MTL file: {mtl_path}"
        content = mtl_path.read_text(encoding="utf-8")
        first_line = content.splitlines()[0].strip() if content.splitlines() else ""
        assert first_line.startswith("#"), f"{mtl_path}: missing comment header"

        lower_content = content.lower()
        assert "ben hogan" not in lower_content and "ben_hogan" not in lower_content, (
            f"{mtl_path}: stale Ben Hogan v2 header/reference leaked into {slug}"
        )
        header_lower = first_line.lower()
        assert (display_name.lower() in header_lower) or (slug in header_lower), (
            f"{mtl_path}: header {first_line!r} does not identify {display_name!r} / {slug!r}"
        )
        assert "hm08" in header_lower, (
            f"{mtl_path}: header {first_line!r} missing 'hm08' version"
        )
        assert "map_kd" not in lower_content, (
            f"{mtl_path}: external image texture forbidden"
        )


# ---------------------------------------------------------------------------
# 2. body_part_shapes/default: X/Z axis convention, metadata & AABB parity
# ---------------------------------------------------------------------------


def test_body_part_shapes_manifest_axes_and_integrity_fields() -> None:
    manifest_path = BODY_PART_DIR / "manifest.json"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Explicit coordinate_frame & SI units contract
    coord = manifest.get("coordinate_frame")
    assert coord == {"up": "+Z", "forward": "+X", "left": "+Y"}, (
        f"body_part_shapes/default/manifest.json missing or wrong coordinate_frame: {coord!r}"
    )
    assert manifest.get("units") == "SI_meters", (
        "body_part_shapes/default/manifest.json missing units='SI_meters'"
    )

    parts = manifest.get("parts") or manifest.get("shapes") or {}
    assert "foot" in parts, "Manifest missing 'foot' entry"

    # Foot in (+X forward, +Y left, +Z up): length X (~0.25) > width Y (~0.10) > height Z (~0.07)
    foot_dims = parts["foot"]["rest_dimensions"]
    assert len(foot_dims) == 3
    fx, fy, fz = map(float, foot_dims)
    assert fx > fy > fz, (
        f"foot rest_dimensions {foot_dims} violates +X forward / +Y left / +Z up "
        f"(expected X > Y > Z, e.g. [0.25, 0.1, 0.07])"
    )

    # Vertical limb/torso segments must have Z as their longest axis
    for part_name in ("torso", "upper_arm", "forearm", "thigh", "shin"):
        dims = parts[part_name]["rest_dimensions"]
        dx, dy, dz = map(float, dims)
        assert dz > dx and dz > dy, (
            f"{part_name} rest_dimensions {dims} must have +Z as longest axis"
        )

    # Every part must pin POSIX path, SHA-256, and byte size
    for part_name, entry in parts.items():
        raw_path = entry.get("file") or entry.get("path")
        posix = _assert_posix_relpath(raw_path, context=f"body_part_shapes:{part_name}")
        mesh_path = (BODY_PART_DIR / posix).resolve()
        assert mesh_path.is_file(), (
            f"body_part_shapes:{part_name} missing file {raw_path}"
        )

        expected_sha = entry.get("sha256", "")
        assert SHA256_RE.match(expected_sha), f"{part_name}: missing/invalid sha256"
        assert _sha256_file(mesh_path) == expected_sha, f"{part_name}: SHA-256 mismatch"

        expected_bytes = entry.get("bytes")
        assert (
            isinstance(expected_bytes, int)
            and expected_bytes == mesh_path.stat().st_size
        ), f"{part_name}: byte-size mismatch"


def test_body_part_shapes_mesh_aabb_matches_manifest() -> None:
    manifest = json.loads((BODY_PART_DIR / "manifest.json").read_text(encoding="utf-8"))
    parts = manifest.get("parts") or manifest.get("shapes") or {}
    for part_name, entry in parts.items():
        raw_path = entry.get("file") or entry.get("path")
        mesh_path = BODY_PART_DIR / PurePosixPath(raw_path)
        extents = _mesh_extents(mesh_path)
        expected = tuple(float(v) for v in entry["rest_dimensions"])
        for axis_label, got, exp in zip(
            ("X", "Y", "Z"), extents, expected, strict=True
        ):
            assert abs(got - exp) <= 0.005, (
                f"{part_name} ({raw_path}) {axis_label}-extent {got:.4f}m != "
                f"manifest rest_dimensions {exp:.4f}m (tol 0.005m)"
            )
