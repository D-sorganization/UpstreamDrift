"""Contract tests for the staged 460 cc driver candidates (UD #16387).

The Gemini Tasks drop ``16387/rev1`` supplies two brand-free, right-handed
460 cc driver heads (``v2`` and ``v3``). They are staged under
``assets/club_heads/candidates`` and are not wired into the canonical MuJoCo
golfer assembly until the owner approves the multi-view preview sheets. These
tests lock that hold and the geometry contract: metres, Z-up, right-handed
frame, watertight visual mesh, <= 64-vertex convex collision hull, and three
texture-free materials. Dropped generator scripts are never imported.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np
import pytest
from defusedxml import ElementTree as ET
from scipy.spatial import ConvexHull

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
CANDIDATES = ROOT / "assets" / "club_heads" / "candidates"
STAGING = CANDIDATES / "STAGING.json"
CANONICAL_XML = ROOT / "assets" / "club_heads" / "driver-head-460cc.xml"
GOLFER_XML = (
    ROOT
    / "src"
    / "engines"
    / "physics_engines"
    / "mujoco"
    / "models"
    / "generated"
    / "golfer.xml"
)
MATERIALS = ("satin_titanium_body", "matte_composite_crown", "dark_scorelines")
CANDIDATE_IDS = ("driver_460cc_v2", "driver_460cc_v3")
BRAND_RE = re.compile(
    r"callaway|taylormade|titleist|\bping\b|cobra|mizuno|srixon|cleveland|"
    r"wilson|pxg|honma|xxio|nike|adidas|yonex|bridgestone",
    re.IGNORECASE,
)
_STL = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def _staging() -> dict:
    assert STAGING.is_file(), "candidate staging manifest is missing"
    return json.loads(STAGING.read_text(encoding="utf-8"))


def _candidate(cid: str) -> Path:
    return CANDIDATES / cid


def _read_stl(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    count = int(struct.unpack("<I", raw[80:84])[0])
    assert len(raw) == 84 + count * _STL.itemsize
    return np.frombuffer(raw, _STL, count, 84)["v"].astype(float)


def _welded(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    verts, inverse = np.unique(
        tris.reshape(-1, 3).round(9), axis=0, return_inverse=True
    )
    return verts, inverse.reshape(-1, 3)


def _is_closed(faces: np.ndarray) -> bool:
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def _euler(faces: np.ndarray) -> int:
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    unique = len(np.unique(np.sort(edges, axis=1), axis=0))
    return int(faces.max()) + 1 - unique + len(faces)


def _volume(verts: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _mjcf(cid: str):
    return ET.parse(_candidate(cid) / "mjcf" / "driver_460cc.xml").getroot()


def _sites(cid: str) -> dict[str, np.ndarray]:
    return {
        s.get("name"): np.array([float(v) for v in s.get("pos", "0 0 0").split()])
        for s in _mjcf(cid).iter("site")
    }


def test_candidates_are_staged_and_the_canonical_assembly_is_held() -> None:
    staging = _staging()
    assert staging["issue"] == 16387
    assert staging["status"] == "pending_owner_visual_approval"
    assert staging["promoted_to_canonical"] is False
    assert staging["canonical_assembly_touched"] is False
    assert "approv" in staging["strict_hold"].lower()
    assert set(staging["candidates"]) == set(CANDIDATE_IDS)
    for cid in CANDIDATE_IDS:
        assert (_candidate(cid) / "mjcf" / "driver_460cc.xml").is_file()
    for path in (CANONICAL_XML, GOLFER_XML):
        text = path.read_text(encoding="utf-8")
        assert "candidates" not in text
        assert not any(cid in text for cid in CANDIDATE_IDS)


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_visual_mesh_is_watertight_genus_zero_and_in_metres(cid: str) -> None:
    verts, faces = _welded(
        _read_stl(_candidate(cid) / "meshes" / "driver_460cc_head.stl")
    )
    assert _is_closed(faces), "visual mesh is not a closed manifold"
    assert _euler(faces) == 2, "visual mesh is not genus 0"
    volume = _volume(verts, faces)
    assert 4.4e-4 <= volume <= 4.8e-4, f"volume {volume} m^3 is not ~460 cc"
    span = np.ptp(verts, axis=0)
    assert 0.10 <= span[0] <= 0.16 and 0.11 <= span[1] <= 0.18
    assert 0.05 <= span[2] <= 0.10
    spec = _staging()["candidates"][cid]["specs"]
    assert abs(volume * 1e6 - spec["volume_cm3"]) < 0.5
    assert spec["textures_used"] == 0 and spec["brand_free_verified"] is True
    assert spec["materials"] == list(MATERIALS)


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_frame_is_z_up_right_handed_with_a_square_target_ward_face(cid: str) -> None:
    verts, _ = _welded(_read_stl(_candidate(cid) / "meshes" / "driver_460cc_head.stl"))
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    assert hi[0] == pytest.approx(0.0077, abs=5e-4)  # face plane at +7.7 mm
    assert hi[2] > 0.03 and lo[2] < -0.03  # +Z up: crown above, sole below
    assert abs(lo[1]) > 3.0 * max(hi[1], 1e-9)  # toe (-Y) dominates heel (+Y)
    assert np.allclose(np.cross([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]), [0, 1, 0])
    assert verts.mean(axis=0)[1] < 0.0  # body centroid is toe-ward
    frame = _staging()["candidates"][cid]["specs"]["frame"]
    assert frame["z_axis"].startswith("+Z") and "up" in frame["z_axis"].lower()
    assert frame["x_axis"].startswith("+X") and "target" in frame["x_axis"].lower()


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_collision_hull_is_convex_closed_and_at_most_64_vertices(cid: str) -> None:
    verts, faces = _welded(
        _read_stl(_candidate(cid) / "meshes" / "driver_460cc_head_collision.stl")
    )
    assert len(verts) <= 64, f"collision hull has {len(verts)} vertices (> 64)"
    assert _is_closed(faces), "collision hull is not closed"
    hull = ConvexHull(verts)
    assert len(hull.vertices) == len(verts), "collision mesh has interior vertices"
    assert hull.volume == pytest.approx(_volume(verts, faces), rel=1e-3)
    assert 4.4e-4 <= hull.volume <= 5.2e-4
    assert _staging()["candidates"][cid]["specs"]["collision_vertices"] == len(verts)


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_three_texture_free_materials_and_geometric_scorelines(cid: str) -> None:
    meshes = _candidate(cid) / "meshes"
    spec = _staging()["candidates"][cid]["specs"]
    materials = {m.get("name"): m for m in _mjcf(cid).iter("material")}
    assert set(materials) == set(MATERIALS)
    assert all(m.get("texture") is None for m in materials.values())
    total = 0
    for name in MATERIALS:
        tris = _read_stl(meshes / f"driver_460cc_head_{name}.stl")
        verts, _ = _welded(tris)
        assert 0.01 < float(np.ptp(verts, axis=0).max()) < 0.3  # metres
        assert len(tris) == spec["part_triangles"][name]
        total += len(tris)
    scorelines = spec["part_triangles"]["dark_scorelines"]
    assert 500 <= scorelines < total
    assert total == spec["triangle_count"]
    assert not list(meshes.glob("*.obj")) and not list(meshes.glob("*.mtl"))


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_mjcf_locks_mass_inertia_and_reference_sites(cid: str) -> None:
    root = _mjcf(cid)
    assert root.tag == "mujoco"
    compiler = root.find("compiler")
    assert compiler.get("angle") == "radian"
    meshdir = compiler.get("meshdir", ".")
    meshes = {m.get("name"): m.get("file") for m in root.iter("mesh")}
    assert len(meshes) == 4
    for rel in meshes.values():
        assert (_candidate(cid) / "mjcf" / meshdir / rel).resolve().is_file()
    inertial = root.find("./worldbody/body/inertial")
    assert float(inertial.get("mass")) == pytest.approx(0.2)
    inertia = [float(v) for v in inertial.get("fullinertia").split()]
    assert len(inertia) == 6 and all(v != 0.0 for v in inertia[:3])
    assert any(abs(v) > 1e-8 for v in inertia[3:]), "inertia is not fully specified"
    assert inertial.find("fullinertia") is None  # attribute, never auto-computed
    sites = _sites(cid)
    assert {"hosel_origin", "sweet_spot_site", "club_sole_site"} <= set(sites)
    assert np.allclose(sites["hosel_origin"], 0.0, atol=1e-12)
    assert sites["sweet_spot_site"][0] > 0.0 and sites["sweet_spot_site"][1] < 0.0
    assert sites["club_sole_site"][2] < 0.0
    visual = [g for g in root.iter("geom") if g.get("material")]
    collision = [g for g in root.iter("geom") if g.get("mesh", "").endswith("hull")]
    assert len(visual) == 3 and len(collision) == 1
    assert all(g.get("contype") == "0" and g.get("conaffinity") == "0" for g in visual)
    assert collision[0].get("contype") == "1" and collision[0].get("conaffinity") == "1"


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_preview_sheet_is_a_multi_view_png_with_recorded_digest(cid: str) -> None:
    entry = _staging()["candidates"][cid]
    raw = (ROOT / entry["preview"]).read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", raw[16:24])
    assert width >= 2000 and height >= 1200 and width / height > 1.4
    assert entry["preview_sha256"] == hashlib.sha256(raw).hexdigest()
    assert entry["preview_bytes"] == len(raw)


def test_staging_hashes_cover_every_committed_drop_asset() -> None:
    staged = _staging()["files"]
    assert len(staged) == 27  # 14 driver assets + 12 rev2 STLs + rev2 preview
    for rel, entry in staged.items():
        raw = (CANDIDATES / rel).read_bytes()
        if rel.endswith(".xml"):
            raw = raw.replace(b"\r\n", b"\n")
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"], rel
        assert len(raw) == entry["bytes"], rel
    on_disk = {
        p.relative_to(CANDIDATES).as_posix()
        for cid in CANDIDATE_IDS
        for p in _candidate(cid).rglob("*")
        if p.is_file() and p.suffix in {".stl", ".glb", ".xml"}
    }
    assert on_disk == {rel for rel in staged if rel.startswith(CANDIDATE_IDS)}
    for cid in CANDIDATE_IDS:
        generator = _staging()["candidates"][cid]["generator"]
        assert generator["committed"] is False and generator["executed"] is False
        assert re.fullmatch(r"[0-9a-f]{64}", generator["sha256"])
        assert not list(_candidate(cid).rglob("*.py"))


def test_text_assets_are_brand_free_and_texture_free() -> None:
    for cid in CANDIDATE_IDS:
        for path in _candidate(cid).rglob("*"):
            if not path.is_file() or path.suffix in {".stl", ".obj", ".glb", ".png"}:
                continue
            text = path.read_text(encoding="utf-8")
            assert BRAND_RE.search(text) is None, path
            assert "http://" not in text and "https://" not in text, path
            assert not re.search(r"\.(png|jpe?g|tga|exr)\b", text), path
    assert _staging()["clean_room_attestation"]
