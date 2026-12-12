"""Contract tests for the staged WP-2 fairway wood and hybrid (UD #16387).

The Gemini Tasks drop supplies two brand-free, right-handed heads
(``fairway_3_wood`` 15 deg, ``hybrid_3`` 19 deg). They are staged under
``assets/club_heads/candidates`` like the driver candidates and are not
wired into the canonical MuJoCo golfer assembly until the owner approves
the preview sheet. The canonical ``driver-head-460cc.xml`` stays on hold
and unmodified. Frame: metres, ``hosel_origin (0, 0, 0)``, ``+Z`` shaft
bore up, ``+X`` target-ward face normal, ``+Y`` toe-ward (``X x Y = Z``).
Dropped generator scripts are never imported.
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
STAGING = CANDIDATES / "STAGING_WP2.json"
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
MATERIALS = ("body_satin", "crown_matte", "grooves_dark")
CANDIDATE_IDS = ("fairway_3_wood", "hybrid_3")
EXPECTED_MASS = {"fairway_3_wood": 0.21, "hybrid_3": 0.236}
EXPECTED_VOLUME_CC = {"fairway_3_wood": (180.0, 210.0), "hybrid_3": (115.0, 145.0)}
BRAND_RE = re.compile(
    r"callaway|taylormade|titleist|\bping\b|cobra|mizuno|srixon|cleveland|"
    r"wilson|pxg|honma|xxio|nike|adidas|yonex|bridgestone",
    re.IGNORECASE,
)
_STL = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def _staging() -> dict:
    assert STAGING.is_file(), "WP-2 staging manifest is missing"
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
    return ET.parse(_candidate(cid) / "mjcf" / f"{cid}.xml").getroot()


def _sites(cid: str) -> dict[str, np.ndarray]:
    return {
        s.get("name"): np.array([float(v) for v in s.get("pos", "0 0 0").split()])
        for s in _mjcf(cid).iter("site")
    }


def test_wp2_candidates_are_staged_and_the_canonical_assembly_is_held() -> None:
    staging = _staging()
    assert staging["issue"] == 16387
    assert staging["status"] == "pending_owner_visual_approval"
    assert staging["promoted_to_canonical"] is False
    assert staging["canonical_assembly_touched"] is False
    assert "driver-head-460cc" in staging["strict_hold"]
    assert set(staging["candidates"]) == set(CANDIDATE_IDS)
    for cid in CANDIDATE_IDS:
        assert (_candidate(cid) / "mjcf" / f"{cid}.xml").is_file()
    for path in (CANONICAL_XML, GOLFER_XML):
        text = path.read_text(encoding="utf-8")
        assert "STAGING_WP2" not in text
        assert not any(cid in text for cid in CANDIDATE_IDS)


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_visual_mesh_is_watertight_two_shells_and_in_metres(cid: str) -> None:
    verts, faces = _welded(_read_stl(_candidate(cid) / "meshes" / f"{cid}.stl"))
    assert _is_closed(faces), "visual mesh is not a closed manifold"
    # Two disjoint genus-0 shells (head + hosel), each watertight: Euler 2 per shell.
    assert _euler(faces) == 4, "visual mesh is not two genus-0 shells"
    assert 6000 <= len(faces) <= 10000, "WP-2 visual triangle budget is 6k-10k"
    volume = _volume(verts, faces)
    lo_cc, hi_cc = EXPECTED_VOLUME_CC[cid]
    assert lo_cc * 1e-6 <= volume <= hi_cc * 1e-6
    span = np.ptp(verts, axis=0)
    assert 0.05 <= span[0] <= 0.10 and 0.08 <= span[1] <= 0.14
    assert 0.03 <= span[2] <= 0.08
    spec = _staging()["candidates"][cid]["specs"]
    assert abs(volume * 1e6 - spec["volume_cm3"]) < 0.5
    assert spec["textures_used"] == 0 and spec["brand_free_verified"] is True
    assert spec["materials"] == list(MATERIALS)
    assert spec["mass_kg"] == pytest.approx(EXPECTED_MASS[cid])


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_frame_is_z_up_right_handed_with_toe_toward_plus_y(cid: str) -> None:
    verts, _ = _welded(_read_stl(_candidate(cid) / "meshes" / f"{cid}.stl"))
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    assert hi[0] > 0.01  # face toward +X target-ward
    assert hi[2] > 0.0 and lo[2] < -0.03  # +Z up: crown above, sole below
    # Hosel at origin; the head body extends toe-ward into +Y.
    assert hi[1] > 0.09 and lo[1] > -0.005
    assert np.allclose(np.cross([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), [0, 0, 1])
    assert verts.mean(axis=0)[1] > 0.03  # body centroid is toe-ward (+Y)
    frame = _staging()["candidates"][cid]["specs"]["frame"]
    assert frame["z_axis"].startswith("+Z") and "up" in frame["z_axis"].lower()
    assert frame["x_axis"].startswith("+X") and "target" in frame["x_axis"].lower()
    assert frame["y_axis"].startswith("+Y") and "toe" in frame["y_axis"].lower()


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_collision_hull_is_convex_closed_and_at_most_64_vertices(cid: str) -> None:
    verts, faces = _welded(
        _read_stl(_candidate(cid) / "meshes" / f"{cid}_collision.stl")
    )
    assert len(verts) <= 64, f"collision hull has {len(verts)} vertices (> 64)"
    assert _is_closed(faces), "collision hull is not closed"
    hull = ConvexHull(verts)
    assert len(hull.vertices) == len(verts), "collision mesh has interior vertices"
    assert hull.volume == pytest.approx(_volume(verts, faces), rel=1e-3)
    spec = _staging()["candidates"][cid]["specs"]
    assert spec["collision_vertices"] == len(verts)
    assert spec["collision_triangles"] == len(faces)


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_three_texture_free_materials_and_geometric_grooves(cid: str) -> None:
    meshes = _candidate(cid) / "meshes"
    spec = _staging()["candidates"][cid]["specs"]
    materials = {m.get("name"): m for m in _mjcf(cid).iter("material")}
    assert set(materials) == set(MATERIALS)
    assert all(m.get("texture") is None for m in materials.values())
    total = 0
    for name in MATERIALS:
        tris = _read_stl(meshes / f"{cid}_{name}.stl")
        verts, _ = _welded(tris)
        assert 0.001 < float(np.ptp(verts, axis=0).max()) < 0.3  # metres
        assert len(tris) == spec["part_triangles"][name]
        total += len(tris)
    grooves = spec["part_triangles"]["grooves_dark"]
    assert 50 <= grooves < total
    assert total == spec["triangle_count"]
    visual_tris = len(_read_stl(meshes / f"{cid}.stl"))
    assert total == visual_tris
    assert not list(meshes.glob("*.obj")) and not list(meshes.glob("*.mtl"))


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_glb_is_present_and_texture_free(cid: str) -> None:
    glb = (_candidate(cid) / "meshes" / f"{cid}.glb").read_bytes()
    assert glb[:4] == b"glTF"
    assert b".png" not in glb.lower() and b".jpg" not in glb.lower()
    assert BRAND_RE.search(glb.decode("utf-8", errors="ignore")) is None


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
    assert float(inertial.get("mass")) == pytest.approx(EXPECTED_MASS[cid])
    inertia = [float(v) for v in inertial.get("fullinertia").split()]
    assert len(inertia) == 6 and all(v != 0.0 for v in inertia[:3])
    assert any(abs(v) > 1e-8 for v in inertia[3:]), "inertia is not fully specified"
    assert inertial.find("fullinertia") is None  # attribute, never auto-computed
    sites = _sites(cid)
    assert {"hosel_origin", "sweet_spot_site", "club_sole_site"} <= set(sites)
    assert np.allclose(sites["hosel_origin"], 0.0, atol=1e-12)
    assert sites["sweet_spot_site"][0] > 0.0 and sites["sweet_spot_site"][1] > 0.0
    assert sites["club_sole_site"][2] < 0.0
    visual = [g for g in root.iter("geom") if g.get("material")]
    collision = [g for g in root.iter("geom") if g.get("mesh", "").endswith("hull")]
    assert len(visual) == 3 and len(collision) == 1
    assert all(g.get("contype") == "0" and g.get("conaffinity") == "0" for g in visual)
    assert collision[0].get("contype") == "1" and collision[0].get("conaffinity") == "1"


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_mjcf_loads_in_mujoco(cid: str) -> None:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(_candidate(cid) / "mjcf" / f"{cid}.xml"))
    assert model.nbody >= 1 and model.ngeom >= 4


@pytest.mark.parametrize("cid", CANDIDATE_IDS)
def test_preview_sheet_is_a_png_with_recorded_digest(cid: str) -> None:
    entry = _staging()["candidates"][cid]
    raw = (ROOT / entry["preview"]).read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", raw[16:24])
    assert width >= 800 and height >= 400
    assert entry["preview_sha256"] == hashlib.sha256(raw).hexdigest()
    assert entry["preview_bytes"] == len(raw)


def test_staging_hashes_cover_every_committed_drop_asset() -> None:
    staged = _staging()["files"]
    assert len(staged) == 14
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
    assert on_disk == set(staged)
    for cid in CANDIDATE_IDS:
        generator = _staging()["candidates"][cid]["generator"]
        assert generator["committed"] is False and generator["executed"] is False
        assert re.fullmatch(r"[0-9a-f]{64}", generator["sha256"])
        assert not list(_candidate(cid).rglob("*.py"))


def test_text_assets_are_brand_free_and_texture_free() -> None:
    for cid in CANDIDATE_IDS:
        for path in _candidate(cid).rglob("*"):
            if not path.is_file() or path.suffix in {".stl", ".glb", ".png"}:
                continue
            text = path.read_text(encoding="utf-8")
            assert BRAND_RE.search(text) is None, path
            assert "http://" not in text and "https://" not in text, path
            assert not re.search(r"\.(png|jpe?g|tga|exr)\b", text), path
    assert _staging()["clean_room_attestation"]
