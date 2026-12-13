"""Contract tests for staged wedge and putter rev2 assets (UD #16387).

The Gemini Tasks rev2 drop supplies two brand-free clean-room clubs,
``sand_wedge_56`` and ``blade_putter``, staged under
``assets/club_heads/candidates`` for owner visual review only. Per-material
OBJ sub-meshes from the drop (millimetres) are converted losslessly to
binary STL in metres, mirroring the driver-candidate staging pattern. The
canonical driver head ``driver-head-460cc.xml`` stays strictly untouched
and nothing here is wired into the canonical MuJoCo golfer assembly.
Dropped generator scripts are never imported or executed.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
CANDIDATES = ROOT / "assets" / "club_heads" / "candidates"
STAGING = CANDIDATES / "STAGING.json"
CANONICAL_XML = ROOT / "assets" / "club_heads" / "driver-head-460cc.xml"
ASSET_IDS = ("sand_wedge_56", "blade_putter")
BRAND_RE = re.compile(
    r"callaway|taylormade|titleist|\bping\b|cobra|mizuno|srixon|cleveland|"
    r"wilson|pxg|honma|xxio|nike|adidas|yonex|bridgestone",
    re.IGNORECASE,
)
_STL = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def _rev2() -> dict:
    assert STAGING.is_file(), "staging manifest is missing"
    staging = json.loads(STAGING.read_text(encoding="utf-8"))
    assert "wedge_putter_rev2" in staging, "rev2 staging section is missing"
    return staging["wedge_putter_rev2"]


def _asset(aid: str) -> Path:
    return CANDIDATES / aid


def _read_stl(path: Path) -> np.ndarray:
    assert path.is_file(), f"staged mesh is missing: {path}"
    raw = path.read_bytes()
    count = int(struct.unpack("<I", raw[80:84])[0])
    assert len(raw) == 84 + count * _STL.itemsize, f"truncated STL: {path}"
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


def test_rev2_is_staging_only_and_the_canonical_driver_is_held() -> None:
    rev2 = _rev2()
    assert rev2["staging_only"] is True
    assert rev2["canonical_driver_modified"] is False
    assert rev2["promoted_to_canonical"] is False
    assert rev2["status"] == "pending_owner_visual_approval"
    assert set(rev2["assets"]) == set(ASSET_IDS)
    canonical = CANONICAL_XML.read_text(encoding="utf-8")
    assert "candidates" not in canonical
    assert not any(aid in canonical for aid in ASSET_IDS)
    assert "wedge_putter_rev2" not in canonical


@pytest.mark.parametrize("aid", ASSET_IDS)
def test_per_material_meshes_are_closed_and_match_source_counts(aid: str) -> None:
    spec = _rev2()["assets"][aid]
    total = 0
    for material, triangles in spec["part_triangles"].items():
        tris = _read_stl(_asset(aid) / "meshes" / f"{material}.stl")
        assert len(tris) == triangles, f"{aid}/{material} triangle count drifted"
        _, faces = _welded(tris)
        assert _is_closed(faces), f"{aid}/{material} is not a closed manifold"
        total += len(tris)
    assert total == spec["triangle_count"]
    assert spec["textures_used"] == 0 and spec["brand_free_verified"] is True
    assert set(spec["part_triangles"]) == set(spec["materials"])


@pytest.mark.parametrize(
    ("aid", "body_material", "body_span_x_m"),
    [
        ("sand_wedge_56", "satin_304_stainless", (0.085, 0.105)),
        ("blade_putter", "brushed_303_stainless", (0.100, 0.130)),
    ],
)
def test_assets_are_in_metres_with_expected_spans(
    aid: str, body_material: str, body_span_x_m: tuple[float, float]
) -> None:
    spec = _rev2()["assets"][aid]
    body = _read_stl(_asset(aid) / "meshes" / f"{body_material}.stl").reshape(-1, 3)
    span = np.ptp(body, axis=0)
    assert body_span_x_m[0] <= span[0] <= body_span_x_m[1]  # blade plus hosel, metres
    assert span[1] < 0.04 and span[2] < 0.07  # head depth/height, metres
    assert abs(span[0] - spec["blade_mm"] / 1000.0) < 0.03  # mm spec, converted
    all_verts = np.concatenate(
        [
            _read_stl(_asset(aid) / "meshes" / f"{m}.stl").reshape(-1, 3)
            for m in spec["materials"]
        ]
    )
    full_span = np.ptp(all_verts, axis=0)
    assert 0.12 <= full_span[0] <= 0.17  # blade plus laid-back shaft stub
    assert 0.02 <= full_span[1] <= 0.04
    assert 0.12 <= full_span[2] <= 0.17  # shaft stub rises in +Z


def test_specs_match_rev2_drop() -> None:
    assets = _rev2()["assets"]
    wedge, putter = assets["sand_wedge_56"], assets["blade_putter"]
    assert (wedge["loft_deg"], wedge["lie_deg"], wedge["bounce_deg"]) == (
        56.0,
        64.0,
        10.0,
    )
    assert wedge["blade_mm"] == 74
    assert (wedge["vertex_count"], wedge["triangle_count"]) == (752, 1420)
    assert (putter["loft_deg"], putter["lie_deg"]) == (3.5, 71.0)
    assert putter["blade_mm"] == 114
    assert (putter["vertex_count"], putter["triangle_count"]) == (362, 636)


def test_staging_hashes_cover_every_rev2_asset() -> None:
    staging = json.loads(STAGING.read_text(encoding="utf-8"))
    rev2_files = {
        rel: entry
        for rel, entry in staging["files"].items()
        if rel.startswith((*ASSET_IDS, "wedge_putter_rev2"))
    }
    assert len(rev2_files) == 13  # 5 + 7 material STLs + preview sheet
    for rel, entry in rev2_files.items():
        raw = (CANDIDATES / rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"], rel
        assert len(raw) == entry["bytes"], rel
    on_disk = {
        p.relative_to(CANDIDATES).as_posix()
        for aid in ASSET_IDS
        for p in _asset(aid).rglob("*")
        if p.is_file()
    }
    assert on_disk == {
        rel for rel in rev2_files if not rel.startswith("wedge_putter_rev2")
    }
    assert _rev2()["generator"]["committed"] is False
    assert _rev2()["generator"]["executed"] is False
    assert re.fullmatch(r"[0-9a-f]{64}", _rev2()["generator"]["sha256"])
    for aid in ASSET_IDS:
        assert not list(_asset(aid).rglob("*.py"))
        assert not list(_asset(aid).rglob("*.obj"))
        assert not list(_asset(aid).rglob("*.mtl"))


def test_preview_sheet_is_a_png_with_recorded_digest() -> None:
    rev2 = _rev2()
    raw = (CANDIDATES / "wedge_putter_rev2" / "preview_iter2.png").read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert rev2["preview_sha256"] == hashlib.sha256(raw).hexdigest()
    assert rev2["preview_bytes"] == len(raw)


def test_rev2_text_is_brand_free() -> None:
    assert BRAND_RE.search(json.dumps(_rev2())) is None
