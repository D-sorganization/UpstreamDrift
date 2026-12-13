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
import math
import re
from pathlib import Path

import numpy as np
import pytest

from tests.fixtures.club_head_meshes import (
    BRAND_RE,
    is_closed,
    read_stl_triangles,
    welded,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
CANDIDATES = ROOT / "assets" / "club_heads" / "candidates"
STAGING = CANDIDATES / "STAGING.json"
CANONICAL_XML = ROOT / "assets" / "club_heads" / "driver-head-460cc.xml"
ASSET_IDS = ("sand_wedge_56", "blade_putter")


def _rev2() -> dict:
    assert STAGING.is_file(), "staging manifest is missing"
    staging = json.loads(STAGING.read_text(encoding="utf-8"))
    assert "wedge_putter_rev2" in staging, "rev2 staging section is missing"
    return staging["wedge_putter_rev2"]


def _asset(aid: str) -> Path:
    return CANDIDATES / aid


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
        tris = read_stl_triangles(_asset(aid) / "meshes" / f"{material}.stl")
        assert len(tris) == triangles, f"{aid}/{material} triangle count drifted"
        _, faces = welded(tris)
        assert is_closed(faces), f"{aid}/{material} is not a closed manifold"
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
    body = read_stl_triangles(_asset(aid) / "meshes" / f"{body_material}.stl").reshape(
        -1, 3
    )
    span = np.ptp(body, axis=0)
    assert body_span_x_m[0] <= span[0] <= body_span_x_m[1]  # blade plus hosel, metres
    assert span[1] < 0.04 and span[2] < 0.07  # head depth/height, metres
    assert abs(span[0] - spec["blade_mm"] / 1000.0) < 0.03  # mm spec, converted
    all_verts = np.concatenate(
        [
            read_stl_triangles(_asset(aid) / "meshes" / f"{m}.stl").reshape(-1, 3)
            for m in spec["materials"]
        ]
    )
    full_span = np.ptp(all_verts, axis=0)
    assert 0.12 <= full_span[0] <= 0.17  # blade plus laid-back shaft stub
    assert 0.02 <= full_span[1] <= 0.04
    assert 0.12 <= full_span[2] <= 0.17  # shaft stub rises in +Z


@pytest.mark.parametrize(
    ("aid", "face_material", "face_horizontal_xy"),
    [
        ("sand_wedge_56", "recessed_groove_dark", (0.0, -1.0)),
        ("blade_putter", "cnc_milled_putter_face", (0.0, 1.0)),
    ],
)
def test_recorded_loft_and_frame_match_measured_geometry(
    aid: str, face_material: str, face_horizontal_xy: tuple[float, float]
) -> None:
    """Derive loft from mesh vertices, not from manifest literals (B1 regression).

    Loft is ``asin(|n_face,z|)`` of the scoreline/face patch plane measured
    against the head's own flat sole facet set, so the recorded ``loft_deg``
    must reproduce the staged geometry within 1.5 deg.
    """
    spec = _rev2()["assets"][aid]
    face = read_stl_triangles(_asset(aid) / "meshes" / f"{face_material}.stl")
    plane = face.reshape(-1, 3) - face.reshape(-1, 3).mean(0)
    n_face = np.linalg.svd(plane)[2][-1]
    measured_loft = math.degrees(math.asin(min(1.0, abs(n_face[2]))))
    assert abs(measured_loft - spec["loft_deg"]) <= 1.5, (
        f"{aid} records loft {spec['loft_deg']} deg but the staged face plane "
        f"measures {measured_loft:.2f} deg off its sole"
    )
    horizontal = n_face[:2] / np.linalg.norm(n_face[:2])
    assert np.allclose(horizontal, face_horizontal_xy, atol=0.05), (
        f"{aid} face normal runs along {horizontal.round(2)}, which the "
        f"recorded frame axis map must state"
    )

    sole = read_stl_triangles(
        _asset(aid) / "meshes" / "tungsten_sole_weight.stl"
    ).reshape(-1, 3, 3)
    cross = np.cross(sole[:, 1] - sole[:, 0], sole[:, 2] - sole[:, 0])
    nn = cross / np.linalg.norm(cross, axis=1, keepdims=True)
    down = nn[:, 2] < -0.995
    assert down.any(), f"{aid} sole weight has no down-facing facet set"
    assert float(np.ptp(sole[down][:, :, 2])) < 1e-4, (
        f"{aid} sole facet set is not a flat horizontal reference"
    )
    if "bounce_deg" in spec:
        measured_bounce = math.degrees(math.acos(abs(nn[down, 2].mean())))
        assert abs(measured_bounce - spec["bounce_deg"]) <= 1.5, (
            f"{aid} records bounce {spec['bounce_deg']} deg but its sole "
            f"measures {measured_bounce:.2f} deg"
        )

    frame = spec["frame"]
    for key in ("units", "x_axis", "y_axis", "z_axis", "origin"):
        assert key in frame, f"{aid} frame must record the axis map ({key} missing)"


def test_specs_match_measured_geometry() -> None:
    assets = _rev2()["assets"]
    wedge, putter = assets["sand_wedge_56"], assets["blade_putter"]
    # Wedge angles are the realized mesh values (see spec_basis): the drop's
    # 56/10 deg intent is contradicted by the staged geometry.
    assert (wedge["loft_deg"], wedge["lie_deg"], wedge["bounce_deg"]) == (
        24.0,
        64.0,
        0.0,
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
