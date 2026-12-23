"""OpenSim draws one bent club for a chain shaft, not two (#12691, R11).

The render model is the exported ``.osim`` plus the worker's visual parts.
With ``club.shaft.model = "chain"`` the exporter used to attach the whole rigid
club (shaft, grip and head) to the club body while the worker added the chain
pieces and a second head on the link bodies, so the viewer showed a straight
club beside the bent one. These tests read both sources together.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from defusedxml import ElementTree as DET

from src.engines.physics_engines.opensim.python import club_visuals
from src.engines.physics_engines.opensim.python.full_body_osim import (
    clean_osim_body_name,
    export_full_body_osim,
)
from src.shared.python.model_appearance.club_chain_meshes import chain_layout
from src.shared.python.model_appearance.defaults import default_appearance
from src.shared.python.model_appearance.mesh_io import read_stl_bytes
from src.shared.python.motion_matching.club_models import DRIVER
from src.shared.python.motion_matching.club_shaft_chain import (
    apply_shaft_chain,
    build_shaft_chain,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]
SPECS = ROOT / "docs/development/full_body_models"
SEED = SPECS / "evidence/ground_support/anthro_driver_seeds"
#: sha256 of the rigid exports' geometry blocks, measured before the chain fix.
RIGID_GEOMETRY_SHA256 = {
    "driver": "90cdb786e33d94a80ac01e8ced36fac3377cdf9b71238773abcd806a872eb9f0",
    "iron7": "0a7e8d2492691f4581091f726e6fb56b9c6d53fa004033d05f4d000c8abd7b69",
}

#: One drawn club part: ``(body, part label, extent along the shaft in metres)``.
Drawn = tuple[str, str, float]


@pytest.fixture(scope="module")
def chain_spec() -> dict[str, Any]:
    rigid = json.loads((SEED / "full_body_spec_hipcal_scaled.json").read_bytes())
    return apply_shaft_chain(rigid, build_shaft_chain(DRIVER))


def _exported(spec: dict[str, Any]) -> list[Drawn]:
    """Club meshes the exported model itself carries, per OpenSim body."""
    xml, _ = export_full_body_osim(json.dumps(spec).encode())
    out: list[Drawn] = []
    for body in DET.fromstring(xml.replace("::", "__")).iter("Body"):
        for mesh in body.findall("attached_geometry/Mesh"):
            path = club_visuals.GEOMETRY_DIR / mesh.findtext("mesh_file")
            y = read_stl_bytes(path.read_bytes()).vertices[:, 1]
            label = mesh.get("name").removeprefix("club_").removesuffix("_geom")
            out.append((body.get("name"), label, float(y.max() - y.min())))
    return out


def _part_label(path: Path) -> str:
    """``head``, ``grip``, ``shaft`` or ``shaft_link<i>`` of a worker OBJ file."""
    for label in ("head", "grip", "shaft", "lead_hand", "trail_hand"):
        if path.stem.endswith(f"_{label}"):
            return label
    return path.stem[path.stem.index("shaft_link") :]


def _from_worker(spec: dict[str, Any], dressed: bool, directory: Path) -> list[Drawn]:
    """Club meshes the render worker adds, per OpenSim body."""
    from src.tools.native_viewer_export.backends import opensim_worker

    layout = chain_layout(spec)
    assert layout is not None
    appearance = default_appearance() if dressed else None
    out: list[Drawn] = []
    for part in opensim_worker.visual_parts(spec, appearance, directory):
        if part.body not in layout.bodies():
            continue
        body = clean_osim_body_name(part.body)
        if part.geometry != "mesh":
            out.append((body, f"hint_{part.geometry}", 0.0))
            continue
        path = Path(part.params[0])
        rows = [ln.split() for ln in path.read_text("utf-8").splitlines()]
        y = [float(row[2]) for row in rows if row and row[0] == "v"]
        out.append((body, _part_label(path), max(y) - min(y)))
    return out


@pytest.fixture(params=[True, False], ids=["dressed", "plain"])
def drawn(
    request: pytest.FixtureRequest, chain_spec: dict[str, Any], tmp_path: Path
) -> list[Drawn]:
    return _exported(chain_spec) + _from_worker(chain_spec, request.param, tmp_path)


def test_chain_club_has_exactly_one_head_on_the_tip_link(
    drawn: list[Drawn], chain_spec: dict[str, Any]
) -> None:
    tip = clean_osim_body_name(chain_spec["club"]["shaft"]["tip_link"])
    heads = [body for body, label, _ in drawn if label == "head"]
    assert heads == [tip]


def test_chain_club_draws_each_shaft_piece_once_and_no_full_length_shaft(
    drawn: list[Drawn], chain_spec: dict[str, Any]
) -> None:
    layout = chain_layout(chain_spec)
    assert layout is not None
    shafts = [(b, size) for b, label, size in drawn if label.startswith("shaft")]
    bodies = [clean_osim_body_name(b) for b in layout.bodies()]
    assert sorted(b for b, _ in shafts) == sorted(bodies)
    span = -layout.links[0].start_y_m
    assert all(size < 0.5 * span for _, size in shafts), shafts
    assert [b for b, label, _ in drawn if label == "grip"] == [bodies[0]]
    assert not [d for d in drawn if d[1].startswith("hint_")]


def test_chain_export_metadata_lists_only_the_meshes_it_attaches(
    chain_spec: dict[str, Any],
) -> None:
    _, meta = export_full_body_osim(json.dumps(chain_spec).encode())
    assert meta["club_geometry"]["files"] == [
        club_visuals.asset_filename("driver", label)
        for _, label, _ in _exported(chain_spec)
    ]


@pytest.mark.parametrize("club", sorted(RIGID_GEOMETRY_SHA256))
def test_rigid_export_geometry_is_byte_identical(club: str) -> None:
    """Every ``<attached_geometry>`` of the rigid export keeps its exact bytes.

    Only the geometry is pinned: masses and inertias are printed to 17 digits
    and may differ in the last digit between platforms.
    """
    raw = (SPECS / f"full_body_spec_anthro_{club}.json").read_bytes()
    xml, meta = export_full_body_osim(raw)
    blocks = re.findall(
        r"<attached_geometry ?/>|<attached_geometry>.*?</attached_geometry>", xml
    )
    digest = hashlib.sha256("\n".join(blocks).encode()).hexdigest()
    assert digest == RIGID_GEOMETRY_SHA256[club]
    assert meta["club_geometry"]["files"] == [
        club_visuals.asset_filename(club, part) for part in club_visuals.PARTS
    ]
