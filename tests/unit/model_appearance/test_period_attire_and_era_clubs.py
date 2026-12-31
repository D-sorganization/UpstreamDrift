"""Period attire presets, tie/sock skins, era clubs, and physics invariance (#16432)."""

from __future__ import annotations

import copy
import functools
import json
from typing import Any

import defusedxml.ElementTree as ET
import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python import body_skin_layer as skin_layer
from src.engines.physics_engines.mujoco.python import full_body_mjcf as exporter
from src.shared.python.model_appearance import (
    body_skin_attire as attire,
    body_skin_export as export,
    body_skin_period as period,
    document_from_dict,
    library,
)
from src.shared.python.model_appearance.body_skin_dress import Layer
from src.shared.python.motion_matching import club_models
from tests.unit.motion_matching.test_mujoco_body_skin import (
    ADDRESS,
    SPEC,
    SWING,
    _plain_xml,
)

mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit
NEW_PRESETS = (
    "classic_1920s_knickers",
    "sunday_red_2000",
    "classic_1940s_pro",
    "classic_tour_polo",
    "modern_tour_athletic",
)


TIE_PRESETS = ("classic_1920s_knickers", "classic_1940s_pro")
KNICKERS = "classic_1920s_knickers"
WORN = ("shirt", "trousers", "collar", "belt", "placket", "buttons")
SECTORS = 12  # of 30 degrees about the shank
SHOE_OVERLAP_MM, LEVEL_MM, TIE_WIDTH_MM = 5.0, 2.0, 1.5


@functools.cache
def _export(
    name: str, glove: str = "none", club: club_models.ClubSpec | None = None
) -> str:
    spec = copy.deepcopy(club_models.apply_club(SPEC, club) if club else SPEC)
    spec["subject"] |= {
        "body_visual_backend": export.SKINNED_BACKEND,
        "body_attire": name,
    }
    doc = {"schema_version": "appearance-v1", "glove": glove}
    return exporter.export_full_body_mjcf(
        json.dumps(spec).encode(), appearance=document_from_dict(doc)
    )[0]


def _material(xml: str, name: str) -> dict[str, str]:
    root = ET.fromstring(xml)
    skin = next(s for s in root.iter("skin") if s.get("name") == f"body_skin_{name}")
    wanted = skin.get("material")
    return next(m.attrib for m in root.iter("material") if m.get("name") == wanted)


def _rgba(xml: str, name: str) -> tuple[float, ...]:
    return tuple(float(v) for v in _material(xml, name)["rgba"].split())


def _assert_same_physics(plain: Any, xml: str, *skins: str) -> None:
    """``xml`` draws ``skins`` and rolls out bit for bit as ``plain``."""
    dressed = mujoco.MjModel.from_xml_string(xml)
    names = {dressed.skin(i).name for i in range(dressed.nskin)}
    assert {f"body_skin_{n}" for n in skins} <= names
    assert np.array_equal(dressed.body_mass, plain.body_mass)
    assert np.array_equal(dressed.body_inertia, plain.body_inertia)
    base = {plain.geom(i).name for i in range(plain.ngeom)} - {""}
    assert skin_layer.colliding_visual_geoms(dressed, base) == []
    digest = skin_layer.seeded_rollout_digest
    assert digest(plain) == digest(dressed)


@functools.cache
def _knickers() -> Any:
    return mujoco.MjModel.from_xml_string(_export(KNICKERS))


def _posed(swing: str, side: str) -> tuple[Any, dict[str, tuple[Any, Any]]]:
    """The 1920s golfer's data and one leg's skins at a stored swing keyframe.

    The knees nearly meet at impact, so a skin is split into its legs at rest.
    """
    model = _knickers()
    data = mujoco.MjData(model)
    for joint, value in ADDRESS.items():
        data.qpos[model.joint(joint).qposadr[0]] = value
    for joint, change in SWING[swing].items():
        data.qpos[model.joint(joint).qposadr[0]] += change
    mujoco.mj_forward(model, data)
    legs = {}
    for name, (points, faces) in skin_layer.posed_skin_layers(model, data).items():
        skin = model.skin(name)
        first, count = int(skin.vertadr[0]), int(skin.vertnum[0])
        left = model.skin_vert[first : first + count, 1] > 0.0
        mine = left if side == "l" else ~left
        legs[name.removeprefix("body_skin_")] = points, faces[mine[faces].all(axis=1)]
    return data, legs


def _on_edges(points: Any, faces: Any) -> Any:
    """Points along every edge, so that a coarse mesh leaves no sector empty."""
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    return np.vstack([a + s * (b - a) for s in np.linspace(0.0, 1.0, 9)])


def _about_shank(data: Any, side: str, points: Any) -> tuple[Any, Any, Any]:
    """Millimetres below the knee, sector and outward ray of ``points``' leg."""
    knee, ankle = data.body(f"tibia_{side}").xpos, data.body(f"talus_{side}").xpos
    length = np.linalg.norm(ankle - knee)
    down = (ankle - knee) / length
    along = (points - knee) @ down
    off = points - knee - np.outer(along, down)
    radius = np.linalg.norm(off, axis=1)
    x = np.cross(down, [0.0, 0.0, 1.0])
    x = x / np.linalg.norm(x)
    turn = np.arctan2(off @ np.cross(down, x), off @ x) / (2.0 * np.pi) + 0.5
    along = np.where((along > 0.2 * length) & (radius < 0.12), along, np.nan)
    sector = np.minimum((turn * SECTORS).astype(int), SECTORS - 1)
    return 1.0e3 * along, sector, off / np.maximum(radius, 1e-9)[:, None]


def _by_sector(pick: Any, along: Any, sector: Any) -> Any:
    return np.array([pick(along[sector == k]) for k in range(SECTORS)])


def _shoe(data: Any, side: str) -> Any:
    model = _knickers()
    shoe = next(
        g
        for g in range(model.ngeom)
        if model.body(model.geom_bodyid[g]).name == f"calcn_{side}"
        and "garment" in model.geom(g).name
    )
    mesh = int(model.geom_dataid[shoe])
    first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    start, faces = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
    upper = (
        model.mesh_vert[first : first + count] @ data.geom_xmat[shoe].reshape(3, 3).T
    )
    return _on_edges(
        upper + data.geom_xpos[shoe], model.mesh_face[start : start + faces]
    )


def _covered(starts: Any, rays: Any, points: Any, faces: Any) -> Any:
    """Whether each ray meets the surface ahead of its start."""
    corner = points[faces[:, 0]]
    first, second = (points[faces[:, k]] - corner for k in (1, 2))
    found = np.zeros(len(starts), dtype=bool)
    for row, (start, ray) in enumerate(zip(starts, rays, strict=True)):
        across = np.cross(ray, second)
        scale = np.einsum("ij,ij->i", first, across)
        scale = np.where(np.abs(scale) > 1e-18, scale, np.inf)
        offset = start - corner
        u = np.einsum("ij,ij->i", offset, across) / scale
        around = np.cross(offset, first)
        v = around @ ray / scale
        reach = np.einsum("ij,ij->i", second, around) / scale
        found[row] = ((u >= 0) & (v >= 0) & (u + v <= 1) & (reach > 0)).any()
    return found


def test_all_period_attire_presets_and_default_load() -> None:
    s = attire.load_attire_settings()
    assert s.default == "tipped_polo" and {"tipped_polo", *NEW_PRESETS} <= set(
        s.attires
    )
    k = s.attire("classic_1920s_knickers")
    assert k.tie is not None and k.socks is not None
    assert (k.sleeve_fraction, k.trouser_end_fraction) == (0.88, 0.56)
    assert s.worn_dress_overrides(attire.NO_ATTIRE) == {}


@pytest.mark.parametrize("name", NEW_PRESETS)
def test_every_period_preset_is_worn_without_changing_physics(name: str) -> None:
    chosen = attire.load_attire_settings().attire(name)
    skins = WORN
    skins += ("tie", "tie_knot") if chosen.tie else ()
    skins += ("socks", "sock_cuff") if chosen.socks else ()
    plain = mujoco.MjModel.from_xml_string(_plain_xml())
    _assert_same_physics(plain, _export(name), *skins)


def test_classic_1920s_knickers_colours() -> None:
    xml = _export(KNICKERS)
    assert _rgba(xml, "shirt")[0] > 0.9
    assert _rgba(xml, "tie")[0] > 0.35 > _rgba(xml, "tie")[1]


@pytest.mark.parametrize("side", ["l", "r"])
@pytest.mark.parametrize("swing", sorted(SWING))
def test_socks_end_level_inside_the_shoe_all_the_way_round(
    swing: str, side: str
) -> None:
    """Cut from the stored leg's ragged rim, they ended 13 to 36 mm above it."""
    data, posed = _posed(swing, side)
    along, sector, _ = _about_shank(data, side, _on_edges(*posed["socks"]))
    end = _by_sector(np.nanmax, along, sector)
    top = _by_sector(np.nanmin, *_about_shank(data, side, _shoe(data, side))[:2])
    assert (end - top).min() >= SHOE_OVERLAP_MM
    assert np.ptp(end) <= LEVEL_MM


@pytest.mark.parametrize("side", ["l", "r"])
@pytest.mark.parametrize("swing", sorted(SWING))
def test_sock_cuff_shows_below_the_knicker_hem_and_never_through_it(
    swing: str, side: str
) -> None:
    data, posed = _posed(swing, side)
    cloth, cloth_faces = posed["trousers"]
    along, sector, _ = _about_shank(data, side, _on_edges(cloth, cloth_faces))
    hem = _by_sector(np.nanmax, along, sector)
    along, sector, _ = _about_shank(data, side, _on_edges(*posed["sock_cuff"]))
    top, low = (_by_sector(f, along, sector) for f in (np.nanmin, np.nanmax))
    height = attire.load_attire_settings().attire(KNICKERS).socks.cuff_height_m
    assert (low - hem).min() >= 0.9e3 * height
    assert (top - hem).min() >= -LEVEL_MM
    for name in ("socks", "sock_cuff"):
        points = posed[name][0][np.unique(posed[name][1])]
        along, sector, rays = _about_shank(data, side, points)
        above = along < hem[sector] - LEVEL_MM
        assert name != "socks" or above.any()  # the sock is tucked under the hem
        assert _covered(points[above], rays[above], cloth, cloth_faces).all()


def test_ankle_stubs_wear_the_sock_cloth_only_under_socks() -> None:
    """In the trouser cloth the stub shows as a dark patch on the thin ankle."""
    for name, socks in ((KNICKERS, True), ("classic_1940s_pro", False)):
        xml = _export(name)
        stubs = [
            g.get("material")
            for g in ET.fromstring(xml).iter("geom")
            if "_ankle" in g.get("name", "")
        ]
        assert len(stubs) == 2
        assert (set(stubs) == {"body_skin_socks_cloth"}) is socks


@pytest.mark.parametrize("piece", period.TIE)
@pytest.mark.parametrize("name", TIE_PRESETS)
def test_tie_is_built_as_wide_as_configured(name: str, piece: str) -> None:
    """On the exported shirt: a Delaunay mesh bridged the outline's notches and
    its sideways edge normals made the 48 mm blade 60 mm wide."""
    settings = attire.load_attire_settings().attire(name).tie
    assert settings is not None
    skins = ET.fromstring(_export(name)).iter("skin")
    node = next(s for s in skins if s.get("name") == f"body_skin_{piece}")
    points = np.array(node.get("vertex", "").split(), dtype=float).reshape(-1, 3)
    wanted = period.tie_widths(settings)[piece]
    for sheet in np.split(points, 2):  # the front of the cloth, then its back
        across = sheet[:, 1].reshape(len(wanted), -1)
        assert (np.diff(across, axis=1) > 0.0).all()
        error = 1.0e3 * np.abs(np.ptp(across, axis=1) - wanted)
        assert error.max() <= TIE_WIDTH_MM


def test_socks_need_knicker_hems_and_room_for_the_cuff() -> None:
    socks = attire.load_attire_settings().attire(KNICKERS).socks
    assert socks is not None
    turn = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    ring = 0.05 * np.column_stack([np.cos(turn), np.sin(turn)])
    points = np.vstack([np.column_stack([ring, np.full(12, z)]) for z in (0.3, 0.0)])
    i, j = np.arange(12), np.roll(np.arange(12), -1)
    faces = np.vstack(
        [np.column_stack([i, i + 12, j]), np.column_stack([j, i + 12, j + 12])]
    )
    tube = Layer(points, np.ones((24, 1)), faces)
    with pytest.raises(ValueError, match="two leg hems"):
        period.leg_socks(tube, tube, socks)


def test_sunday_red_2000_lead_glove_975d_physics_invariance() -> None:
    club = club_models.TIGER_2000_975D_X100
    spec = json.dumps(club_models.apply_club(SPEC, club)).encode()
    plain = mujoco.MjModel.from_xml_string(exporter.export_full_body_mjcf(spec)[0])
    xml = _export("sunday_red_2000", glove="lead", club=club)
    _assert_same_physics(plain, xml, "shirt", "placket", "belt")
    assert _rgba(xml, "shirt")[0] > 0.6 and _rgba(xml, "shirt")[1] < 0.15
    assert "glove_white" in xml


def test_era_clubs_and_finishes_preserve_canonical_driver_and_975d() -> None:
    assert club_models.DRIVER.length_m == pytest.approx(1.156)
    assert club_models.TIGER_2000_975D_X100.length_m == pytest.approx(43.5 * 0.0254)
    assert set(club_models.CLUBS) == {"driver", "iron7"}
    expected = {
        "hickory_persimmon_1920s": club_models.HICKORY_PERSIMMON_1920S,
        "classic_persimmon_steel": club_models.CLASSIC_PERSIMMON_STEEL,
        "modern_tour_driver": club_models.MODERN_TOUR_DRIVER,
    }
    for key, spec in expected.items():
        assert club_models.ERA_CLUBS[key] is spec
        assert club_models.apply_club(SPEC, spec)["club"]["length_m"] == pytest.approx(
            spec.length_m
        )
    for f in ("wood_hickory", "persimmon_mahogany", "titanium_975d", "modern_carbon"):
        assert f in library.CLUB_FINISHES and f in library.MATERIALS
    assert "shoe_oxford_twotone" in library.MATERIALS
