"""The drawn grip and the solved-on grip are one definition (issue #15185).

Offline and mock-free: read the shipped settings, build the mesh, recompute the
residual against the solver's own distance function.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.model_appearance.hand_backends.golf_grip import load_golf_grip
from src.shared.python.model_appearance.hand_backends.posing import cylinder_distance
from src.shared.python.model_appearance.hand_backends.tapered_grip import (
    TaperedGripProfile,
)
from src.shared.python.model_appearance.hand_backends.tapered_grip_render_mesh_15185 import (
    CONFIG_DIR,
    GripRenderMesh,
    GripRenderMeshConfig,
    analytical_grip_sdf,
    build_tapered_grip_render_mesh,
    load_grip_render_mesh_config,
    verify_mesh_sdf_parity,
)

pytestmark = pytest.mark.unit

MODULE_PATH = (
    Path(__file__).resolve().parents[4]
    / "src/shared/python/model_appearance/hand_backends/"
    "tapered_grip_render_mesh_15185.py"
)
_PROFILE = load_golf_grip().to_tapered_profile()
_STATION_M = float(GripSpec.legacy().lead_below_butt_m)
_RADIUS_M = 0.010917
_SPAN_M = _PROFILE.length_m + _PROFILE.butt_cap_height_m
_TYPES: tuple[Any, ...] = (True, np.bool_(False), None, "0.011")
_RANGES_M: tuple[Any, ...] = (float("nan"), float("inf"), -0.001)
_FIELDS = ("grip_radius_m", "below_butt_m", "radial_segments", "axial_segments")
_TESSELLATION_KEYS = ("grip_radial_segments", "grip_axial_segments")
_REJECTIONS: list[tuple[str, Any, type[Exception]]] = (
    [(f, v, TypeError) for f in _FIELDS for v in _TYPES]
    + [(f, v, TypeError) for f in _FIELDS[2:] for v in (32.5, [32])]
    + [(f, v, ValueError) for f in _FIELDS[:2] for v in _RANGES_M]
    + [
        ("grip_radius_m", 0.0, ValueError),
        ("radial_segments", 7, ValueError),
        ("axial_segments", 1, ValueError),
    ]
)


def _settings(**overrides: Any) -> GripRenderMeshConfig:
    base: dict[str, Any] = {
        "grip_radius_m": _RADIUS_M,
        "below_butt_m": _STATION_M,
        "radial_segments": 32,
        "axial_segments": 12,
    }
    return GripRenderMeshConfig(**{**base, **overrides})


def _mesh(profile: TaperedGripProfile = _PROFILE, **overrides: Any):
    cfg = _settings(**overrides)
    return build_tapered_grip_render_mesh(profile, cfg), cfg


def _rho(mesh: GripRenderMesh) -> np.ndarray:
    return np.hypot(mesh.vertices_m[:, 0], mesh.vertices_m[:, 1])


def _volume(mesh: GripRenderMesh) -> float:
    tri = mesh.vertices_m[mesh.triangle_indices]
    side = np.cross(tri[:, 1], tri[:, 2])
    return float(np.einsum("ij,ij->i", tri[:, 0], side).sum() / 6.0)


@pytest.mark.parametrize(("field", "bad", "guard"), _REJECTIONS)
def test_an_unusable_setting_is_refused_before_it_reaches_the_mesh(
    field: str, bad: object, guard: type[Exception]
) -> None:
    with pytest.raises(guard, match="m|segments"):
        _settings(**{field: bad})


def test_a_station_past_the_butt_is_refused_before_any_mesh_is_built() -> None:
    cfg = _settings(below_butt_m=_PROFILE.length_m + 0.05)
    with pytest.raises(ValueError, match="grip"):
        build_tapered_grip_render_mesh(_PROFILE, cfg)


def _quality() -> dict[str, Any]:
    return json.loads((CONFIG_DIR / "hand_visual_quality.json").read_text("utf-8"))


def _quality_with(**overrides: Any) -> dict[str, Any]:
    """The shipped quality settings with these tessellation keys replaced."""
    return {**_quality(), **overrides}


def test_a_missing_radius_setting_is_refused_by_name() -> None:
    slimmed = {k: v for k, v in _quality().items() if k != "grip_radius_m"}
    with pytest.raises(ValueError, match="grip_radius_m"):
        load_grip_render_mesh_config(_STATION_M, quality=slimmed)


def test_the_shipped_settings_drive_the_mesh_without_a_source_literal() -> None:
    shipped = _quality()
    cfg = load_grip_render_mesh_config(_STATION_M, quality=shipped)
    assert cfg == load_grip_render_mesh_config(_STATION_M) == _settings()
    assert cfg.grip_radius_m == shipped["grip_radius_m"] == _RADIUS_M
    assert load_grip_render_mesh_config(_STATION_M, 0.013).grip_radius_m == 0.013
    assert (cfg.radial_segments, cfg.axial_segments) == (
        shipped["grip_radial_segments"],
        shipped["grip_axial_segments"],
    )


@pytest.mark.parametrize(
    ("key", "value"), [("grip_radial_segments", 20), ("grip_axial_segments", 6)]
)
def test_the_settings_choose_how_finely_the_grip_is_drawn(key: str, value: int) -> None:
    """Each tessellation key moves its own field; the other one stays shipped."""
    cfg = load_grip_render_mesh_config(
        _STATION_M, quality=_quality_with(**{key: value})
    )
    field = key.removeprefix("grip_")
    other = "axial_segments" if field == "radial_segments" else "radial_segments"
    assert getattr(cfg, field) == value
    assert getattr(cfg, other) == _quality()[f"grip_{other}"]


@pytest.mark.parametrize("key", _TESSELLATION_KEYS)
def test_a_missing_tessellation_setting_is_refused_by_name(key: str) -> None:
    slimmed = {k: v for k, v in _quality().items() if k != key}
    with pytest.raises(ValueError, match=key):
        load_grip_render_mesh_config(_STATION_M, quality=slimmed)


_NON_WHOLE_TESSELLATION = _TYPES + (32.5, [32], float("nan"), float("inf"))
_SETTING_REJECTIONS: list[tuple[str, Any, type[Exception]]] = [
    (key, bad, TypeError)
    for key in _TESSELLATION_KEYS
    for bad in _NON_WHOLE_TESSELLATION
] + [
    ("grip_radial_segments", 7, ValueError),
    ("grip_axial_segments", 1, ValueError),
]


@pytest.mark.parametrize(("key", "bad", "guard"), _SETTING_REJECTIONS)
def test_an_unusable_tessellation_setting_is_refused_before_the_mesh(
    key: str, bad: object, guard: type[Exception]
) -> None:
    with pytest.raises(guard, match=key):
        load_grip_render_mesh_config(_STATION_M, quality=_quality_with(**{key: bad}))


@pytest.mark.parametrize(("radial", "axial"), [(8, 2), (64, 24)])
def test_the_setting_reaches_the_drawn_surface_and_the_gate_holds_there(
    radial: int, axial: int
) -> None:
    """Not an unwired seam: the counts change the geometry the gate measures."""
    cfg = load_grip_render_mesh_config(
        _STATION_M,
        quality=_quality_with(grip_radial_segments=radial, grip_axial_segments=axial),
    )
    mesh = build_tapered_grip_render_mesh(_PROFILE, cfg)
    rings = axial + 1 + max(4, axial // 2)
    assert mesh.vertices_m.shape == (rings * radial + 2, 3)
    assert mesh.triangle_indices.shape == (2 * rings * radial, 3)
    assert verify_mesh_sdf_parity(mesh, _PROFILE, cfg) <= 1e-11 * _SPAN_M


def test_the_config_has_no_default_tessellation_to_drift_from_the_settings() -> None:
    """The counts arrive from the settings or nowhere, so nothing can drift (#15185)."""
    defaulted = [
        field.name
        for field in dataclasses.fields(GripRenderMeshConfig)
        if field.default is not dataclasses.MISSING
        or field.default_factory is not dataclasses.MISSING
    ]
    assert not defaulted
    tree = ast.parse(MODULE_PATH.read_text("utf-8"))
    config = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "GripRenderMeshConfig"
    )
    assert not [
        node.target.id
        for node in config.body
        if isinstance(node, ast.AnnAssign) and node.value is not None
    ]


def test_the_mesh_is_one_watertight_shell_on_the_solver_obstacle() -> None:
    mesh, cfg = _mesh()
    rings = cfg.axial_segments + 1 + max(4, cfg.axial_segments // 2)
    assert mesh.vertices_m.shape == (rings * cfg.radial_segments + 2, 3)
    assert mesh.triangle_indices.shape == (2 * rings * cfg.radial_segments, 3)
    assert mesh.vertices_m.dtype == np.float64
    assert mesh.triangle_indices.dtype == np.int32
    np.testing.assert_allclose(np.linalg.norm(mesh.vertex_normals, axis=1), 1, 1e-9)
    assert float(mesh.vertices_m[:, 2].min()) == pytest.approx(
        -cfg.below_butt_m, abs=1e-12
    )
    assert _volume(mesh) > 0.0

    phi = analytical_grip_sdf(_PROFILE, cfg)(mesh.vertices_m)
    ring = _rho(mesh) > 0.0
    np.testing.assert_allclose(phi[ring], 0.0, atol=1e-9 * _SPAN_M)
    np.testing.assert_allclose(
        np.sort(mesh.vertices_m[~ring, 2]),
        [-cfg.below_butt_m, _PROFILE.length_m - mesh.cap_edge_m],
        atol=1e-12,
    )
    assert verify_mesh_sdf_parity(mesh, _PROFILE, cfg) <= 1e-11 * _SPAN_M
    assert float(_rho(mesh).max()) == pytest.approx(
        _PROFILE.butt_radius_m + _PROFILE.butt_cap_flare_m + mesh.radius_offset_m,
        abs=1e-12,
    )

    # Independent oracle: central difference of the obstacle the hand is solved on.
    sdf = analytical_grip_sdf(_PROFILE, cfg)
    points = mesh.vertices_m[ring]
    grad = np.stack(
        [(sdf(points + d) - sdf(points - d)) / 2e-7 for d in 1e-7 * np.eye(3)], axis=1
    )
    grad /= np.linalg.norm(grad, axis=1, keepdims=True)
    cos = np.einsum("ij,ij->i", mesh.vertex_normals[ring], grad)
    assert float(cos.min()) > 1.0 - 1e-4  # slack for the shaft/flare kink
    centre_m = float(mesh.vertices_m[:, 2].mean())
    for row, normal in zip(
        mesh.vertices_m[~ring], mesh.vertex_normals[~ring], strict=True
    ):
        away = math.copysign(1.0, float(row[2]) - centre_m)
        np.testing.assert_allclose(normal, [0.0, 0.0, away], atol=1e-12)


def test_a_constant_profile_still_draws_todays_uniform_tube() -> None:
    """The issue's equivalence: an untapered profile is today's constant grip."""
    tube = TaperedGripProfile(
        butt_radius_m=_RADIUS_M,
        tip_radius_m=_RADIUS_M,
        length_m=_PROFILE.length_m,
        butt_cap_height_m=_PROFILE.butt_cap_height_m,
        butt_cap_flare_m=0.0,
    )
    mesh, cfg = _mesh(tube)
    ring = _rho(mesh) > 0.0
    np.testing.assert_allclose(_rho(mesh)[ring], cfg.grip_radius_m, atol=1e-12)
    assert mesh.mouth_radius_m == pytest.approx(cfg.grip_radius_m, abs=1e-12)
    polygon_m2 = 0.5 * cfg.radial_segments * math.sin(2 * math.pi / cfg.radial_segments)
    assert _volume(mesh) == pytest.approx(
        polygon_m2 * cfg.grip_radius_m**2 * _SPAN_M, rel=1e-11
    )
    np.testing.assert_allclose(
        analytical_grip_sdf(tube, cfg)(mesh.vertices_m[ring]),
        cylinder_distance(cfg.grip_radius_m, 0.0)(mesh.vertices_m[ring]),
        atol=1e-12,
    )
    assert verify_mesh_sdf_parity(mesh, tube, cfg) <= 1e-11 * _SPAN_M


@pytest.mark.parametrize(
    ("cut", "expect"),
    [
        ("push", r"worst surface \d\.\d{3}e-03 m"),
        ("hole", r"3 untwinned"),
        ("inverted", r"volume -\d\.\d{3}e"),
        ("tight", r"of 1\.000e-20 m allowed"),
        ("crown", r"closure 3\.000e-03 m off station"),
        ("duplicate", r"Euler characteristic 1218"),
        ("nan", r"non-finite vertex"),
        ("inf", r"non-finite vertex"),
    ],
)
def test_the_gate_refuses_a_mesh_that_is_not_the_grip(cut: str, expect: str) -> None:
    """Every breach names the gate that caught it, so no guard can sit inert."""
    mesh, cfg = _mesh()
    faces = mesh.triangle_indices
    kwargs: dict[str, Any] = {}
    broken = mesh
    if cut == "push":
        vertices = mesh.vertices_m.copy()
        vertices[np.flatnonzero(_rho(mesh) > 0.0)[0], 0] += 0.004
        broken = dataclasses.replace(mesh, vertices_m=vertices)
    elif cut == "crown":
        vertices = mesh.vertices_m.copy()
        closures = np.flatnonzero(_rho(mesh) == 0.0)
        vertices[closures[np.argmin(vertices[closures, 2])], 2] -= 0.003
        broken = dataclasses.replace(mesh, vertices_m=vertices)
    elif cut in ("nan", "inf"):
        vertices = mesh.vertices_m.copy()
        vertices[np.flatnonzero(_rho(mesh) == 0.0)[0], 2] = (
            np.nan if cut == "nan" else np.inf
        )
        broken = dataclasses.replace(mesh, vertices_m=vertices)
    elif cut == "duplicate":
        broken = dataclasses.replace(mesh, triangle_indices=np.tile(faces, (2, 1)))
    elif cut == "hole":
        broken = dataclasses.replace(mesh, triangle_indices=faces[:-1])
    elif cut == "inverted":
        flipped = np.ascontiguousarray(faces[:, ::-1], dtype=np.int32)
        broken = dataclasses.replace(mesh, triangle_indices=flipped)
    else:
        kwargs = {"tol_m": 1e-20}
    with pytest.raises(ValueError, match=expect):
        verify_mesh_sdf_parity(broken, _PROFILE, cfg, **kwargs)


def test_the_module_holds_no_asserts_prints_or_gui_imports() -> None:
    """Zero ``assert`` and no ``__debug__`` read: the guards survive ``python -O``."""
    source = MODULE_PATH.read_text("utf-8")
    nodes = list(ast.walk(ast.parse(source)))
    calls = [n.func for n in nodes if isinstance(n, ast.Call)]
    assert not [n for n in nodes if isinstance(n, ast.Assert)]
    assert not any(isinstance(f, ast.Name) and f.id == "print" for f in calls)
    assert "PyQt6" not in source and "__debug__" not in source
