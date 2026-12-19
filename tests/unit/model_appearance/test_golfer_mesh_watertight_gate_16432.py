"""Failing-first TDD & DbC tests for Wave A/B/C watertight mesh hygiene. Refs #16432."""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.contracts import ContractViolationError
from src.shared.python.model_appearance.golfer_mesh_watertight_gate import (
    WatertightGeometryPolicy,
    WatertightMeshInput,
    validate_watertight_mesh,
    validate_wave_mesh_batch,
)

SRC_MODULE = (
    Path(__file__).resolve().parents[3]
    / "src/shared/python/model_appearance/golfer_mesh_watertight_gate.py"
)

pytestmark = pytest.mark.unit


def _make_closed_box(
    dx: float = 0.20, dy: float = 0.16, dz: float = 0.24, z_min: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    hx, hy = dx / 2.0, dy / 2.0
    z0, z1 = z_min, z_min + dz
    verts = np.array(
        [
            [-hx, -hy, z0],
            [+hx, -hy, z0],
            [+hx, +hy, z0],
            [-hx, +hy, z0],
            [-hx, -hy, z1],
            [+hx, -hy, z1],
            [+hx, +hy, z1],
            [-hx, +hy, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _make_mesh_input(
    asset_id: str = "tiger_woods_head",
    wave: str = "A",
    asset_kind: str = "head",
    verts: np.ndarray | None = None,
    faces: np.ndarray | None = None,
) -> WatertightMeshInput:
    v, f = _make_closed_box() if verts is None else (verts, faces)
    assert f is not None
    return WatertightMeshInput(
        asset_id=asset_id,
        wave=wave,
        asset_kind=asset_kind,
        coordinate_frame="z_up_rh",
        units="SI_meters",
        vertices_m=v,
        faces=f,
    )


def test_ac01_valid_head_mesh_passes_with_exact_geometry_metrics() -> None:
    mesh = _make_mesh_input()
    v_before = mesh.vertices_m.copy()
    rep = validate_watertight_mesh(mesh)
    assert rep.passed is True
    assert rep.boundary_edge_count == 0
    assert rep.nonmanifold_edge_count == 0
    assert rep.inconsistent_winding_edges == 0
    assert rep.signed_volume_m3 == pytest.approx(0.00768, rel=0.0, abs=1e-12)
    assert rep.min_triangle_area_m2 == pytest.approx(0.016, rel=0.0, abs=1e-12)
    assert rep.extents_m == pytest.approx((0.20, 0.16, 0.24), abs=1e-12)
    np.testing.assert_array_equal(mesh.vertices_m, v_before)


@pytest.mark.parametrize("bad_scalar", [np.nan, np.inf, -np.inf])
def test_ac01_rejects_nonfinite_and_bool_inputs_pre_coercion(bad_scalar: float) -> None:
    v, f = _make_closed_box()
    v_bad = v.copy()
    v_bad[2, 1] = bad_scalar
    with pytest.raises(ContractViolationError):
        validate_watertight_mesh(_make_mesh_input(verts=v_bad, faces=f))

    v_bool = np.ones((8, 3), dtype=np.bool_)
    with pytest.raises(ContractViolationError):
        validate_watertight_mesh(_make_mesh_input(verts=v_bool, faces=f))

    bad_policy = WatertightGeometryPolicy(max_triangles=True)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        validate_watertight_mesh(_make_mesh_input(), policy=bad_policy)


def test_ac02_rejects_open_boundary_and_nonmanifold_degree3_edges() -> None:
    v, f = _make_closed_box()
    with pytest.raises(ContractViolationError, match="(?i)boundary|watertight"):
        validate_watertight_mesh(_make_mesh_input(verts=v, faces=f[:-1]))

    v_fin = np.vstack([v, np.array([[0.0, 0.0, -0.02]], dtype=np.float64)])
    f_fin = np.vstack([f, np.array([[0, 1, 8]], dtype=np.int64)])
    with pytest.raises(ContractViolationError, match="(?i)manifold|degree"):
        validate_watertight_mesh(_make_mesh_input(verts=v_fin, faces=f_fin))


def test_ac03_rejects_inverted_normals_and_mixed_winding() -> None:
    v, f = _make_closed_box()
    with pytest.raises(ContractViolationError, match="(?i)volume|outward|winding"):
        validate_watertight_mesh(_make_mesh_input(verts=v, faces=f[:, [0, 2, 1]]))

    f_mixed = f.copy()
    f_mixed[0] = f_mixed[0, [0, 2, 1]]
    with pytest.raises(ContractViolationError, match="(?i)winding|orientation"):
        validate_watertight_mesh(_make_mesh_input(verts=v, faces=f_mixed))


def test_ac04_rejects_degenerate_zero_and_sliver_triangles() -> None:
    v, f = _make_closed_box()
    v_sliver = v.copy()
    v_sliver[1] = v_sliver[0] + np.array([1e-14, 0.0, 0.0], dtype=np.float64)
    v_sliver[2] = v_sliver[0] + np.array([0.0, 1e-14, 0.0], dtype=np.float64)
    with pytest.raises(ContractViolationError, match="(?i)area|degenerate"):
        validate_watertight_mesh(_make_mesh_input(verts=v_sliver, faces=f))

    f_dup = f.copy()
    f_dup[0] = [0, 0, 1]
    with pytest.raises(ContractViolationError, match="(?i)degenerate|distinct"):
        validate_watertight_mesh(_make_mesh_input(verts=v, faces=f_dup))


def test_ac05_z_up_si_envelope_and_wave_batch_hygiene() -> None:
    v, f = _make_closed_box()
    for bad_verts in (
        v * 10.0,
        v * 1000.0,
        v[:, [0, 2, 1]] - np.array([0.0, 0.0, 0.12]),
    ):
        with pytest.raises(ContractViolationError, match="(?i)envelope|extent|z"):
            validate_watertight_mesh(_make_mesh_input(verts=bad_verts, faces=f))

    hat_v, hat_f = _make_closed_box(dx=0.28, dy=0.22, dz=0.14, z_min=0.16)
    batch = [
        _make_mesh_input("ben_hogan_head", "A", "head"),
        _make_mesh_input("ben_hogan_cap", "A", "headwear", hat_v, hat_f),
        _make_mesh_input("rory_mcilroy_head", "C", "head"),
    ]
    reports = validate_wave_mesh_batch(batch)
    assert set(reports) == {"ben_hogan_head", "ben_hogan_cap", "rory_mcilroy_head"}
    assert all(r.passed for r in reports.values())

    with pytest.raises(ContractViolationError, match="(?i)duplicate"):
        validate_wave_mesh_batch([batch[0], dataclasses.replace(batch[0])])


def test_ac06_src_module_python_o_and_import_hygiene() -> None:
    tree = ast.parse(SRC_MODULE.read_text(encoding="utf-8"), filename=str(SRC_MODULE))
    forbidden = {"PyQt6", "bpy", "bmesh", "makehuman", "mpfb"}
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), "Bare assert forbidden in src/"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print", "print() forbidden in src/"
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] not in forbidden for a in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden
