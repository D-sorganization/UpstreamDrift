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


@pytest.mark.parametrize(
    "field_name",
    [
        "head_extent_bounds_m",
        "hair_extent_bounds_m",
        "headwear_extent_bounds_m",
    ],
)
@pytest.mark.parametrize(
    "bad_bounds",
    [
        ((0.14, 0.26),),
        ((0.14, 0.26), (0.12, 0.22), (0.17, 0.30), (0.10, 0.20)),
        None,
        3,
        "abc",
        ((0.14, 0.26, 0.30), (0.12, 0.22), (0.17, 0.30)),
        (("a", 0.30), (0.12, 0.22), (0.17, 0.30)),
        ((False, 0.26), (0.12, 0.22), (0.17, 0.30)),
        ((0.14, True), (0.12, 0.22), (0.17, 0.30)),
        ((np.nan, 0.26), (0.12, 0.22), (0.17, 0.30)),
        ((0.14, np.inf), (0.12, 0.22), (0.17, 0.30)),
        ((0.30, 0.14), (0.12, 0.22), (0.17, 0.30)),
        ((-0.01, 0.26), (0.12, 0.22), (0.17, 0.30)),
        ((0.0, 0.0), (0.12, 0.22), (0.17, 0.30)),
    ],
)
def test_ac07_rejects_malformed_policy_extent_envelopes(
    field_name: str, bad_bounds: object
) -> None:
    policy = WatertightGeometryPolicy(**{field_name: bad_bounds})  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        validate_watertight_mesh(_make_mesh_input(), policy=policy)


@pytest.mark.parametrize(
    "bad_batch",
    [None, 3, "abc", b"abc", [], ["not_a_mesh"]],
)
def test_ac08_rejects_invalid_batch_inputs_as_contract_violation(
    bad_batch: object,
) -> None:
    with pytest.raises(ContractViolationError):
        validate_wave_mesh_batch(bad_batch)  # type: ignore[arg-type]


def test_ac08_rejects_unhashable_metadata_fields_as_contract_violation() -> None:
    v, f = _make_closed_box()
    bad_id = WatertightMeshInput(
        asset_id=["bad"],  # type: ignore[arg-type]
        wave="A",
        asset_kind="head",
        coordinate_frame="z_up_rh",
        units="SI_meters",
        vertices_m=v,
        faces=f,
    )
    with pytest.raises(ContractViolationError):
        validate_wave_mesh_batch([bad_id])

    bad_wave = dataclasses.replace(_make_mesh_input(), wave=["A"])  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        validate_watertight_mesh(bad_wave)

    bad_kind = dataclasses.replace(_make_mesh_input(), asset_kind=["head"])  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        validate_watertight_mesh(bad_kind)


def test_ac09_rejects_unreferenced_interior_vertices() -> None:
    v, f = _make_closed_box()
    v_with_orphan = np.vstack([v, np.array([[0.0, 0.0, 0.12]], dtype=np.float64)])
    with pytest.raises(ContractViolationError, match="(?i)unreferenced|orphan"):
        validate_watertight_mesh(_make_mesh_input(verts=v_with_orphan, faces=f))


@pytest.mark.parametrize(
    "policy_kwargs",
    [
        {"head_extent_bounds_m": ((0.14, 10**400), (0.12, 0.22), (0.17, 0.30))},
        {"head_extent_bounds_m": ((10**400, 0.30), (0.12, 0.22), (0.17, 0.30))},
        {"hair_extent_bounds_m": ((0.05, 0.36), (0.05, 10**400), (0.02, 0.36))},
        {"min_triangle_area_m2": 10**400},
        {"min_signed_volume_m3": 10**400},
        {"z_min_floor_m": -(10**400)},
        {"z_max_ceiling_m": 10**400},
    ],
)
def test_ac10_rejects_oversized_int_policy_scalars_as_contract_violation(
    policy_kwargs: dict[str, object],
) -> None:
    policy = WatertightGeometryPolicy(**policy_kwargs)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        validate_watertight_mesh(_make_mesh_input(), policy=policy)


def test_ac11_rejects_masked_array_mesh_inputs() -> None:
    v, f = _make_closed_box()
    masked_v = np.ma.array(v, mask=np.zeros(v.shape, dtype=bool))
    with pytest.raises(ContractViolationError):
        validate_watertight_mesh(_make_mesh_input(verts=masked_v, faces=f))

    masked_f = np.ma.array(f, mask=np.zeros(f.shape, dtype=bool))
    with pytest.raises(ContractViolationError):
        validate_watertight_mesh(_make_mesh_input(verts=v, faces=masked_f))
