"""WP-3 triangulated-marker to golfer IK adapter contracts (#16390)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.motion_capture.reconstruct.wp3_golfer_ik_adapter import (
    WP3_TIER,
    CoupledTrunkDofViolationError,
    GolferIkRawSolution,
    Wp3AdapterContractError,
    Wp3GolferIkPayload,
    Wp3IkResidualError,
    Wp3ProvenanceEscalationError,
    Wp3TriangulatedMarkerBatch,
    adapt_wp3_markers_to_golfer_ik,
    coupled_trunk_coordinates,
    run_wp3_triangulated_golfer_ik,
    trunk_coupling_residual_rad,
)
from src.shared.python.motion_matching.full_body_migration import RegionalPrior
from src.shared.python.motion_matching.full_body_v2 import V2_TRUNK

pytestmark = pytest.mark.unit

MARKERS = ("pelvis", "left_hip", "right_hip", "thorax", "left_wrist")
FRAMES = 4
POSE = np.array(
    [[0, 0, 0.95], [0, 0.12, 0.93], [0, -0.12, 0.93], [0, 0, 1.4], [0.35, 0.2, 1.1]]
)


def _batch(**overrides: object) -> Wp3TriangulatedMarkerBatch:
    markers = np.tile(POSE, (FRAMES, 1, 1))
    mask = np.ones((FRAMES, len(MARKERS)), dtype=bool)
    mask[1, 4] = False
    markers[1, 4] = np.nan
    fields: dict[str, object] = {
        "timestamps_s": np.arange(FRAMES) / 200.0,
        "marker_names": MARKERS,
        "markers_3d_m": markers,
        "observed_mask": mask,
        "tier": WP3_TIER,
        "provenance_badge": "derived",
        "calibration_verified": True,
        "camera_count": 6,
        "fps_hz": 200.0,
        "source_model_id": "rtmpose_apache2_triangulated_v1",
    }
    fields.update(overrides)
    return Wp3TriangulatedMarkerBatch(**fields)  # type: ignore[arg-type]


TOTALS = np.array(
    [[0.10, -0.05, 0.20], [0.12, -0.04, 0.24], [0.14, -0.03, 0.28], [0.15, -0.02, 0.3]]
)


def _solver(
    payload: Wp3GolferIkPayload,
    *,
    drift: float = 0.0,
    flip: bool = False,
    rmse: float = 0.008,
    peak: float = 0.014,
) -> GolferIkRawSolution:
    n = payload.timestamps_s.shape[0]
    trunk = coupled_trunk_coordinates(TOTALS[:n]).copy()
    trunk[2, 0] += drift
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    if flip:
        quat[2] = -quat[2]
    return GolferIkRawSolution(
        pelvis_quat_wxyz=quat,
        trunk_coordinates_rad=trunk,
        marker_rmse_m=rmse,
        peak_marker_err_m=peak,
    )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"tier": "wp2_monocular_server"}, "tier"),
        ({"provenance_badge": "model_scenario"}, "model_scenario"),
        ({"calibration_verified": False}, "calibration"),
        ({"source_model_id": "zju3dv/GVHMR_smplx"}, "banned"),
        ({"camera_count": 3}, "camera_count"),
        ({"fps_hz": 120.0}, "fps_hz"),
        ({"coordinate_frame": "y_up"}, "z_up_rh"),
    ],
)
def test_provenance_gate_fails_closed(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(Wp3ProvenanceEscalationError, match=match):
        adapt_wp3_markers_to_golfer_ik(_batch(**overrides))


def test_payload_is_read_only_and_never_mutates_or_invents() -> None:
    batch = _batch()
    before = batch.markers_3d_m.copy()
    payload = adapt_wp3_markers_to_golfer_ik(batch)
    assert payload.markers_3d_m.flags.writeable is False
    assert payload.observed_mask.flags.writeable is False
    assert payload.marker_names == MARKERS
    assert payload.source_marker_provenance == "derived"
    assert np.isnan(payload.markers_3d_m[1, 4]).all()
    np.testing.assert_array_equal(payload.observed_mask, batch.observed_mask)
    np.testing.assert_array_equal(batch.markers_3d_m, before)


@pytest.mark.parametrize(
    ("index", "value", "match"), [((1, 4), 0.0, "NaN"), ((0, 0), np.inf, "finite")]
)
def test_missingness(index: tuple[int, int], value: float, match: str) -> None:
    batch = _batch()
    batch.markers_3d_m[index] = value
    with pytest.raises(Wp3AdapterContractError, match=match):
        adapt_wp3_markers_to_golfer_ik(batch)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"marker_names": (*MARKERS[:3], "neck", "x")}, "anchor"),
        ({"marker_names": (*MARKERS[:4], "pelvis")}, "unique"),
        ({"timestamps_s": np.array([0.0, 0.01, 0.01, 0.02])}, "increasing"),
        ({"observed_mask": np.ones((FRAMES, 5))}, "bool"),
        ({"markers_3d_m": np.zeros((FRAMES, 5, 3), dtype=object)}, "dtype"),
        ({"fps_hz": True}, "bool"),
        ({"camera_count": True}, "bool"),
        ({"calibration_verified": 1}, "bool"),
    ],
)
def test_layout_contracts(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(Wp3AdapterContractError, match=match):
        adapt_wp3_markers_to_golfer_ik(_batch(**overrides))


def test_coupled_trunk_follows_the_adr0059_regional_split() -> None:
    coords = coupled_trunk_coordinates(TOTALS)
    assert float(np.max(np.abs(trunk_coupling_residual_rad(coords)))) <= 1e-12
    share_l = RegionalPrior.from_coupling_law("bruno2015_regional").lumbar_share
    for name, column in zip(V2_TRUNK.coordinates, coords.T, strict=True):
        axis, sign = V2_TRUNK.isb_axis(name)
        k = ("flexion_extension", "lateral_bending", "axial_rotation").index(axis)
        share = share_l[axis] if name.startswith("lumbar_") else 1.0 - share_l[axis]
        np.testing.assert_allclose(sign * column, share * TOTALS[:, k], atol=1e-15)


def _short(p: Wp3GolferIkPayload) -> GolferIkRawSolution:
    return replace(_solver(p), pelvis_quat_wxyz=np.tile([1.0, 0, 0, 0], (2, 1)))


@pytest.mark.parametrize(
    ("solver", "error", "match"),
    [
        (lambda p: _solver(p, drift=1e-4), CoupledTrunkDofViolationError, "ADR 0059"),
        (lambda p: _solver(p, flip=True), Wp3AdapterContractError, "hemisphere"),
        (lambda p: _solver(p, rmse=0.025, peak=0.03), Wp3IkResidualError, "RMSE"),
        (lambda p: _solver(p, rmse=0.01, peak=0.05), Wp3IkResidualError, "peak"),
        (_short, Wp3AdapterContractError, "frames"),
    ],
)
def test_solution_contracts(solver: Any, error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        run_wp3_triangulated_golfer_ik(_batch(), ik_solver=solver)


def test_end_to_end_stamps_derived_with_deterministic_receipt() -> None:
    batch = _batch(provenance_badge="observed")
    first = run_wp3_triangulated_golfer_ik(batch, ik_solver=_solver)
    second = run_wp3_triangulated_golfer_ik(batch, ik_solver=_solver)
    stamp = (first.provenance_badge, first.source_marker_provenance, first.units)
    assert stamp == ("derived", "observed", "SI")
    assert first.coordinate_frame == "z_up_rh"
    assert first.max_trunk_coupling_err_rad <= 1e-12
    assert first.trunk_coordinates_rad.flags.writeable is False
    assert first.receipt_sha256 == second.receipt_sha256 != ""
    other = run_wp3_triangulated_golfer_ik(batch, ik_solver=_solver_rmse_009)
    assert other.receipt_sha256 != first.receipt_sha256


def _solver_rmse_009(p: Wp3GolferIkPayload) -> GolferIkRawSolution:
    return _solver(p, rmse=0.009)
