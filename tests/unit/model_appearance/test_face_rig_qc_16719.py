"""Rigged-deformation QC for the NecroMatcher face identity (#16719 slice)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from src.shared.python.model_appearance.face_rig_qc import (
    RigQcContractError,
    RigQcReport,
    RigQcThresholds,
    _delta_norm_error,
    _edges,
    _max_stretch,
    evaluate_rig_qc,
)
from src.shared.python.model_appearance.head_identity import HeadIdentity

pytestmark = pytest.mark.unit

# A six-vertex canonical head strip (head lengths): chin/jaw low at large x,
# scalp high, neck at the origin side. x forward, y left, z up.
BIND = np.array(
    [
        [0.42, 0.0, 0.30],  # menton/chin
        [0.40, 0.10, 0.34],  # jaw side
        [0.30, 0.0, 0.45],  # cheek
        [-0.05, 0.0, 0.60],  # brow
        [-0.10, 0.0, 0.80],  # scalp (sealed by hairline default 0.62)
        [-0.05, 0.0, 0.05],  # neck ring (sealed)
    ]
)
FACES = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [0, 2, 5]])


def _identity() -> HeadIdentity:
    deltas = np.zeros_like(BIND)
    deltas[0] = [0.01, 0.0, 0.005]
    deltas[2] = [-0.008, 0.004, 0.0]
    return HeadIdentity(BIND.copy(), deltas)


def _weights() -> tuple[np.ndarray, np.ndarray]:
    jaw = np.array([1.0, 1.0, 0.5, 0.0, 0.0, 0.0])
    neck = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])  # neck row held by spine
    return jaw, neck


def test_clean_identity_passes_jaw_and_neck_probes() -> None:
    jaw, neck = _weights()
    report = evaluate_rig_qc(_identity(), jaw, neck, faces=FACES)
    assert report.passed
    assert report.sealed_vertices_moved == 0
    assert report.jaw_edge_stretch <= RigQcThresholds().max_edge_stretch
    assert report.neck_edge_stretch <= RigQcThresholds().max_edge_stretch
    assert np.isfinite(report.max_delta_norm)


def test_sealed_vertex_delta_is_reported_and_fails() -> None:
    # HeadIdentity refuses sealed motion at construction, so the gate's
    # defence-in-depth recount is exercised by overwriting the frozen field.
    identity = _identity()
    deltas = identity.deltas.copy()
    deltas[4] = [0.0, 0.0, 0.01]  # scalp row, sealed by the hairline
    object.__setattr__(identity, "deltas", deltas)
    jaw, neck = _weights()
    report = evaluate_rig_qc(identity, jaw, neck, faces=FACES)
    assert report.sealed_vertices_moved == 1
    assert report.passed is False


def test_mismatched_weight_length_is_contract_error() -> None:
    jaw, neck = _weights()
    with pytest.raises(RigQcContractError, match="jaw_weights"):
        evaluate_rig_qc(_identity(), jaw[:-1], neck)


def test_jaw_edge_stretch_over_bound_fails() -> None:
    # Row 2 alone rides the jaw, so its delta turns against its neighbours.
    jaw = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    _, neck = _weights()
    gate = RigQcThresholds(max_edge_stretch=0.1)
    report = evaluate_rig_qc(
        _identity(), jaw, neck, jaw_angle_deg=35.0, faces=FACES, thresholds=gate
    )
    assert report.jaw_edge_stretch > gate.max_edge_stretch
    assert report.neck_edge_stretch <= gate.max_edge_stretch
    assert report.passed is False


def test_neck_edge_stretch_over_bound_fails() -> None:
    jaw, neck = _weights()
    clean = evaluate_rig_qc(_identity(), jaw, neck, faces=FACES)
    assert clean.jaw_edge_stretch < clean.neck_edge_stretch
    bound = 0.5 * (clean.jaw_edge_stretch + clean.neck_edge_stretch)
    gate = RigQcThresholds(max_edge_stretch=bound)
    report = evaluate_rig_qc(_identity(), jaw, neck, faces=FACES, thresholds=gate)
    assert report.jaw_edge_stretch <= bound < report.neck_edge_stretch
    assert report.passed is False


def _duplicated(row: int, delta: list[float]) -> tuple[HeadIdentity, np.ndarray]:
    """BIND plus a coincident copy of ``row`` joined to it by a zero edge."""
    bind = np.vstack([BIND, BIND[row]])
    deltas = np.zeros_like(bind)
    deltas[row] = delta
    faces = np.vstack([FACES, [[row, 6, 3]]])
    return HeadIdentity(bind, deltas), faces


def test_separating_zero_length_canonical_edge_fails_closed() -> None:
    identity, faces = _duplicated(2, [-0.008, 0.004, 0.0])
    jaw = np.array([1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.5])
    neck = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    report = evaluate_rig_qc(identity, jaw, neck, faces=faces)
    assert math.isinf(report.jaw_edge_stretch)
    assert math.isinf(report.neck_edge_stretch)
    assert report.passed is False


def test_closed_zero_length_canonical_edge_adds_no_stretch() -> None:
    identity, faces = _duplicated(5, [0.0, 0.0, 0.0])
    jaw = np.array([1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    neck = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    report = evaluate_rig_qc(identity, jaw, neck, faces=faces)
    assert math.isfinite(report.jaw_edge_stretch)
    assert report.passed is True


def test_max_stretch_degenerate_edges() -> None:
    base = np.zeros((2, 3))
    edge = np.array([[0, 1]], dtype=np.intp)
    assert _max_stretch(base, base, edge) == 0.0
    apart = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1e-6]])
    assert _max_stretch(base, apart, edge) == math.inf


def test_rigid_rows_preserve_identity_delta_norm() -> None:
    jaw, neck = _weights()
    report = evaluate_rig_qc(_identity(), jaw, neck, jaw_angle_deg=30.0)
    assert report.jaw_delta_norm_error < 1e-9
    assert report.neck_delta_norm_error < 1e-9
    # The check itself measures a rigid row whose delta was rescaled.
    deltas = np.array([[0.01, 0.0, 0.0], [0.0, 0.0, 0.0]])
    flat = np.zeros((2, 3))
    rigid = np.array([True, False])
    assert _delta_norm_error(flat, 2.0 * deltas, deltas, rigid) == pytest.approx(0.01)
    assert _delta_norm_error(flat, 2.0 * deltas, deltas, ~rigid) == 0.0


def test_thresholds_must_be_rig_qc_thresholds() -> None:
    jaw, neck = _weights()
    with pytest.raises(RigQcContractError, match="thresholds"):
        evaluate_rig_qc(_identity(), jaw, neck, thresholds=object())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [
        np.ones(6, dtype=bool),
        ["a", "b", "c", "d", "e", "f"],
        [[1.0], [1.0, 2.0]],
        None,
    ],
)
def test_weights_reject_bool_and_non_numeric(bad: object) -> None:
    _, neck = _weights()
    with pytest.raises(RigQcContractError, match="jaw_weights"):
        evaluate_rig_qc(_identity(), bad, neck)


def test_faces_reject_bool_and_non_numeric() -> None:
    jaw, neck = _weights()
    with pytest.raises(RigQcContractError, match="faces"):
        evaluate_rig_qc(_identity(), jaw, neck, faces=np.ones((2, 3), dtype=bool))
    with pytest.raises(RigQcContractError, match="faces"):
        evaluate_rig_qc(_identity(), jaw, neck, faces=[["a", "b", "c"]])


def test_edges_are_integer_pairs() -> None:
    empty = _edges(np.empty((0, 3)), 6)
    assert empty.shape == (0, 2) and empty.dtype == np.intp
    pairs = _edges(FACES, 6)
    assert pairs.shape == (3 * len(FACES), 2) and pairs.dtype == np.intp


def test_negative_jaw_angle_is_contract_error() -> None:
    jaw, neck = _weights()
    with pytest.raises(RigQcContractError, match="jaw_angle"):
        evaluate_rig_qc(_identity(), jaw, neck, jaw_angle_deg=-5.0)
    report = evaluate_rig_qc(_identity(), jaw, neck, jaw_angle_deg=0.0)
    assert report.passed is True


def test_report_postconditions() -> None:
    jaw, neck = _weights()
    report = evaluate_rig_qc(_identity(), jaw, neck, faces=FACES)
    with pytest.raises(RigQcContractError, match="pass flag"):
        dataclasses.replace(report, passed=1)
    with pytest.raises(RigQcContractError, match="sealed_vertices_moved"):
        dataclasses.replace(report, sealed_vertices_moved=-1)
    with pytest.raises(RigQcContractError, match="jaw_edge_stretch"):
        dataclasses.replace(report, jaw_edge_stretch=math.nan)
    with pytest.raises(RigQcContractError, match="max_delta_norm"):
        dataclasses.replace(report, max_delta_norm=math.inf)
    torn = dataclasses.replace(report, passed=False, neck_edge_stretch=math.inf)
    assert isinstance(torn, RigQcReport)


def test_angle_bounds_are_contract_preconditions() -> None:
    jaw, neck = _weights()
    with pytest.raises(RigQcContractError, match="jaw_angle"):
        evaluate_rig_qc(_identity(), jaw, neck, jaw_angle_deg=90.0)
    with pytest.raises(RigQcContractError, match="neck_angle"):
        evaluate_rig_qc(_identity(), jaw, neck, neck_angle_deg=-120.0)


def test_weights_must_be_finite_unit_interval() -> None:
    jaw, neck = _weights()
    bad = jaw.copy()
    bad[0] = 1.5
    with pytest.raises(RigQcContractError, match="jaw_weights"):
        evaluate_rig_qc(_identity(), bad, neck)
    bad2 = neck.copy()
    bad2[1] = np.nan
    with pytest.raises(RigQcContractError, match="neck_weights"):
        evaluate_rig_qc(_identity(), jaw, bad2)


def test_rigid_rows_preserve_pairwise_distances_under_jaw() -> None:
    jaw, neck = _weights()
    report = evaluate_rig_qc(_identity(), jaw, neck, jaw_angle_deg=30.0)
    # Rows 0 and 1 are fully jaw-weighted: their mutual distance is rigid.
    assert report.jaw_rigid_distance_error < 1e-9


def test_thresholds_validate() -> None:
    with pytest.raises(RigQcContractError):
        RigQcThresholds(max_edge_stretch=0.0)
    with pytest.raises(RigQcContractError):
        RigQcThresholds(max_jaw_angle_deg=-1.0)


def test_nonfinite_bind_rejected() -> None:
    jaw, neck = _weights()
    bad_bind = BIND.copy()
    bad_bind[0, 0] = np.inf
    deltas = np.zeros_like(BIND)
    with pytest.raises(ValueError):
        HeadIdentity(bad_bind, deltas)
    with pytest.raises(RigQcContractError, match="finite"):
        evaluate_rig_qc(_identity(), jaw, neck, faces=np.array([[0, 1, 99]]))
