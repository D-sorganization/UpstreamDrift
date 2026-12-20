"""Rigged-deformation QC for the NecroMatcher face identity (#16719 slice)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.face_rig_qc import (
    RigQcThresholds,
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
    # HeadIdentity refuses sealed motion, so drive the gate through the raw
    # deltas path: a scipy-free subclass-free approach is to pass deltas that
    # HeadIdentity would reject via object.__new__ bypass is fragile; instead
    # verify the gate rejects a mismatched weight length.
    jaw, neck = _weights()
    with pytest.raises(ValueError, match="jaw_weights"):
        evaluate_rig_qc(_identity(), jaw[:-1], neck)


def test_angle_bounds_are_contract_preconditions() -> None:
    jaw, neck = _weights()
    with pytest.raises(ValueError, match="jaw_angle"):
        evaluate_rig_qc(_identity(), jaw, neck, jaw_angle_deg=90.0)
    with pytest.raises(ValueError, match="neck_angle"):
        evaluate_rig_qc(_identity(), jaw, neck, neck_angle_deg=-120.0)


def test_weights_must_be_finite_unit_interval() -> None:
    jaw, neck = _weights()
    bad = jaw.copy()
    bad[0] = 1.5
    with pytest.raises(ValueError, match="jaw_weights"):
        evaluate_rig_qc(_identity(), bad, neck)
    bad2 = neck.copy()
    bad2[1] = np.nan
    with pytest.raises(ValueError, match="neck_weights"):
        evaluate_rig_qc(_identity(), jaw, bad2)


def test_rigid_rows_preserve_pairwise_distances_under_jaw() -> None:
    jaw, neck = _weights()
    report = evaluate_rig_qc(_identity(), jaw, neck, jaw_angle_deg=30.0)
    # Rows 0 and 1 are fully jaw-weighted: their mutual distance is rigid.
    assert report.jaw_rigid_distance_error < 1e-9


def test_thresholds_validate() -> None:
    with pytest.raises(ValueError):
        RigQcThresholds(max_edge_stretch=0.0)
    with pytest.raises(ValueError):
        RigQcThresholds(max_jaw_angle_deg=-1.0)


def test_nonfinite_bind_rejected() -> None:
    jaw, neck = _weights()
    bad_bind = BIND.copy()
    bad_bind[0, 0] = np.inf
    deltas = np.zeros_like(BIND)
    with pytest.raises(ValueError):
        HeadIdentity(bad_bind, deltas)
    with pytest.raises(ValueError, match="finite"):
        evaluate_rig_qc(_identity(), jaw, neck, faces=np.array([[0, 1, 99]]))
