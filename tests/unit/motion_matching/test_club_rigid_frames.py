"""Rigid club matching must preserve measured distances in every frame."""

import numpy as np
import pytest

from src.shared.python.motion_matching.club_only import (
    ClubMatchErrorReport,
    RigidPlacement,
    separate_plane_and_3d_errors,
)

pytestmark = pytest.mark.unit


def _score(basis: np.ndarray, mask: np.ndarray) -> ClubMatchErrorReport:
    return separate_plane_and_3d_errors(
        predicted_xyz_m=np.array([[0.04, 0.03, 0.0], [5.0, 5.0, 5.0]]),
        measured_xyz_m=np.zeros((2, 3)),
        plane_origin=np.array([1.0, 2.0, 3.0]),
        plane_basis=basis,
        observed_mask=mask,
    )


@pytest.mark.parametrize(
    "matrix",
    [
        np.diag([2.0, 0.5, 1.0]),
        np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]]),
        np.diag([1.0, 1.0, -1.0]),
        np.zeros((3, 3)),
        np.eye(3, dtype=bool),
    ],
)
def test_retrieval_rejects_nonrigid_placements(matrix: np.ndarray) -> None:
    with pytest.raises(ValueError, match="rotation"):
        RigidPlacement(matrix, np.zeros(3))


@pytest.mark.parametrize(
    "basis", [np.zeros((3, 3)), np.diag([2.0, 0.5, 1.0]), np.diag([1.0, -1.0, 1.0])]
)
def test_invalid_plane_cannot_hide_a_real_tracking_error(basis: np.ndarray) -> None:
    with pytest.raises(ValueError, match="plane_basis"):
        _score(basis, np.array([True, False]))


@pytest.mark.parametrize("unexpected", [2.0, -1.0, np.inf, np.nan])
def test_invalid_mask_cannot_include_an_unmeasured_frame(unexpected: float) -> None:
    with pytest.raises(ValueError, match="mask"):
        _score(np.eye(3), np.array([1, unexpected]))


def test_rotated_basis_decomposes_only_measured_error() -> None:
    placement = RigidPlacement(
        np.array([[0.0, 0, 1], [1.0, 0, 0], [0.0, 1, 0]]), np.ones(3)
    )
    report = _score(placement.rotation, np.array([1, 0], dtype=np.uint8))
    assert report.n_valid == 1
    assert report.in_plane_rmse_m == pytest.approx(0.03)
    assert report.out_of_plane_rmse_m == pytest.approx(0.04)
    assert report.original_3d_rmse_m == pytest.approx(0.05)
