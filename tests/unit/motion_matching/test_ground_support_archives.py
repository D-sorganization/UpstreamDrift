"""Ground-support package conversion with named and legacy NPZ inputs."""

from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching.candidate import CandidateProfile
from src.shared.python.motion_matching.candidate_convert import (
    convert_ground_support_dynamics,
    convert_ground_support_ik,
)

pytestmark = pytest.mark.unit


def _states() -> dict[str, np.ndarray]:
    return {"time_s": np.array([0.0, 0.1]), "q": np.array([[0.1, 1.1], [0.2, 1.2]])}


def test_named_ik_keeps_coordinate_and_marker_order_from_the_archive(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ik_trajectory.npz"
    valid = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    np.savez(
        path,
        allow_pickle=False,
        **_states(),
        coordinate_names=["knee", "hip"],
        marker_labels=["ankle", "thigh"],
        valid=valid,
        errors_m=np.zeros((2, 2)),
    )
    result = convert_ground_support_ik(path, spec={"coordinate_order": ["hip", "knee"]})
    assert result.metadata.profile == CandidateProfile.KINEMATIC
    assert result.metadata.coordinate_names == ("knee", "hip")
    assert result.metadata.marker_names == ("ankle", "thigh")
    np.testing.assert_array_equal(result.q, _states()["q"])
    assert (
        result.marker_validity is not None and result.marker_validity.dtype == np.bool_
    )
    np.testing.assert_array_equal(result.marker_validity, valid)
    assert result.v is result.tau is None


@pytest.mark.parametrize("value", [-1, 2, np.nan, np.inf])
def test_corrupt_mask_is_not_promoted_to_observed(tmp_path: Path, value: float) -> None:
    path = tmp_path / "ik_trajectory.npz"
    np.savez(path, allow_pickle=False, **_states(), valid=np.array([[value], [1.0]]))
    with pytest.raises(ValueError, match="mask"):
        convert_ground_support_ik(path)


@pytest.mark.parametrize(
    ("key", "labels"),
    [
        ("coordinate_names", ["a"]),
        ("coordinate_names", ["a", "a"]),
        ("coordinate_names", ["a", " "]),
        ("marker_labels", ["a", "b"]),
        ("marker_labels", [["x"]]),
    ],
)
def test_ambiguous_columns_are_rejected(
    tmp_path: Path, key: str, labels: object
) -> None:
    path = tmp_path / "ik_trajectory.npz"
    np.savez(
        path,
        allow_pickle=False,
        **_states(),
        valid=np.ones((2, 1)),
        **{key: np.asarray(labels)},
    )
    with pytest.raises(ValueError, match=key):
        convert_ground_support_ik(path)


@pytest.mark.parametrize("named", [True, False])
def test_dynamic_columns_are_preserved_without_reordering_efforts(
    tmp_path: Path, named: bool
) -> None:
    path = tmp_path / "dynamics_record.npz"
    fields = _states()
    if named:
        fields["coordinate_names"] = np.array(["knee", "hip"])
    v = np.array([[2.0, 3.0], [3.0, 4.0]])
    tau = np.array([[7.0, -3.0], [8.0, -4.0]])
    np.savez(path, allow_pickle=False, **fields, v=v, tau=tau)
    result = convert_ground_support_dynamics(
        path, spec={"coordinate_order": ["hip", "knee"]}
    )
    assert result.metadata.profile == CandidateProfile.DYNAMIC
    assert result.metadata.coordinate_names == (
        ("knee", "hip") if named else ("hip", "knee")
    )
    np.testing.assert_array_equal(result.q, fields["q"])
    np.testing.assert_array_equal(result.v, v)
    np.testing.assert_array_equal(result.tau, tau)


def test_unnamed_legacy_ik_does_not_invent_observations(tmp_path: Path) -> None:
    path = tmp_path / "ik_trajectory.npz"
    np.savez(path, allow_pickle=False, **_states())
    result = convert_ground_support_ik(path)
    assert result.metadata.coordinate_names == ("q_0", "q_1")
    assert result.metadata.marker_names == ()
    assert result.marker_validity is None
