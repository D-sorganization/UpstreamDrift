"""WP4 scorecard contracts. No dynamics or physical acceptance implied."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.engines.physics_engines.mujoco.python import escalation_ladder as ladder
from tests.helpers.ezc3d_support import require_ezc3d


pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[3]


def sample(index: int = 0) -> ladder.RungOutcome:
    return ladder.RungOutcome(
        rung_id=ladder.RUNG_ORDER[index],
        tracking_rms_rad=0.01,
        energy_drift_j=1.0,
        contact_residual_n=3.0,
        root_assist_n=0.0,
        elapsed_cpu_s=1.0,
        tau_ff_rms_nm=10.0,
        tau_fb_rms_nm=0.0,
    )


def _write_synthetic_c3d(
    path: Path,
    *,
    coord_value: float = 1000.0,
    n_markers: int = 2,
    dropout_frames: tuple[int, ...] = (),
    unmarked_nan: bool = False,
    unmarked_all_nan: bool = False,
    inf_point: bool = False,
    bad_analog: bool = False,
    truncate: bool = False,
) -> Path:
    ezc3d = require_ezc3d()
    data = ezc3d.c3d()
    n_frames = 100
    data["parameters"]["POINT"]["RATE"]["value"] = [100.0]
    data["parameters"]["POINT"]["LABELS"]["value"] = [f"m{i}" for i in range(n_markers)]
    data["parameters"]["POINT"]["UNITS"]["value"] = ["mm"]
    data["parameters"]["ANALOG"]["RATE"]["value"] = [200.0]
    data["parameters"]["ANALOG"]["LABELS"]["value"] = ["analog0"]

    points: NDArray[np.float64] = np.full(
        (4, n_markers, n_frames), coord_value, dtype=np.float64
    )
    points[3] = 1.0
    residuals: NDArray[np.float64] = np.zeros(
        (1, n_markers, n_frames), dtype=np.float64
    )
    for frame in dropout_frames:
        points[:3, 0, frame] = np.nan
        residuals[0, 0, frame] = -1.0
    if unmarked_nan:
        points[0, 0, 10] = np.nan
    if unmarked_all_nan:
        points[:3, 0, 10] = np.nan
    if inf_point:
        points[0, 0, 10] = np.inf
    data["data"]["points"] = points
    data["data"]["meta_points"]["residuals"] = residuals
    analogs: NDArray[np.float64] = np.ones((1, 1, 2 * n_frames), dtype=np.float64)
    if bad_analog:
        analogs[0, 0, 10] = np.nan
    data["data"]["analogs"] = analogs
    data.write(str(path))
    if truncate:
        path.write_bytes(path.read_bytes()[:-1024])
    return path


def test_separate_torque_channels_and_limits() -> None:
    ff = np.array([[3.0, -3.0], [3.0, -3.0]])
    fb = np.array([[1.0, -1.0], [1.0, -1.0]])
    metrics = ladder.torque_metrics(ff, fb)
    assert metrics == (3.0, 1.0)
    gates = ladder.PassGates(max_feedback_ratio=(0.0, 0.25, 0.5))
    for i in range(3):
        out = replace(sample(i), tau_ff_rms_nm=metrics[0], tau_fb_rms_nm=metrics[1])
        assert out.feedback_ratio == pytest.approx(1 / 3)
        assert ladder.evaluate_pass_gates(out, gates) is (i == 2)
    assert not ladder.evaluate_pass_gates(replace(out, tau_ff_rms_nm=0.0), gates)
    # Zero-torque (unactuated/kinematic) rungs must never pass feedforward gates.
    zero_torque = replace(sample(0), tau_ff_rms_nm=0.0, tau_fb_rms_nm=0.0)
    assert not ladder.evaluate_pass_gates(zero_torque, gates)


def test_wrong_types_raise_validation_error() -> None:
    receipt = ladder.score_ladder((sample(),))
    bad_gates: Any = None
    bad_outcome: Any = None
    bad_matrix: Any = [[1.0, 2.0], [3.0, 4.0]]
    with pytest.raises(ladder.LadderValidationError):
        ladder.score_ladder((sample(),), bad_gates)
    with pytest.raises(ladder.LadderValidationError):
        ladder.evaluate_pass_gates(sample(), bad_gates)
    with pytest.raises(ladder.LadderValidationError):
        ladder.evaluate_pass_gates(bad_outcome, ladder.PassGates())
    with pytest.raises(ladder.LadderValidationError):
        ladder.verify_receipt(receipt, expected_gates=bad_gates)
    with pytest.raises(ladder.LadderValidationError):
        ladder.torque_metrics(bad_matrix, bad_matrix)


@pytest.mark.parametrize("size", [1, 2])
def test_array_rung_id_is_invalid(size: int) -> None:
    """Even a one-element array must not stand in for a measured rung name."""
    value: Any = np.repeat(ladder.RUNG_ORDER[0], size)
    with pytest.raises(ladder.LadderValidationError):
        replace(sample(), rung_id=value)


@pytest.mark.parametrize("field", ["final_status", "schema_version", "winning_rung"])
@pytest.mark.parametrize("size", [1, 2])
def test_array_receipt_label_is_invalid(field: str, size: int) -> None:
    """Reject nonscalar labels before comparing the recomputed receipt."""
    receipt = ladder.score_ladder((sample(),))
    changes: dict[str, Any] = {field: np.repeat(getattr(receipt, field), size)}
    with pytest.raises(ladder.LadderValidationError):
        ladder.verify_receipt(replace(receipt, **changes))


def test_no_surrogate_or_header_only_acceptance(tmp_path: Path) -> None:
    assert not hasattr(ladder, "_sim_rung")
    path = tmp_path / "bad.c3d"
    path.write_bytes(b"\x02P" + bytes(510))
    with pytest.raises(ladder.CorruptC3DInputError):
        ladder.validate_c3d_file(path)
    bad_path: Any = None
    with pytest.raises(ladder.CorruptC3DInputError):
        ladder.validate_c3d_file(bad_path)


@pytest.mark.parametrize("bad", [True, np.bool_(False), np.nan, np.inf, -1, 10**400])
def test_invalid_numbers(bad: float) -> None:
    with pytest.raises(ladder.LadderValidationError):
        ladder.PassGates(max_energy_drift_j=bad)
    with pytest.raises(ladder.LadderValidationError):
        replace(sample(), tau_fb_rms_nm=bad)


def test_receipt_recomputes_order_budgets_and_verdict() -> None:
    first = replace(sample(), tracking_rms_rad=1.0)
    second = replace(sample(1), elapsed_cpu_s=121.0)
    third = sample(2)
    receipt = ladder.score_ladder((first, second, third))
    assert receipt.winning_rung == third.rung_id
    assert ladder.verify_receipt(receipt)
    for forged in (
        replace(receipt, schema_version="old"),
        replace(receipt, rung_history=(second, third)),
        replace(receipt, rung_history=(sample(), second, third)),
        replace(
            receipt, rung_history=(first, second, replace(third, root_assist_n=1.0))
        ),
        replace(
            receipt, rung_history=(first, second, replace(third, tau_fb_rms_nm=50.0))
        ),
    ):
        with pytest.raises(ladder.LadderValidationError):
            ladder.verify_receipt(forged)
    failure = ladder.score_ladder((first, second, replace(third, energy_drift_j=10.0)))
    assert failure.final_status == "FAIL"
    assert failure.winning_rung is None
    assert ladder.verify_receipt(failure)


@pytest.mark.parametrize(
    "bad_channel",
    ["none", "points", "unmarked_all_nan", "inf", "analogs", "truncated"],
)
def test_read_real_frames(tmp_path: Path, bad_channel: str) -> None:
    path = _write_synthetic_c3d(
        tmp_path / "sample.c3d",
        unmarked_nan=(bad_channel == "points"),
        unmarked_all_nan=(bad_channel == "unmarked_all_nan"),
        inf_point=(bad_channel == "inf"),
        bad_analog=(bad_channel == "analogs"),
        truncate=(bad_channel == "truncated"),
    )
    if bad_channel == "none":
        assert ladder.validate_c3d_file(path) == path
    else:
        with pytest.raises(ladder.CorruptC3DInputError):
            ladder.validate_c3d_file(path)


def test_c3d_dropout_limit_and_unit_scale(tmp_path: Path) -> None:
    ok_dropout = _write_synthetic_c3d(
        tmp_path / "ok_dropout.c3d", coord_value=1500.0, dropout_frames=(0, 1, 2, 3)
    )
    assert ladder.validate_c3d_file(ok_dropout) == ok_dropout
    with pytest.raises(ladder.CorruptC3DInputError):
        ladder.validate_c3d_file(ok_dropout, max_dropout_fraction=0.01)

    too_many = _write_synthetic_c3d(
        tmp_path / "too_many.c3d", coord_value=1500.0, dropout_frames=tuple(range(20))
    )
    with pytest.raises(ladder.CorruptC3DInputError):
        ladder.validate_c3d_file(too_many)

    huge = _write_synthetic_c3d(tmp_path / "huge.c3d", coord_value=20_000.0)
    with pytest.raises(ladder.CorruptC3DInputError):
        ladder.validate_c3d_file(huge)


@pytest.mark.parametrize("missing", [87, 100])
def test_other_markers_cannot_hide_one_missing_track(
    tmp_path: Path, missing: int
) -> None:
    """A single lost track contributes at most 1/44 to file-wide dropout."""
    path = _write_synthetic_c3d(
        tmp_path / "lost.c3d", n_markers=44, dropout_frames=tuple(range(missing))
    )
    with pytest.raises(ladder.CorruptC3DInputError):
        ladder.validate_c3d_file(path)


def test_marker_limit_is_inclusive_and_independent(tmp_path: Path) -> None:
    """Check both boundaries without changing the aggregate limit."""
    path = _write_synthetic_c3d(
        tmp_path / "partial.c3d", n_markers=44, dropout_frames=tuple(range(86))
    )
    assert ladder.validate_c3d_file(path) == path
    assert ladder.validate_c3d_file(path, max_marker_dropout_fraction=0.86) == path
    with pytest.raises(ladder.CorruptC3DInputError):
        ladder.validate_c3d_file(path, max_marker_dropout_fraction=0.85)
    with pytest.raises(ladder.CorruptC3DInputError):
        ladder.validate_c3d_file(path, max_dropout_fraction=0.01)


@pytest.mark.parametrize(
    "bad_limit", [True, np.bool_(False), np.nan, np.inf, -0.01, 1.0, 1.5, "0.05"]
)
def test_c3d_invalid_dropout_limit(tmp_path: Path, bad_limit: Any) -> None:
    path = _write_synthetic_c3d(tmp_path / "valid.c3d")
    with pytest.raises(ladder.LadderValidationError):
        ladder.validate_c3d_file(path, max_dropout_fraction=bad_limit)
    with pytest.raises(ladder.LadderValidationError):
        ladder.validate_c3d_file(path, max_marker_dropout_fraction=bad_limit)


@pytest.mark.parametrize(
    "rel_path",
    [
        "data/cmu_mocap/subject_64/64_01.c3d",
        "data/cmu_mocap/subject_64/64_02.c3d",
        "data/C3D_TA_Driver.c3d",
        "data/C3D_TA_Iron.c3d",
    ],
)
def test_tracked_repo_c3d_captures_accepted(rel_path: str) -> None:
    require_ezc3d()
    path = REPO_ROOT / rel_path
    assert path.is_file()
    assert ladder.validate_c3d_file(path) == path
