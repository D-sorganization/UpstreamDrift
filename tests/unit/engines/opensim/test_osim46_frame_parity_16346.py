"""Failing-first tests for the #16346 AC-05 OpenSim 4.6 frame-alignment parity gate.

OpenSim reports positions in its Y-up ground frame; UpstreamDrift's canonical
frame is right-handed Z-up. The gate rotates OpenSim points with the shared
``frame_y_up_to_z_up`` helper and compares them, by name, with reference points
already in Z-up. Every contract check must also hold under ``python -O``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.opensim.python.motion_matching.coord_map import (
    frame_z_up_to_y_up,
)
from src.engines.physics_engines.opensim.python.osim46_frame_parity import (
    FRAME_PARITY_CONFIG_PATH,
    FrameParityReceipt,
    FrameParitySettings,
    OpenSimFrameParityError,
    load_frame_parity_settings,
    verify_opensim_frame_parity,
)
from src.engines.physics_engines.opensim.python.osim46_plugin_contract import (
    OpenSim46ContractError,
)
from src.engines.physics_engines.opensim.python.osim46_state_contract import (
    OpenSim46NumericError,
    OpenSimNonFiniteStateError,
)

pytestmark = pytest.mark.unit

SETTINGS = load_frame_parity_settings()
NAMES = ("pelvis", "torso", "head", "hand_r", "hand_l", "foot_r")
# Canonical Z-up reference positions (m) of a standing golfer at address.
REFERENCE_Z_UP = np.array(
    [
        [0.00, 0.00, 0.95],
        [0.02, 0.00, 1.30],
        [0.05, 0.00, 1.62],
        [0.35, -0.10, 0.80],
        [0.33, 0.05, 0.82],
        [0.00, -0.15, 0.05],
    ],
    dtype=np.float64,
)


def _opensim_y_up() -> np.ndarray:
    """The same points as OpenSim would report them in its Y-up ground frame."""
    return frame_z_up_to_y_up(REFERENCE_Z_UP)


def _verify(**overrides: Any) -> FrameParityReceipt:
    kwargs: dict[str, Any] = {
        "point_names": NAMES,
        "opensim_points_y_up": _opensim_y_up(),
        "reference_points_z_up": REFERENCE_Z_UP,
    }
    kwargs.update(overrides)
    return verify_opensim_frame_parity(**kwargs)


def _labels(receipt: FrameParityReceipt) -> set[str]:
    return {r.split(":", 1)[0] for r in receipt.failure_reasons}


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_settings_load_from_the_versioned_config() -> None:
    raw = json.loads(FRAME_PARITY_CONFIG_PATH.read_text(encoding="utf-8"))
    assert SETTINGS.max_point_error_m == raw["max_point_error_m"]
    assert SETTINGS.max_rms_error_m == raw["max_rms_error_m"]
    assert SETTINGS.min_points == raw["min_points"]
    assert SETTINGS.min_frame_spread_m == raw["min_frame_spread_m"]
    assert SETTINGS.bounds_status == raw["bounds_status"] == "provisional"
    assert raw["issue_ref"] == "#16346"
    assert raw["bounds_basis"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_point_error_m": 0.0},
        {"max_point_error_m": -1.0},
        {"max_point_error_m": float("inf")},
        {"max_point_error_m": float("nan")},
        {"max_point_error_m": True},
        {"max_point_error_m": np.True_},
        {"max_point_error_m": "0.001"},
        {"max_rms_error_m": 1.0},  # RMS limit above the point limit
        {"min_points": 2},
        {"min_points": 3.0},
        {"min_points": True},
        {"min_frame_spread_m": 0.0},
        {"bounds_status": "accepted"},
    ],
)
def test_unusable_settings_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(OpenSimFrameParityError):
        replace(SETTINGS, **overrides)


def test_numpy_scalar_settings_are_normalised() -> None:
    numpy_scalars: dict[str, Any] = {
        "min_points": np.int64(4),
        "max_point_error_m": np.float32(0.002),
    }
    s = replace(SETTINGS, **numpy_scalars)
    assert type(s.min_points) is int and s.min_points == 4
    assert type(s.max_point_error_m) is float


@pytest.mark.parametrize(
    ("key", "value"),
    [("schema_version", "other/1"), ("max_point_error_m", -1.0)],
)
def test_bad_config_file_is_rejected(tmp_path: Path, key: str, value: object) -> None:
    raw = json.loads(FRAME_PARITY_CONFIG_PATH.read_text(encoding="utf-8"))
    raw[key] = value
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(OpenSimFrameParityError):
        load_frame_parity_settings(path)


def test_errors_belong_to_the_osim46_contract_family() -> None:
    assert issubclass(OpenSimFrameParityError, OpenSim46ContractError)


# ---------------------------------------------------------------------------
# Parity verdicts
# ---------------------------------------------------------------------------


def test_correctly_rotated_opensim_points_pass_with_zero_error() -> None:
    receipt = _verify()
    assert receipt.passed is True
    assert receipt.failure_reasons == ()
    assert receipt.point_names == NAMES
    assert receipt.max_error_m == pytest.approx(0.0, abs=1e-15)
    assert receipt.rms_error_m == pytest.approx(0.0, abs=1e-15)
    assert receipt.bounds_status == SETTINGS.bounds_status


def test_points_already_in_z_up_are_caught_as_a_frame_error() -> None:
    """Feeding Z-up data as if it were OpenSim Y-up lays the golfer down."""
    receipt = _verify(opensim_points_y_up=REFERENCE_Z_UP.copy())
    assert receipt.passed is False
    assert {"max_point_error_m", "max_rms_error_m"} <= _labels(receipt)
    assert receipt.worst_point == "head"


def test_one_displaced_point_is_named_as_the_worst_point() -> None:
    shifted = REFERENCE_Z_UP.copy()
    shifted[3, 0] += SETTINGS.max_point_error_m * 2  # hand_r, along +X
    receipt = _verify(opensim_points_y_up=frame_z_up_to_y_up(shifted))
    assert "max_point_error_m" in _labels(receipt)
    assert receipt.worst_point == "hand_r"
    assert receipt.point_errors_m[3] == pytest.approx(SETTINGS.max_point_error_m * 2)


def test_rms_limit_fires_without_the_point_limit() -> None:
    """A uniform offset between the RMS and point limits trips only the RMS."""
    offset = (SETTINGS.max_rms_error_m + SETTINGS.max_point_error_m) / 2
    receipt = _verify(
        opensim_points_y_up=frame_z_up_to_y_up(REFERENCE_Z_UP + [offset, 0.0, 0.0])
    )
    assert _labels(receipt) == {"max_rms_error_m"}


def test_errors_equal_to_the_limits_pass() -> None:
    offset = SETTINGS.max_rms_error_m
    shifted = frame_z_up_to_y_up(REFERENCE_Z_UP + [0.0, 0.0, offset])
    measured = _verify(opensim_points_y_up=shifted)
    at_limit = replace(
        SETTINGS,
        max_point_error_m=measured.max_error_m,
        max_rms_error_m=measured.rms_error_m,
    )
    assert _verify(opensim_points_y_up=shifted, settings=at_limit).passed is True


def test_points_are_matched_by_name_not_by_row() -> None:
    order = [5, 4, 3, 2, 1, 0]
    receipt = _verify(
        point_names=tuple(NAMES[i] for i in order),
        opensim_points_y_up=_opensim_y_up()[order],
        reference_points_z_up=REFERENCE_Z_UP[order],
    )
    assert receipt.passed is True


def test_caller_arrays_are_not_mutated_and_receipt_is_read_only() -> None:
    opensim = _opensim_y_up()
    reference = REFERENCE_Z_UP.copy()
    before = (opensim.copy(), reference.copy())
    receipt = _verify(opensim_points_y_up=opensim, reference_points_z_up=reference)
    np.testing.assert_array_equal(opensim, before[0])
    np.testing.assert_array_equal(reference, before[1])
    assert not receipt.point_errors_m.flags.writeable


def test_receipt_refuses_a_writeable_error_array() -> None:
    """A receipt built around a still-writeable error array breaks its read-only contract."""
    receipt = _verify(
        opensim_points_y_up=_opensim_y_up(), reference_points_z_up=REFERENCE_Z_UP
    )
    writeable = np.array(receipt.point_errors_m, dtype=np.float64)
    assert writeable.flags.writeable
    with pytest.raises(OpenSimFrameParityError, match="read-only"):
        replace(receipt, point_errors_m=writeable)


# ---------------------------------------------------------------------------
# Input contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "names",
    [
        "pelvis",
        list(NAMES),
        (),
        NAMES[:-1],
        ("pelvis", "pelvis", "head", "hand_r", "hand_l", "foot_r"),
        (" pelvis", "torso", "head", "hand_r", "hand_l", "foot_r"),
        ("pelvis", "torso", "head", "hand_r", "hand_l", 7),
    ],
)
def test_bad_point_names_are_rejected(names: object) -> None:
    with pytest.raises(OpenSimFrameParityError, match="point_names"):
        _verify(point_names=names)


@pytest.mark.parametrize("field", ["opensim_points_y_up", "reference_points_z_up"])
@pytest.mark.parametrize(
    ("make", "error"),
    [
        (lambda a: np.where(a == a.flat[2], np.nan, a), OpenSimNonFiniteStateError),
        (lambda a: np.where(a == a.flat[2], np.inf, a), OpenSimNonFiniteStateError),
        (lambda a: a.astype(np.complex128), OpenSim46NumericError),
        (lambda a: a.astype(object), OpenSim46NumericError),
        (lambda a: a > 0, OpenSim46NumericError),
        (lambda a: [[True, 0.0, 1.0]] * len(a), OpenSim46NumericError),
        (lambda a: a[:, :2], OpenSimFrameParityError),
        (lambda a: a[:-1], OpenSimFrameParityError),
        (lambda a: a.ravel(), OpenSim46NumericError),
    ],
)
def test_bad_point_arrays_are_rejected(
    field: str, make: Any, error: type[Exception]
) -> None:
    base = {
        "opensim_points_y_up": _opensim_y_up(),
        "reference_points_z_up": REFERENCE_Z_UP,
    }
    with pytest.raises(error):
        _verify(**{field: make(base[field])})


def test_too_few_points_are_rejected() -> None:
    n = SETTINGS.min_points - 1
    with pytest.raises(OpenSimFrameParityError, match="min_points"):
        _verify(
            point_names=NAMES[:n],
            opensim_points_y_up=_opensim_y_up()[:n],
            reference_points_z_up=REFERENCE_Z_UP[:n],
        )


def test_collinear_reference_points_cannot_check_a_frame() -> None:
    """Points on one line cannot reveal a rotation about that line."""
    line = np.outer(np.linspace(0.0, 1.0, len(NAMES)), [0.0, 0.0, 1.0])
    with pytest.raises(OpenSimFrameParityError, match="min_frame_spread_m"):
        _verify(
            opensim_points_y_up=frame_z_up_to_y_up(line), reference_points_z_up=line
        )


@pytest.mark.parametrize("settings", ["strict", {}, 3])
def test_settings_must_be_frame_parity_settings(settings: object) -> None:
    with pytest.raises(OpenSimFrameParityError, match="FrameParitySettings"):
        _verify(settings=settings)


def test_receipt_postcondition_rejects_inconsistent_verdict() -> None:
    receipt = _verify()
    with pytest.raises(OpenSimFrameParityError, match="passed"):
        replace(receipt, passed=False)
