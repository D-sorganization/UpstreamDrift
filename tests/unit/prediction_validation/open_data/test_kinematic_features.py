"""Kinematic features against closed-form trajectories (MPL-9, #17184).

All sequences are synthetic. Joint indices are arbitrary test choices and say
nothing about the order in the published dataset.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.motion_datasets.multisense_contract import (
    MultiSenseEventsV1,
    MultiSenseSequenceV1,
)
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.open_data.kinematic_features import (
    FEATURE_NAMES,
    extract_kinematic_features,
    feature_matrix,
)

pytestmark = pytest.mark.unit

H = 1.0 / 96.0
FRAMES = 97
TIMES = np.arange(FRAMES) * H
ROLES = {
    "lead_hand": 0,
    "left_pelvis": 1,
    "right_pelvis": 2,
    "left_shoulder": 3,
    "right_shoulder": 4,
}
# Speed v(t) = MEAN - SWING cos(K (t - TOP)): minimum at TOP, peaks at TOP +- 0.25 s.
TOP = 48 * H
MEAN, SWING, K = 4.0, 3.0, 2.0 * np.pi / 0.5
START, IMPACT = 4 * H, 68 * H
PELVIS_RATE, THORAX_RATE = 2.0, 7.0


def _line(angle: np.ndarray, height: float) -> tuple[np.ndarray, np.ndarray]:
    half = 0.2 * np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), 1)
    centre = np.array([0.0, 0.0, height])
    return centre - half, centre + half


def _hand_track(times: np.ndarray) -> np.ndarray:
    tau = times - TOP
    track = np.zeros((times.size, 3))
    track[:, 0] = MEAN * tau - SWING / K * np.sin(K * tau)
    return track


def _sequence(
    hand: np.ndarray | None = None,
    *,
    unit_scale: float = 1.0,
    unit: str = "m",
    events: tuple[float, float] = (START, IMPACT),
    pelvis_offset: float = 0.0,
) -> MultiSenseSequenceV1:
    positions = np.zeros((FRAMES, 21, 3))
    positions[:, 0] = _hand_track(TIMES) if hand is None else hand
    pelvis = PELVIS_RATE * (TIMES - START) + pelvis_offset
    thorax = THORAX_RATE * (TIMES - START) + pelvis_offset
    positions[:, 1], positions[:, 2] = _line(pelvis, 0.9)
    positions[:, 3], positions[:, 4] = _line(thorax, 1.4)
    return MultiSenseSequenceV1(
        participant_id="P01",
        swing_id="synthetic",
        skill_group="Beginner",
        native_frame="z_up_rh",
        native_length_unit=unit,
        quat_order="wxyz",
        timestamps_s=TIMES,
        joint_positions=positions * unit_scale,
        root_quat=np.tile([1.0, 0.0, 0.0, 0.0], (FRAMES, 1)),
        events=MultiSenseEventsV1(events[0], events[1], events[1] + 0.1),
    )


def _difference_speed(times: np.ndarray) -> np.ndarray:
    """Exact central difference of the sinusoidal part of the hand track."""
    return MEAN - SWING * np.sin(K * H) / (K * H) * np.cos(K * (times - TOP))


def test_hand_speed_on_a_circle() -> None:
    radius, omega = 0.6, 5.0
    circle = radius * np.stack(
        (np.cos(omega * TIMES), np.zeros(FRAMES), np.sin(omega * TIMES)), axis=1
    )
    expected = radius * np.sin(omega * H) / H  # central difference of a circle
    assert expected == pytest.approx(radius * omega, rel=1e-3)
    # A constant speed has no top of backswing, so add a dip that leaves the
    # impact neighbourhood circular.
    track = _hand_track(TIMES)
    track[60:] = circle[60:] + (track[60] - circle[60])
    features = extract_kinematic_features(_sequence(track), joint_roles=ROLES)
    assert features["lead_hand_speed_at_impact"] == pytest.approx(expected, abs=1e-10)


def test_features_match_closed_form_values() -> None:
    features = extract_kinematic_features(_sequence(), joint_roles=ROLES)

    assert tuple(features) == FEATURE_NAMES
    window = TIMES[(TIMES >= START) & (TIMES <= IMPACT)]
    assert features["peak_lead_hand_speed"] == pytest.approx(
        _difference_speed(window).max(), abs=1e-10
    )
    assert features["lead_hand_speed_at_impact"] == pytest.approx(
        _difference_speed(np.array([IMPACT]))[0], abs=1e-10
    )
    assert features["peak_pelvis_thorax_separation"] == pytest.approx(
        (THORAX_RATE - PELVIS_RATE) * (IMPACT - START), abs=1e-10
    )
    assert features["downswing_duration"] == pytest.approx(IMPACT - TOP, abs=1e-12)


def test_impact_between_samples_is_interpolated() -> None:
    impact = 68.5 * H
    features = extract_kinematic_features(
        _sequence(events=(START, impact)), joint_roles=ROLES
    )
    speeds = _difference_speed(np.array([68 * H, 69 * H]))
    assert features["lead_hand_speed_at_impact"] == pytest.approx(speeds.mean())
    assert features["peak_pelvis_thorax_separation"] == pytest.approx(
        (THORAX_RATE - PELVIS_RATE) * (impact - START), abs=1e-10
    )


@pytest.mark.parametrize("offset", [3.0, -3.1])
def test_separation_is_unaffected_by_azimuth_wrapping(offset: float) -> None:
    features = extract_kinematic_features(
        _sequence(pelvis_offset=offset), joint_roles=ROLES
    )
    assert features["peak_pelvis_thorax_separation"] == pytest.approx(
        (THORAX_RATE - PELVIS_RATE) * (IMPACT - START), abs=1e-10
    )


def test_declared_length_unit_converts_to_metres() -> None:
    metres = extract_kinematic_features(_sequence(), joint_roles=ROLES)
    centimetres = extract_kinematic_features(
        _sequence(unit_scale=100.0, unit="cm"), joint_roles=ROLES
    )
    assert centimetres == pytest.approx(metres)


def test_joint_names_resolve_to_indices() -> None:
    named = ROLES | {"lead_hand": "Hips"}  # index 0 in the contract's order
    assert extract_kinematic_features(
        _sequence(), joint_roles=named
    ) == extract_kinematic_features(_sequence(), joint_roles=ROLES)


@pytest.mark.parametrize("role", sorted(ROLES))
def test_missing_role_is_refused(role: str) -> None:
    roles = {k: v for k, v in ROLES.items() if k != role}
    with pytest.raises(ContractError, match=role):
        extract_kinematic_features(_sequence(), joint_roles=roles)


@pytest.mark.parametrize("bad", [21, -1, True, 1.0, "NoSuchJoint"])
def test_bad_joint_is_refused(bad: object) -> None:
    with pytest.raises(ContractError, match="lead_hand"):
        extract_kinematic_features(_sequence(), joint_roles=ROLES | {"lead_hand": bad})


def test_unknown_role_and_degenerate_line_are_refused() -> None:
    with pytest.raises(ContractError, match="unknown"):
        extract_kinematic_features(_sequence(), joint_roles=ROLES | {"head": 6})
    with pytest.raises(ContractError, match="azimuth is undefined"):
        extract_kinematic_features(_sequence(), joint_roles=ROLES | {"right_pelvis": 1})


def test_short_window_is_refused() -> None:
    with pytest.raises(ContractError, match="at least 3"):
        extract_kinematic_features(
            _sequence(events=(START, START + 1.5 * H)), joint_roles=ROLES
        )


@pytest.mark.parametrize("events", [(START, 100 * H), (100 * H, 101 * H)])
def test_event_outside_stream_is_refused(events: tuple[float, float]) -> None:
    with pytest.raises(ContractError, match="outside the stream"):
        extract_kinematic_features(_sequence(events=events), joint_roles=ROLES)


def test_monotonic_speed_has_no_backswing_peak() -> None:
    track = np.zeros((FRAMES, 3))
    track[:, 0] = TIMES**2
    with pytest.raises(ContractError, match="no backswing speed peak"):
        extract_kinematic_features(_sequence(track), joint_roles=ROLES)


def test_still_hand_is_refused() -> None:
    with pytest.raises(ContractError, match="no backswing speed peak"):
        extract_kinematic_features(_sequence(np.zeros((FRAMES, 3))), joint_roles=ROLES)


def test_speed_without_minimum_before_impact_is_refused() -> None:
    # Impact falls while the speed is still dropping from its first peak.
    with pytest.raises(ContractError, match="top of the backswing is undefined"):
        extract_kinematic_features(
            _sequence(events=(START, TOP - 4 * H)), joint_roles=ROLES
        )


def test_feature_matrix_orders_and_refuses() -> None:
    row = {name: float(i) for i, name in enumerate(FEATURE_NAMES)}
    other = {name: value + 10.0 for name, value in reversed(list(row.items()))}
    table = {"a": row, "b": other}

    np.testing.assert_array_equal(
        feature_matrix(table, ["b", "a"]), [[10, 11, 12, 13], [0, 1, 2, 3]]
    )
    for units in ([], ["a", "a"], ["a", "c"]):
        with pytest.raises(ContractError):
            feature_matrix(table, units)
    with pytest.raises(ContractError, match="exactly the features"):
        feature_matrix({"a": {FEATURE_NAMES[0]: 1.0}}, ["a"])
    with pytest.raises(ContractError, match="finite"):
        feature_matrix({"a": row | {FEATURE_NAMES[0]: np.nan}}, ["a"])
