"""SI ↔ imperial dimensional gate for flight and rollout results (#15443).

Every number is float64 and every check is an explicit ``if``/``raise``, so the
suite behaves the same under ``python -O``. No mocks and no network.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.core.contracts.flight_rollout_unit_gate import (
    DEG_TO_RAD,
    MPH_TO_MPS,
    RPM_TO_RAD_S,
    YD_TO_M,
    DimensionalGateError,
    admit_si_flight_rollout,
    project_to_imperial_display,
    reconstruct_si_from_imperial_display,
)

pytestmark = pytest.mark.unit


def _canonical_tour_driver_si() -> dict[str, object]:
    """Tour driver: 112 mph club, 167 mph ball, 10.9 deg, 2680 rpm, 265 + 22 yd."""
    carry_m = 265.0 * YD_TO_M
    roll_m = 22.0 * YD_TO_M
    return {
        "unit_system": "SI",
        "club_speed_mps": 112.0 * MPH_TO_MPS,
        "ball_speed_mps": 167.0 * MPH_TO_MPS,
        "launch_angle_rad": 10.9 * DEG_TO_RAD,
        "backspin_rad_s": 2680.0 * RPM_TO_RAD_S,
        "sidespin_rad_s": -150.0 * RPM_TO_RAD_S,
        "carry_m": carry_m,
        "roll_m": roll_m,
        "total_m": carry_m + roll_m,
    }


def test_tv01_si_admission_and_imperial_round_trip_float64() -> None:
    payload = _canonical_tour_driver_si()
    before = dict(payload)
    si_rec = admit_si_flight_rollout(payload)
    assert payload == before  # caller mapping is not mutated
    assert si_rec.unit_system == "SI"
    assert type(si_rec.carry_m) is float

    disp = project_to_imperial_display(si_rec)
    assert disp.unit_system == "IMPERIAL_DISPLAY"
    expected = {
        "club_speed_mph": 112.0,
        "ball_speed_mph": 167.0,
        "launch_angle_deg": 10.9,
        "backspin_rpm": 2680.0,
        "sidespin_rpm": -150.0,
        "carry_yd": 265.0,
        "roll_yd": 22.0,
        "total_yd": 287.0,
    }
    for name, value in expected.items():
        assert math.isclose(getattr(disp, name), value, rel_tol=1e-12, abs_tol=1e-12)

    recovered = reconstruct_si_from_imperial_display(disp)
    for name in si_rec.__slots__[1:]:  # every numeric field
        assert math.isclose(
            getattr(recovered, name),
            getattr(si_rec, name),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )


def test_tv02_smash_factor_dimensionless_invariance() -> None:
    si_rec = admit_si_flight_rollout(_canonical_tour_driver_si())
    disp = project_to_imperial_display(si_rec)
    expected_smash = 167.0 / 112.0
    assert math.isclose(si_rec.smash_factor, expected_smash, rel_tol=1e-12)
    assert math.isclose(disp.smash_factor, si_rec.smash_factor, rel_tol=1e-12)
    assert math.isclose(
        disp.ball_speed_mph / disp.club_speed_mph, disp.smash_factor, rel_tol=1e-12
    )


@pytest.mark.parametrize(
    ("bad_field", "bad_value"),
    [
        ("club_speed_mps", True),
        ("ball_speed_mps", np.bool_(True)),
        ("launch_angle_rad", float("nan")),
        ("backspin_rad_s", float("inf")),
        ("carry_m", float("-inf")),
        ("roll_m", "20.0"),
        ("sidespin_rad_s", None),
    ],
)
def test_tv03_pre_coercion_bool_nan_inf_rejected(
    bad_field: str, bad_value: object
) -> None:
    payload = _canonical_tour_driver_si()
    payload[bad_field] = bad_value
    with pytest.raises(DimensionalGateError):
        admit_si_flight_rollout(payload)


def test_tv03b_missing_field_rejected() -> None:
    payload = _canonical_tour_driver_si()
    del payload["roll_m"]
    with pytest.raises(DimensionalGateError, match="roll_m"):
        admit_si_flight_rollout(payload)


def test_tv03c_numpy_scalars_admitted_as_builtin_float() -> None:
    payload = _canonical_tour_driver_si()
    payload["club_speed_mps"] = np.float64(112.0 * MPH_TO_MPS)
    payload["sidespin_rad_s"] = np.int64(0)
    si_rec = admit_si_flight_rollout(payload)
    assert type(si_rec.club_speed_mps) is float
    assert type(si_rec.sidespin_rad_s) is float


@pytest.mark.parametrize(
    ("leak_field", "leak_value"),
    [
        ("club_speed_mps", 112.0),  # mph leaked into m/s
        ("ball_speed_mps", 167.0),  # mph leaked into m/s
        ("launch_angle_rad", 10.9),  # degrees leaked into radians
        ("backspin_rad_s", 2680.0),  # rpm leaked into rad/s
        ("sidespin_rad_s", -2500.0),  # rpm leaked into rad/s
        ("total_m", 460.0),  # yards-scale total leaked into metres
    ],
)
def test_tv04_imperial_unit_leaks_rejected_at_si_boundary(
    leak_field: str, leak_value: float
) -> None:
    payload = _canonical_tour_driver_si()
    payload[leak_field] = leak_value
    if leak_field == "total_m":
        payload["carry_m"] = 440.0
        payload["roll_m"] = 20.0
    with pytest.raises(DimensionalGateError, match=leak_field):
        admit_si_flight_rollout(payload)


def test_tv05_distance_closure_and_unit_tag_fail_closed() -> None:
    broken_sum = _canonical_tour_driver_si()
    broken_sum["total_m"] = (265.0 + 22.0) * YD_TO_M + 1e-6
    with pytest.raises(DimensionalGateError, match="closure"):
        admit_si_flight_rollout(broken_sum)

    for tag in ("IMPERIAL_DISPLAY", None, "si"):
        wrong_tag = _canonical_tour_driver_si()
        wrong_tag["unit_system"] = tag
        with pytest.raises(DimensionalGateError, match="unit_system"):
            admit_si_flight_rollout(wrong_tag)

    untagged = _canonical_tour_driver_si()
    del untagged["unit_system"]
    with pytest.raises(DimensionalGateError, match="unit_system"):
        admit_si_flight_rollout(untagged)


def test_tv05b_non_mapping_payload_rejected() -> None:
    with pytest.raises(DimensionalGateError):
        admit_si_flight_rollout([("unit_system", "SI")])  # type: ignore[arg-type]


def test_tv05c_ball_speed_without_club_speed_rejected() -> None:
    payload = _canonical_tour_driver_si()
    payload["club_speed_mps"] = 0.0
    with pytest.raises(DimensionalGateError, match="club_speed_mps"):
        admit_si_flight_rollout(payload)


def test_tv05d_reconstruct_rejects_wrong_tag_and_broken_display() -> None:
    disp = project_to_imperial_display(
        admit_si_flight_rollout(_canonical_tour_driver_si())
    )
    with pytest.raises(DimensionalGateError, match="unit_system"):
        reconstruct_si_from_imperial_display(
            replace(disp, unit_system="SI")  # type: ignore[arg-type]
        )
    with pytest.raises(DimensionalGateError, match="closure"):
        reconstruct_si_from_imperial_display(
            replace(disp, total_yd=disp.total_yd + 1.0)
        )
    with pytest.raises(DimensionalGateError):
        reconstruct_si_from_imperial_display("not a display")  # type: ignore[arg-type]


def test_tv06_zero_roll_and_zero_club_speed_edge_bounds() -> None:
    still = _canonical_tour_driver_si()
    for name in ("club_speed_mps", "ball_speed_mps", "carry_m", "roll_m", "total_m"):
        still[name] = 0.0
    si_rec = admit_si_flight_rollout(still)
    assert si_rec.smash_factor == 0.0
    disp = project_to_imperial_display(si_rec)
    assert disp.total_yd == 0.0
    assert disp.smash_factor == 0.0


def test_tv07_records_are_immutable_and_error_is_value_error() -> None:
    si_rec = admit_si_flight_rollout(_canonical_tour_driver_si())
    with pytest.raises(AttributeError):
        si_rec.carry_m = 1.0  # type: ignore[misc]
    assert issubclass(DimensionalGateError, ValueError)


# --- Gemini review 6368362761 (#16785): each written failing first. ---

_SI_FLOATS: tuple[str, ...] = ("club_speed_mps", "ball_speed_mps", "launch_angle_rad")
_SI_FLOATS += ("backspin_rad_s", "sidespin_rad_s", "carry_m", "roll_m", "total_m")
_DISPLAY_FLOATS: tuple[str, ...] = (
    "club_speed_mph",
    "ball_speed_mph",
    "launch_angle_deg",
)
_DISPLAY_FLOATS += ("backspin_rpm", "sidespin_rpm", "carry_yd", "roll_yd", "total_yd")
_BAD_SCALARS = [True, np.bool_(False), "112.0", None, math.nan, math.inf, -math.inf]


@pytest.mark.parametrize("gap_m", [0.92e-9, 0.95e-9, 0.99e-9])
def test_tv08_admitted_closure_gap_survives_yard_projection(gap_m: float) -> None:
    """An SI gap in (0.9144e-9, 1e-9] m is > 1e-9 once expressed in yards."""
    payload = _canonical_tour_driver_si() | {"carry_m": 200.0, "roll_m": 20.0}
    si_rec = admit_si_flight_rollout(payload | {"total_m": 220.0 + gap_m})
    disp = project_to_imperial_display(si_rec)
    assert abs(disp.total_yd - (disp.carry_yd + disp.roll_yd)) > 1e-9
    back = reconstruct_si_from_imperial_display(disp)
    assert back.total_m == pytest.approx(si_rec.total_m, rel=1e-12)


@pytest.mark.parametrize("field", _SI_FLOATS + ("smash_factor",))
@pytest.mark.parametrize("bad", _BAD_SCALARS)
def test_tv09_projection_rejects_invalid_record_fields(field: str, bad: object) -> None:
    si_rec = admit_si_flight_rollout(_canonical_tour_driver_si())
    with pytest.raises(DimensionalGateError):
        project_to_imperial_display(replace(si_rec, **{field: bad}))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "change",
    [{"unit_system": "IMPERIAL_DISPLAY"}, {"club_speed_mps": 112.0}, {"carry_m": -1.0}],
)
def test_tv09b_projection_rejects_wrong_tag_and_out_of_envelope(change: dict) -> None:
    si_rec = admit_si_flight_rollout(_canonical_tour_driver_si())
    with pytest.raises(DimensionalGateError):
        project_to_imperial_display(replace(si_rec, **change))


@pytest.mark.parametrize("field", _DISPLAY_FLOATS)
@pytest.mark.parametrize("bad", _BAD_SCALARS)
def test_tv10_reconstruction_rejects_invalid_display_fields(
    field: str, bad: object
) -> None:
    """Rejected before ``value * FACTOR`` can coerce a bool or raise TypeError."""
    disp = project_to_imperial_display(
        admit_si_flight_rollout(_canonical_tour_driver_si())
    )
    with pytest.raises(DimensionalGateError):
        reconstruct_si_from_imperial_display(replace(disp, **{field: bad}))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "change",
    [
        {"launch_angle_rad": math.pi / 2},
        {"launch_angle_rad": -math.pi / 2},
        {"club_speed_mps": -1.0},
        {"ball_speed_mps": -1.0},
        {"roll_m": -1.0},
        {"carry_m": 300.0},  # carry exceeds total
    ],
)
def test_tv11_boundary_rejections(change: dict) -> None:
    with pytest.raises(DimensionalGateError):
        admit_si_flight_rollout(_canonical_tour_driver_si() | change)
