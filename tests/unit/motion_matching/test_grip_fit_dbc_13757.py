"""DbC hardening and receipt-verification tests for grip_fit (HRG-HX1, #13757).

The neutral-prior fit landed earlier, but its inputs were only partly
validated: bool/string/NaN/inf values silently coerced through
``np.asarray(..., dtype=float)``, non-rotation stacks were accepted, ranges
were not checked at construction, and ``GripFit.as_document()`` omitted the
prior weight and neutral deviations its own DbC postcondition promises.
These tests pin the hardened contract and a receipt verifier that
recomputes every reported metric from the recorded rotation, so a forged
receipt is rejected instead of trusted.
"""

from __future__ import annotations

import pytest

import numpy as np
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching import grip_fit as module

pytestmark = pytest.mark.unit

BASE = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
RANGES = [(-90.0, 90.0), (-40.0, 25.0), (-70.0, 70.0)]
NAN = float("nan")
INF = float("inf")


def _stack(frames: int = 6) -> np.ndarray:
    rng = np.random.default_rng(7)
    angles = rng.uniform(-0.4, 0.4, size=(frames, 3))
    return module.wrist_rotation(angles, BASE)


# ---------------------------------------------------------------------------
# Rotation stacks / single rotations must be genuine SO(3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        np.stack([2.0 * np.eye(3)]),
        np.stack([np.diag([1.0, 1.0, -1.0])]),
        np.stack([np.zeros((3, 3))]),
        np.eye(3, dtype=bool)[None],
        np.array([[["1.0"] * 3] * 3]),
    ],
)
def test_wrist_angles_rejects_non_rotation_stacks(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        module.wrist_angles(bad, BASE)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [NAN, INF, -INF])
def test_wrist_angles_rejects_non_finite(value: float) -> None:
    bad = _stack(2)
    bad[0, 0, 0] = value
    with pytest.raises(ValueError):
        module.wrist_angles(bad, BASE)


@pytest.mark.parametrize(
    "euler",
    [
        [True, 0.0, 0.0],
        ["10.0", 0.0, 0.0],
        [NAN, 0.0, 0.0],
        [INF, 0.0, 0.0],
        [None, 0.0, 0.0],
    ],
)
def test_grip_rotation_rejects_bool_str_nonfinite(euler: list) -> None:
    with pytest.raises(ValueError):
        module.grip_rotation(euler)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "angles", [[[NAN, 0.0, 0.0]], [[INF, 0.0, 0.0]], [[[True, 0.0, 0.0]]][0]]
)
def test_wrist_rotation_rejects_non_finite_or_bool(angles: list) -> None:
    with pytest.raises(ValueError):
        module.wrist_rotation(np.asarray(angles, dtype=object), BASE)


def test_neutral_deviation_rejects_non_rotation() -> None:
    objective = module.ExcessObjective(_stack(2), BASE, RANGES)
    with pytest.raises(ValueError):
        objective.neutral_deviation_deg(2.0 * np.eye(3))
    with pytest.raises(ValueError):
        objective.neutral_deviation_deg(np.diag([1.0, 1.0, -1.0]))


# ---------------------------------------------------------------------------
# Ranges / weights are validated at construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ranges",
    [
        [(NAN, 1.0)] * 3,
        [(0.0, INF)] * 3,
        [(1.0, 0.0)] * 3,
        [(True, 1.0)] * 3,
        [("0.0", 1.0)] * 3,
        [(-90.0, 90.0)],
        [(-90.0, 90.0), (-40.0, 25.0)],
    ],
)
def test_excess_objective_rejects_bad_ranges_at_construction(ranges: list) -> None:
    with pytest.raises(ValueError):
        module.ExcessObjective(_stack(2), BASE, ranges)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "weights",
    [
        [True, 1.0, 1.0],
        ["1.0", 1.0, 1.0],
        [NAN, 1.0, 1.0],
        [INF, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
        [1.0, 1.0],
    ],
)
def test_excess_objective_rejects_bad_weights(weights: list) -> None:
    with pytest.raises(ValueError):
        module.ExcessObjective(_stack(2), BASE, RANGES, weights=weights)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_ranges",
    [[(NAN, 1.0)] * 3, [(True, 1.0)] * 3],
)
def test_excess_deg_rejects_non_finite_or_bool_ranges(bad_ranges: list) -> None:
    with pytest.raises(ValueError):
        module.excess_deg(np.zeros((2, 3)), bad_ranges)  # type: ignore[arg-type]


def test_excess_deg_rejects_non_finite_angles() -> None:
    with pytest.raises(ValueError):
        module.excess_deg(np.array([[INF, 0.0, 0.0]]), RANGES)


# ---------------------------------------------------------------------------
# Fit grid parameters and neutral target
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grid_half_deg": NAN},
        {"grid_half_deg": INF},
        {"grid_half_deg": True},
        {"grid_half_deg": "90"},
        {"grid_step_deg": NAN},
        {"grid_step_deg": INF},
        {"grid_step_deg": True},
        {"grid_step_deg": -15.0},
        {"neutral_prior_weight_deg2": True},
        {"neutral_prior_weight_deg2": "0.1"},
    ],
)
def test_fit_rejects_bad_grid_and_prior(kwargs: dict) -> None:
    call_kwargs: dict = {"grid_step_deg": 45.0}
    call_kwargs.update(kwargs)
    with pytest.raises(ValueError):
        module.fit_grip_rotation(_stack(3), BASE, RANGES, **call_kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "neutral", [[True, 0.0, 0.0], ["0.0", 0.0, 0.0], [NAN, 0.0, 0.0]]
)
def test_fit_rejects_bad_explicit_neutral(neutral: list) -> None:
    with pytest.raises(ValueError):
        module.fit_grip_rotation(
            _stack(3),
            BASE,
            RANGES,
            grid_step_deg=45.0,
            side=neutral,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# weighted_frames stack / impact validation (frames need not be rotations)
# ---------------------------------------------------------------------------


def test_weighted_frames_rejects_bool_str_nonfinite_stacks() -> None:
    with pytest.raises(ValueError):
        module.weighted_frames(np.eye(3, dtype=bool)[None])
    with pytest.raises(ValueError):
        module.weighted_frames(np.array([[["1.0"] * 3] * 3]))
    bad = np.zeros((2, 3, 3))
    bad[0, 0, 0] = NAN
    with pytest.raises(ValueError):
        module.weighted_frames(bad)


def test_weighted_frames_rejects_bool_impact_frame() -> None:
    with pytest.raises(ValueError):
        module.weighted_frames(
            np.zeros((3, 3, 3)), True, window_frames=1, window_weight=1
        )  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Receipt records neutral prior + deviations; verifier recomputes them
# ---------------------------------------------------------------------------


def _fit_with_prior() -> module.GripFit:
    return module.fit_grip_rotation(
        _stack(12),
        BASE,
        RANGES,
        grid_step_deg=45.0,
        neutral_prior_weight_deg2=0.01,
        side="R",
    )


def test_as_document_records_neutral_prior_and_deviations() -> None:
    fit = _fit_with_prior()
    doc = fit.as_document()
    assert doc["neutral_prior_weight_deg2"] == pytest.approx(0.01, rel=1e-12)
    assert doc["neutral_deviation_before_deg"] == pytest.approx(
        fit.neutral_deviation_before_deg, abs=0.051
    )
    assert doc["neutral_deviation_after_deg"] == pytest.approx(
        fit.neutral_deviation_after_deg, abs=0.051
    )


def test_verify_grip_fit_document_accepts_genuine_receipt() -> None:
    fit = _fit_with_prior()
    module.verify_grip_fit_document(
        fit.as_document(),
        _stack(12),
        BASE,
        RANGES,
        neutral_prior_weight_deg2=0.01,
        side="R",
    )


@pytest.mark.parametrize(
    "tamper",
    [
        lambda d: d.__setitem__(
            "cost_after_rms_excess_deg", d["cost_after_rms_excess_deg"] + 25.0
        ),
        lambda d: d.__setitem__(
            "neutral_deviation_after_deg", d["neutral_deviation_after_deg"] + 25.0
        ),
        lambda d: d.__setitem__("neutral_prior_weight_deg2", 99.0),
        lambda d: d.__setitem__("rotation_deg", [v + 30.0 for v in d["rotation_deg"]]),
        lambda d: d.__setitem__(
            "max_excess_after_deg",
            {k: v + 25.0 for k, v in d["max_excess_after_deg"].items()},
        ),
        lambda d: d.pop("neutral_deviation_before_deg"),
    ],
)
def test_verify_grip_fit_document_rejects_forged_receipt(tamper) -> None:
    doc = _fit_with_prior().as_document()
    tamper(doc)
    with pytest.raises(ValueError):
        module.verify_grip_fit_document(
            doc,
            _stack(12),
            BASE,
            RANGES,
            neutral_prior_weight_deg2=0.01,
            side="R",
        )


def test_verify_grip_fit_document_rejects_wrong_prior_weight_used_at_fit() -> None:
    doc = _fit_with_prior().as_document()
    with pytest.raises(ValueError):
        module.verify_grip_fit_document(
            doc, _stack(12), BASE, RANGES, neutral_prior_weight_deg2=0.0, side="R"
        )


# ---------------------------------------------------------------------------
# Review 6429967439 regressions: complex prior weight, huge ints, reflection base
# ---------------------------------------------------------------------------

HUGE_INT = 10**400


@pytest.mark.parametrize(
    "bad_value",
    [np.complex128(1 + 2j), np.complex128(1 + 0j), 1 + 0j, np.bool_(True)],
)
def test_prior_weight_rejects_complex_and_bool(bad_value: object) -> None:
    with pytest.raises(ValueError):
        module.ExcessObjective(
            _stack(2),
            BASE,
            RANGES,
            neutral_prior_weight_deg2=bad_value,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        module.fit_grip_rotation(
            _stack(2),
            BASE,
            RANGES,
            grid_step_deg=45.0,
            neutral_prior_weight_deg2=bad_value,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grid_half_deg": HUGE_INT},
        {"grid_step_deg": HUGE_INT},
        {"neutral_prior_weight_deg2": HUGE_INT},
    ],
)
def test_fit_rejects_huge_int_without_overflow(kwargs: dict) -> None:
    call_kwargs: dict = {"grid_step_deg": 45.0}
    call_kwargs.update(kwargs)
    with pytest.raises(ValueError):
        module.fit_grip_rotation(_stack(3), BASE, RANGES, **call_kwargs)  # type: ignore[arg-type]


def test_excess_objective_rejects_huge_prior_weight() -> None:
    with pytest.raises(ValueError):
        module.ExcessObjective(
            _stack(2),
            BASE,
            RANGES,
            neutral_prior_weight_deg2=HUGE_INT,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "key",
    [
        "cost_before_rms_excess_deg",
        "cost_after_rms_excess_deg",
        "neutral_prior_weight_deg2",
        "neutral_deviation_before_deg",
        "neutral_deviation_after_deg",
    ],
)
def test_verify_rejects_huge_int_receipt_fields(key: str) -> None:
    doc = _fit_with_prior().as_document()
    doc[key] = HUGE_INT
    with pytest.raises(ValueError):
        module.verify_grip_fit_document(
            doc,
            _stack(12),
            BASE,
            RANGES,
            neutral_prior_weight_deg2=0.01,
            side="R",
        )


def test_verify_rejects_huge_int_per_angle_receipt() -> None:
    doc = _fit_with_prior().as_document()
    doc["max_excess_after_deg"] = dict.fromkeys(module.ANGLE_NAMES, HUGE_INT)  # type: ignore[assignment]
    with pytest.raises(ValueError):
        module.verify_grip_fit_document(
            doc,
            _stack(12),
            BASE,
            RANGES,
            neutral_prior_weight_deg2=0.01,
            side="R",
        )


def test_reflection_wrist_base_rejected_at_construction() -> None:
    reflection = BASE.copy()
    reflection[:, 0] = -reflection[:, 0]
    assert np.allclose(reflection @ reflection.T, np.eye(3))
    assert np.allclose(reflection.T @ np.array([0.0, 0.0, 1.0]), module.WRIST_BASE_AXIS)
    assert np.linalg.det(reflection) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        module.ExcessObjective(_stack(2), reflection, RANGES)
    with pytest.raises(ValueError):
        module.wrist_angles(_stack(2), reflection)
    with pytest.raises(ValueError):
        module.wrist_rotation(np.zeros((2, 3)), reflection)


def test_valid_inputs_still_accepted() -> None:
    # Integer ranges/weights and int euler angles remain valid numeric input.
    objective = module.ExcessObjective(
        _stack(3), BASE, [(-90, 90), (-40, 25), (-70, 70)], weights=[1, 2, 1]
    )
    assert objective.cost(np.eye(3)) >= 0.0
    rotation = Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_matrix()
    assert np.allclose(module.grip_rotation([10, -20, 30]), rotation)


def _prior_sweep(relative: np.ndarray) -> np.ndarray:
    """Report unpenalized RMS excess, neutral distance and set in degrees."""
    from src.shared.python.motion_matching.grip_contract import hand_from_euler

    rows = []
    for weight in (0.0, 0.001, 0.1):
        fit = module.fit_grip_rotation(
            relative,
            BASE,
            RANGES,
            grid_step_deg=30.0,
            neutral_prior_weight_deg2=weight,
            side="L",
        )
        excess = module.excess_deg(fit.angles_after_deg, RANGES)
        rms = float(np.sqrt(np.mean(excess**2)))
        gamma = hand_from_euler(fit.rotation_deg).gamma_deg
        rows.append((rms, fit.neutral_deviation_after_deg, gamma))
    result = np.array(rows)
    if np.ptp(result[:, 0]) < 1e-9:
        raise ValueError("no residual contrast to support a prior choice")
    return result


def test_synthetic_prior_tradeoff() -> None:
    """A strong prior buys neutral proximity at a measurable ROM cost."""
    from src.shared.python.motion_matching.grip_contract import (
        HandAngles,
        hand_to_euler,
    )

    grip = module.grip_rotation(hand_to_euler(HandAngles(15, 40, 12)))
    limits = np.array(RANGES).T
    wrist = module.wrist_rotation(np.deg2rad(limits), BASE)
    rows = _prior_sweep(wrist @ grip.T)
    assert np.isfinite(rows).all()
    assert rows[0, 0] < rows[-1, 0]
    assert rows[0, 1] > rows[-1, 1]
    spread = float(np.ptp(rows[:, 2]))
    assert spread > 0
    print("RMS, neutral distance, gamma (deg)", rows, "gamma spread", spread)


def test_flat_data_cannot_select_a_prior() -> None:
    """A static pose equally compatible with multiple grips cannot choose one."""
    from src.shared.python.motion_matching.grip_contract import neutral_euler_deg

    neutral = module.grip_rotation(neutral_euler_deg("L"))
    static = module.wrist_rotation(np.zeros((6, 3)), BASE) @ neutral.T
    with pytest.raises(ValueError, match="no residual contrast"):
        _prior_sweep(static)
