"""Synthetic known answers through the #18152 public entry point."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from math import sqrt
from typing import Any

import numpy as np
import pytest

from src.shared.python.biomechanics import inertia_sensitivity as sensitivity
from src.shared.python.biomechanics.club_inertia_partition import RigidInertia
from src.shared.python.estimation.mosaic.planar_chain import PlanarChain

pytestmark = pytest.mark.unit

# Test choices only. All thresholds are absolute central interval widths.
PLAN = sensitivity.SensitivityPlan(
    kinematics="held",
    draws=128,
    seed=18152,
    torque_width_nm=0.5,
    work_width_j=0.25,
    force_width_n=1.0,
    moment_width_nm=0.125,
)
T = np.array([0.0, 1.0, 3.0])
MOTION = sensitivity.HeldMotion(
    ("pin",), T, T[:, None] ** 2, 2 * T[:, None], np.full((3, 1), 2.0)
)
SMALL = sensitivity.SegmentPoint(2.0, 0.25, (0.125, 0.125, 0.0625))
LARGE = sensitivity.SegmentPoint(4.0, 0.5, (0.25, 0.25, 0.125))
PRIOR = sensitivity.EmpiricalPrior(
    source="synthetic transfer between a rotating link and a fixed base",
    total_mass_kg=6.0,
    lengths_m={"link": 2.0, "base": 1.0},
    rows=({"link": SMALL, "base": LARGE}, {"link": LARGE, "base": SMALL}),
)


def _pin(
    bodies: Mapping[str, RigidInertia], motion: sensitivity.HeldMotion
) -> sensitivity.Loads:
    """Zero-gravity gripped test link. The fixed base does not rotate."""
    body = bodies["link"]
    mass, radius = body.mass_kg, body.com_m[2]
    assert mass + bodies["base"].mass_kg == 6.0
    assert body.com_m == (0, 0, 0.5 if mass == 2 else 1)
    # Map segment (z, x, y) to the planar (x, y, z) axes. Move I to the pin.
    inertia = body.inertia_com_kg_m2
    expected = [0.125, 0.125, 0.03125] if mass == 2 else [1.0, 1.0, 0.25]
    np.testing.assert_array_equal(inertia, np.diag(expected))
    params = np.array([mass, mass * radius, 0.0, inertia[1, 1] + mass * radius**2])
    chain = PlanarChain(np.array([2.0]), np.array([True]), gravity=np.zeros(2))
    q, v, a = motion.q_rad, motion.qd_rad_s, motion.qdd_rad_s2
    torque = chain.regressor(q, v, a) @ params
    # Analytical net load on the link at the pin, expressed in world axes.
    zero = np.zeros_like(q)
    radial = np.hstack((np.cos(q), np.sin(q), zero))
    tangent = np.hstack((-np.sin(q), np.cos(q), zero))
    force = mass * radius * (a * tangent - v**2 * radial)
    return sensitivity.Loads(torque, force, np.hstack((zero, zero, torque)))


def _run(**overrides: Any) -> dict[str, Any]:
    args = {"plan": PLAN, "motion": MOTION, "prior": PRIOR, "evaluate": _pin}
    return sensitivity.run_sensitivity(**{**args, **overrides})


def test_seeded_joint_prior_through_planar_regressor() -> None:
    result = _run()
    assert json.loads(json.dumps(result, allow_nan=False)) == result == _run()
    assert result["label"] == "prior-conditional sensitivity"
    assert result["plan"]["kinematics"] == "held"
    assert result["thresholds"] == PLAN.thresholds()
    assert "p97.5 minus p2.5" in result["materiality"]
    assert result["prior_source"] == PRIOR.source
    assert result["row_counts"] == [70, 58]
    assert _run(plan=replace(PLAN, seed=72))["row_counts"] != [70, 58]
    assert result["joint_names"] == ["pin"]
    assert result["time_s"] == T.tolist()
    assert "world" in result["wrench_convention"]
    assert "midpoint" in result["wrench_convention"]
    out = result["outputs"]
    # I_pin = 0.625 or 5 kg m², alpha = 2 rad/s², angle swept = 9 rad.
    for metric in ("peak_abs_torque_nm", "rms_torque_nm"):
        assert out[metric]["p025"] == out[metric]["p50"] == [1.25]
        assert out[metric]["p975"] == [10.0]
        assert out[metric]["material"] == [True]
    assert out["net_work_j"]["p025"] == [11.25]
    assert out["net_work_j"]["p975"] == [90.0]
    assert out["grip_force_n"]["p025"][0] == [0.0, 2.0, 0.0]
    assert out["grip_force_n"]["p975"][0] == [0.0, 8.0, 0.0]
    assert out["grip_moment_nm"]["p975"][0] == [0.0, 0.0, 10.0]
    assert out["peak_grip_force_n"]["p025"] == pytest.approx(sqrt(1300))
    assert out["rms_grip_force_n"]["p975"] == pytest.approx(4 * sqrt(444))
    assert out["peak_grip_moment_nm"]["p975"] == 10.0
    assert out["rms_grip_moment_nm"]["p025"] == 1.25


def test_nonuniform_clock_signed_work_and_separate_wrench_units() -> None:
    velocity = np.tile([2.0, -1.0], (3, 1))
    motion = sensitivity.HeldMotion(
        ("a", "b"), T, T[:, None] * velocity, velocity, np.zeros_like(velocity)
    )
    loads = sensitivity.Loads(
        np.array([[-4, 3], [2, 3], [2, 3]]),
        np.array([[3, -4, 0], [0, 0, 0], [0, 0, 12]]),
        np.array([[0, 0, -2], [1, 2, 2], [0, 0, 0]]),
    )
    out = _run(motion=motion, evaluate=lambda *_: loads)["outputs"]
    assert out["peak_abs_torque_nm"]["p50"] == [4, 3]
    assert out["rms_torque_nm"]["p50"] == pytest.approx([sqrt(6), 3])
    assert out["net_work_j"]["p50"] == [6, -9]
    assert out["net_work_j"]["material"] == [False, False]
    assert out["grip_force_n"]["p50"] == loads.grip_force_n.tolist()
    assert out["grip_moment_nm"]["p50"] == loads.grip_moment_nm.tolist()
    assert out["peak_grip_force_n"]["p50"] == 12
    assert out["rms_grip_force_n"]["p50"] == pytest.approx(sqrt(313 / 6))
    assert out["peak_grip_moment_nm"]["p50"] == 3
    assert out["rms_grip_moment_nm"]["p50"] == pytest.approx(sqrt(31 / 6))


def test_missing_prior_is_unavailable_without_calling_evaluator() -> None:
    result = _run(prior=None, evaluate=lambda *_: pytest.fail("invented a prior"))
    assert result["status"] == "unavailable"
    assert result["row_counts"] == []
    assert result["outputs"] is None
    assert "de Leva" in result["reason"] and "Dumas" in result["reason"]


def test_empirical_quantiles_use_draw_multiplicities_and_preserve_axes() -> None:
    # Integer-coded synthetic rows. Ranks 4, 64 and 125 of 128 draws are
    # 2, 30 and 63. Both extremes and the unweighted median differ.
    point = replace(LARGE, radii_fraction=(0.25, 0.21875, 0.125))
    rows = tuple(
        {"link": replace(point, mass_kg=i), "base": replace(SMALL, mass_kg=65 - i)}
        for i in range(1, 65)
    )
    prior = replace(PRIOR, rows=rows, total_mass_kg=65.0, source="synthetic ranks")
    seen = []

    def evaluate(
        bodies: Mapping[str, RigidInertia], _: sensitivity.HeldMotion
    ) -> sensitivity.Loads:
        body = bodies["link"]
        seen.append(body.mass_kg)
        np.testing.assert_array_equal(
            body.inertia_com_kg_m2,
            body.mass_kg * np.diag([0.25, 0.19140625, 0.0625]),
        )
        return sensitivity.Loads(
            np.full((3, 1), body.mass_kg), np.zeros((3, 3)), np.zeros((3, 3))
        )

    result = _run(prior=prior, evaluate=evaluate)
    assert sum(result["row_counts"]) == 128
    assert len(set(seen)) == len(seen) == 54
    peak = result["outputs"]["peak_abs_torque_nm"]
    assert [peak[key] for key in ("p025", "p50", "p975")] == [[2], [30], [63]]


@pytest.mark.parametrize(
    "bad", [None, {"link": None, "base": SMALL}, {"link": LARGE, "base": 4}]
)
def test_reject_malformed_prior_rows_before_evaluation(bad: Any) -> None:
    with pytest.raises((ValueError, TypeError), match="row"):
        _run(prior=replace(PRIOR, rows=(bad,)), evaluate=lambda *_: pytest.fail())


def test_reject_wrong_result_type_and_unrepresentable_duration() -> None:
    for field in ("plan", "motion", "prior"):
        with pytest.raises(TypeError):
            _run(**{field: "missing"})
    with pytest.raises((ValueError, TypeError), match="Loads"):
        _run(evaluate=lambda *_: None)
    with pytest.raises(ValueError, match="duration"):
        replace(MOTION, time_s=np.array([-1e308, 1, 1e308]))


def test_masked_data_cannot_expose_finite_backing_values() -> None:
    with pytest.raises(ValueError, match="time_s"):
        replace(MOTION, time_s=np.ma.array(T, mask=[False, True, False]))
    with pytest.raises(ValueError, match="grip_force_n"):
        loads = sensitivity.Loads(
            np.zeros((3, 1)), np.ma.array(np.eye(3), mask=True), np.zeros((3, 3))
        )
        _run(evaluate=lambda *_: loads)


def _cycle() -> list[Any]:
    values: list[Any] = []
    values.append(values)
    return values


@pytest.mark.parametrize("bad", [_cycle(), np.zeros((1,) * 40)])
def test_excessive_motion_nesting_rejected_before_evaluation(bad: Any) -> None:
    with pytest.raises(ValueError, match="q_rad"):
        replace(MOTION, q_rad=bad)


def test_width_threshold_is_inclusive_and_unit_specific() -> None:
    def evaluate(
        bodies: Mapping[str, RigidInertia], _: sensitivity.HeldMotion
    ) -> sensitivity.Loads:
        load = np.full((3, 1), bodies["link"].mass_kg / 4)
        along_x = np.hstack((load, np.zeros((3, 2))))
        return sensitivity.Loads(load, 2 * along_x, 0.25 * along_x)

    t = np.array([0.0, 0.25, 0.5])
    motion = sensitivity.HeldMotion(
        ("pin",), t, t[:, None], np.ones((3, 1)), np.zeros((3, 1))
    )
    out = _run(motion=motion, evaluate=evaluate)["outputs"]
    assert out["net_work_j"]["material"] == [True]
    assert out["peak_abs_torque_nm"]["material"] == [True]
    assert out["rms_torque_nm"]["material"] == [True]
    assert out["grip_force_n"]["material"] == [[True, False, False]] * 3
    assert out["grip_moment_nm"]["material"] == [[True, False, False]] * 3
    higher = replace(PLAN, work_width_j=np.nextafter(0.25, 1.0))
    revised = _run(plan=higher, motion=motion, evaluate=evaluate)["outputs"]
    assert revised["net_work_j"]["material"] == [False]


@pytest.mark.parametrize(
    "change",
    [
        {"mass_kg": True},
        {"mass_kg": float("nan")},
        {"mass_kg": -2.0},
        {"mass_kg": 2000.0},  # wrong budget, no silent renormalization
        {"com_fraction": 0.0},
        {"com_fraction": 1.1},
        {"com_fraction": "0.25"},
        {"radii_fraction": (0.2, 0.2)},
        {"radii_fraction": (0.2, 0.2, 0)},
        {"radii_fraction": (-0.1, 0.2, 0.2)},
        {"radii_fraction": (20, 20, 20)},
        {"radii_fraction": (0.1, np.inf, 0.1)},
        {"radii_fraction": (0.1, 0.1, 0.5)},  # SPD but triangle fails
        {"radii_fraction": (0.3, 0.4, 0.5)},  # zero thickness
        {"radii_fraction": (0.6, 0.6, 0.1)},  # impossible axial variance
    ],
)
def test_invalid_support_rejected_before_any_evaluation(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        bad = {**PRIOR.rows[0], "link": replace(SMALL, **change)}
        _run(
            prior=replace(PRIOR, rows=(PRIOR.rows[1], bad)),
            evaluate=lambda *_: pytest.fail("evaluated before checking all rows"),
        )


@pytest.mark.parametrize(
    "change",
    [
        {"kinematics": "refit"},
        {"kinematics": np.array("held")},
        {"draws": True},
        {"draws": 10**400},
        {"draws": 1},
        {"draws": 2.5},
        {"seed": -1},
        {"seed": True},
        {"work_width_j": 0.0},
        {"torque_width_nm": False},
        {"force_width_n": np.nan},
        {"moment_width_nm": -1.0},
    ],
)
def test_require_valid_declaration(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _run(plan=replace(PLAN, **change), evaluate=lambda *_: pytest.fail())


@pytest.mark.parametrize(
    "change",
    [
        {"source": " "},
        {"rows": ()},
        {"rows": ({"base": LARGE},)},
        {"lengths_m": {"link": -1, "base": 1}},
        {"total_mass_kg": np.nan},
        {"total_mass_kg": np.ma.masked_array(6.0, mask=True)},
    ],
)
def test_require_complete_traceable_prior(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _run(prior=replace(PRIOR, **change), evaluate=lambda *_: pytest.fail())


@pytest.mark.parametrize(
    "change",
    [
        {"time_s": [0.0, 1.0, 1.0]},
        {"time_s": [1, 0, 2]},
        {"time_s": [0]},
        {"joint_names": ("x", "x")},
        {"qd_rad_s": np.ones((3, 2))},
        {"q_rad": np.full((3, 1), np.nan)},
        {"qdd_rad_s2": [0, 1, 2]},
    ],
)
def test_require_common_finite_clock_and_coordinates(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _run(motion=replace(MOTION, **change), evaluate=lambda *_: pytest.fail())


def test_cannot_mutate_motion_or_reuse_invalid_loads() -> None:
    def evaluate(
        bodies: Mapping[str, RigidInertia], motion: sensitivity.HeldMotion
    ) -> sensitivity.Loads:
        with pytest.raises(ValueError):
            motion.qd_rad_s[0, 0] = 42
        with pytest.raises(ValueError):
            bodies["link"].inertia_com_kg_m2[0, 0] = 42
        return _pin(bodies, motion)

    assert _run(evaluate=evaluate) == _run()
    assert T.flags.writeable
    for change in (
        {"joint_torque_nm": np.ones(3)},
        {"grip_force_n": np.zeros((2, 3))},
        {"grip_moment_nm": np.full((3, 3), np.nan)},
        {"grip_force_n": None},
        {"grip_force_n": [np.ma.array([1.0, 2.0, 3.0], mask=[True, False, False])] * 3},
        {"joint_torque_nm": np.full((3, 1), 1e300)},
    ):

        def invalid(
            bodies: Mapping[str, RigidInertia],
            motion: sensitivity.HeldMotion,
            values: dict[str, Any] = change,
        ) -> sensitivity.Loads:
            return replace(_pin(bodies, motion), **values)

        with pytest.raises(ValueError):
            _run(evaluate=invalid)
