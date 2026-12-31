"""Synthetic coupled responses for the terminal delivery loop (#17886)."""

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.swing_comparison.delivery import (
    DeliveredHead,
    DeliveryFailure,
    DeliverySettings,
    GeometrySettings,
    ImpactTrim,
    converge_at_tempo,
    converge_delivery,
)

from src.shared.python.swing_comparison.swing_family import SwingFamilySpec

pytestmark = pytest.mark.unit


@dataclass(frozen=True)
class Report:
    club: str
    step_s: float
    failures: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return not self.failures


def halving(club: str, solve: Callable[[float], DeliveredHead], step: float) -> Report:
    coarse, fine = solve(step), solve(step / 2)
    assert coarse.peak_strain == fine.peak_strain
    return Report(club, step)


def replay(trim: ImpactTrim, alpha: float, step: float) -> DeliveredHead:
    return DeliveredHead(
        shaft_model="flexible",
        shaft_model_id="synthetic",
        head_speed_mph=100 * alpha + trim.face_deg + step,
        strike_error_mm=(3 + trim.x_mm, 4 + trim.y_mm),
        face_error_deg=-2 + trim.face_deg,
        peak_strain=0.001,
        peak_joint_loads_nm=(10.0,),
        max_frequency_hz=100.0,
    )


def settings(**overrides: object) -> DeliverySettings:
    args = {
        "spec": SwingFamilySpec.model_validate(
            {
                "club": overrides.pop("club", "driver"),
                "target_chs_mph": overrides.pop("target_chs_mph", 135.0),
            }
        ),
        "shaft_model_id": "synthetic",
        "bracket": (0.7, 1.6),
        "step_s": 0.0002,
        "strike_tolerance_mm": 0.1,
        "face_tolerance_deg": 0.05,
        "max_offset_mm": 6.0,
        "max_angle_deg": 3.0,
    }
    return DeliverySettings.model_validate(args | overrides)


def test_trims_impact_and_recloses_speed_on_each_pose() -> None:
    poses: list[ImpactTrim] = []

    def record(trim: ImpactTrim, alpha: float, step: float) -> DeliveredHead:
        if not poses or poses[-1] != trim:
            poses.append(trim)
        return replay(trim, alpha, step)

    result = converge_delivery(settings(), record, halving)
    assert poses[0] == ImpactTrim()
    assert poses[1] == ImpactTrim(x_mm=-1.5, y_mm=-2, face_deg=1)
    assert result.iterations == len(poses) == 7
    assert result.trim == poses[-1]
    assert result.achieved_retiming_alpha == pytest.approx(1.3303105)
    assert result.head == replay(result.trim, result.achieved_retiming_alpha, 0.0001)
    assert result.head.head_speed_mph == pytest.approx(135, abs=0.1)
    assert result.report.passed


def test_saturation_is_bounded_and_fails_without_a_solution() -> None:
    seen: list[ImpactTrim] = []

    def limited(trim: ImpactTrim, alpha: float, step: float) -> DeliveredHead:
        seen.append(trim)
        return replay(trim, alpha, step)

    with pytest.raises(DeliveryFailure, match="trim"):
        converge_delivery(
            settings(max_offset_mm=1.0, max_angle_deg=0.5), limited, halving
        )
    assert seen[-1] == ImpactTrim(x_mm=-0.6, y_mm=-0.8, face_deg=0.5)


@pytest.mark.parametrize(
    "key,value",
    [
        ("target_chs_mph", 135.01),
        ("bracket", (1.0, 1.0)),
        ("damping", 1.0),
        ("max_iterations", True),
        ("step_s", float("nan")),
        ("max_angle_deg", -1.0),
        ("strike_tolerance_mm", 0.0),
        ("club", "unknown"),
    ],
)
def test_invalid_contract(key: str, value: object) -> None:
    with pytest.raises(ValueError):
        settings(**{key: value})


def test_refuses_unbracketed_or_unconverged() -> None:
    with pytest.raises(DeliveryFailure, match="bracket"):
        converge_delivery(settings(bracket=(0.5, 1.0)), replay, halving)
    with pytest.raises(DeliveryFailure, match="iteration"):
        converge_delivery(settings(max_iterations=1), replay, halving)


@pytest.mark.parametrize(
    "change",
    [
        {"shaft_model_id": "other"},
        {"shaft_model": "rigid"},
        {"head_speed_mph": 134.8},
        {"face_error_deg": float("inf")},
        {"peak_strain": -1.0},
    ],
)
def test_fails_on_invalid_refined_delivery(change: dict[str, object]) -> None:
    def corrupt(trim: ImpactTrim, alpha: float, step: float) -> DeliveredHead:
        head = replay(trim, alpha, step)
        return head.model_copy(update=change) if step < 0.0002 else head

    with pytest.raises(DeliveryFailure):
        converge_delivery(settings(), corrupt, halving)


@pytest.mark.parametrize(
    "invalid",
    [
        Report("iron7", 0.0002),
        Report("driver", 0.0001),
        Report("driver", 0.0002, ("load",)),
    ],
)
def test_invalid_halving_report(invalid: Report) -> None:
    def gate(club: str, solve: Callable[[float], DeliveredHead], step: float) -> Report:
        halving(club, solve, step)
        return invalid

    with pytest.raises(DeliveryFailure, match="halving"):
        converge_delivery(settings(), replay, gate)


def test_no_pass_without_diagnostics() -> None:
    with pytest.raises(DeliveryFailure, match="halving"):
        converge_delivery(
            settings(), replay, lambda club, solve, step: Report(club, step)
        )


def test_missed_impact_aborts_the_bracket() -> None:
    def miss(trim: ImpactTrim, alpha: float, step: float) -> DeliveredHead:
        raise ValueError("missed impact")

    with pytest.raises(DeliveryFailure, match="missed impact"):
        converge_delivery(settings(), miss, halving)


def test_expensive_replay_runs_once_per_pose_tempo_and_step() -> None:
    trials: set[tuple[ImpactTrim, float, float]] = set()

    def counted(trim: ImpactTrim, alpha: float, step: float) -> DeliveredHead:
        key = (trim, alpha, step)
        assert key not in trials
        trials.add(key)
        return replay(trim, alpha, step)

    result = converge_delivery(
        settings(club="7iron", target_chs_mph=110.0), counted, halving
    )
    assert result.report.club == "iron7"
    assert result.head.head_speed_mph == pytest.approx(110.0, abs=0.1)


def test_coupled_integrator_failure_propagates_as_failed_delivery() -> None:
    from src.shared.python.core.error_utils import SimulationStepError

    def unstable(trim: ImpactTrim, alpha: float, step: float) -> DeliveredHead:
        raise SimulationStepError(5, "no convergence")

    with pytest.raises(DeliveryFailure, match="no convergence"):
        converge_delivery(settings(), unstable, halving)


def test_baseline_request_has_no_speed_target() -> None:
    with pytest.raises(ValueError, match="target_chs_mph"):
        settings(spec=SwingFamilySpec(club="7iron"))


@pytest.mark.parametrize(
    "passed, accepted",
    [(np.True_, True), (np.False_, False), ("no", False), (1, False)],
)
def test_halving_verdict_must_be_a_boolean(passed: object, accepted: bool) -> None:
    def gate(
        club: str, solve: Callable[[float], DeliveredHead], step: float
    ) -> SimpleNamespace:
        halving(club, solve, step)
        return SimpleNamespace(club=club, step_s=step, passed=passed)

    if accepted:
        assert converge_delivery(settings(), replay, gate).iterations == 7
    else:
        with pytest.raises(DeliveryFailure, match="halving"):
            converge_delivery(settings(), replay, gate)


def test_missing_impact_event_is_a_failed_delivery() -> None:
    def miss(trim: ImpactTrim, alpha: float, step: float) -> DeliveredHead:
        raise KeyError("impact_index")

    with pytest.raises(DeliveryFailure, match="impact_index"):
        converge_delivery(settings(), miss, halving)


def test_untargeted_swing_trims_geometry_at_its_own_tempo() -> None:
    fields = settings().model_dump(include=set(GeometrySettings.model_fields))
    cfg = GeometrySettings.model_validate(
        fields | {"spec": SwingFamilySpec(club="driver", arc_length_scale=1.12)}
    )
    tempos: set[float] = set()

    def record(trim: ImpactTrim, alpha: float, step: float) -> DeliveredHead:
        tempos.add(alpha)
        return replay(trim, alpha, step)

    result = converge_at_tempo(cfg, 1.0, record, halving)
    assert tempos == {1.0}
    assert result.achieved_retiming_alpha == 1.0
    assert abs(result.head.face_error_deg) <= cfg.face_tolerance_deg
    assert result.report.passed

    def unresolved(
        club: str, solve: Callable[[float], DeliveredHead], step: float
    ) -> Report:
        solve(step), solve(step / 2)
        return Report(club, step, ("speed",))

    with pytest.raises(DeliveryFailure, match="halving"):
        converge_at_tempo(cfg, 1.0, replay, unresolved)


def test_fixed_tempo_never_replaces_a_speed_target() -> None:
    cfg = settings()
    with pytest.raises(ValueError, match="target"):
        converge_at_tempo(cfg, 1.0, replay, halving)
    fields = cfg.model_dump(include=set(GeometrySettings.model_fields))
    free = GeometrySettings.model_validate(
        fields | {"spec": SwingFamilySpec(club="driver")}
    )
    for bad in (0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tempo"):
            converge_at_tempo(free, bad, replay, halving)
