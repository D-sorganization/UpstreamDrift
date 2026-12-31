"""Synthetic replay contracts for #17875, independent of a physics engine."""

import json
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.swing_comparison.speed_target import target_speed
from src.shared.python.swing_comparison.variation import (
    SwingVariationBundle,
    ValidityStatus,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def solved() -> SwingVariationBundle:
    """Keep the fixture tag even when testing a fully populated shaft history."""
    path = Path(__file__).with_name("fixtures") / "variation_v1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(validity="model_dependent", achieved_chs_mph=100)
    for sample in data["samples"]:
        sample["shaft_q"] = [0.01]
    return SwingVariationBundle.model_validate_json(json.dumps(data))


def retime(solved: SwingVariationBundle, alpha: float) -> SwingVariationBundle:
    return solved.model_copy(
        update={
            "samples": tuple(
                sample.model_copy(update={"time_s": sample.time_s / alpha})
                for sample in solved.samples
            )
        }
    )


def test_nonlinear_response_and_verified_fine_result(
    solved: SwingVariationBundle,
) -> None:
    trials: list[tuple[float, float]] = []

    def replay(alpha: float, dt: float) -> SwingVariationBundle:
        trials.append((alpha, dt))
        return retime(solved, alpha).model_copy(
            update={"achieved_chs_mph": 75 + 32 * alpha**2 + 40 * dt}
        )

    result = target_speed(replay, bracket=(0.8, 1.6), timestep_s=0.002)
    assert result.tempo_scale == pytest.approx(((125 - 75 - 0.08) / 32) ** 0.5)
    assert result.coarse_chs_mph == pytest.approx(125.0)
    assert result.bundle.achieved_chs_mph == pytest.approx(124.96)
    assert result.bundle.source == "fixture"
    assert result.bundle.validity == solved.validity
    assert result.timestep_s == 0.001
    assert trials[-1] == (result.tempo_scale, result.timestep_s)
    assert (result.tempo_scale, 0.002) in trials
    assert all(0.8 <= alpha <= 1.6 for alpha, _ in trials)


@pytest.mark.parametrize("target", [100.0, 110.0, 150.0])
def test_descending_response_including_endpoints(
    solved: SwingVariationBundle, target: float
) -> None:
    def replay(alpha: float, dt: float) -> SwingVariationBundle:
        return retime(solved, alpha).model_copy(
            update={"achieved_chs_mph": 200 - 50 * alpha}
        )

    result = target_speed(
        replay, bracket=(1, 2), timestep_s=0.001, target_chs_mph=target
    )
    assert result.tempo_scale == pytest.approx((200 - target) / 50)
    assert result.bundle.achieved_chs_mph == pytest.approx(target)


@pytest.mark.parametrize(
    "options",
    [
        {"bracket": (1, 1)},
        {"bracket": (2, 1)},
        {"bracket": (0, 1)},
        {"bracket": (True, 2)},
        {"bracket": (1, float("inf"))},
        {"target_chs_mph": 0},
        {"target_chs_mph": 269},
        {"target_chs_mph": "125"},
        {"timestep_s": False},
        {"timestep_s": float("nan")},
        {"timestep_s": 5e-324},
    ],
)
def test_bad_search_inputs_never_launch_replay(options: dict[str, Any]) -> None:
    def unexpected(alpha: float, dt: float) -> SwingVariationBundle:
        pytest.fail("Invalid search launched the replay")

    with pytest.raises(ValueError):
        target_speed(unexpected, **{"bracket": (1, 2), "timestep_s": 0.002, **options})


def test_no_extrapolation_even_when_close(solved: SwingVariationBundle) -> None:
    with pytest.raises(ValueError, match="bracket"):
        target_speed(
            lambda a, dt: retime(solved, a),
            bracket=(1, 2),
            timestep_s=0.002,
            target_chs_mph=100.05,
        )


def test_jump_across_target_is_not_a_root(solved: SwingVariationBundle) -> None:
    def jump(alpha: float, dt: float) -> SwingVariationBundle:
        return retime(solved, alpha).model_copy(
            update={"achieved_chs_mph": 100 if alpha < 1.3 else 140}
        )

    with pytest.raises(ValueError, match="speed"):
        target_speed(jump, bracket=(1, 2), timestep_s=0.002)


@pytest.mark.parametrize("at_refinement", [True, False])
@pytest.mark.parametrize(
    "change",
    [
        {"baseline_id": "different"},
        {"shaft_model_id": "different"},
        {"arc_length_scale": 0.88},
        {"source": "solver"},
        {"source": "measured"},
        {"achieved_chs_mph": float("nan")},
        {"shaft_model": "rigid"},
        {"impact_index": None},
        {"samples": ()},
        {
            "validity": ValidityStatus.SOLVER_FAILED,
            "failure_reason": "missed impact",
            "samples": (),
            "top_index": None,
            "impact_index": None,
            "achieved_chs_mph": None,
        },
    ],
)
def test_unusable_replays_abort_the_search(
    solved: SwingVariationBundle, change: dict[str, Any], at_refinement: bool
) -> None:
    def replay(alpha: float, dt: float) -> SwingVariationBundle:
        bundle = retime(solved, alpha).model_copy(
            update={"achieved_chs_mph": 100 * alpha}
        )
        if (dt < 0.002) == at_refinement and alpha > 1:
            return bundle.model_copy(update=change)
        return bundle

    with pytest.raises(ValueError):
        target_speed(replay, bracket=(1, 2), timestep_s=0.002)


def test_timestep_drift_rejects_an_apparent_root(solved: SwingVariationBundle) -> None:
    def replay(alpha: float, dt: float) -> SwingVariationBundle:
        return retime(solved, alpha).model_copy(
            update={"achieved_chs_mph": 100 * alpha + 200 * dt}
        )

    with pytest.raises(ValueError, match="refin"):
        target_speed(replay, bracket=(1, 2), timestep_s=0.002)


def test_failed_impact_aborts_without_probing_another_tempo(
    solved: SwingVariationBundle,
) -> None:
    trials = []

    def miss(alpha: float, dt: float) -> SwingVariationBundle:
        trials.append(alpha)
        return retime(solved, alpha).model_copy(
            update={
                "validity": ValidityStatus.SOLVER_FAILED,
                "failure_reason": "missed impact",
                "samples": (),
                "top_index": None,
                "impact_index": None,
                "achieved_chs_mph": None,
            }
        )

    with pytest.raises(ValueError, match="missed impact"):
        target_speed(miss, bracket=(1, 2), timestep_s=0.002)
    assert trials == [1.0]


def test_measured_capture_is_never_a_replay(solved: SwingVariationBundle) -> None:
    def measured(alpha: float, dt: float) -> SwingVariationBundle:
        return retime(solved, alpha).model_copy(
            update={"source": "measured", "achieved_chs_mph": 100 * alpha}
        )

    with pytest.raises(ValueError, match="replay"):
        target_speed(measured, bracket=(1, 2), timestep_s=0.002)


@pytest.mark.parametrize("change", ["clock", "path", "phase", "shaft", "top"])
def test_refinement_keeps_the_prescribed_path(
    solved: SwingVariationBundle, change: str
) -> None:
    def replay(alpha: float, dt: float) -> SwingVariationBundle:
        trial = retime(solved, alpha).model_copy(
            update={"achieved_chs_mph": 100 * alpha}
        )
        if dt == 0.002:
            return trial
        if change == "top":
            return trial.model_copy(update={"top_index": 2, "impact_index": 3})
        if change == "shaft":
            samples = tuple(
                s.model_copy(update={"shaft_q": (0.1, 0.2)}) for s in trial.samples
            )
        else:
            fields: dict[str, dict[str, object]] = {
                "clock": {"time_s": 0.5},
                "phase": {"phase": 0.55},
                "path": {"body_q": (1.0, 0.3)},
            }
            sample = trial.samples[1].model_copy(update=fields[change])
            samples = (trial.samples[0], sample, *trial.samples[2:])
        return trial.model_copy(update={"samples": samples})

    with pytest.raises(ValueError, match="path|clock|shaft"):
        target_speed(replay, bracket=(1, 2), timestep_s=0.002)


def test_relabelled_speed_on_an_unchanged_clock_is_rejected(
    solved: SwingVariationBundle,
) -> None:
    def replay(alpha: float, dt: float) -> SwingVariationBundle:
        return solved.model_copy(update={"achieved_chs_mph": 100 * alpha})

    with pytest.raises(ValueError, match="clock"):
        target_speed(replay, bracket=(1, 2), timestep_s=0.002)


def test_geometric_impact_can_move_under_refinement(
    solved: SwingVariationBundle,
) -> None:
    def replay(alpha: float, dt: float) -> SwingVariationBundle:
        return retime(solved, alpha).model_copy(
            update={
                "impact_index": 2 if dt == 0.002 else 3,
                "achieved_chs_mph": 100 * alpha,
            }
        )

    result = target_speed(replay, bracket=(1, 2), timestep_s=0.002)
    assert result.bundle.impact_index == 3


def test_result_uses_the_revalidated_samples(solved: SwingVariationBundle) -> None:
    def replay(alpha: float, dt: float) -> SwingVariationBundle:
        raw = retime(solved, alpha).model_dump()
        return solved.model_copy(update={**raw, "achieved_chs_mph": 100 * alpha})

    result = target_speed(replay, bracket=(1, 2), timestep_s=0.002)
    assert result.bundle.samples[1].body_q == solved.samples[1].body_q


def test_same_sign_tiny_residuals_are_not_a_bracket(
    solved: SwingVariationBundle,
) -> None:
    def replay(alpha: float, dt: float) -> SwingVariationBundle:
        return retime(solved, alpha).model_copy(update={"achieved_chs_mph": 2e-200})

    with pytest.raises(ValueError, match="bracket"):
        target_speed(replay, bracket=(1, 2), timestep_s=0.002, target_chs_mph=1e-200)
