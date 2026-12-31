"""Physical acceptance and same-path scaling regressions for #17877."""

from typing import Any

import pytest

from src.shared.python.swing_comparison import variation as v
from src.shared.python.swing_comparison.variation_gates import (
    PhysicsLimits,
    Residuals,
    check_realizability,
    torque_scaling,
)

pytestmark = pytest.mark.unit


def swing(
    tempo: float = 1.0, torques: tuple[float, ...] = (2.0, -4.0, 3.0), **kw: Any
) -> v.SwingVariationBundle:
    data: dict[str, Any] = {
        "schema_version": "1.0",
        "bundle_id": f"run-{tempo}",
        "baseline_id": "driver",
        "shaft_model": "flexible",
        "shaft_model_id": "shaft",
        "spec_hash": "a" * 64,
        "source": "solver",
        "validity": v.ValidityStatus.MODEL_DEPENDENT,
        "arc_length_scale": 1.0,
        "achieved_chs_mph": 100.0,
        "failure_reason": None,
        "top_index": 1,
        "impact_index": 2,
        "samples": tuple(
            v.SwingSample(
                time_s=2 + phase / tempo,
                phase=phase,
                body_q=(phase,),
                shaft_q=(phase * tempo,),
                loads=v.SwingLoads(joint_torques_nm=(torque, 1e-12)),
            )
            for phase, torque in zip((0.0, 0.5, 1.0), torques, strict=True)
        ),
    }
    return v.SwingVariationBundle(**(data | kw))


def assess(
    bundle: v.SwingVariationBundle, **changes: Any
) -> tuple[tuple[int, str], ...]:
    frame = {
        "shaft_nm": 0.1,
        "grip_m": 0.01,
        "contact_n": 1.0,
        "force_n": 2.0,
        "moment_nm": 3.0,
    }
    limits: dict[str, Any] = {
        "residuals": Residuals(**frame),
        "body_lower": (0.0,),
        "body_upper": (1.0,),
        "strength_nm": (4.0, 1.0),
    }
    middle = frame | changes.pop("residual", {})
    return check_realizability(
        bundle,
        changes.pop("digest", bundle.content_sha256()),
        tuple(Residuals(**row) for row in (frame, middle, frame)),
        PhysicsLimits(**(limits | changes)),
    )


def test_inclusive_limits_preserve_load_attribution() -> None:
    bundle = swing()
    assert assess(bundle) == ()
    assert bundle.validity is v.ValidityStatus.MODEL_DEPENDENT


@pytest.mark.parametrize(
    ("change", "gate"),
    [
        ({"residual": {"shaft_nm": 0.11}}, "shaft"),
        ({"residual": {"grip_m": 0.011}}, "grip"),
        ({"residual": {"contact_n": 1.01}}, "contact"),
        ({"residual": {"force_n": 2.01}}, "momentum"),
        ({"residual": {"moment_nm": 3.01}}, "momentum"),
        ({"strength_nm": (3.99, 1.0)}, "strength"),
    ],
)
def test_each_interior_violation_is_localized(
    change: dict[str, Any], gate: str
) -> None:
    assert assess(swing(), **change) == ((1, gate),)


def test_collect_multiple_failures_in_sample_order() -> None:
    assert assess(swing(), body_lower=(0.1,), strength_nm=(3.5, 1.0)) == (
        (0, "joint"),
        (1, "strength"),
    )


@pytest.mark.parametrize(
    "change",
    [
        {"digest": swing(2).content_sha256()},
        {"residual": {"shaft_nm": -1.0}},
        {"residual": {"force_n": float("nan")}},
        {"body_upper": (-1.0,)},
        {"body_lower": (0.0, 0.0)},
        {"strength_nm": (1.0,)},
        {"strength_nm": (0.0, 1.0)},
    ],
)
def test_reject_unusable_evidence(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        assess(swing(), **change)


def test_fixture_cannot_qualify() -> None:
    with pytest.raises(ValueError):
        assess(swing(source="fixture"))


GRAVITY = ((1.0, 0.0), (-2.0, 0.0), (2.0, 0.0))


def test_reference_uses_elapsed_tempo_and_signed_frame_gravity_before_peak() -> None:
    # At twice the tempo, [2, -4, 3] becomes [5, -10, 6], independent of CHS.
    report = torque_scaling(swing(), swing(2, (5.0, -11.0, 6.0)), GRAVITY)
    assert report[0].measured_ratio == 2.75
    assert report[0].reference_ratio == 2.5
    assert report[0].deviation_nm == 1.0
    assert report[1].measured_ratio is report[1].reference_ratio is None


@pytest.mark.parametrize("arc", [0.88, 1.12])
def test_morph_only_has_measured_ratios(arc: float) -> None:
    row = torque_scaling(swing(), swing(2, arc_length_scale=arc), GRAVITY)[0]
    assert row.measured_ratio == 1.0
    assert row.reference_ratio is row.deviation_nm is None


@pytest.mark.parametrize(
    "change", [{"body_q": (0.4,)}, {"time_s": 2.2}, {"phase": 0.4}]
)
def test_unit_arc_alone_does_not_establish_same_path(change: dict[str, Any]) -> None:
    first, mid, last = swing(2).samples
    variant = swing(2, samples=(first, mid.model_copy(update=change), last))
    assert torque_scaling(swing(), variant, GRAVITY)[0].reference_ratio is None


@pytest.mark.parametrize("key", ["baseline_id", "shaft_model_id", "source"])
def test_incompatible_runs_are_not_comparable(key: str) -> None:
    with pytest.raises(ValueError):
        overrides: dict[str, Any] = {key: "fixture"}
        torque_scaling(swing(), swing(2, **overrides), GRAVITY)


@pytest.mark.parametrize("gravity", [(), ((0.0,),) * 3, ((float("inf"), 1.0),) * 3])
def test_reject_incomplete_or_nonfinite_gravity(gravity: Any) -> None:
    with pytest.raises(ValueError):
        torque_scaling(swing(), swing(2), gravity)


def test_missing_frame_cannot_pass_by_truncation() -> None:
    run = swing()
    row = Residuals(shaft_nm=0, grip_m=0, contact_n=0, force_n=0, moment_nm=0)
    limits = PhysicsLimits(
        residuals=row, body_lower=(0.0,), body_upper=(1.0,), strength_nm=(5.0, 1.0)
    )
    with pytest.raises(ValueError):
        check_realizability(run, run.content_sha256(), (row, row), limits)


def test_missing_loads_do_not_produce_zero_peaks() -> None:
    run = swing(
        samples=tuple(s.model_copy(update={"loads": None}) for s in swing().samples)
    )
    with pytest.raises(ValueError):
        assess(run)
    with pytest.raises(ValueError):
        torque_scaling(swing(), run, GRAVITY)


def test_identity_scaling_preserves_tiny_signed_torques() -> None:
    base = swing(torques=(2e-8, -4e-8, 3e-8))
    row = torque_scaling(base, base, ((2000.0, 0.0),) * 3)[0]
    assert row.reference_ratio == 1.0
    assert row.deviation_nm == 0.0


def test_missing_solver_evidence_is_a_contract_error() -> None:
    zero = Residuals(shaft_nm=0, grip_m=0, contact_n=0, force_n=0, moment_nm=0)
    limits = PhysicsLimits(
        residuals=zero, body_lower=(0.0,), body_upper=(1.0,), strength_nm=(5.0, 1.0)
    )
    invalid: Any = None
    run = swing()
    with pytest.raises(ValueError):
        check_realizability(run, run.content_sha256(), invalid, limits)
    with pytest.raises(ValueError):
        torque_scaling(run, invalid)


def test_impact_may_shift_when_only_the_passive_shaft_response_changes() -> None:
    def replay(tempo: float, impact: int) -> v.SwingVariationBundle:
        base = swing(tempo)
        first, mid, last = base.samples
        extra = mid.model_copy(update={"phase": 0.75, "time_s": 2 + 0.75 / tempo})
        return swing(tempo, impact_index=impact, samples=(first, mid, extra, last))

    row = torque_scaling(replay(1, 2), replay(2, 3), GRAVITY + ((2.0, 0.0),))[0]
    assert row.reference_ratio == 5.5
