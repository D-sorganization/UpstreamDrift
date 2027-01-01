"""Wire contract regressions for #17860 Gate 0."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.shared.python.swing_comparison import variation
from src.shared.python.swing_comparison.variation import (
    SwingLoads,
    SwingVariationBundle,
    SwingVariationSet,
    ValidityStatus,
)


pytestmark = pytest.mark.unit


@pytest.fixture
def payload() -> dict[str, Any]:
    fixture = Path(__file__).with_name("fixtures") / "variation_v1.json"
    return json.loads(fixture.read_text(encoding="utf-8"))


def parse(data: dict[str, Any]) -> SwingVariationBundle:
    return SwingVariationBundle.model_validate_json(json.dumps(data))


def test_golden_preview(payload: dict[str, Any]) -> None:
    bundle = parse(payload)
    assert bundle.validity is ValidityStatus.KINEMATIC_PREVIEW_ONLY
    assert json.loads(bundle.model_dump_json()) == payload
    assert bundle.impact_index is not None
    assert bundle.samples[bundle.impact_index].phase == 0.8
    with pytest.raises(ValidationError):
        bundle.samples[0].phase = 1


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("schema_version", "2.0"),
        ("shaft_model", "rigid"),
        ("shaft_model_id", " "),
        ("spec_hash", "x" * 64),
        ("validity", "verified"),
        ("source", "unknown"),
        ("arc_length_scale", 0),
        ("target_chs_mph", 125),
        ("achieved_chs_mph", 125),
        ("top_index", 0),
        ("impact_index", 1),
        ("impact_index", 4),
        ("failure_reason", "unstable"),
    ],
)
def test_reject_bad_metadata(payload: dict[str, Any], key: str, value: object) -> None:
    payload[key] = value
    with pytest.raises(ValidationError):
        parse(payload)


@pytest.mark.parametrize(
    ("index", "key", "value"),
    [
        (0, "phase", 0.1),
        (3, "phase", 0.99),
        (2, "time_s", 0.7),
        (2, "phase", 0.4),
        (2, "body_q", [1]),
        (2, "body_q", [1, float("inf")]),
        (2, "shaft_q", [0]),
    ],
)
def test_reject_invalid_samples(
    payload: dict[str, Any], index: int, key: str, value: object
) -> None:
    payload["samples"][index][key] = value
    with pytest.raises(ValidationError):
        parse(payload)


def test_failure_requires_reason_and_no_solution(payload: dict[str, Any]) -> None:
    payload.update(
        validity="solver_failed", samples=[], top_index=None, impact_index=None
    )
    with pytest.raises(ValidationError):
        parse(payload)
    payload["failure_reason"] = "missed impact"
    assert parse(payload).samples == ()
    payload["achieved_chs_mph"] = 125
    with pytest.raises(ValidationError):
        parse(payload)


@pytest.mark.parametrize("status", ["dynamically_consistent", "model_dependent"])
def test_solved_requires_complete_shaft_history(
    payload: dict[str, Any], status: str
) -> None:
    payload.update(source="solver", validity=status, achieved_chs_mph=124.98)
    for sample in payload["samples"]:
        sample["shaft_q"] = [0.02]
    assert parse(payload).achieved_chs_mph == 124.98
    payload["samples"][1]["shaft_q"] = None
    with pytest.raises(ValidationError):
        parse(payload)


def test_failed_solve_cannot_retain_trajectory(payload: dict[str, Any]) -> None:
    payload.update(validity="solver_failed", failure_reason="unstable")
    with pytest.raises(ValidationError):
        parse(payload)


def test_loads_are_optional_but_must_align(payload: dict[str, Any]) -> None:
    payload.update(
        source="solver", validity="dynamically_consistent", achieved_chs_mph=125
    )
    for sample in payload["samples"]:
        sample.update(shaft_q=[0.1], loads={"joint_torques_nm": [5, 6]})
    assert parse(payload).samples[0].loads is not None
    payload["samples"][1]["loads"] = None
    with pytest.raises(ValidationError):
        parse(payload)


def test_reject_absurd_finite_values(payload: dict[str, Any]) -> None:
    payload["arc_length_scale"] = 1e300
    with pytest.raises(ValidationError):
        parse(payload)
    payload["arc_length_scale"] = 1.0
    payload["achieved_chs_mph"] = 1e300
    with pytest.raises(ValidationError):
        parse(payload)
    payload["achieved_chs_mph"] = None
    payload["samples"][0]["time_s"] = 1e300
    with pytest.raises(ValidationError):
        parse(payload)
    payload["samples"][0]["time_s"] = 0
    payload["samples"][0]["body_q"] = [1e300, 0]
    with pytest.raises(ValidationError):
        parse(payload)
    with pytest.raises(ValidationError):
        SwingLoads(joint_torques_nm=(1e300,))


def test_clubhead_speed_exposes_si_property(payload: dict[str, Any]) -> None:
    assert parse(payload).achieved_chs_mps is None
    payload.update(
        source="solver", validity="dynamically_consistent", achieved_chs_mph=100
    )
    for sample in payload["samples"]:
        sample["shaft_q"] = [0.02]
    assert parse(payload).achieved_chs_mps == pytest.approx(100 * 0.44704)


def test_canonical_json_and_digest_ignore_key_order_and_negative_zero(
    payload: dict[str, Any],
) -> None:
    payload["samples"][0]["body_q"] = [-0.0, 0]
    bundle = parse(payload)
    other = parse(dict(reversed(list(payload.items()))))
    canonical = bundle.to_canonical_json()
    assert canonical == other.to_canonical_json()
    assert "-0.0" not in canonical
    assert canonical == json.dumps(
        json.loads(canonical), sort_keys=True, separators=(",", ":")
    )
    assert bundle.content_sha256() == other.content_sha256()
    assert bundle.content_sha256() == hashlib.sha256(canonical.encode()).hexdigest()


def test_measured_source_and_variation_set_invariants(payload: dict[str, Any]) -> None:
    payload["source"] = "measured"
    bundle = parse(payload)
    assert bundle.source == "measured"
    with pytest.raises(ValidationError):
        SwingVariationSet(
            schema_version="1.0", baseline_id="fixture-driver", bundles=()
        )
    with pytest.raises(ValidationError, match="fixture-driver-long"):
        SwingVariationSet(
            schema_version="1.0",
            baseline_id="fixture-driver",
            bundles=(bundle, bundle),
        )
    with pytest.raises(ValidationError):
        SwingVariationSet(schema_version="1.0", baseline_id="other", bundles=(bundle,))
    assert SwingVariationSet(
        schema_version="1.0", baseline_id="fixture-driver", bundles=(bundle,)
    ).bundles == (bundle,)


def test_variation_requests_are_frozen_and_hashable_for_v1(
    payload: dict[str, Any],
) -> None:
    baseline = variation.SwingVariationSpec()
    assert baseline.shaft_model == "flexible"
    assert baseline.arc_length_scale == 1.0
    assert baseline.target_chs_mph is None and baseline.tempo_scale is None
    with pytest.raises(ValidationError):
        baseline.arc_length_scale = 1.12

    longer = variation.SwingVariationSpec(target_chs_mph=125, arc_length_scale=1.12)
    same = variation.SwingVariationSpec.model_validate_json(
        '{"arc_length_scale":1.12,"target_chs_mph":125.0}'
    )
    assert same.content_sha256() == longer.content_sha256()
    shorter = variation.SwingVariationSpec(tempo_scale=1.2, arc_length_scale=0.88)
    assert len({s.content_sha256() for s in (baseline, longer, shorter)}) == 3
    payload["spec_hash"] = longer.content_sha256()
    assert parse(payload).spec_hash == same.content_sha256()


@pytest.mark.parametrize(
    "options",
    [
        {"target_chs_mph": 125, "tempo_scale": 1},
        {"shaft_model": "rigid"},
        {"achieved_chs_mph": 125},
        {"target_chs_mph": variation.MAX_CHS_MPH + 1},
        {"arc_length_scale": variation.MAX_ARC_LENGTH_SCALE + 1},
    ],
)
def test_variation_rejects_incompatible_requests(options: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        variation.SwingVariationSpec.model_validate(options)


@pytest.mark.parametrize("field", ["target_chs_mph", "tempo_scale", "arc_length_scale"])
@pytest.mark.parametrize(
    "value", [0, -1, True, "1", float("nan"), float("inf"), 10**400]
)
def test_variation_requires_positive_finite_numbers(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        variation.SwingVariationSpec.model_validate({field: value})


def test_phase_matches_golden_events(payload: dict[str, Any]) -> None:
    bundle = parse(payload)
    assert bundle.top_index is not None and bundle.impact_index is not None
    phase = variation.normalized_phase(
        tuple(s.time_s for s in bundle.samples),
        top_index=bundle.top_index,
        impact_index=bundle.impact_index,
    )
    assert phase == tuple(s.phase for s in bundle.samples)


@pytest.mark.parametrize("tempo", [0.8, 1.0, 1.25])
def test_phase_preserves_nonuniform_timing_at_each_tempo(tempo: float) -> None:
    times = tuple(t / tempo for t in (0, 0.1, 0.5, 0.6, 0.9, 1.2, 1.3))
    phase = variation.normalized_phase(times, top_index=2, impact_index=4)
    assert phase == pytest.approx((0, 0.1, 0.5, 0.575, 0.8, 0.95, 1))
    assert (phase[0], phase[2], phase[4], phase[-1]) == (0, 0.5, 0.8, 1)


def test_phase_supports_a_record_ending_at_impact() -> None:
    assert variation.normalized_phase(
        (1.0, 2.0, 2.5, 3.0), top_index=1, impact_index=3
    ) == (0, 0.5, 0.75, 1)


@pytest.mark.parametrize(
    ("times", "top", "impact"),
    [
        ((), 1, 2),
        ((0, 1, 2), 0, 2),
        ((0, 1, 2), 1, 1),
        ((0, 1, 2), 1, 3),
        ((0, 1, 2), True, 2),
        ((0, 1, 2), 1, 2.0),
        ((0, 1, 1), 1, 2),
        ((0, 2, 1, 3), 1, 3),
        ((0, True, 2), 1, 2),
        ((0, float("nan"), 2), 1, 2),
        ((0, 1, float("inf")), 1, 2),
        ((-1, 0, 1), 1, 2),
        ((0, 1, 61), 1, 2),
        ((0, 5e-324, 2, 3), 2, 3),  # first interior phase rounds to zero
    ],
)
def test_phase_rejects_invalid_or_indistinguishable_samples(
    times: tuple[float, ...], top: int, impact: int
) -> None:
    with pytest.raises(ValueError):
        variation.normalized_phase(times, top_index=top, impact_index=impact)


def test_variation_rejects_cyclic_input_as_validation_error() -> None:
    request: dict[str, object] = {}
    request["tempo_scale"] = request
    with pytest.raises(ValidationError):
        variation.SwingVariationSpec.model_validate(request)
