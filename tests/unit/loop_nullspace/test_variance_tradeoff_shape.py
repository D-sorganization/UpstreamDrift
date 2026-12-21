"""NSX-94 (#12723): the variance trade-off *shape*, pinned on synthetic loops.

Every curve is propagated through the synthetic closed loop of
``_muscle_fixtures`` (antagonist pair on :class:`OneJoint`); nothing is native
engine evidence.  Both mechanisms give the U-curve; each negative fixture
removes one: stiffness only falls (``S_ext / (2 B K(c))``), signal-dependent
noise only rises, neither is flat, and a reserve-loaded frame is UNAVAILABLE.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.loop_nullspace.muscle_fiber import total_activation
from src.shared.python.loop_nullspace.muscle_variance import (
    CocontractionVarianceCurve,
    VarianceShape,
    classify_variance_shape,
    cocontraction_variance_curve,
)
from src.shared.python.loop_nullspace.nsx94_tradeoff_report import (
    closed_loop_variance_block,
    load_tradeoff_report,
    validate_closed_loop_variance,
    validate_tradeoff_report,
)
from tests.unit.loop_nullspace._muscle_fixtures import (
    PAIR_ARM,
    PAIR_FORCE,
    PAIR_KAPPA,
    elbow_frame,
    pair_frame,
    pair_sweep_config,
    pair_variance_model,
)

pytestmark = pytest.mark.unit

TAU = 8.0
N_LEVELS = 9
FIXTURE = "synthetic-antagonist-pair-one-joint"


def _pair_curve(*, kappa: float, stiffness: bool) -> CocontractionVarianceCurve:
    frame = pair_frame()
    return cocontraction_variance_curve(
        frame,
        np.array([TAU]),
        total_activation(2),
        pair_sweep_config(frame, kappa=kappa, stiffness=stiffness, n_levels=N_LEVELS),
        pair_variance_model(),
    )


@pytest.fixture(scope="module")
def u_curve() -> CocontractionVarianceCurve:
    return _pair_curve(kappa=PAIR_KAPPA, stiffness=True)


@pytest.fixture(scope="module")
def u_block(u_curve: CocontractionVarianceCurve) -> dict:
    return closed_loop_variance_block(u_curve, fixture=FIXTURE)


LEVELS5 = [0.2, 0.6, 1.0, 1.4, 1.8]


@pytest.mark.parametrize(
    ("variance", "shape"),
    [
        ([3.0, 2.0, 1.0, 2.0, 3.0], VarianceShape.U_CURVE),
        ([5.0, 4.0, 3.0, 2.0, 1.0], VarianceShape.DECREASING),
        ([1.0, 2.0, 3.0, 4.0, 5.0], VarianceShape.INCREASING),
        ([2.0, 2.0, 2.0, 2.0, 2.0], VarianceShape.FLAT),
        ([0.0, 0.0, 0.0, 0.0, 0.0], VarianceShape.FLAT),
        ([1.0, 3.0, 2.0, 4.0, 5.0], VarianceShape.IRREGULAR),
        ([3.0, 1.0, 1.0, 2.0, 3.0], VarianceShape.IRREGULAR),  # plateau minimum
        ([3.0, 2.0, 1.0, 2.0, 1.5], VarianceShape.IRREGULAR),  # W, not U
    ],
)
def test_classifier_names_each_shape(variance: list[float], shape) -> None:
    assert classify_variance_shape(LEVELS5, variance) is shape


@pytest.mark.parametrize(
    ("levels", "variance", "match"),
    [
        ([0.2, 0.6], [1.0, 2.0], "at least three"),
        ([0.2, 0.6, 1.0], [1.0, 2.0], "same length"),
        ([0.2, 0.2, 1.0], [1.0, 2.0, 3.0], "strictly increasing"),
        ([0.2, 0.6, 1.0], [1.0, -2.0, 3.0], "non-negative"),
        ([0.2, 0.6, 1.0], [1.0, math.nan, 3.0], "finite"),
        ([[0.2, 0.6, 1.0]], [[1.0, 2.0, 3.0]], "one-dimensional"),
    ],
)
def test_classifier_rejects_ill_posed_curves(levels, variance, match) -> None:
    with pytest.raises(ValueError, match=match):
        classify_variance_shape(levels, variance)


def test_analytic_closed_loop_curve_is_a_u_curve(u_curve) -> None:
    assert u_curve.shape is VarianceShape.U_CURVE
    lo, hi = u_curve.sweep.level_range
    assert lo < u_curve.argmin_level < hi


@pytest.mark.parametrize(
    ("kappa", "stiffness", "shape"),
    [
        (0.0, True, VarianceShape.DECREASING),
        (PAIR_KAPPA, False, VarianceShape.INCREASING),
        (0.0, False, VarianceShape.FLAT),
    ],
    ids=["stiffness-only", "noise-only", "no-mechanism"],
)
def test_removing_a_mechanism_breaks_the_u_curve(kappa, stiffness, shape) -> None:
    curve = _pair_curve(kappa=kappa, stiffness=stiffness)
    assert curve.shape is shape
    block = closed_loop_variance_block(curve, fixture=FIXTURE)
    assert block["shape"] == shape.value
    with pytest.raises(ValueError, match="U_CURVE|mechanism"):
        validate_closed_loop_variance(block)


def test_unqualified_frame_has_no_shape_and_cannot_be_reported() -> None:
    frame = elbow_frame()
    model = pair_variance_model()
    ext = replace(model.external, channels=("elbow_flexion",))
    model = replace(model, external=ext)
    curve = cocontraction_variance_curve(
        frame,
        np.array([80.0]),
        total_activation(3),
        pair_sweep_config(frame, kappa=PAIR_KAPPA, stiffness=True, n_levels=3),
        model,
    )
    assert curve.shape is None
    with pytest.raises(ValueError, match="UNAVAILABLE"):
        closed_loop_variance_block(curve, fixture=FIXTURE)


def test_u_curve_block_validates_and_survives_a_json_round_trip(
    u_curve, u_block
) -> None:
    validate_closed_loop_variance(u_block)
    validate_closed_loop_variance(json.loads(json.dumps(u_block)))
    with pytest.raises(ValueError, match="fixture"):
        closed_loop_variance_block(u_curve, fixture=" ")
    assert len(u_block["levels"]) == len(u_block["outcome_variance"]) == N_LEVELS
    d = TAU / (PAIR_ARM * PAIR_FORCE)
    c_star = math.sqrt(0.5 + d**2)  # sqrt(S_ext / 2 + d^2), S_ext = 1
    step = max(np.diff(u_block["levels"]))
    assert abs(u_block["argmin_level"] - c_star) <= step


def _tamper(block: dict, key: str, value: object) -> dict:
    bad = copy.deepcopy(block)
    bad[key] = value
    return bad


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("shape", "DECREASING", "shape"),
        ("argmin_level", 1.8, "argmin_level"),
        ("validation_status", "VALIDATED", "UNVALIDATED"),
        ("allocation_dependence", "INVARIANT", "FAMILY_DEPENDENT"),
        ("hypotheses", ["H-NOISE-SIGNAL-DEPENDENT"], "mechanism"),
        ("fixture", "", "fixture"),
        ("levels", [0.2, 1.0], "at least three|same length"),
        ("outcome_variance", "not-a-list", "outcome_variance"),
        ("outcome_variance", [True, False, True], "outcome_variance"),
    ],
)
def test_tampered_block_fails_closed(u_block, key, value, match) -> None:
    with pytest.raises(ValueError, match=match):
        validate_closed_loop_variance(_tamper(u_block, key, value))


def test_block_whose_numbers_are_not_a_u_curve_fails_even_if_labelled_one(
    u_block,
) -> None:
    rising = sorted(u_block["outcome_variance"])
    bad = _tamper(u_block, "outcome_variance", rising)
    bad["argmin_level"] = bad["levels"][0]
    with pytest.raises(ValueError, match="U_CURVE"):
        validate_closed_loop_variance(bad)
    nan = list(u_block["outcome_variance"])
    nan[1] = math.nan
    with pytest.raises(ValueError, match="finite"):
        validate_closed_loop_variance(_tamper(u_block, "outcome_variance", nan))
    with pytest.raises(TypeError, match="mapping"):
        validate_closed_loop_variance([1, 2, 3])


def test_committed_native_evidence_is_untouched_by_the_synthetic_shape() -> None:
    doc = load_tradeoff_report()
    validate_tradeoff_report(doc)
    for entry in doc["entries"]:
        assert "closed_loop_variance" not in entry
