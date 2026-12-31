"""Contract tests for sensitivity report sections (NSX-99, #12728).

Previously untested: ``sensitivity_sections`` is pure serialisation, so these
tests pin the values/units/evidence rules, the unavailable-shares behaviour
for a non-positive total, and the arm/comparison dict shapes.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.loop_nullspace.evidence import (
    AllocationDependence,
    InputProvenance,
    ModelProvenance,
    QuantityRecord,
)
from src.shared.python.loop_nullspace.sensitivity_sections import (
    arm_dict,
    arm_sd_dict,
    budget_records,
    comparison_dict,
    primary_row,
    sd_record,
    unavailable_record,
)
from src.shared.python.loop_nullspace.strategy_arms import ArmResult, ArmStatus
from src.shared.python.loop_nullspace.strategy_campaign import (
    ComparisonMode,
    ComparisonReport,
    MatchSettings,
    RankedArm,
)
from src.shared.python.loop_nullspace.strategy_spec import StrategyId

pytestmark = pytest.mark.unit


def _record(values: object, units: str = "(deg)^2") -> QuantityRecord:
    return QuantityRecord(
        values=np.asarray(values, dtype=float),
        units=units,
        allocation_dependence=AllocationDependence.INVARIANT,
        model_provenance=ModelProvenance("model", "v1", "hash"),
        input_provenance=InputProvenance("synthetic", "test", ""),
    )


def test_sd_record_is_sqrt_with_new_units() -> None:
    out = sd_record(_record([4.0, 9.0]), "(deg)")
    np.testing.assert_allclose(out.values, [2.0, 3.0])
    assert out.units == "(deg)"
    assert out.allocation_dependence is AllocationDependence.INVARIANT


def test_sd_record_keeps_unavailable_values() -> None:
    base = unavailable_record(_record([1.0, 2.0]), "not computed")
    out = sd_record(base, "(deg)")
    assert np.isnan(np.asarray(out.values)).all()
    assert out.units == "(deg)"
    assert out.reason == "not computed"


def test_unavailable_record_nans_values_and_sets_reason() -> None:
    out = unavailable_record(_record([[1.0, 2.0], [3.0, 4.0]]), "missing")
    assert out.allocation_dependence is AllocationDependence.UNAVAILABLE
    assert np.isnan(np.asarray(out.values)).all()
    assert out.reason == "missing"


def test_primary_row_drops_the_outcome_axis() -> None:
    rec = _record([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(primary_row(rec, axis=0, index=1).values, [3.0, 4.0])
    np.testing.assert_allclose(primary_row(rec, axis=1, index=0).values, [1.0, 3.0])


def test_budget_records_shares_sum_to_one_for_positive_total() -> None:
    parts = np.array([1.0, 3.0])
    out = budget_records(
        _record([4.0]), ("a", "b"), parts, np.array([[1.0], [3.0]]), total=4.0
    )
    np.testing.assert_allclose(out["parts"].values, parts)
    np.testing.assert_allclose(out["shares"].values, [0.25, 0.75])
    assert out["shares"].units == "1"


@pytest.mark.parametrize("total", [0.0, -1.0, float("inf"), float("nan")])
def test_budget_records_shares_unavailable_for_bad_total(total: float) -> None:
    parts = np.array([1.0, 3.0])
    out = budget_records(
        _record([4.0]), ("a", "b"), parts, np.array([[1.0], [3.0]]), total=total
    )
    shares = out["shares"]
    assert shares.allocation_dependence is AllocationDependence.UNAVAILABLE
    assert np.isnan(np.asarray(shares.values)).all()
    assert shares.reason


def test_budget_records_rejects_class_count_mismatch() -> None:
    with pytest.raises(ValueError, match="one part"):
        budget_records(
            _record([4.0]),
            ("a",),
            np.array([1.0, 3.0]),
            np.array([[1.0], [3.0]]),
            total=4.0,
        )


def _arm(**kwargs: object) -> ArmResult:
    defaults: dict[str, object] = {
        "strategy": StrategyId.S1,
        "label": "arm-a",
        "status": ArmStatus.OK,
    }
    defaults.update(kwargs)
    return ArmResult(**defaults)  # type: ignore[arg-type]


def test_arm_sd_dict_without_variance_gives_reason() -> None:
    out = arm_sd_dict(_arm())
    assert out["sd"] is None
    assert out["reason"] == "the arm produced no variance"


def test_arm_sd_dict_rejects_non_square_units() -> None:
    arm = _arm(record=_record([4.0], units="deg"), face_variance=4.0)
    out = arm_sd_dict(arm)
    assert out["sd"] is None
    assert "not a square" in out["reason"]


def test_arm_sd_dict_sqrt_of_face_variance() -> None:
    arm = _arm(record=_record([4.0]), face_variance=9.0)
    out = arm_sd_dict(arm)
    assert out["reason"] is None
    assert out["sd"]["values"] == [3.0]
    assert out["sd"]["units"] == "deg"


def test_arm_and_comparison_dict_shapes() -> None:
    arm = _arm(chs_mps=50.0, effort=2.0, effort_basis="torque")
    row = RankedArm(arm=arm, rank=1, admitted=True, exclusion=None, beats_baseline=True)
    arm_out = arm_dict(row)
    assert arm_out["label"] == "arm-a"
    assert arm_out["strategy"] == "S1"
    assert arm_out["status"] == "ok"
    assert arm_out["rank"] == 1
    assert arm_out["ratio"] is None

    report = ComparisonReport(
        mode=ComparisonMode.UNCONSTRAINED,
        settings=MatchSettings(reference_chs_mps=50.0),
        rows=(row,),
        fronts={"front-0": ("arm-a",)},
        failure_rate=0.0,
        not_attempted=(),
    )
    comp = comparison_dict(report)
    assert comp["mode"] == "unconstrained"
    assert comp["arms"][0]["label"] == "arm-a"
    assert comp["fronts"] == {"front-0": ["arm-a"]}
    assert comp["settings"]["reference_chs_mps"] == 50.0
