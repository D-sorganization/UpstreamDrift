"""Comparison-table rendering for SPN-14b (#12770).

Every number is INVENTED: receipts and load artifacts are synthetic.  Tests
cover ordering, propagation of unmatched levels and unavailable arms,
deterministic rendering and the fail-closed verifier, not physiology.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.engines.physics_engines.opensim.python.spine.cross_model_comparison import (
    ArmPair,
    CrossModelReport,
    build_cross_model_comparison,
)
from src.engines.physics_engines.opensim.python.spine.cross_model_table import (
    ComparisonTableContractError,
    ComparisonTableIntegrityError,
    build_comparison_table,
    render_markdown,
    verify_comparison_table,
    write_table_csv,
)
from tests.opensim.spine.test_cross_model_comparison import _arm, _relabel_levels

pytestmark = pytest.mark.unit


def _two_arm_report(tmp_path: Path, **change: Any) -> CrossModelReport:
    arms = [_arm(tmp_path, "a"), _arm(tmp_path, "b", base="model-b", **change)]
    return build_cross_model_comparison(arms)


def _pair_report(pair: ArmPair) -> CrossModelReport:
    return CrossModelReport(arms=(), pairs=(pair,), note="")


def _delta(**overrides: Any) -> Any:
    from src.engines.physics_engines.opensim.python.spine.study_aggregation import (
        VariantDelta,
    )

    fields: dict[str, Any] = {
        "variant": "b",
        "observable": "joint_reaction",
        "level": "L5_S1",
        "quantity": "compression",
        "units": "N",
        "baseline_source": "law-a",
        "variant_source": "law-a",
        "baseline_law": "law-1",
        "variant_law": "law-1",
        "baseline_peak": 100.0,
        "variant_peak": 250.0,
        "delta": 150.0,
        "ratio": 2.5,
    }
    fields.update(overrides)
    return VariantDelta(**fields)


def test_rows_follow_pair_then_observable_then_caudal_to_cranial_order(
    tmp_path: Path,
) -> None:
    table = build_comparison_table(_two_arm_report(tmp_path, scale=1.5))
    keys = [(r.observable, r.level, r.quantity) for r in table.rows]
    assert keys[:3] == [
        ("generalized_effort", "L5_S1", "moment_x"),
        ("generalized_effort", "L5_S1", "moment_y"),
        ("generalized_effort", "L5_S1", "moment_z"),
    ]
    assert keys[3] == ("generalized_effort", "L4_L5", "moment_x")
    assert keys[6] == ("joint_reaction", "L5_S1", "ap_shear")
    assert keys[-1] == ("joint_reaction", "L4_L5", "moment_z")
    compression = [
        r for r in table.rows if (r.level, r.quantity) == ("L5_S1", "compression")
    ]
    (row,) = compression
    assert (row.baseline_peak, row.variant_peak, row.delta, row.ratio) == (
        300.0,
        450.0,
        150.0,
        1.5,
    )
    assert row.attribution == "confounded"
    assert row.differing_factors == ("geometry", "muscles")


def test_unmatched_levels_are_listed_with_their_reason(tmp_path: Path) -> None:
    arms = [_arm(tmp_path, "a"), _arm(tmp_path, "b", base="model-b")]
    _relabel_levels(arms[1], ["L5_S1", "T1_T2"])
    table = build_comparison_table(build_cross_model_comparison(arms))
    assert {u.level for u in table.unmatched} == {"L4_L5"}
    assert {u.reason for u in table.unmatched} == {"missing in variant"}
    assert {u.observable for u in table.unmatched} == {
        "generalized_effort",
        "joint_reaction",
    }
    assert {r.level for r in table.rows} == {"L5_S1"}


def test_every_arm_is_listed_with_status_and_never_tabulated(tmp_path: Path) -> None:
    from src.engines.physics_engines.opensim.python.spine.cross_model_comparison import (
        ComparisonArm,
    )

    arms = [
        _arm(tmp_path, "a"),
        _arm(tmp_path, "b", base="model-b", status="unqualified"),
        ComparisonArm("c", "model-c", True, unavailable_reason="asset not pinned"),
    ]
    table = build_comparison_table(build_cross_model_comparison(arms))
    assert [(r.arm_id, r.status) for r in table.arms] == [
        ("a", "pass"),
        ("b", "unqualified"),
        ("c", "unavailable"),
    ]
    assert table.rows == ()
    assert table.scientific_status == "unqualified"
    assert table.is_acceptance is False


def test_markdown_is_deterministic_and_states_status_and_attribution(
    tmp_path: Path,
) -> None:
    table = build_comparison_table(_two_arm_report(tmp_path, scale=1.5))
    text = render_markdown(table)
    assert text == render_markdown(table)
    assert text.splitlines()[0] == "# Cross-model lumbar comparison (SPN-14b)"
    assert "Scientific status: unqualified" in text
    assert "### a vs b --- attribution: confounded" in text
    assert "| L5_S1 | compression | N | 300 | 450 | 150 | 1.5 |" in text
    assert "| level | quantity | units | a | b | delta | ratio |" in text


def test_markdown_lists_unmatched_and_non_pass_arms(tmp_path: Path) -> None:
    arms = [
        _arm(tmp_path, "a"),
        _arm(tmp_path, "b", base="model-b"),
        _arm(tmp_path, "c", base="model-c", status="failed"),
    ]
    _relabel_levels(arms[1], ["L5_S1", "T1_T2"])
    text = render_markdown(build_comparison_table(build_cross_model_comparison(arms)))
    assert "| L4_L5 | joint_reaction | compression | missing in variant |" in text
    assert "`c`" in text and "failed" in text


def test_csv_has_a_units_column_and_stable_bytes(tmp_path: Path) -> None:
    table = build_comparison_table(_two_arm_report(tmp_path, scale=1.5))
    first = write_table_csv(table, tmp_path / "t1.csv").read_bytes()
    second = write_table_csv(table, tmp_path / "t2.csv").read_bytes()
    assert first == second
    lines = first.decode("utf-8").splitlines()
    assert lines[0] == (
        "pair,baseline,variant,attribution,observable,level,quantity,units,"
        "baseline_peak,variant_peak,delta,ratio"
    )
    assert lines[1].startswith(
        "a|b,a,b,confounded,generalized_effort,L5_S1,moment_x,N*m,"
    )


def test_verify_recomputes_every_row_and_field(tmp_path: Path) -> None:
    report = _two_arm_report(tmp_path, scale=1.5)
    table = build_comparison_table(report)
    verify_comparison_table(table, report)
    (row,) = [
        r for r in table.rows if (r.level, r.quantity) == ("L5_S1", "compression")
    ]
    for poisoned in (
        replace(row, delta=151.0),
        replace(row, ratio=1.4),
        replace(row, attribution="geometry"),
        replace(row, differing_factors=("geometry",)),
        replace(row, variant_peak=451.0),
    ):
        rows = tuple(poisoned if r is row else r for r in table.rows)
        with pytest.raises(ComparisonTableIntegrityError):
            verify_comparison_table(replace(table, rows=rows), report)
    with pytest.raises(ComparisonTableIntegrityError):
        verify_comparison_table(replace(table, rows=table.rows[:-1]), report)


def test_verify_refuses_a_table_built_from_another_report(tmp_path: Path) -> None:
    report = _two_arm_report(tmp_path, scale=1.5)
    other = _two_arm_report(tmp_path, scale=2.0)
    with pytest.raises(ComparisonTableIntegrityError, match="row"):
        verify_comparison_table(build_comparison_table(report), other)


def test_ratio_is_none_when_the_baseline_peak_is_zero() -> None:
    pair = ArmPair(
        baseline="a",
        variant="b",
        differing_factors=("passive_stiffness",),
        attribution="passive_stiffness",
        deltas=(_delta(baseline_peak=0.0, variant_peak=12.0, delta=12.0, ratio=None),),
        unmatched=(),
    )
    table = build_comparison_table(_pair_report(pair))
    (row,) = table.rows
    assert row.ratio is None
    assert "| 0 | 12 | 12 | n/a |" in render_markdown(table)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"baseline_peak": math.nan}, ComparisonTableContractError),
        ({"variant_peak": math.inf}, ComparisonTableContractError),
        ({"delta": True}, ComparisonTableContractError),
        ({"ratio": "1.5"}, ComparisonTableContractError),
        ({"delta": 150.0, "ratio": 2.6}, ComparisonTableIntegrityError),
    ],
)
def test_bad_peaks_and_inconsistent_deltas_are_refused(
    overrides: dict[str, Any], error: type[Exception]
) -> None:
    pair = ArmPair(
        baseline="a",
        variant="b",
        differing_factors=("passive_stiffness",),
        attribution="passive_stiffness",
        deltas=(_delta(**overrides),),
        unmatched=(),
    )
    with pytest.raises(error):
        build_comparison_table(_pair_report(pair))


def test_wrong_report_type_is_a_type_error() -> None:
    with pytest.raises(TypeError, match="CrossModelReport"):
        build_comparison_table(
            [],
        )  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ComparisonTable"):
        verify_comparison_table(object(), _pair_report(_empty_report_pair()))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ComparisonTable"):
        render_markdown(object())  # type: ignore[arg-type]


def _empty_report_pair() -> ArmPair:
    return ArmPair(
        baseline="a",
        variant="b",
        differing_factors=("passive_stiffness",),
        attribution="passive_stiffness",
        deltas=(_delta(),),
        unmatched=(),
    )
