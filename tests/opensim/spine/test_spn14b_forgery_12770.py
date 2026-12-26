"""Forged-record refusals for the SPN-14b table and regime verifier (#12770).

The comparison table and the Senteler regime summary are quotable only
through their verifiers.  These tests pin the fail-closed edges a forged
record must not cross: a table claiming qualified/acceptance status must
not render or write, a verifier must recompute the table note, and the
regime verifier must not let ``bool``/``float`` stand in for the exact
``int`` counts and indexes it recomputes.  All numbers are invented.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.engines.physics_engines.opensim.python.spine.assets import (
    SpineAssetReceipt,
    SpineAssetStatus,
)
from src.engines.physics_engines.opensim.python.spine.cross_model_comparison import (
    ArmPair,
    ArmRecord,
    ComparisonArm,
    CrossModelReport,
)
from src.engines.physics_engines.opensim.python.spine.cross_model_table import (
    ComparisonTable,
    ComparisonTableContractError,
    ComparisonTableIntegrityError,
    UnmatchedRow,
    build_comparison_table,
    render_markdown,
    verify_comparison_table,
    write_table_csv,
)
from src.engines.physics_engines.opensim.python.spine.spn14b_same_swing_runner import (
    REQUIRED_ASSET_IDS,
    SameSwingArmTrace,
    validate_same_swing_arm_cohort,
)
from src.engines.physics_engines.opensim.python.spine.spn14b_senteler_regime import (
    SentelerRegimeContractError,
    SentelerRegimeIntegrityError,
    SentelerRegimeThresholds,
    SentelerSample,
    summarize_senteler_regimes,
    verify_senteler_regime_summary,
)
from tests.opensim.spine.test_cross_model_table_12770 import (
    _delta,
    _empty_report_pair,
    _pair_report,
)

pytestmark = pytest.mark.unit

_THRESHOLDS = SentelerRegimeThresholds(10.0, 1000.0)


def _legit_table() -> tuple[ComparisonTable, object]:
    report = _pair_report(_empty_report_pair())
    return build_comparison_table(report), report


def test_render_refuses_a_table_claiming_qualified_status() -> None:
    forged = ComparisonTable(
        rows=(), unmatched=(), scientific_status="qualified", is_acceptance=True
    )
    with pytest.raises(ComparisonTableIntegrityError, match="scientific status"):
        render_markdown(forged)


def test_csv_refuses_a_forged_table_and_writes_nothing(tmp_path: Path) -> None:
    forged = ComparisonTable(
        rows=(), unmatched=(), scientific_status="qualified", is_acceptance=False
    )
    target = tmp_path / "forged.csv"
    with pytest.raises(ComparisonTableIntegrityError, match="scientific status"):
        write_table_csv(forged, target)
    assert not target.exists()


def test_verify_refuses_a_forged_note() -> None:
    table, report = _legit_table()
    verify_comparison_table(table, report)  # type: ignore[arg-type]
    with pytest.raises(ComparisonTableIntegrityError, match="note"):
        verify_comparison_table(replace(table, note="forged"), report)  # type: ignore[arg-type]


def test_legit_table_still_renders_and_verifies() -> None:
    table, report = _legit_table()
    assert "Scientific status: unqualified" in render_markdown(table)
    assert _delta().delta == 150.0


def _summary_and_samples() -> tuple[object, list[SentelerSample]]:
    samples = [SentelerSample("L5_S1", extension_deg=20.0, compression_n=2000.0)]
    return summarize_senteler_regimes(samples, _THRESHOLDS), samples


def test_regime_verify_refuses_bool_counts_and_fraction() -> None:
    summary, samples = _summary_and_samples()
    verify_senteler_regime_summary(summary, samples, _THRESHOLDS)  # type: ignore[arg-type]
    forged = replace(
        summary,
        counts={
            "within_declared_envelope": 0,
            "extension_degraded": False,
            "heavy_load_degraded": False,
            "extension_and_heavy_load_degraded": True,
        },
        degraded_fraction=True,
    )
    with pytest.raises(SentelerRegimeIntegrityError, match="counts"):
        verify_senteler_regime_summary(forged, samples, _THRESHOLDS)  # type: ignore[arg-type]


def test_regime_verify_refuses_float_counts_and_bool_indexes() -> None:
    summary, samples = _summary_and_samples()
    forged_counts = replace(
        summary,
        counts={
            "within_declared_envelope": 0.0,
            "extension_degraded": 0.0,
            "heavy_load_degraded": 0.0,
            "extension_and_heavy_load_degraded": 1.0,
        },
    )
    with pytest.raises(SentelerRegimeIntegrityError, match="counts"):
        verify_senteler_regime_summary(forged_counts, samples, _THRESHOLDS)  # type: ignore[arg-type]
    forged_index = replace(summary, first_extension_index=True)
    with pytest.raises(SentelerRegimeIntegrityError, match="first_extension_index"):
        verify_senteler_regime_summary(forged_index, samples, _THRESHOLDS)  # type: ignore[arg-type]


def test_regime_verify_refuses_non_finite_fraction() -> None:
    summary, samples = _summary_and_samples()
    forged = replace(summary, degraded_fraction=math.nan)
    with pytest.raises(SentelerRegimeIntegrityError, match="degraded_fraction"):
        verify_senteler_regime_summary(forged, samples, _THRESHOLDS)  # type: ignore[arg-type]


def test_comparison_arm_rejects_wrong_types() -> None:
    with pytest.raises(TypeError, match="unavailable_reason"):
        ComparisonArm("a", "model-a", True, unavailable_reason=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="receipt_path"):
        ComparisonArm("a", "model-a", True, receipt_path="receipt.json")  # type: ignore[arg-type]


def _unit_peak_table() -> tuple[ComparisonTable, CrossModelReport]:
    pair = ArmPair(
        baseline="a",
        variant="b",
        differing_factors=("passive_stiffness",),
        attribution="passive_stiffness",
        deltas=(_delta(baseline_peak=1.0, variant_peak=1.0, delta=0.0, ratio=1.0),),
        unmatched=(),
    )
    report = _pair_report(pair)
    return build_comparison_table(report), report


@pytest.mark.parametrize(
    ("field", "forged_value"),
    [
        ("baseline_peak", True),
        ("variant_peak", True),
        ("delta", False),
        ("ratio", True),
        ("baseline_peak", np.bool_(True)),
        ("delta", np.bool_(False)),
        ("ratio", np.bool_(True)),
    ],
)
def test_table_verify_refuses_bool_and_numpy_bool_row_numbers(
    field: str, forged_value: Any
) -> None:
    table, report = _unit_peak_table()
    verify_comparison_table(table, report)
    forged_row = replace(table.rows[0], **{field: cast(Any, forged_value)})
    with pytest.raises(ComparisonTableIntegrityError, match=field):
        verify_comparison_table(replace(table, rows=(forged_row,)), report)


def test_table_verify_refuses_non_bool_is_acceptance_and_malformed_rows() -> None:
    table, report = _unit_peak_table()
    for bad_flag in (0, 0.0, np.bool_(False)):
        with pytest.raises(ComparisonTableIntegrityError, match="scientific status"):
            verify_comparison_table(
                replace(table, is_acceptance=cast(Any, bad_flag)), report
            )
    bad_str_row = replace(table.rows[0], baseline_peak=cast(Any, "1.0"))
    with pytest.raises(ComparisonTableIntegrityError, match="baseline_peak"):
        verify_comparison_table(replace(table, rows=(bad_str_row,)), report)
    with pytest.raises(ComparisonTableIntegrityError, match="row 0"):
        verify_comparison_table(replace(table, rows=cast(Any, ("not-a-row",))), report)
    with pytest.raises(ComparisonTableIntegrityError, match="rows"):
        verify_comparison_table(
            replace(table, rows=cast(Any, list(table.rows))), report
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"baseline_peak": np.bool_(True)},
        {"variant_peak": np.bool_(True)},
        {"delta": np.bool_(False)},
        {"ratio": np.bool_(True)},
    ],
)
def test_build_table_refuses_numpy_bool_peaks_and_ratio(
    overrides: dict[str, Any],
) -> None:
    fields: dict[str, Any] = {
        "baseline_peak": 1.0,
        "variant_peak": 1.0,
        "delta": 0.0,
        "ratio": 1.0,
        **overrides,
    }
    pair = ArmPair(
        baseline="a",
        variant="b",
        differing_factors=("passive_stiffness",),
        attribution="passive_stiffness",
        deltas=(_delta(**fields),),
        unmatched=(),
    )
    with pytest.raises(ComparisonTableContractError, match="real number"):
        build_comparison_table(_pair_report(pair))


def test_same_swing_cohort_refuses_empty_file_asset_sha256() -> None:
    empty_sha = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    receipts = {
        asset_id: SpineAssetReceipt(
            asset_id=asset_id,
            status=SpineAssetStatus.QUALIFIED,
            model_basename=f"{asset_id}.osim",
            model_sha256=empty_sha,
            resources=(),
            licence_id="simtk-mit-use-agreement-unverified",
            message="qualified: empty-file hash forgery test",
        )
        for asset_id in REQUIRED_ASSET_IDS.values()
    }
    t = np.linspace(0.0, 0.5, 6)
    ax = np.broadcast_to(np.eye(3), (5, 3, 3)).copy()
    u = np.zeros((6, 5, 3))
    w = np.zeros((6, 5, 6))
    sha = "a1" * 32
    verdict = validate_same_swing_arm_cohort(
        SameSwingArmTrace("bruno_2015_3dof", 3, sha, t, ax, u, w, 0.01),
        SameSwingArmTrace("senteler_2016_3dof", 3, sha, t, ax, u, w, 0.01),
        SameSwingArmTrace("senteler_2016_30dof", 6, sha, t, ax, u, w, 0.01),
        asset_receipts=receipts,
    )
    assert not verdict.cohort_qualified
    assert "OWNER_ASSETS_UNVERIFIED" in verdict.disqualification_reasons


def test_build_table_refuses_forged_report_status_and_malformed_arms() -> None:
    pair = _empty_report_pair()
    for kwargs in (
        {"scientific_status": "qualified", "is_acceptance": False},
        {"scientific_status": "unqualified", "is_acceptance": True},
        {"scientific_status": "unqualified", "is_acceptance": cast(Any, 0)},
        {
            "scientific_status": "unqualified",
            "is_acceptance": cast(Any, np.bool_(False)),
        },
    ):
        forged_report = CrossModelReport(arms=(), pairs=(pair,), note="", **kwargs)
        with pytest.raises(ComparisonTableIntegrityError, match="scientific status"):
            build_comparison_table(forged_report)
    for bad_passive in (1, np.bool_(True)):
        bad_arm = ArmRecord("a", "model-a", cast(Any, bad_passive), "pass", ())
        with pytest.raises(ComparisonTableIntegrityError, match="arm statuses"):
            build_comparison_table(
                CrossModelReport(arms=(bad_arm,), pairs=(pair,), note="")
            )
    with pytest.raises(ComparisonTableIntegrityError, match="note"):
        build_comparison_table(
            CrossModelReport(arms=(), pairs=(pair,), note=cast(Any, 123))
        )


def test_render_and_csv_refuse_forged_row_arithmetic_and_bad_rows(
    tmp_path: Path,
) -> None:
    table, _ = _unit_peak_table()
    for field, forged_row in (
        ("delta", replace(table.rows[0], delta=999.0)),
        ("ratio", replace(table.rows[0], ratio=99.0)),
    ):
        forged = replace(table, rows=(forged_row,))
        with pytest.raises(ComparisonTableIntegrityError, match=field):
            render_markdown(forged)
        target = tmp_path / f"forged_{field}.csv"
        with pytest.raises(ComparisonTableIntegrityError, match=field):
            write_table_csv(forged, target)
        assert not target.exists()

    for bad_peak, pattern in (
        (True, "real number"),
        (np.bool_(True), "real number"),
        (math.nan, "finite"),
        (math.inf, "finite"),
    ):
        forged = replace(
            table, rows=(replace(table.rows[0], baseline_peak=cast(Any, bad_peak)),)
        )
        with pytest.raises(ComparisonTableContractError, match=pattern):
            render_markdown(forged)
        target = tmp_path / f"bad_peak_{pattern.replace(' ', '_')}.csv"
        with pytest.raises(ComparisonTableContractError, match=pattern):
            write_table_csv(forged, target)
        assert not target.exists()

    for bad_rows, pattern in (
        (list(table.rows), "rows"),
        (("not-a-row",), "row 0"),
    ):
        forged = replace(table, rows=cast(Any, bad_rows))
        with pytest.raises(ComparisonTableIntegrityError, match=pattern):
            render_markdown(forged)
        target = tmp_path / f"bad_container_{pattern.replace(' ', '_')}.csv"
        with pytest.raises(ComparisonTableIntegrityError, match=pattern):
            write_table_csv(forged, target)
        assert not target.exists()


@pytest.mark.parametrize("bad_passive", [1, 1.0, np.bool_(True)])
def test_table_verify_refuses_non_bool_arm_passive_stiffness(
    bad_passive: Any,
) -> None:
    arm = ArmRecord("a", "model-a", True, "pass", ())
    report = CrossModelReport(arms=(arm,), pairs=(_empty_report_pair(),), note="")
    table = build_comparison_table(report)
    verify_comparison_table(table, report)
    forged_arm = replace(arm, passive_stiffness=cast(Any, bad_passive))
    with pytest.raises(ComparisonTableIntegrityError, match="arm statuses"):
        verify_comparison_table(replace(table, arms=(forged_arm,)), report)


@pytest.mark.parametrize(
    "bad_samples",
    [None, 42, "L5_S1", b"L5_S1"],
)
def test_regime_summarize_and_verify_refuse_non_sequence_samples(
    bad_samples: Any,
) -> None:
    summary, samples = _summary_and_samples()
    with pytest.raises(SentelerRegimeContractError, match="Sequence"):
        summarize_senteler_regimes(bad_samples, _THRESHOLDS)
    with pytest.raises(SentelerRegimeContractError, match="Sequence"):
        verify_senteler_regime_summary(summary, bad_samples, _THRESHOLDS)  # type: ignore[arg-type]
    with pytest.raises(SentelerRegimeContractError, match="Sequence"):
        summarize_senteler_regimes(cast(Any, iter(samples)), _THRESHOLDS)
    with pytest.raises(SentelerRegimeContractError, match="Sequence"):
        verify_senteler_regime_summary(
            cast(Any, summary), cast(Any, iter(samples)), _THRESHOLDS
        )


def _assert_not_quotable(table: ComparisonTable, pattern: str, target: Path) -> None:
    with pytest.raises(ComparisonTableIntegrityError, match=pattern):
        render_markdown(table)
    with pytest.raises(ComparisonTableIntegrityError, match=pattern):
        write_table_csv(table, target)
    assert not target.exists()


@pytest.mark.parametrize(
    ("field", "forged_value", "pattern"),
    [
        ("arms", ("not-an-arm",), "arm statuses"),
        ("arms", [], "arm statuses"),
        ("unmatched", ("not-an-entry",), "unmatched"),
        ("unmatched", [], "unmatched"),
        ("note", 123, "note"),
    ],
)
def test_render_and_csv_refuse_malformed_table_members(
    tmp_path: Path, field: str, forged_value: Any, pattern: str
) -> None:
    table, _ = _unit_peak_table()
    forged = replace(table, **{field: cast(Any, forged_value)})
    _assert_not_quotable(forged, pattern, tmp_path / "forged.csv")


@pytest.mark.parametrize(
    ("field", "forged_value"),
    [
        ("baseline", None),
        ("variant", None),
        ("attribution", None),
        ("observable", None),
        ("level", 42),
        ("quantity", None),
        ("units", None),
        ("differing_factors", 5),
        ("differing_factors", ["passive_stiffness"]),
        ("differing_factors", (5,)),
    ],
)
def test_render_and_csv_refuse_wrong_type_text_cells(
    tmp_path: Path, field: str, forged_value: Any
) -> None:
    table, _ = _unit_peak_table()
    row = replace(table.rows[0], **{field: cast(Any, forged_value)})
    _assert_not_quotable(replace(table, rows=(row,)), field, tmp_path / "forged.csv")


def test_build_render_and_csv_refuse_a_repeated_row_key(tmp_path: Path) -> None:
    table, _ = _unit_peak_table()
    second = replace(table.rows[0], variant_peak=3.0, delta=2.0, ratio=3.0)
    forged = replace(table, rows=(table.rows[0], second))
    _assert_not_quotable(forged, "duplicate key", tmp_path / "forged.csv")

    pair = ArmPair(
        baseline="a",
        variant="b",
        differing_factors=("passive_stiffness",),
        attribution="passive_stiffness",
        deltas=(_delta(), _delta(variant_peak=900.0, delta=800.0, ratio=9.0)),
        unmatched=(),
    )
    with pytest.raises(ComparisonTableIntegrityError, match="duplicate key"):
        build_comparison_table(_pair_report(pair))


@pytest.mark.parametrize(
    ("field", "forged_value"),
    [
        ("arm_id", None),
        ("base_model", 42),
        ("status", 123),
        ("reasons", "pass"),
        ("reasons", (123,)),
        ("law", 123),
        ("request_sha256", 5),
    ],
)
def test_render_and_csv_refuse_wrong_type_arm_text_cells(
    tmp_path: Path, field: str, forged_value: Any
) -> None:
    table, _ = _unit_peak_table()
    legit_arm = ArmRecord("a", "model-a", True, "pass", ())
    arm = replace(legit_arm, **{field: cast(Any, forged_value)})
    _assert_not_quotable(
        replace(table, arms=(arm,)), "arm statuses", tmp_path / "forged.csv"
    )


@pytest.mark.parametrize(
    ("field", "forged_value"),
    [
        ("variant", None),
        ("observable", 42),
        ("level", 42),
        ("quantity", None),
        ("reason", 123),
    ],
)
def test_render_and_csv_refuse_wrong_type_unmatched_text_cells(
    tmp_path: Path, field: str, forged_value: Any
) -> None:
    table, _ = _unit_peak_table()
    entry = UnmatchedRow("b", "observable", "L5_S1", "peak", "missing")
    forged_entry = replace(entry, **{field: cast(Any, forged_value)})
    _assert_not_quotable(
        replace(table, unmatched=(forged_entry,)),
        "unmatched",
        tmp_path / "forged.csv",
    )


def test_build_refuses_wrong_type_arm_and_unmatched_text() -> None:
    pair = _empty_report_pair()
    bad_arm = ArmRecord("a", "model-a", True, cast(Any, 123), ())
    with pytest.raises(ComparisonTableIntegrityError, match="arm statuses"):
        build_comparison_table(
            CrossModelReport(arms=(bad_arm,), pairs=(pair,), note="")
        )
    forged_pair = replace(
        pair, unmatched=(("b", "obs", "L5_S1", "peak", cast(Any, 123)),)
    )
    with pytest.raises(ComparisonTableIntegrityError, match="unmatched"):
        build_comparison_table(CrossModelReport(arms=(), pairs=(forged_pair,), note=""))


def test_table_verify_refuses_dropped_arms() -> None:
    arm = ArmRecord("a", "model-a", True, "pass", ())
    report = CrossModelReport(arms=(arm,), pairs=(_empty_report_pair(),), note="")
    table = build_comparison_table(report)
    with pytest.raises(ComparisonTableIntegrityError, match="arm statuses"):
        verify_comparison_table(replace(table, arms=()), report)


def test_build_render_verify_refuse_duplicate_arm_ids(tmp_path: Path) -> None:
    arm = ArmRecord("a", "model-a", True, "pass", ())
    with pytest.raises(ComparisonTableIntegrityError, match="arm statuses"):
        build_comparison_table(
            CrossModelReport(arms=(arm, arm), pairs=(_empty_report_pair(),), note="")
        )
    table, report = _unit_peak_table()
    forged = replace(table, arms=(arm, arm))
    _assert_not_quotable(forged, "arm statuses", tmp_path / "dup_arms.csv")
    with pytest.raises(ComparisonTableIntegrityError, match="arm statuses"):
        verify_comparison_table(forged, report)


@pytest.mark.parametrize("bad_pairs", ["list", "generator"])
def test_build_refuses_non_tuple_pairs(bad_pairs: str) -> None:
    pair = _empty_report_pair()
    forged_pairs: Any = [pair] if bad_pairs == "list" else (p for p in (pair,))
    with pytest.raises(ComparisonTableIntegrityError, match="pairs must be a tuple"):
        build_comparison_table(CrossModelReport(arms=(), pairs=forged_pairs, note=""))


@pytest.mark.parametrize(
    ("field", "forged_value", "pattern"),
    [
        ("attribution", None, "attribution"),
        ("differing_factors", 5, "differing_factors"),
        ("differing_factors", ["passive_stiffness"], "differing_factors"),
    ],
)
def test_build_refuses_wrong_type_pair_text(
    field: str, forged_value: Any, pattern: str
) -> None:
    pair = replace(_empty_report_pair(), **{field: cast(Any, forged_value)})
    # _empty_report_pair carries no deltas; give it one so the row is built.
    pair = replace(pair, deltas=(_delta(),))
    with pytest.raises(ComparisonTableIntegrityError, match=pattern):
        build_comparison_table(_pair_report(pair))


@pytest.mark.parametrize(
    ("field", "forged_value"),
    [
        ("observable", None),
        ("level", 42),
        ("quantity", None),
        ("units", None),
    ],
)
def test_build_refuses_wrong_type_delta_text(field: str, forged_value: Any) -> None:
    pair = _empty_report_pair()
    bad_delta = replace(_delta(), **{field: cast(Any, forged_value)})
    forged_pair = replace(pair, deltas=(bad_delta,))
    with pytest.raises(ComparisonTableIntegrityError, match=field):
        build_comparison_table(_pair_report(forged_pair))
