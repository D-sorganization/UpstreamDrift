"""Synthetic WP5 flex designs, replay and v2 exchange (#18066)."""

import json

import numpy as np
import pytest

from src.shared.python.club_fitting import replay_sweep as wp5

pytestmark = pytest.mark.unit
CENTER = wp5.Strike(toe_m=0, high_m=0)
MOTION = b"synthetic"
FOUR = [("X-Stiff", 272), ("Stiff", 258), ("Regular", 244), ("Senior", 230)]


def test_validation_schema_advertises_preset_and_custom_list() -> None:
    schema = wp5.FlexSweepSpec.model_json_schema()
    options = schema["properties"]["flexes"]["anyOf"]
    assert any(option.get("const") == "4-flex" for option in options)
    assert any(
        option.get("type") == "array" and option["minItems"] == 1 for option in options
    )


def test_four_flex_runs_as_ordinary_wp5_cases() -> None:
    calls = []

    def solve(point: wp5.Point, motion: bytes, strike: wp5.Strike) -> wp5.Response:
        calls.append((point, motion, strike))
        return wp5.Response(metrics={"sample": 1}, peak_torque_nm=5)

    spec = wp5.FlexSweepSpec(
        flexes="4-flex",
        address_convention="soled",
        adjustment_mode="synthetic_override",
    )
    cases = spec.expand()
    assert cases == spec.expand()
    assert [(c.flex, c.flex_cpm) for c in cases] == FOUR
    assert all(c.address_convention == "soled" for c in cases)
    assert all(c.adjustment_mode == "synthetic_override" for c in cases)
    assert all(c.delivery_model == "replay" for c in cases)
    engine = wp5.ReplaySweep(solve, torque_limit_nm=5)
    rows = engine.run(spec, MOTION, CENTER)
    assert rows == engine.run(cases, MOTION, CENTER)
    assert calls == [({"flex_cpm": cpm}, MOTION, CENTER) for _, cpm in FOUR]
    for row, (label, cpm) in zip(rows, FOUR, strict=True):
        assert row.parameters == {"flex_cpm": cpm}
        assert row.metrics == {
            "sample": 1,
            "flex": label,
            "flex_cpm": cpm,
            "address_convention": "soled",
            "adjustment_mode": "synthetic_override",
        }
        assert row.delivery_model == "replay" and row.strike == CENTER
        assert row.torque_feasible is True and row.rom_feasible is None
        assert wp5.ShaftFitRecord.from_dict(json.loads(row.model_dump_json())) == row
    assert rows == wp5.ReplaySweep(solve, torque_limit_nm=5).run(spec, MOTION, CENTER)


def test_custom_list_is_snapshotted_in_order_and_keeps_duplicates() -> None:
    levels = [("B", 237.25), ("A", 266), ("B", 237.25)]
    spec = wp5.FlexSweepSpec(flexes=levels)
    levels.clear()
    assert wp5.FlexSweepSpec.model_validate_json(spec.model_dump_json()) == spec
    calls = []

    def solve(point: wp5.Point, *_: object) -> wp5.Response:
        calls.append(point.pop("flex_cpm"))
        return wp5.Response(metrics={"sample": 1})

    rows = wp5.ReplaySweep(solve).run(spec, MOTION, CENTER)
    assert calls == [237.25, 266]
    assert [r.metrics["flex"] for r in rows] == ["B", "A", "B"]
    assert rows[0] == rows[2] and rows[0].parameters == {"flex_cpm": 237.25}
    rows[0].metrics.clear()
    assert rows[2].metrics["flex"] == "B"


def test_custom_cpm_and_named_ratings_accept_more_than_four_levels() -> None:
    spec = wp5.FlexSweepSpec.model_validate_json(
        '{"flexes":["Ladies",249.125,261,["Sample",240],"Senior",227]}'
    )
    cases = spec.expand()
    assert [c.flex_cpm for c in cases] == [220, 249.125, 261, 240, 230, 227]
    assert [c.flex for c in cases] == [
        "Ladies",
        "249.125 CPM",
        "261 CPM",
        "Sample",
        "Senior",
        "227 CPM",
    ]
    assert (
        cases == wp5.FlexSweepSpec.model_validate_json(spec.model_dump_json()).expand()
    )


def test_tags_separate_cache_entries_from_one_another_and_plain_points() -> None:
    shared = wp5.Response(metrics={"sample": 1})
    engine = wp5.ReplaySweep(lambda *_: shared)
    spec = wp5.FlexSweepSpec(flexes=[("Custom", 244)])
    (base,) = spec.expand()
    variants = [
        wp5.FlexSweepSpec.model_validate({**spec.model_dump(), **change}).expand()[0]
        for change in (
            {"address_convention": "soled"},
            {"adjustment_mode": "synthetic_override"},
            {"flexes": [("Other", 244)]},
        )
    ]
    rows = engine.run([{"flex_cpm": 244.0}, base, *variants], MOTION, CENTER)
    assert len({r.input_hash for r in rows}) == 5
    assert rows[0].metrics == shared.metrics == {"sample": 1}
    assert rows[1].metrics["address_convention"] == "square_face"
    assert rows[1].metrics["adjustment_mode"] == "sleeve"


def test_adaptive_is_a_design_tag_only_for_replay() -> None:
    spec = wp5.FlexSweepSpec(flexes="4-flex", delivery_model="adaptive")
    cases = spec.expand()
    assert all(case.delivery_model == "adaptive" for case in cases)
    engine = wp5.ReplaySweep(lambda *_: pytest.fail("solver must not run"))
    with pytest.raises(ValueError, match="replay"):
        engine.run(spec, MOTION, CENTER)
    with pytest.raises(ValueError, match="replay"):
        engine.run([{"x": 1.0}, *cases], MOTION, CENTER)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        "other",
        ["unknown"],
        [True],
        {"A": 200},
        {("A", 200)},
        [(" ", 230)],
        [("A",)],
        [("A", 3, 1)],
    ]
    + [
        [("A", value)]
        for value in (
            0,
            -1,
            True,
            np.bool_(True),
            np.array(244.0),
            "244",
            None,
            float("nan"),
            float("inf"),
        )
    ],
)
def test_bad_levels_fail_closed(bad: object) -> None:
    with pytest.raises(ValueError):
        wp5.FlexSweepSpec.model_validate({"flexes": bad})


@pytest.mark.parametrize(
    "changes",
    [
        {"address_convention": "open"},
        {"adjustment_mode": "both"},
        {"delivery_model": "simulation"},
        {"loft_deg": 10},
    ],
)
def test_invalid_design_tags(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        wp5.FlexSweepSpec.model_validate({"flexes": "4-flex", **changes})


def test_replay_rechecks_cases_before_any_solver_call() -> None:
    (case,) = wp5.FlexSweepSpec(flexes=[244]).expand()
    engine = wp5.ReplaySweep(lambda *_: pytest.fail("solver must not run"))
    for change in ({"flex_cpm": -1}, {"adjustment_mode": "unspecified"}):
        with pytest.raises(ValueError):
            engine.run([case, case.model_copy(update=change)], MOTION, CENTER)


@pytest.mark.parametrize(
    ("key", "conflict"),
    [
        ("flex", "B"),
        ("flex_cpm", 240),
        ("adjustment_mode", "synthetic_override"),
        ("address_convention", "soled"),
        ("delivery_model", "adaptive"),
    ],
)
def test_solver_cannot_relabel_a_design_or_poison_the_cache(
    key: str, conflict: str | int
) -> None:
    spec = wp5.FlexSweepSpec(flexes=[("A", 249)])
    responses = iter(
        [wp5.Response(metrics={key: conflict}), wp5.Response(metrics={"flex": "A"})]
    )
    engine = wp5.ReplaySweep(lambda *_: next(responses))
    with pytest.raises(ValueError, match=key):
        engine.run(spec, MOTION, CENTER)
    assert engine.run(spec, MOTION, CENTER)[0].metrics["flex"] == "A"


def test_v2_additive_migration_preserves_unknowns_and_strict_reader() -> None:
    legacy = {"flex": "Regular", "impact_head_speed_mph": 90.0}
    v1 = wp5.ShaftFitRecord.from_dict(legacy)
    assert v1.metrics == legacy and v1.parameters == {}
    v2 = {
        "schema_version": 2,
        "metrics": {"sample": 1},
        "parameters": {"flex_cpm": 244.0},
        "strike": None,
        "delivery_model": "adaptive",
        "torque_feasible": None,
        "rom_feasible": None,
    }
    old = wp5.ShaftFitRecord.from_dict(v2)
    assert old.metrics == {"sample": 1} and old.delivery_model == "adaptive"
    assert old.strike is old.torque_feasible is old.rom_feasible is None
    spec = wp5.FlexSweepSpec(flexes=[("Regular", 244)])
    engine = wp5.ReplaySweep(lambda *_: wp5.Response(metrics={"sample": 1}))
    (tagged,) = engine.run(spec, MOTION, CENTER)
    payload = json.loads(tagged.model_dump_json())
    assert payload.keys() == old.model_dump().keys()
    assert tagged.schema_version == 2 and tagged.metrics["flex"] == "Regular"
    assert wp5.ShaftFitRecord.from_dict(payload) == tagged
    with pytest.raises(ValueError):
        wp5.ShaftFitRecord.from_dict({**payload, "unknown": 1})


@pytest.mark.slow
def test_preset_preserves_fixed_grip_solver_metrics() -> None:
    """Exercise the legacy flex evaluator with a synthetic in-memory arc."""
    pytest.importorskip("mujoco")
    from src.shared.python.club_fitting import ClubPoseTrack
    from src.shared.python.club_fitting.flex_sweep import run_flex_sweep
    from src.shared.python.motion_matching import club_models
    from tests.unit.club_fitting.test_flex_sweep import FAST, HEAD, track

    arc = track()
    motion = json.dumps(
        [a.tolist() for a in (arc.times_s, arc.grip_m, arc.rotation)]
    ).encode()
    names: dict[float, str] = {cpm: label for label, cpm in FOUR}
    original: list[dict[str, object]] = []

    def solve(point: wp5.Point, data: bytes, strike: wp5.Strike) -> wp5.Response:
        assert data == motion and strike == CENTER
        grip = ClubPoseTrack(*(np.asarray(a) for a in json.loads(data)))
        (row,) = run_flex_sweep(
            grip, club_models.DRIVER, HEAD, 0, [names[point["flex_cpm"]]], FAST
        )
        original.append(row.record())
        return wp5.Response.model_validate({"metrics": original[-1]})

    preset = wp5.FlexSweepSpec(flexes="4-flex")
    records = wp5.ReplaySweep(solve).run(preset, motion, CENTER)
    assert len(records) == len(FOUR)
    for record, before in zip(records, original, strict=True):
        assert record.metrics == {
            **before,
            "address_convention": "square_face",
            "adjustment_mode": "sleeve",
        }
