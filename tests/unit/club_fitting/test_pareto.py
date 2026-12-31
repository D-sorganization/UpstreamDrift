"""Synthetic WP6 ranking contracts and WP7 interoperability."""

from typing import Any

import pytest
from hypothesis import given, strategies as st

from src.shared.python.club_fitting.pareto import RankedFit, rank_fits
from src.shared.python.club_fitting.replay_sweep import (
    ReplaySweep,
    Response,
    ShaftFitRecord,
    Strike,
)
from src.shared.python.clubfitting.readonly_report_view import (
    build_clubfitting_report_view,
)

pytestmark = pytest.mark.unit


def fit(speed: float, miss: float = 0.0, **changes: Any) -> ShaftFitRecord:
    return ShaftFitRecord.model_validate(
        {
            "metrics": {"speed": speed, "miss": miss},
            "delivery_model": "replay",
            "parameters": {"scale": 1.0},
            "strike": None,
            "torque_limit_nm": 10,
            "peak_torque_nm": 8,
            "rom_limit_deg": 90,
            "rom_deg": 40,
            "torque_feasible": True,
            "rom_feasible": True,
        }
        | changes
    )


def test_fronts_tradeoffs_and_input_order() -> None:
    rows = {"D": fit(1, 5), "C": fit(2, 4), "A": fit(4, 4), "B": fit(3, 1)}
    goals = {"speed": "max", "miss": "min"}
    widths = {key: {"speed": 0, "miss": 0} for key in rows}
    before = {key: row.model_dump() for key, row in rows.items()}
    result = rank_fits(rows, rows, goals, widths)
    assert [(r.record_id, r.rank) for r in result] == [
        ("A", 1),
        ("B", 1),
        ("C", 2),
        ("D", 3),
    ]
    assert all(not r.ties and r.delivery_model == "replay" for r in result)
    assert result == rank_fits(dict(reversed(rows.items())), rows, goals, widths)
    assert before == {key: row.model_dump() for key, row in rows.items()}


def pair(
    a: float, b: float, width: float, *, flip: bool = False
) -> tuple[RankedFit, ...]:
    coarse = {"A": fit(a), "B": fit(b)}
    fine = {"A": fit(b), "B": fit(a)} if flip else coarse
    return rank_fits(
        coarse, fine, {"speed": "max"}, {k: {"speed": width} for k in fine}
    )


@given(st.integers(-500, 500), st.integers(1, 500), st.integers(0, 250))
def test_dominance_and_closed_intervals(x: int, gap: int, width: int) -> None:
    rows = pair(x, x + gap, width)
    if gap <= 2 * width:
        assert [r.rank for r in rows] == [1, 1]
        assert rows[0].ties == (("B", "uncertainty_overlap"),)
        assert rows[1].ties == (("A", "uncertainty_overlap"),)
    else:
        assert [(r.record_id, r.rank) for r in rows] == [("B", 1), ("A", 2)]
        assert not any(r.ties for r in rows)


@given(st.integers(-500, 500), st.integers(1, 500))
def test_refinement_reversal_always_ties(x: int, gap: int) -> None:
    rows = pair(x, x + gap, 0, flip=True)
    assert [r.rank for r in rows] == [1, 1]
    assert rows[0].ties == (("B", "n12_rank_flip"),)
    assert rows[1].ties == (("A", "n12_rank_flip"),)


@pytest.mark.parametrize("flip", [True, False])
def test_report_consumes_refined_scores_and_ties(flip: bool) -> None:
    rows = pair(20, 22, 0 if flip else 1, flip=flip)
    view = build_clubfitting_report_view(
        [r.as_response() for r in rows], primary_metric="speed"
    )
    assert all(r.is_tied and r.torque_rom_feasible for r in view.rows)
    assert view.rows[0].primary_band.center == (22 if flip else 20)
    assert view.has_overlapping_tie is not flip


def test_exact_and_nontransitive_ties() -> None:
    assert pair(3, 3, 0)[0].ties == (("B", "identical_score"),)
    rows = {"A": fit(4), "B": fit(2), "C": fit(0)}
    a, b, c = rank_fits(rows, rows, {"speed": "max"}, {k: {"speed": 1} for k in rows})
    assert [a.rank, b.rank, c.rank] == [1, 1, 2]
    assert len(b.ties) == 2 and a.ties == c.ties == (("B", "uncertainty_overlap"),)


@pytest.mark.parametrize("bad", [True, "1", None, -1, float("nan"), float("inf")])
def test_width_must_be_explicit_and_nonnegative(bad: Any) -> None:
    with pytest.raises(ValueError):
        pair(1, 2, bad)


def test_reject_unmatched_designs_and_missing_evidence() -> None:
    one = {"A": fit(1)}
    for other in (
        {},
        {"A": fit(1, delivery_model="adaptive")},
        {"A": fit(1, parameters={})},
        {"A": fit(1, metrics={"speed": "1"})},
        {"A": fit(1, metrics={"miss": 4})},
        {"A": fit(1, peak_torque_nm=20, torque_feasible=False)},
    ):
        with pytest.raises(ValueError):
            rank_fits(one, other, {"speed": "max"}, {"A": {"speed": 0}})
    with pytest.raises(ValueError):
        rank_fits(one, one, {"speed": "max"}, {"A": {}})


def test_replay_sweep_to_report_without_simulation() -> None:
    def solve(point: dict[str, float], motion: bytes, strike: Strike) -> Response:
        return Response(metrics={"speed": point["scale"]}, peak_torque_nm=1, rom_deg=2)

    def sweep() -> dict[str, ShaftFitRecord]:
        engine = ReplaySweep(solve, torque_limit_nm=2, rom_limit_deg=3)
        rows = engine.run(
            [{"scale": 1}, {"scale": 2}], b"synthetic", Strike(toe_m=0, high_m=0)
        )
        return dict(zip(("A", "B"), rows, strict=True))

    rows = rank_fits(
        sweep(), sweep(), {"speed": "max"}, {"A": {"speed": 0}, "B": {"speed": 0}}
    )
    view = build_clubfitting_report_view(
        [r.as_response() for r in rows], primary_metric="speed"
    )
    assert [(r.record_id, r.rank) for r in view.rows] == [("B", 1), ("A", 2)]


def test_unknown_limits_are_never_promoted_to_feasible() -> None:
    rows = {"A": fit(1, torque_limit_nm=None, torque_feasible=None)}
    (row,) = rank_fits(rows, rows, {"speed": "min"}, {"A": {"speed": 0}})
    assert row.torque_rom_feasible is None
    with pytest.raises(ValueError, match="evidence"):
        row.as_response()


@given(
    st.lists(
        st.tuples(st.integers(-20, 20), st.integers(-20, 20)), min_size=1, max_size=12
    )
)
def test_first_front_matches_exact_dominance(points: list[tuple[int, int]]) -> None:
    rows = {str(i): fit(*point) for i, point in enumerate(points)}
    result = rank_fits(
        rows,
        rows,
        {"speed": "max", "miss": "min"},
        {k: {"speed": 0, "miss": 0} for k in rows},
    )
    expected = {
        str(i)
        for i, (x, y) in enumerate(points)
        if not any(u >= x and v <= y and (x, y) != (u, v) for u, v in points)
    }
    assert {r.record_id for r in result if r.rank == 1} == expected
