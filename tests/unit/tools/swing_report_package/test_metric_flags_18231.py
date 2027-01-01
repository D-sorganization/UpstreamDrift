"""Reference-range and implausible-value flags on made-up metrics (#18231)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tools.swing_report_package.metric_flags import (
    MetricValue,
    Status,
    carry_ceiling_m,
    check_metrics,
    load_reference,
    write_flags,
)

pytestmark = pytest.mark.unit


def _check(club: str, *metrics: MetricValue) -> dict:
    return {f.metric: f for f in check_metrics(metrics, club)}


def test_a_value_far_from_a_small_sample_is_outside_reference() -> None:
    found = _check("5-iron", MetricValue("x_factor_peak", 70.0, "deg"))["x_factor_peak"]
    assert found.status is Status.OUTSIDE
    assert (found.sample, found.confidence) == ("10 golfers", "low")
    assert "Meister" in found.source


def test_the_range_allows_for_the_sample_size() -> None:
    """Mean 56, SD 4, n 10: the 95% interval for a new golfer is 46.5 to 65.5."""
    found = _check("5-iron", MetricValue("x_factor_peak", 65.0, "deg"))["x_factor_peak"]
    assert found.status is Status.WITHIN
    assert (found.low, found.high) == pytest.approx((46.51, 65.49), abs=0.01)


def test_an_average_without_spread_never_flags() -> None:
    found = _check("driver", MetricValue("launch_angle", 25.0, "deg"))["launch_angle"]
    assert found.status is Status.AVERAGE_ONLY
    assert found.low is None and "no spread" in found.detail


def test_a_range_for_another_club_is_not_borrowed() -> None:
    found = _check("driver", MetricValue("x_factor_peak", 90.0, "deg"))["x_factor_peak"]
    assert found.status is Status.NO_REFERENCE
    assert "No population data" in found.detail


def test_carry_too_long_for_the_clubhead_speed_is_implausible() -> None:
    speed = MetricValue("clubhead_speed", 40.0, "m/s")
    carry = MetricValue("carry", 230.0, "m", assumption="centre strike")
    found = _check("driver", speed, carry)["carry"]
    assert found.status is Status.IMPLAUSIBLE
    assert "clubhead speed" in found.detail and "centre strike" in found.detail
    shorter = MetricValue("carry", 190.0, "m")
    assert _check("driver", speed, shorter)["carry"].status is Status.AVERAGE_ONLY


def test_published_tour_averages_pass_every_physical_limit() -> None:
    for club in ("driver", "5-iron", "7-iron", "pitching wedge"):
        rows = [r for r in load_reference() if r.club == club and r.metric != "carry"]
        rows += [r for r in load_reference() if r.club == club and r.metric == "carry"]
        found = _check(club, *(MetricValue(r.metric, r.mean, r.units) for r in rows))
        assert Status.IMPLAUSIBLE not in {f.status for f in found.values()}, club


@pytest.mark.parametrize(
    "metrics",
    [
        [MetricValue("smash_factor", 1.7, "1")],
        [MetricValue("clubhead_speed", 112.0, "m/s")],  # mph read as m/s
        [MetricValue("carry", -5.0, "m")],
        [MetricValue("carry", 200.0, "m"), MetricValue("total", 180.0, "m")],
        [
            MetricValue("clubhead_speed", 40.0, "m/s"),
            MetricValue("ball_speed", 70.0, "m/s"),
        ],
    ],
)
def test_physically_impossible_values_are_implausible(metrics) -> None:
    found = check_metrics(metrics, "driver")
    assert found[-1].status is Status.IMPLAUSIBLE


def test_wrong_units_and_repeated_metrics_are_refused() -> None:
    with pytest.raises(ValueError, match="m/s"):
        check_metrics([MetricValue("clubhead_speed", 100.0, "mph")], "driver")
    with pytest.raises(ValueError, match="twice"):
        check_metrics([MetricValue("carry", 1.0, "m")] * 2, "driver")
    with pytest.raises(ValueError, match="finite"):
        check_metrics([MetricValue("carry", float("nan"), "m")], "driver")


def test_every_reference_row_names_source_sample_and_confidence() -> None:
    for row in load_reference():
        source = row.source
        assert source.citation and source.url.startswith("https://") and source.opened
        assert source.sample and source.confidence in ("low", "medium", "high")
        assert row.sd is None or source.golfers


def test_carry_ceiling_rises_with_ball_speed_and_covers_the_tour_average() -> None:
    speeds = [10.0, 30.0, 50.0, 76.4, 90.0, 100.0]
    ceilings = [carry_ceiling_m(v) for v in speeds]
    assert ceilings == sorted(ceilings)
    assert 258.0 < carry_ceiling_m(76.4) < 310.0


def test_the_flag_file_says_what_was_not_checked(tmp_path: Path) -> None:
    findings = check_metrics([MetricValue("hand_speed", 9.0, "m/s")], "driver")
    path = write_flags(findings, tmp_path / "flags.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["counts"] == {"no_reference": 1}
    assert document["flags"][0]["metric"] == "hand_speed"
    assert "not a medical or coaching judgement" in document["note"]


@pytest.mark.parametrize("club_speed", [0.0, -0.0])
def test_a_ball_speed_without_clubhead_speed_is_implausible(club_speed) -> None:
    club = MetricValue("clubhead_speed", club_speed, "m/s")
    ball = MetricValue("ball_speed", 80.0, "m/s")
    found = _check("driver", club, ball)["ball_speed"]
    assert found.status is Status.IMPLAUSIBLE
    assert "clubhead speed" in found.detail


_ROW = "x_factor_peak,5-iron,deg,56,4,meister2011,"


def _reference_copy(folder: Path, rows: list[str], **source: object) -> Path:
    """Synthetic reference files: one header, ``rows`` and one edited source."""
    header = "metric,club,units,mean,sd,source,definition"
    (folder / "reference_ranges.csv").write_text(
        "\n".join([header, *rows]), encoding="utf-8"
    )
    entry = {
        "citation": "Made-up study",
        "url": "https://example.invalid",
        "opened": "2026-01-01",
        "sample": "10 golfers",
        "golfers": 10,
        "population": "Synthetic",
        "confidence": "low",
    } | source
    text = json.dumps({"sources": {"meister2011": entry}})
    (folder / "reference_sources.json").write_text(text, encoding="utf-8")
    return folder


def test_a_complete_synthetic_reference_loads(tmp_path: Path) -> None:
    rows = load_reference(_reference_copy(tmp_path, [_ROW + "made up"]))
    assert rows[0].interval() is not None


@pytest.mark.parametrize(
    "source",
    [
        {"citation": " "},
        {"sample": ""},
        {"golfers": None},
        {"golfers": 1},
        {"golfers": True},
        {"golfers": 10.5},
    ],
)
def test_a_spread_without_source_or_sample_size_is_refused(
    tmp_path: Path, source: dict
) -> None:
    folder = _reference_copy(tmp_path, [_ROW + "made up"], **source)
    with pytest.raises(ValueError, match="citation|sample|golfers"):
        load_reference(folder)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([_ROW.replace("meister2011", "")], "source"),
        ([_ROW.replace(",4,", ",nan,")], "sd"),
        ([_ROW.replace(",4,", ",-4,")], "sd"),
        ([_ROW.replace(",56,", ",inf,")], "mean"),
        ([_ROW, _ROW], "twice"),
        ([_ROW, _ROW.replace("5-iron,deg", "driver,rad")], "units"),
    ],
)
def test_a_bad_reference_row_is_refused(
    tmp_path: Path, rows: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_reference(_reference_copy(tmp_path, rows))
