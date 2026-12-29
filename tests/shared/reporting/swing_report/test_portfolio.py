"""The offline swing portfolio (#17826), synthetic only."""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

import pytest

from src.shared.python.reporting.swing_report import portfolio
from src.shared.python.reporting.swing_report.capture_comparison import (
    compare_reports,
)
from src.shared.python.reporting.swing_report.capture_report import capture_report
from src.shared.python.reporting.swing_report.portfolio import (
    MAX_ENTRIES,
    build_portfolio,
)
from tests.shared.reporting.swing_report import _synthetic_swing as syn

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_MP4 = "data:video/mp4;base64,"
_NORMAL = ("reports", 0, "report", "manifest", "conventions", "plane", "normal")


@pytest.fixture(scope="module")
def swing() -> dict[str, Any]:
    return capture_report(syn.make_capture(shaft=syn.SHAFT), label="Before")


@pytest.fixture
def doc(swing: dict[str, Any]) -> dict[str, Any]:
    other = {**swing, "label": "After"}
    return deepcopy(syn.portfolio(swing, other, syn.averaged_reference()))


def test_page_reuses_the_report_and_comparison_service(doc: dict[str, Any]) -> None:
    page = build_portfolio(doc)
    json.dumps(page, allow_nan=False)
    before, after, average = (entry["report"] for entry in page["reports"])
    assert before == doc["reports"][0]["report"]
    assert page["comparisons"][0]["result"] == compare_reports(before, after)
    against_average = page["comparisons"][1]["result"]
    assert against_average == compare_reports(before, average)
    assert against_average["curves"] is None


def test_plane_inclination_comes_from_the_manifest_normal(doc: dict[str, Any]) -> None:
    entries = build_portfolio(doc)["reports"]
    # The synthetic plane normal is tilted 40 degrees from horizontal.
    assert entries[0]["plane_inclination_deg"] == pytest.approx(40.0, abs=0.1)
    assert entries[2]["plane_inclination_deg"] is None


def _set(doc: dict[str, Any], path: tuple[Any, ...], value: Any) -> None:
    for key in path[:-1]:
        doc = doc[key]
    doc[path[-1]] = value


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("title",), " "),
        (("extra",), 1),
        (("schema_version",), "2.0.0"),
        (("reports",), []),
        (("reports", 0, "id"), "swing-2"),
        (("reports", 0, "id"), "a b"),
        (("reports", 0, "id"), 3),
        (("comparisons", 0, "pairing"), []),
        (("reports", 0, "report"), "before.json"),
        (("reports", 0, "video"), {"media": "file:///swing.mp4", "impact_s": 1.0}),
        (("reports", 0, "video"), {"media": "https://a.test/b.mp4", "impact_s": 1.0}),
        (("reports", 0, "video"), {"media": _MP4 + "AAA", "impact_s": 1.0}),
        (("reports", 0, "video"), {"media": _MP4 + "A==", "impact_s": 1.0}),
        (("reports", 0, "video"), {"media": syn.VIDEO, "impact_s": -1.0}),
        (("reports", 0, "video"), {"media": syn.VIDEO, "impact_s": True}),
        (("reports", 0, "video"), {"media": syn.VIDEO, "impact_s": float("nan")}),
        (_NORMAL, [0.0, 0.0, 0.0]),
        (_NORMAL, [1e200, 1e200, 0.0]),
        (_NORMAL, [1e-200, 0.0, 0.0]),
        (("reports", 2, "video"), {"media": syn.VIDEO, "impact_s": 1.0}),
        (("comparisons", 0, "baseline"), "swing-9"),
        (("comparisons", 0, "comparison"), "swing-1"),
        (("comparisons", 0, "pairing"), "tour"),
        (("comparisons",), {}),
    ],
)
def test_malformed_portfolios_are_refused(
    doc: dict[str, Any], path: tuple[Any, ...], value: Any
) -> None:
    _set(doc, path, value)
    with pytest.raises(ValueError):
        build_portfolio(doc)


def test_a_pair_is_compared_once(doc: dict[str, Any]) -> None:
    pair = doc["comparisons"][0]
    doc["comparisons"].append({**pair, "pairing": "shot_type"})
    with pytest.raises(ValueError, match="comparisons/2 repeats"):
        build_portfolio(doc)
    swapped = {"baseline": pair["comparison"], "comparison": pair["baseline"]}
    doc["comparisons"][2] = {**swapped, "pairing": None}
    with pytest.raises(ValueError, match="comparisons/2 repeats"):
        build_portfolio(doc)


@pytest.mark.parametrize("name", ["reports", "comparisons"])
def test_a_portfolio_has_a_size_limit(doc: dict[str, Any], name: str) -> None:
    doc[name] = doc[name][:1] * (MAX_ENTRIES + 1)
    with pytest.raises(ValueError, match=f"{name} takes at most {MAX_ENTRIES}"):
        build_portfolio(doc)


def test_videos_share_a_size_limit(doc: dict[str, Any], monkeypatch) -> None:
    video = {"media": syn.VIDEO, "impact_s": 1.0}
    doc["reports"][0]["video"] = doc["reports"][1]["video"] = video
    monkeypatch.setattr(portfolio, "MAX_VIDEO_CHARACTERS", 2 * len(syn.VIDEO))
    build_portfolio(doc)
    monkeypatch.setattr(portfolio, "MAX_VIDEO_CHARACTERS", 2 * len(syn.VIDEO) - 1)
    with pytest.raises(ValueError, match="videos are too large"):
        build_portfolio(doc)


def test_a_portfolio_needs_a_swing() -> None:
    doc = syn.portfolio(syn.averaged_reference())
    with pytest.raises(ValueError, match="swing"):
        build_portfolio(doc)


@pytest.mark.parametrize("scale", [1e-200, 1e200, -1e308])
def test_inclination_is_scale_independent(swing: dict[str, Any], scale: float) -> None:
    reading = portfolio.read_report(deepcopy(swing))
    reading.document["manifest"]["conventions"]["plane"]["normal"] = [scale] * 3
    assert portfolio._inclination_deg(reading) == pytest.approx(54.735610317245346)


@pytest.mark.parametrize(
    "normal",
    [
        [0, 0, 0],
        [True, 0, 1],
        [1, 2],
        [1] * 4,
        [1, 0, float("nan")],
        [1, 0, float("inf")],
        "xyz",
    ],
)
def test_inclination_requires_a_normal(swing: dict[str, Any], normal: Any) -> None:
    reading = portfolio.read_report(deepcopy(swing))
    reading.document["manifest"]["conventions"]["plane"]["normal"] = normal
    with pytest.raises(ValueError, match="normal"):
        portfolio._inclination_deg(reading)


@pytest.mark.parametrize("payload", ["A", "AAA", "A===", "AAAA=", "AA=A", "A" * 12])
def test_video_bounds_and_padding(
    payload: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        portfolio, "MAX_VIDEO_MEDIA_CHARS", len(syn.VIDEO), raising=False
    )
    video = {"media": syn.VIDEO, "impact_s": 0}
    assert portfolio._video(video, "clip") == video
    video["media"] = syn.VIDEO.replace("AAAA", payload)
    with pytest.raises(ValueError, match="media"):
        portfolio._video(video, "clip")


def test_title_precedes_report_validation(doc: dict[str, Any]) -> None:
    doc.update(title="x" * 257, reports=[None])
    with pytest.raises(ValueError, match="title"):
        build_portfolio(doc)


def test_labels_are_isolated(doc: dict[str, Any]) -> None:
    labels = build_portfolio(doc)["wrist_labels"]
    labels["flexion"]["isb"] = "changed"
    assert build_portfolio(doc)["wrist_labels"]["flexion"]["isb"] != "changed"


@pytest.mark.parametrize("cycle", [False, True])
def test_container_guard(doc: dict[str, Any], cycle: bool) -> None:
    nested: list[Any] = []
    doc["reports"][0]["report"]["manifest"]["metrics"] = nested
    if cycle:
        nested.append(doc)
    else:
        for _ in range(33):
            nested.append([])
            nested = nested[0]
    with pytest.raises(ValueError, match="depth|cycle"):
        build_portfolio(doc)


@pytest.mark.parametrize("error", [IndexError, TypeError, KeyError, RecursionError])
def test_structural_errors_are_invalid_input(
    doc: dict[str, Any], monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    def broken(_: Any) -> None:
        raise error("internal detail")

    monkeypatch.setattr(portfolio, "read_report", broken)
    with pytest.raises(ValueError, match="portfolio"):
        build_portfolio(doc)


def test_long_id_without_comparisons(doc: dict[str, Any]) -> None:
    doc["reports"][0]["id"] = "a" * 65
    doc["comparisons"] = []
    with pytest.raises(ValueError, match="id"):
        build_portfolio(doc)


def test_reject_too_many_reports_before_traversal(doc: dict[str, Any]) -> None:
    reports: list[Any] = [None] * (MAX_ENTRIES + 1)
    doc["reports"] = reports
    reports[0] = doc
    with pytest.raises(ValueError, match="reports takes at most"):
        build_portfolio(doc)
