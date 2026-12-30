"""The offline swing portfolio (#17826), synthetic only."""

from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import pytest

from src.shared.python.reporting.swing_report import capture_cli, portfolio
from src.shared.python.reporting.swing_report.capture_cli import main
from src.shared.python.reporting.swing_report.capture_comparison import (
    compare_reports,
)
from src.shared.python.reporting.swing_report.capture_report import capture_report
from src.shared.python.reporting.swing_report.portfolio import (
    MAX_ENTRIES,
    _compact,
    build_portfolio,
    render_portfolio,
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
        (("reports", 0, "video"), {"media": syn.VIDEO, "impact_s": float("inf")}),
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


def test_video_padding_is_limited_even_for_complete_quartets() -> None:
    for payload in ("AA==", "AAA=", "AAAA"):
        video = {"media": syn.VIDEO.replace("AAAA", payload), "impact_s": 0}
        assert portfolio._video(video, "clip") == video
    with pytest.raises(ValueError, match="media"):
        portfolio._video({"media": syn.VIDEO + "====", "impact_s": 0}, "clip")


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


def _embedded(html: str) -> dict[str, Any]:
    found = re.search(r'<script type="application/json"[^>]*>(.*?)</script>', html)
    assert found is not None
    return json.loads(found[1])


def test_page_is_one_file_that_allows_only_its_own_script(doc: dict[str, Any]) -> None:
    doc["reports"][0]["video"] = {"media": syn.VIDEO, "impact_s": 1.1}
    html = render_portfolio(build_portfolio(doc))
    policy = re.search(
        r'http-equiv="Content-Security-Policy"\s+content="([^"]*)"', html
    )
    assert policy is not None
    assert "default-src 'none'" in policy[1]
    script = re.search(r'<script type="module">(.*?)</script>', html, re.DOTALL)
    assert script is not None
    digest = base64.b64encode(hashlib.sha256(script[1].encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in policy[1]
    assert not re.search(
        r"""(?:src|href)=["']|@import|url\(|https?://(?!www\.w3)""", html
    )
    assert "@@" not in html


def test_embedded_numbers_keep_seven_digits(doc: dict[str, Any]) -> None:
    page = build_portfolio(doc)
    embedded = _embedded(render_portfolio(page))
    name = "lead_flexion_impact"
    for key in ("value", "bounds"):
        assert embedded["reports"][0]["report"]["manifest"]["metrics"][name][
            key
        ] == pytest.approx(
            page["reports"][0]["report"]["manifest"]["metrics"][name][key], rel=1e-6
        )


def test_labels_cannot_become_markup(doc: dict[str, Any]) -> None:
    attack = "</script><img src=x onerror=alert(1)>&\u2028"
    doc["title"] = attack
    doc["reports"][0]["report"]["label"] = attack
    html = render_portfolio(build_portfolio(doc))
    assert "<img" not in html
    assert _embedded(html)["title"] == attack


def _write(path: Path, doc: Any) -> str:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def test_command_writes_a_page_for_one_swing_and_for_two(
    tmp_path: Path, swing: dict[str, Any], capsys
) -> None:
    before = _write(tmp_path / "a.json", swing)
    after = _write(tmp_path / "b.json", {**swing, "label": "After"})
    one, two = tmp_path / "one.html", tmp_path / "two.html"
    assert main([before, "--html", str(one)]) == 0
    assert _embedded(one.read_text("utf-8"))["comparisons"] == []
    argv = [before, "--compare", after, "--pairing", "shot_type", "--html", str(two)]
    assert main(argv) == 0
    page = _embedded(two.read_text("utf-8"))
    assert page["title"] == "After and Before"
    assert page["comparisons"][0]["result"]["pairing"] == "shot_type"
    assert main([before, "--html", str(one)]) == 2
    assert capsys.readouterr().err


def test_a_failed_write_leaves_no_file(
    tmp_path: Path, swing: dict[str, Any], monkeypatch, capsys
) -> None:
    source = _write(tmp_path / "a.json", swing)
    out = tmp_path / "index.html"
    # A lone surrogate cannot be written as UTF-8.
    monkeypatch.setattr(capture_cli, "render_portfolio", lambda page: "a\ud800")
    assert main([source, "--html", str(out)]) == 2
    assert "cannot create" in capsys.readouterr().err
    assert not out.exists()


UI_FIXTURE = (
    Path(__file__).parents[4]
    / "ui/src/components/analysis/swingReport/fixtures/portfolioPage.json"
)


def ui_page() -> dict[str, Any]:
    """The page behind the web renderer's tests: two swings that differ."""
    before = capture_report(syn.make_capture(shaft=syn.SHAFT), label="Before")
    after = capture_report(syn.bow_lead_wrist(syn.make_capture(), 6.0), label="After")
    average = syn.averaged_reference()
    return build_portfolio(
        syn.portfolio(syn.thinned(before), syn.thinned(after), average)
    )


def _assert_close(actual: Any, expected: Any) -> None:
    assert type(actual) is type(expected) or {type(actual), type(expected)} == {
        int,
        float,
    }
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key, value in expected.items():
            _assert_close(actual[key], value)
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for pair in zip(actual, expected, strict=True):
            _assert_close(*pair)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-3, abs=1e-3)
    else:
        assert actual == expected


def test_web_renderer_fixture_is_current() -> None:
    """Set ``UPDATE_UI_FIXTURE=1`` to rewrite the fixture."""
    if os.environ.get("UPDATE_UI_FIXTURE") == "1":
        text = json.dumps(_compact(ui_page()), separators=(",", ":"))
        UI_FIXTURE.write_text(text + "\n", encoding="utf-8")
    _assert_close(json.loads(UI_FIXTURE.read_text("utf-8")), ui_page())


def test_joined_script_is_valid_javascript(tmp_path: Path, doc: dict[str, Any]) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    html = render_portfolio(build_portfolio(doc))
    script = re.search(r'<script type="module">(.*?)</script>', html, re.DOTALL)
    assert script is not None
    path = tmp_path / "page.mjs"
    path.write_text(script[1], encoding="utf-8")
    subprocess.run([node, "--check", str(path)], check=True, timeout=30)
