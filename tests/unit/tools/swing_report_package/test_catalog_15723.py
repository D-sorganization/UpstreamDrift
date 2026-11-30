"""Swing report package catalog and planner (#15723, SRP-4).

A package is a default selection of catalog items (videos, grids, phase
sheets, charts) that the user can extend, trim and override item by item,
view by view and speed by speed. The planner turns a request into ordered
jobs, pulling in what a composite needs, and never renders anything itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tools.code_quality_check import check_file
from src.tools.swing_report_package import catalog as catalog_module
from src.tools.swing_report_package.catalog import (
    CATALOG_PATH,
    KINDS,
    PackageRequest,
    load_catalog,
    package_request,
    plan_package,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _ids(jobs) -> list[str]:
    return [j.item for j in jobs]


def test_the_default_package_plans_its_items_with_composites_last() -> None:
    catalog = load_catalog()
    jobs = plan_package(catalog, PackageRequest())
    items = set(_ids(jobs))
    assert set(catalog.default_package) <= items
    order = _ids(jobs)
    for job in jobs:
        for need in job.needs:
            assert any(
                order.index(j.item) < order.index(job.item)
                for j in jobs
                if j.key == need
            )
    # one video job per item, view and speed
    videos = [j for j in jobs if j.kind == "video"]
    assert len({j.key for j in videos}) == len(videos)


def test_a_composite_pulls_in_the_renders_it_needs() -> None:
    catalog = load_catalog()
    jobs = plan_package(catalog, PackageRequest(include=("case_grid",), default=False))
    assert {"case_ztcf", "case_zvcf", "case_total", "case_grid"} == set(_ids(jobs))


def test_views_speeds_and_overrides_are_the_users() -> None:
    catalog = load_catalog()
    request = PackageRequest(
        include=("midhands_total",),
        default=False,
        views=("down_the_line",),
        speeds=(0.5,),
        render_overrides={"size": "3840x2160"},
        item_overrides={"midhands_total": {"ztcf_arrow_gain": 6}},
    )
    (job,) = plan_package(catalog, request)
    assert job.view == "down_the_line" and job.speed == 0.5
    assert job.args["size"] == "3840x2160"
    assert job.args["ztcf_arrow_gain"] == 6
    assert job.args["ztcf_zvcf_hands"] == "midhands"
    argv = job.exporter_argv()
    assert argv[argv.index("--views") + 1] == "down_the_line"
    assert argv[argv.index("--speeds") + 1] == "0.5"
    assert "--ztcf-zvcf-hand-force" in argv  # a true flag is passed bare


def test_exclude_removes_and_unknown_items_are_refused() -> None:
    catalog = load_catalog()
    jobs = plan_package(catalog, PackageRequest(exclude=("tip_to_tail",)))
    assert "tip_to_tail" not in _ids(jobs)
    with pytest.raises(ValueError, match="unknown"):
        plan_package(catalog, PackageRequest(include=("teleport",)))
    with pytest.raises(ValueError, match="override"):
        plan_package(catalog, PackageRequest(item_overrides={"nope": {}}))


def test_a_request_file_round_trips(tmp_path) -> None:
    path = tmp_path / "my_package.json"
    path.write_text(
        json.dumps({"include": ["case_grid"], "default": False, "views": ["face_on"]}),
        encoding="utf-8",
    )
    request = PackageRequest.from_file(path)
    assert request.include == ("case_grid",) and not request.default
    with pytest.raises(ValueError, match="key"):
        path.write_text(json.dumps({"inclde": []}), encoding="utf-8")
        PackageRequest.from_file(path)


def test_the_catalog_is_checked(tmp_path) -> None:
    doc = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    doc["items"]["case_grid"]["needs"] = ["ghost"]
    bad = tmp_path / "c.json"
    bad.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="ghost"):
        load_catalog(bad)


def test_the_catalog_holds_chart_and_summary_deliverables() -> None:
    """Every deliverable kind of the issue is catalogued: case videos,
    grids and phase sheets, plus the chart set and the summary."""
    assert {"video", "grid", "phase_sheet", "chart_set", "summary"} == set(KINDS)
    catalog = load_catalog()
    charts = catalog.items["report_charts"]
    summary = catalog.items["swing_summary"]
    assert charts["kind"] == "chart_set" and charts["title"]
    assert summary["kind"] == "summary" and summary["title"]
    # no executor yet, so they are opt-in: in no shipped starting set
    sets = {"default": catalog.default_package, **catalog.packages}
    for name in ("report_charts", "swing_summary"):
        assert not any(name in members for members in sets.values())


def test_chart_and_summary_items_plan_as_jobs() -> None:
    catalog = load_catalog()
    jobs = plan_package(
        catalog,
        PackageRequest(include=("report_charts", "swing_summary"), default=False),
    )
    assert [(j.item, j.kind, j.view) for j in jobs] == [
        ("report_charts", "chart_set", "face_on"),
        ("report_charts", "chart_set", "down_the_line"),
        ("swing_summary", "summary", "face_on"),
        ("swing_summary", "summary", "down_the_line"),
    ]


def test_unknown_selection_names_list_the_valid_choices() -> None:
    catalog = load_catalog()
    with pytest.raises(ValueError, match=r"valid items: .*case_ztcf"):
        plan_package(catalog, PackageRequest(include=("case_ztcf", "case_ztcf_")))
    with pytest.raises(ValueError, match=r"valid items: .*phase_sheet"):
        plan_package(catalog, PackageRequest(item_overrides={"phase_shee": {}}))
    with pytest.raises(ValueError, match="midhands"):
        package_request(catalog, "defualt")


def test_unknown_override_options_fail_with_the_valid_choices() -> None:
    catalog = load_catalog()
    with pytest.raises(ValueError, match=r"sizee.*valid exporter options: .*size"):
        plan_package(catalog, PackageRequest(render_overrides={"sizee": "64x48"}))
    with pytest.raises(ValueError, match="arrow_styles"):
        plan_package(
            catalog,
            PackageRequest(item_overrides={"case_ztcf": {"arrow_styles": "slim"}}),
        )


def test_runner_owned_options_may_not_be_overridden() -> None:
    catalog = load_catalog()
    for name in ("bundle", "out", "swing", "club", "views", "speeds", "impact_time"):
        with pytest.raises(ValueError, match=f"reserved.*{name}"):
            plan_package(catalog, PackageRequest(render_overrides={name: "x"}))


def test_bad_views_and_speeds_are_refused() -> None:
    catalog = load_catalog()
    with pytest.raises(ValueError, match=r"unknown views.*face_on"):
        plan_package(catalog, PackageRequest(views=("back_on",)))
    with pytest.raises(ValueError, match="speed"):
        plan_package(catalog, PackageRequest(speeds=(0,)))
    with pytest.raises(ValueError, match="speed"):
        plan_package(catalog, PackageRequest(speeds=("fast",)))


def test_a_request_file_checks_its_value_types(tmp_path) -> None:
    path = tmp_path / "types.json"
    for doc, word in (
        ({"include": "case_grid"}, "include"),
        ({"views": "face_on"}, "views"),
        ({"speeds": [0.25, "fast"]}, "speeds"),
        ({"render_overrides": []}, "render_overrides"),
    ):
        path.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError, match=word):
            PackageRequest.from_file(path)


def test_the_catalog_module_clears_the_ci_quality_gate() -> None:
    """The CI code-quality job scans every line of a changed file, not just the
    added ones, so the module must pay its own debt in full."""
    assert check_file(Path(catalog_module.__file__)) == []
