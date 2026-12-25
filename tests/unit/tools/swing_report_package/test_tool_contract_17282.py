"""The swing report package's tool contract (Issue #17282 / Epic #17252).

The contract describes the launcher tile, so its inputs must stay those of
``ReportChoice``, the request the tile's window builds.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from pydantic import TypeAdapter

from src.shared.python.tool_contract import ToolContractRegistry, ordered_fields
from src.tools.swing_report_package import gui_model
from src.tools.swing_report_package.catalog import load_catalog
from src.tools.swing_report_package.runner import load_runner_settings
from src.tools.swing_report_package.tool_contract import swing_report_contract

pytestmark = pytest.mark.unit

_CONTRACT = swing_report_contract()
_SCHEMA: dict[str, Any] = _CONTRACT.input_schema
_PROPERTIES: dict[str, Any] = _SCHEMA["properties"]


def test_contract_describes_the_launcher_tile() -> None:
    assert ToolContractRegistry([_CONTRACT]).get(_CONTRACT.tool_id) is _CONTRACT
    assert _CONTRACT.tool_id == "swing_report_package"
    assert _CONTRACT.title == gui_model.load_gui_settings()["window"]["title"]


def test_input_schema_does_not_drift_from_the_request_model() -> None:
    derived = TypeAdapter(gui_model.ReportChoice).json_schema()
    fields = [field.name for field in dataclasses.fields(gui_model.ReportChoice)]
    assert list(_PROPERTIES) == fields
    assert _SCHEMA["required"] == derived["required"] == fields
    for name, source in derived["properties"].items():
        assert _PROPERTIES[name]["type"] == source["type"], name


def test_choices_and_defaults_are_the_ones_the_window_offers() -> None:
    catalog = load_catalog()
    package = _PROPERTIES["package"]
    assert package["enum"] == list(gui_model.package_names(catalog))
    assert package["default"] == gui_model.load_gui_settings()["defaults"]["package"]
    assert _PROPERTIES["checked"]["items"]["enum"] == list(catalog.items)
    defaults = load_runner_settings()["cli_defaults"]
    assert {k: _PROPERTIES[k]["default"] for k in defaults} == defaults


def test_every_input_has_a_hint_and_is_reachable() -> None:
    assert set(_CONTRACT.ui_hints.fields) == set(_PROPERTIES)
    assert sorted(ordered_fields(_CONTRACT)) == sorted(_PROPERTIES)
    assert ordered_fields(_CONTRACT)[0] == "bundle"


@pytest.mark.parametrize("package", _PROPERTIES["package"]["enum"])
def test_input_accepted_by_the_schema_plans_a_package(package: str) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(_SCHEMA)
    values = {"bundle": "swing.npz", "out": "package", "package": package}
    values |= {"checked": ["case_total"], "swing": "swing", "club": "Driver"}
    assert validator.is_valid(values)
    assert not validator.is_valid(values | {"package": "ghost"})
    assert not validator.is_valid(values | {"checked": ["ghost"]})
    choice = TypeAdapter(gui_model.ReportChoice).validate_python(values)
    jobs = gui_model.plan_preview(load_catalog(), choice)["jobs"]
    assert {job["item"] for job in jobs} == {"case_total"}


def test_results_are_the_files_a_run_writes() -> None:
    served = {(r.kind, r.media_type, r.viewer) for r in _CONTRACT.results}
    assert served == {
        ("manifest", "application/json", "download"),
        ("videos", "video/mp4", "download"),
        ("phase_sheets", "image/png", "download"),
    }
