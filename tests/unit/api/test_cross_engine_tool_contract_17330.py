"""The perturbation analysis tool contract (Issue #17330 / Epic #17252).

Every expectation comes from the request models of ``POST
/analysis/cross-engine``, so a changed bound or default must flow through.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

from pydantic import ValidationError  # noqa: E402

from src.api.routes import cross_engine as route  # noqa: E402
from src.api.routes.cross_engine_tool_contract import (  # noqa: E402
    perturbation_contract,
    study_request,
)
from src.config.launcher_manifest_loader import LauncherManifest  # noqa: E402
from src.shared.python.tool_contract import validate_against_manifest  # noqa: E402

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONTRACT = perturbation_contract()
_SCHEMA: dict[str, Any] = _CONTRACT.input_schema
_PROPERTIES: dict[str, Any] = _SCHEMA["properties"]
_CONFIG = route.CrossEnginePerturbationConfig.model_json_schema()["properties"]
_TOP = route.CrossEngineStudyRequest.model_json_schema()["properties"]
_DEFAULTS = {name: prop["default"] for name, prop in _PROPERTIES.items()}
_CHANGED: dict[str, Any] = {
    "engines": ["drake", "mujoco"],
    "allow_stub_substitution": False,
    "t_end": 2.5,
    "dt": 0.02,
    "noise_amplitude": 0.3,
    "n_trials": 7,
    "seed": 9,
}


def _keys(node: Any) -> set[str]:
    """Return every mapping key at any depth of ``node``."""
    if isinstance(node, dict):
        return set(node).union(*map(_keys, node.values()))
    return set().union(*map(_keys, node)) if isinstance(node, list) else set()


def _model_accepts(inputs: dict[str, Any]) -> bool:
    try:
        route.CrossEngineStudyRequest.model_validate(study_request(inputs))
    except ValidationError:
        return False
    return True


def test_contract_describes_the_launcher_tile() -> None:
    tile = LauncherManifest.load().get_tile("perturbation_analysis")
    assert tile is not None
    assert (_CONTRACT.tool_id, _CONTRACT.title) == (tile.id, tile.name)
    validate_against_manifest(_CONTRACT)


def test_contract_matches_the_published_schema() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    path = _REPO_ROOT / "schemas" / "tool-contract-v1.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    document = _CONTRACT.model_dump(mode="json")
    jsonschema.Draft202012Validator(schema).validate(document)
    jsonschema.Draft202012Validator.check_schema(_SCHEMA)


def test_inputs_are_the_flattened_request_fields() -> None:
    assert set(_PROPERTIES) == (set(_TOP) - {"config"}) | set(_CONFIG)
    assert not _keys(_SCHEMA) & {"$ref", "$defs"}


@pytest.mark.parametrize("name", _CONFIG)
def test_config_field_is_carried_from_the_model_unchanged(name: str) -> None:
    assert _PROPERTIES[name] == _CONFIG[name]


def test_top_level_fields_add_only_the_engine_choices_and_default() -> None:
    toggle = "allow_stub_substitution"
    assert _PROPERTIES[toggle] == _TOP[toggle]
    engines = _PROPERTIES["engines"]
    assert engines["items"]["enum"] == list(route.ENGINE_NAMES)
    assert engines["default"] == route.CrossEngineStudyRequest().engines
    kept = {k: v for k, v in engines.items() if k not in ("items", "default")}
    assert kept == {k: v for k, v in _TOP["engines"].items() if k != "items"}


def test_a_changed_model_bound_reaches_the_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = route.CrossEnginePerturbationConfig
    schema = model.model_json_schema()
    schema["properties"]["n_trials"]["maximum"] = 321
    request = route.CrossEngineStudyRequest.model_json_schema()
    request["$defs"][model.__name__] = schema
    monkeypatch.setattr(model, "model_json_schema", lambda: schema)
    monkeypatch.setattr(
        route.CrossEngineStudyRequest, "model_json_schema", lambda: request
    )
    properties: Any = perturbation_contract().input_schema["properties"]
    assert properties["n_trials"]["maximum"] == 321


def test_every_input_has_a_fitting_hint() -> None:
    hints = _CONTRACT.ui_hints
    assert set(hints.fields) == set(_PROPERTIES)
    assert len(hints.groups) == 2
    by_type = {"array": "select", "boolean": "toggle"}
    for name, hint in hints.fields.items():
        prop = _PROPERTIES[name]
        assert hint.control == by_type.get(prop["type"], "number"), name
        assert hint.unit == ("s" if name in ("t_end", "dt") else None), name
        assert hint.group is not None, name
        assert hint.help == prop["description"], name


def test_defaults_give_the_default_request() -> None:
    request = route.CrossEngineStudyRequest.model_validate(study_request(_DEFAULTS))
    assert request == route.CrossEngineStudyRequest()


def test_every_changed_input_lands_in_its_place() -> None:
    assert set(_CHANGED) == set(_PROPERTIES)
    assert all(_CHANGED[name] != _DEFAULTS[name] for name in _CHANGED)
    body = study_request(_CHANGED)
    request = route.CrossEngineStudyRequest.model_validate(body)
    assert request.model_dump() == body
    assert body == {
        "engines": _CHANGED["engines"],
        "allow_stub_substitution": False,
        "config": {name: _CHANGED[name] for name in _CONFIG},
    }


@pytest.mark.parametrize("name", _PROPERTIES)
def test_missing_input_is_refused_and_named(name: str) -> None:
    inputs = {key: value for key, value in _DEFAULTS.items() if key != name}
    with pytest.raises(ValueError, match=rf"missing.*'{name}'"):
        study_request(inputs)


@pytest.mark.parametrize("name", ["ghost", "config"])
def test_unknown_input_is_refused_and_named(name: str) -> None:
    with pytest.raises(ValueError, match=rf"unknown.*'{name}'"):
        study_request(_DEFAULTS | {name: 1})


@pytest.mark.parametrize(
    ("name", "value", "accepted"),
    [
        ("n_trials", 0, False),
        ("n_trials", 1, True),
        ("n_trials", 200, True),
        ("n_trials", 201, False),
        ("dt", 0, False),
        ("t_end", 0, False),
        ("noise_amplitude", -0.1, False),
        ("noise_amplitude", 0, True),
        ("engines", [], False),
        ("engines", ["ghost"], False),
        ("engines", list(route.ENGINE_NAMES), True),
    ],
)
def test_schema_and_model_agree(name: str, value: Any, accepted: bool) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    inputs = _DEFAULTS | {name: value}
    validator = jsonschema.Draft202012Validator(_SCHEMA)
    assert validator.is_valid(inputs) is accepted
    assert _model_accepts(inputs) is accepted


def test_the_study_is_a_json_download() -> None:
    (result,) = _CONTRACT.results
    assert (result.media_type, result.viewer) == ("application/json", "download")


def test_contract_loads_no_gui_or_engine_package() -> None:
    code = (
        "import sys; from src.api.routes import cross_engine_tool_contract as c; "
        "c.perturbation_contract(); "
        "print([m for m in ('PyQt6', 'mujoco', 'matplotlib') if m in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "[]"
