"""The tool contract of the perturbation analysis tile (Issue #17330); no Qt.

The inputs are the fields of ``CrossEngineStudyRequest``, the body of ``POST
/analysis/cross-engine``, with its nested ``config`` flattened: a tool page has
one flat form. ``study_request`` nests them again. This module has no
``router``, so route discovery skips it.

JSON Schema cannot state that ``dt`` is below ``t_end``; the route refuses that.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.api.routes.cross_engine import (
    CrossEnginePerturbationConfig,
    CrossEngineStudyRequest,
    run_study,
)
from src.config.launcher_manifest_loader import LauncherManifest
from src.shared.python.analysis.cross_engine import ENGINE_NAMES
from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints

TOOL_ID = "perturbation_analysis"

_CONFIG = "config"
_GROUPS = ("engines", "study")
# (input, control, group, unit), in page order; help is the model's description.
_FIELDS = (
    ("engines", "select", "engines", None),
    ("allow_stub_substitution", "toggle", "engines", None),
    ("t_end", "number", "study", "s"),
    ("dt", "number", "study", "s"),
    ("noise_amplitude", "number", "study", None),
    ("n_trials", "number", "study", None),
    ("seed", "number", "study", None),
)


def _input_schema() -> dict[str, Any]:
    """Return the request schema with the fields of ``config`` at the top level."""
    properties = CrossEngineStudyRequest.model_json_schema()["properties"]
    del properties[_CONFIG]
    properties |= CrossEnginePerturbationConfig.model_json_schema()["properties"]
    engines = properties["engines"]
    engines["items"]["enum"] = list(ENGINE_NAMES)
    # Pydantic leaves a ``default_factory`` value out of the schema.
    engines["default"] = CrossEngineStudyRequest().engines
    return {"type": "object", "properties": properties}


def _ui_hints(properties: Mapping[str, Any]) -> UiHints:
    """Return the hints of ``_FIELDS``, with help from ``properties``."""
    fields = {
        name: {
            "control": control,
            "group": group,
            "unit": unit,
            "order": order,
            "help": properties[name]["description"],
        }
        for order, (name, control, group, unit) in enumerate(_FIELDS)
    }
    groups = [{"id": group, "title": group.title()} for group in _GROUPS]
    return UiHints.model_validate({"groups": groups, "fields": fields})


def _tile_name() -> str:
    """Return the tile's name in the launcher manifest."""
    manifest = LauncherManifest.load(include_provider_tiles=False)
    return {tile.id: tile.name for tile in manifest.tiles}[TOOL_ID]


def perturbation_contract() -> ToolContract:
    """Return the contract of the ``perturbation_analysis`` launcher tile."""
    schema = _input_schema()
    # ``report_preview`` refuses all but its own document format, which the
    # study is not, so the study is a download.
    study = ResultHint(
        kind="study",
        media_type="application/json",
        viewer="download",
        title="Cross-Engine Study",
    )
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=_tile_name(),
        input_schema=schema,
        ui_hints=_ui_hints(schema["properties"]),
        results=(study,),
    )


def study_request(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Return the ``POST /analysis/cross-engine`` body for flat ``inputs``.

    Values are not checked here; the route's model does that.

    Raises:
        ValueError: an input of the contract is missing, or one is unknown.
    """
    nested = set(CrossEnginePerturbationConfig.model_fields)
    top = set(CrossEngineStudyRequest.model_fields) - {_CONFIG}
    if missing := sorted((nested | top) - set(inputs)):
        raise ValueError(f"missing study inputs {missing}")
    if unknown := sorted(set(inputs) - nested - top):
        raise ValueError(f"unknown study inputs {unknown}")
    body = {name: value for name, value in inputs.items() if name in top}
    config = {name: value for name, value in inputs.items() if name in nested}
    return {**body, _CONFIG: config}


def run_perturbation_study(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Run the study of validated flat ``inputs``: the runner of this tool."""
    request = CrossEngineStudyRequest.model_validate(study_request(inputs))
    return {"study": run_study(request)}
