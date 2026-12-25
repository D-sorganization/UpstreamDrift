"""The tool contract of the swing report package tile (Issue #17282); no Qt.

The inputs are the JSON Schema of ``ReportChoice``, the request the window
builds, plus the labels, choices and defaults the window reads from the
settings files and the catalog.
"""

from __future__ import annotations

from typing import Any

from pydantic import TypeAdapter

from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints
from src.tools.swing_report_package.catalog import load_catalog
from src.tools.swing_report_package.gui_model import (
    ReportChoice,
    load_gui_settings,
    package_names,
)
from src.tools.swing_report_package.runner import load_runner_settings

TOOL_ID = "swing_report_package"

_GROUPS = ("files", "contents", "labels")
_CHECKED_HELP = (
    "Items to produce. Charts and the summary stay unavailable: "
    "they need a results file that only the command line takes."
)
# (input, control, group, help), in page order.
_FIELDS = (
    ("bundle", "file", "files", "Kinetic-match swing bundle (.npz)."),
    ("out", "text", "files", "Folder that receives the package files."),
    ("package", "select", "contents", "Named starting set of catalog items."),
    ("checked", "select", "contents", _CHECKED_HELP),
    ("swing", "text", "labels", "Swing name used in the output file names."),
    ("club", "text", "labels", "Club label passed to the renderer."),
)
# (kind, media type, title); a run writes files, so each is a download.
_RESULTS = (
    ("manifest", "application/json", "Package Manifest"),
    ("videos", "video/mp4", "Force Videos and Case Grids"),
    ("phase_sheets", "image/png", "Key-Phase Sheets"),
)


def _ui_hints() -> UiHints:
    """Return the groups and field hints of ``_GROUPS`` and ``_FIELDS``."""
    fields = {
        name: {"control": control, "group": group, "order": order, "help": text}
        for order, (name, control, group, text) in enumerate(_FIELDS)
    }
    groups = [{"id": group, "title": group.title()} for group in _GROUPS]
    return UiHints.model_validate({"groups": groups, "fields": fields})


def _input_schema() -> dict[str, Any]:
    """Return the schema of ``ReportChoice`` with the window's choices."""
    settings, catalog = load_gui_settings(), load_catalog()
    schema = TypeAdapter(ReportChoice).json_schema()
    properties = schema["properties"]
    for name, prop in properties.items():
        prop["title"] = settings["labels"]["items" if name == "checked" else name]
    properties["package"]["enum"] = list(package_names(catalog))
    properties["checked"]["items"]["enum"] = list(catalog.items)
    defaults = {**settings["defaults"], **load_runner_settings()["cli_defaults"]}
    for name, value in defaults.items():
        properties[name]["default"] = value
    return schema


def swing_report_contract() -> ToolContract:
    """Return the contract of the ``swing_report_package`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=load_gui_settings()["window"]["title"],
        input_schema=_input_schema(),
        ui_hints=_ui_hints(),
        results=tuple(
            ResultHint(kind=kind, media_type=media, viewer="download", title=title)
            for kind, media, title in _RESULTS
        ),
    )
