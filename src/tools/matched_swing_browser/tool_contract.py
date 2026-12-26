"""Headless versioned tool contract for Matched Swing Browser (Refs #17252).

Defines ``matched_swing_browser_contract()`` without importing PyQt6 or
``src.api``. Filter fields match :class:`MatchedSwingFilter`.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints

TOOL_ID = "matched_swing_browser"
TOOL_TITLE = "Matched Swing Browser"
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]
AcceptanceVerdict = Literal["ACCEPTED", "REJECTED", "UNCLASSIFIED"]


class MatchedSwingBrowserToolInputs(BaseModel):
    """Flat, JSON-Schema-ready filter inputs for the matched swing ledger."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    ledger_path: str | None = Field(default=None, min_length=1, max_length=512)
    engine: str | None = Field(default=None, min_length=1, max_length=64)
    capture: str | None = Field(default=None, min_length=1, max_length=64)
    lane: str | None = Field(default=None, min_length=1, max_length=64)
    verdict: AcceptanceVerdict | None = None
    drive_mode: str | None = Field(default=None, min_length=1, max_length=64)
    profile: str | None = Field(default=None, min_length=1, max_length=64)
    text: str | None = Field(default=None, max_length=256)
    max_rows: int = Field(default=200, ge=1, le=10000, strict=True)


_GROUPS = (
    ("source", "Ledger Source"),
    ("filters", "Filters"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
    (
        "ledger_path",
        "file",
        "source",
        None,
        "Optional path to a matched_swing_ledger.json file.",
    ),
    ("max_rows", "number", "source", None, "Maximum number of rows returned."),
    ("engine", "text", "filters", None, "Filter by physics engine name."),
    ("capture", "text", "filters", None, "Filter by capture identifier."),
    ("lane", "text", "filters", None, "Filter by workflow lane label."),
    ("verdict", "select", "filters", None, "Filter by acceptance verdict."),
    ("drive_mode", "text", "filters", None, "Filter by actuation drive mode."),
    ("profile", "text", "filters", None, "Filter by subject or swing profile."),
    ("text", "text", "filters", None, "Free-text substring search over ledger rows."),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("ledger_table", "application/json", "report_preview", "Filtered Ledger Table"),
    ("playback_preview", "application/json", "kinematics_3d", "Swing Playback Preview"),
    ("ledger_export", "application/json", "download", "Filtered Ledger Export JSON"),
)


def _ui_hints() -> UiHints:
    """Build ordered UI hints for the Matched Swing Browser groups and fields."""
    fields: dict[str, dict[str, Any]] = {}
    group_orders: dict[str, int] = {}
    for name, control, group, unit, help_text in _FIELDS:
        order = group_orders.get(group, 0)
        group_orders[group] = order + 1
        entry: dict[str, Any] = {
            "control": control,
            "group": group,
            "order": order,
            "help": help_text,
        }
        if unit is not None:
            entry["unit"] = unit
        fields[name] = entry
    groups = [{"id": gid, "title": title} for gid, title in _GROUPS]
    return UiHints.model_validate({"groups": groups, "fields": fields})


def matched_swing_browser_contract() -> ToolContract:
    """Return the versioned headless contract for ``matched_swing_browser``."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=MatchedSwingBrowserToolInputs.model_json_schema(),
        ui_hints=_ui_hints(),
        results=tuple(
            ResultHint(kind=kind, media_type=media, viewer=viewer, title=title)
            for kind, media, viewer, title in _RESULTS
        ),
    )


__all__ = [
    "MatchedSwingBrowserToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "matched_swing_browser_contract",
]
