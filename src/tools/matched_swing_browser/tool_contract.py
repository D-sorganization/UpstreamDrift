"""Headless versioned tool contract for Matched Swing Browser (Refs #17252).

Defines ``matched_swing_browser_contract()`` without importing PyQt6 or
``src.api``. Filter fields match :class:`MatchedSwingFilter`.

Contract scope:
- ``ledger_path`` is intentionally omitted from the client-facing contract so
  callers cannot supply arbitrary server filesystem paths (cf. ``#17440``).
- ``max_rows`` is omitted because ``MatchedSwingFilter`` / ``load_ledger`` do
  not enforce a row limit.
- Verdict values match :meth:`MatchedSwingBrowserModel.extract_verdict_string`
  (``PASSED``, ``REJECTED``, ``UNCLASSIFIED``, ``DIAGNOSTIC``, ``UNVERIFIED``).
"""

from __future__ import annotations

from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.tool_contract import (
    FieldHint,
    GroupHint,
    ResultHint,
    ToolContract,
    UiHints,
)

TOOL_ID = "matched_swing_browser"
TOOL_TITLE = "Matched Swing Browser"
ControlName = Literal["number", "slider", "select", "toggle", "text", "file", "vector3"]
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]
AcceptanceVerdict = Literal[
    "PASSED", "REJECTED", "UNCLASSIFIED", "DIAGNOSTIC", "UNVERIFIED"
]


class MatchedSwingBrowserToolInputs(BaseModel):
    """Flat, JSON-Schema-ready filter inputs for the matched swing ledger."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    engine: str | None = Field(default=None, min_length=1, max_length=64)
    capture: str | None = Field(default=None, min_length=1, max_length=64)
    lane: str | None = Field(default=None, min_length=1, max_length=64)
    verdict: AcceptanceVerdict | None = None
    drive_mode: str | None = Field(default=None, min_length=1, max_length=64)
    profile: str | None = Field(default=None, min_length=1, max_length=64)
    text: str | None = Field(default=None, max_length=256)


_GROUPS: tuple[tuple[str, str], ...] = (("filters", "Filters"),)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlName, str, str | None, str], ...] = (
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


def _input_schema() -> dict[str, Any]:
    """Build strict JSON Schema with explicit verdict enum order."""
    schema = MatchedSwingBrowserToolInputs.model_json_schema()
    schema["additionalProperties"] = False
    verdict_prop = schema["properties"]["verdict"]
    verdicts = list(get_args(AcceptanceVerdict))
    for branch in verdict_prop.get("anyOf", []):
        if branch.get("type") == "string":
            branch["enum"] = verdicts
    return schema


def _build_hints() -> UiHints:
    """Build typed ``UiHints`` with per-group page ordering."""
    grouped = {gid: [f for f in _FIELDS if f[2] == gid] for gid, _ in _GROUPS}
    hints = {
        name: FieldHint(control=ctrl, group=grp, order=idx, unit=unit, help=text)
        for gid, items in grouped.items()
        for idx, (name, ctrl, grp, unit, text) in enumerate(items)
    }
    return UiHints(
        groups=tuple(GroupHint(id=gid, title=title) for gid, title in _GROUPS),
        fields=hints,
    )


def matched_swing_browser_contract() -> ToolContract:
    """Return the versioned headless contract for ``matched_swing_browser``."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=_build_hints(),
        results=tuple(
            ResultHint(kind=kind, media_type=media, viewer=viewer, title=title)
            for kind, media, viewer, title in _RESULTS
        ),
    )


__all__ = [
    "TOOL_ID",
    "TOOL_TITLE",
    "AcceptanceVerdict",
    "ControlName",
    "MatchedSwingBrowserToolInputs",
    "ResultViewer",
    "matched_swing_browser_contract",
]
