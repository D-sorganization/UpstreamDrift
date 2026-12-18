"""Headless Club Fitting panel view model (#15684 F4).

One flex sweep (:func:`club_fitting.flex_sweep.run_flex_sweep`) becomes the
table the Club Fitting panel shows: head speed, dynamic loft, launch, spin and
carry per flex (and per stiffness scale), with the owner's limits beside it.
Columns, units, decimals and the missing-value text are settings
(``src/config/club_fitting_panel.json``). No PyQt6: the GUI is frozen by
#16492, so a widget, REST or MCP binds to :func:`build_fitting_panel` later.

The answer is open-loop and same-motion: every row replays one grip track, so
it shows what the bend does for that motion, not how a golfer would adapt.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path
from typing import Any

from src.shared.python.club_fitting.flex_sweep import DISCLOSURES, FlexRow

__all__ = [
    "ANSWER_MODE",
    "SETTINGS_PATH",
    "PanelColumn",
    "PanelSettings",
    "build_fitting_panel",
    "load_panel_settings",
]

SETTINGS_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "club_fitting_panel.json"
)
ANSWER_MODE = "open_loop_same_motion"
SOURCES = ("row", "shot")
_ROW_FIELDS = frozenset(f.name for f in fields(FlexRow))
_EI_NOTE = (
    "EI profile provenance is '{provenance}': the chain stiffness is calibrated "
    "from the flex frequency rating, not measured on a bend bench."
)


@dataclass(frozen=True)
class PanelColumn:
    """One table column: ``source`` ``row`` reads FlexRow ``field`` (default
    ``key``); ``shot`` reads ``key`` from the row's shot model."""

    key: str
    title: str
    unit: str
    source: str
    decimals: int
    field: str | None = None

    def __post_init__(self) -> None:
        for name in ("key", "title", "unit"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"panel column {name} must be a non-blank string")
        if self.source not in SOURCES:
            raise ValueError(f"panel column source {self.source!r} not in {SOURCES}")
        decimals = self.decimals
        if isinstance(decimals, bool) or not isinstance(decimals, int) or decimals < 0:
            raise ValueError(f"panel column decimals must be an int >= 0: {decimals!r}")
        if self.source == "row" and self.row_field not in _ROW_FIELDS:
            raise ValueError(
                f"panel column field {self.row_field!r} is not a FlexRow field"
            )

    @property
    def row_field(self) -> str:
        """The FlexRow attribute a ``row`` column reads."""
        return self.field or self.key


@dataclass(frozen=True)
class PanelSettings:
    """Ordered columns plus the text shown for a value the sweep lacks."""

    columns: tuple[PanelColumn, ...]
    missing_text: str

    def __post_init__(self) -> None:
        if not self.columns:
            raise ValueError("panel settings need at least one column")
        keys = [c.key for c in self.columns]
        if len(set(keys)) != len(keys):
            raise ValueError(f"duplicate panel column keys: {keys}")
        if not isinstance(self.missing_text, str):
            raise ValueError("panel missing_text must be a string")


def load_panel_settings(path: Path | str = SETTINGS_PATH) -> PanelSettings:
    """Read the panel settings JSON (``ValueError`` on a bad file)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not isinstance(raw.get("columns"), list):
        raise ValueError(f"{path}: panel settings need a 'columns' list")
    try:
        columns = tuple(PanelColumn(**c) for c in raw["columns"])
    except TypeError as exc:
        raise ValueError(f"{path}: bad panel column: {exc}") from exc
    missing = raw.get("missing_text")
    if not isinstance(missing, str):
        raise ValueError(f"{path}: panel settings need a 'missing_text' string")
    return PanelSettings(columns=columns, missing_text=missing)


def _finite(value: object, where: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{where} must be a number or None, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{where} must be finite, got {value!r}")
    return float(value)


def _value(row: FlexRow, column: PanelColumn) -> float | None:
    where = f"{row.label} {column.key}"
    if column.source == "row":
        return _finite(getattr(row, column.row_field), where)
    return _finite((row.shot or {}).get(column.key), where)


def _ei_provenance(rows: Sequence[FlexRow]) -> str:
    found = {r.ei_profile_provenance for r in rows}
    if len(found) != 1:
        raise ValueError(f"one panel needs one EI provenance, got {sorted(found)}")
    return found.pop()


def build_fitting_panel(
    rows: Sequence[FlexRow], settings: PanelSettings | None = None
) -> dict[str, Any]:
    """Return the Club Fitting panel view model for one flex sweep.

    Postconditions: one entry per row in sweep order, each with ``values``
    (float or None, keyed by column) and ``display`` text at the configured
    decimals; the result is strict JSON (no NaN or Inf). Raises ``TypeError``
    for a non-FlexRow and ``ValueError`` for no rows, a duplicate label, a
    non-finite or non-numeric value, or mixed EI provenance.
    """
    cfg = settings or load_panel_settings()
    if not rows:
        raise ValueError("the panel needs at least one sweep row")
    for row in rows:
        if not isinstance(row, FlexRow):
            raise TypeError(f"panel rows must be FlexRow, got {type(row).__name__}")
    labels = [r.label for r in rows]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate sweep row labels: {labels}")
    provenance = _ei_provenance(rows)
    table = []
    for row in rows:
        values = {c.key: _value(row, c) for c in cfg.columns}
        display = {
            c.key: cfg.missing_text if v is None else f"{v:.{c.decimals}f}"
            for c, v in zip(cfg.columns, values.values(), strict=True)
        }
        table.append(
            {
                "label": row.label,
                "flex": row.flex,
                "stiffness_scale": float(row.stiffness_scale),
                "values": values,
                "display": display,
            }
        )
    return {
        "answer_mode": ANSWER_MODE,
        "columns": [
            {"key": c.key, "title": c.title, "unit": c.unit} for c in cfg.columns
        ],
        "rows": table,
        "ei_profile_provenance": provenance,
        "disclosures": {
            **DISCLOSURES,
            "ei_profile": _EI_NOTE.format(provenance=provenance),
        },
    }
