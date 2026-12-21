"""Plain labels and tooltips for Advanced mode's jargon terms (#16851).

The ten terms the UI/UX panel flagged (Mode, Views, Gain, Auto-exposure,
Proxies, Ingest, Plan, Reconstruct, Kinetics, Provenance) keep their meaning
and their command names; only what the operator reads changes. The wording
lives in ``src/config/capture_rig_advanced_labels.json`` and is validated by
:mod:`.exposure_and_labels`, so this module only decides where each entry is
drawn.

Exposure and gain stay in the camera driver's own steps: their tooltips say so
rather than promise milliseconds or decibels the rig has not been measured for.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Protocol

from PyQt6.QtWidgets import QFormLayout, QLabel, QTabWidget, QWidget

from .exposure_and_labels import AdvancedLabelCatalog, load_advanced_label_catalog

__all__ = [
    "ACTION_TERMS",
    "EXPOSURE_LABEL",
    "EXPOSURE_TIP",
    "CaptureFields",
    "action_tip",
    "add_capture_rows",
    "add_tab",
    "plain",
    "plain_actions",
    "tip",
]

# Command name -> the jargon term its button used to show.
ACTION_TERMS: Mapping[str, str] = {
    "plan_check": "plan",
    "proxy": "proxies",
    "ingest": "ingest",
    "reconstruct": "reconstruct",
    "kinetics": "kinetics",
}

EXPOSURE_LABEL = "Shutter Time"
EXPOSURE_TIP = (
    "How long the sensor gathers light for each frame: shorter freezes a swing, "
    "longer is brighter. The number is in the camera driver's own steps, not ms. "
    "Leave empty for the camera default."
)


class CaptureFields(Protocol):
    """The capture controls the form rows are built from (read-only)."""

    @property
    def mode_combo(self) -> QWidget:
        """Capture resolution and frame rate chooser."""
        ...

    @property
    def views_edit(self) -> QWidget:
        """Camera angle filter field."""
        ...

    @property
    def exposure_edit(self) -> QWidget:
        """Shutter time field."""
        ...

    @property
    def gain_edit(self) -> QWidget:
        """Sensor amplification field."""
        ...

    @property
    def auto_exposure_combo(self) -> QWidget:
        """Automatic shutter chooser."""
        ...


@lru_cache(maxsize=1)
def _catalog() -> AdvancedLabelCatalog:
    return load_advanced_label_catalog()


def plain(term: str) -> str:
    """The plain label that replaces jargon ``term``; unknown terms raise."""
    return _catalog().resolve(term).plain_label


def tip(term: str) -> str:
    """The one-sentence explanation shown on hover for ``term``."""
    return _catalog().resolve(term).tooltip


def plain_actions(
    actions: Sequence[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    """``actions`` with every jargon button label replaced by its plain one.

    Precondition: ``(command, label)`` pairs. Postcondition: the commands and
    their order are unchanged; labels of commands outside :data:`ACTION_TERMS`
    are returned as given.
    """
    return tuple(
        (action, plain(ACTION_TERMS[action]) if action in ACTION_TERMS else label)
        for action, label in actions
    )


def action_tip(action: str, hints: Mapping[str, str]) -> str:
    """A button's tooltip: why it is unavailable, else what it does."""
    hint = hints.get(action, "")
    if hint or action not in ACTION_TERMS:
        return hint
    return tip(ACTION_TERMS[action])


def _row(form: QFormLayout, text: str, tooltip: str, field: QWidget) -> None:
    label = QLabel(text)
    label.setToolTip(tooltip)
    field.setToolTip(tooltip)
    form.addRow(label, field)


def add_capture_rows(form: QFormLayout, fields: CaptureFields) -> None:
    """Append the capture-mode, angle and exposure rows with plain labels.

    Postcondition: five rows, each label and its field carrying the same
    tooltip, in the order the panel has always shown them.
    """
    _row(form, plain("mode"), tip("mode"), fields.mode_combo)
    _row(form, plain("views"), tip("views"), fields.views_edit)
    _row(form, EXPOSURE_LABEL, EXPOSURE_TIP, fields.exposure_edit)
    _row(form, plain("gain"), tip("gain"), fields.gain_edit)
    _row(form, plain("auto_exposure"), tip("auto_exposure"), fields.auto_exposure_combo)


def add_tab(tabs: QTabWidget, page: QWidget, term: str) -> None:
    """Add ``page`` to ``tabs`` under ``term``'s plain label and tooltip."""
    tabs.setTabToolTip(tabs.addTab(page, plain(term)), tip(term))
