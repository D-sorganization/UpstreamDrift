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

from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache

from PyQt6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QWidget,
)

from src.shared.python.theme.layout_metrics import LayoutMetrics

from . import workflow
from .control_tips import describe
from .exposure_and_labels import AdvancedLabelCatalog, load_advanced_label_catalog

__all__ = [
    "ACTION_TERMS",
    "EXPOSURE_LABEL",
    "EXPOSURE_TIP",
    "CAPTURE_ROWS",
    "add_capture_rows",
    "add_tab",
    "browse_row",
    "plain",
    "plain_actions",
    "plain_hints",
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

# Panel attribute -> jargon term of its row; ``None`` is the shutter row, which
# is not one of the ten catalogued terms.
CAPTURE_ROWS: tuple[tuple[str, str | None], ...] = (
    ("mode_combo", "mode"),
    ("views_edit", "views"),
    ("exposure_edit", None),
    ("gain_edit", "gain"),
    ("auto_exposure_combo", "auto_exposure"),
)

EXPOSURE_LABEL = "Shutter Time"
EXPOSURE_TIP = (
    "How long the sensor gathers light for each frame: shorter freezes a swing, "
    "longer is brighter. The number is in the camera driver's own steps, not ms. "
    "Leave empty for the camera default."
)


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


def plain_hints(
    states: tuple[workflow.StepState, ...], always: frozenset[str]
) -> dict[str, str]:
    """Tooltip per action, with the renamed commands explained in catalog words.

    :func:`workflow.action_hints` says what each action does and, when it is
    withheld, why. For the commands in :data:`ACTION_TERMS` the first part is
    replaced by the catalog tooltip, so the button, the step rail and the
    catalog use one wording; the ``Disabled:`` reason is kept unchanged.
    Postcondition: the same keys as :func:`workflow.action_hints`.
    """
    hints = workflow.action_hints(states, always)
    for action, term in ACTION_TERMS.items():
        generic = workflow.ACTION_HELP[action]
        hint = hints.get(action, "")
        if hint.startswith(generic):
            hints[action] = tip(term) + hint[len(generic) :]
    return hints


def _row(form: QFormLayout, text: str, tooltip: str, field: QWidget) -> None:
    label = QLabel(text)
    label.setToolTip(tooltip)
    describe(field, tooltip, name=text)
    form.addRow(label, field)


def browse_row(edit: QLineEdit, on_click: Callable[[], None], what: str) -> QWidget:
    """``edit`` beside a "…" button that calls ``on_click`` to browse for ``what``."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(LayoutMetrics.SPACING_SM)
    button = QPushButton("…")
    # Its own size: the theme's padding leaves a fixed icon width no text.
    button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    button.clicked.connect(on_click)
    describe(button, f"Browse for the {what}", name=f"Browse for the {what}")
    layout.addWidget(edit)
    layout.addWidget(button)
    return row


def add_capture_rows(form: QFormLayout, panel: object) -> None:
    """Append the capture-mode, angle and exposure rows with plain labels.

    Precondition: ``panel`` has a widget attribute for every entry of
    :data:`CAPTURE_ROWS`; a missing or non-widget one raises. Postcondition:
    five rows, each label and its field carrying the same tooltip, in the
    order the panel has always shown them.
    """
    for attribute, term in CAPTURE_ROWS:
        field = getattr(panel, attribute)
        if not isinstance(field, QWidget):
            raise TypeError(f"{attribute!r} is not a widget")
        if term is None:
            _row(form, EXPOSURE_LABEL, EXPOSURE_TIP, field)
        else:
            _row(form, plain(term), tip(term), field)


def add_tab(tabs: QTabWidget, page: QWidget, term: str) -> None:
    """Add ``page`` to ``tabs`` under ``term``'s plain label and tooltip."""
    tabs.setTabToolTip(tabs.addTab(page, plain(term)), tip(term))
