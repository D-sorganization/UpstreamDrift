"""Qt-free view-model of a validated swing report (#12329, epic #11419).

The report dialog consumes only this model, never raw engine output. A row
exposes labels and text, never data: a withheld quantity therefore cannot leak
a number through the UI (fail-closed policy of #10382, invariants I5/I8).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass
import logging
from pathlib import Path

from .contract import PlotDescriptor, Quantity, SwingReport
from .exporter import export_package
from .plot_choices import ChoicePreview, PlotChoices
from .policy import STATUS_WITHHELD
from .selection import PlotSelection, select_plots

logger = logging.getLogger(__name__)

MODE_FULL = "full"
MODE_CUSTOM = "custom"
NOT_VALIDATED_LABEL = "Not Validated"
ADVERTISED_LABEL = "Advertised With Uncertainty"


@dataclass(frozen=True)
class PlotRow:
    """One plot as the dialog shows it (text only, no numeric data)."""

    plot_id: str
    title: str
    kind: str
    enabled: bool
    status_label: str
    detail: str
    unavailable_reason: str | None = None


def _uncertainty_text(quantity: Quantity | None) -> str:
    unc = None if quantity is None else quantity.uncertainty
    if unc is None:
        return ""
    return f"Uncertainty: {unc.kind} ({unc.budget_source}), units {unc.units}"


def _row(plot: PlotDescriptor, quantity: Quantity | None) -> PlotRow:
    withheld = plot.render == "unavailable" or (
        quantity is not None and quantity.status == STATUS_WITHHELD
    )
    if withheld:
        reason = plot.unavailable_reason or "Not validated"
        return PlotRow(
            plot.plot_id,
            plot.title,
            plot.kind,
            False,
            NOT_VALIDATED_LABEL,
            reason,
            reason,
        )
    return PlotRow(
        plot.plot_id,
        plot.title,
        plot.kind,
        plot.is_selectable,
        ADVERTISED_LABEL,
        _uncertainty_text(quantity),
    )


class ReportViewModel:
    """Selection state over a validated ``SwingReport``.

    Invariants: ``selected_ids`` only ever holds enabled plot ids; in Full mode
    it is every enabled plot; a withheld plot can never be selected.
    """

    def __init__(self, report: SwingReport) -> None:
        by_id = {q.quantity_id: q for q in report.quantities}
        self._report = report
        self._rows = tuple(_row(p, by_id.get(p.quantity_id)) for p in report.plots)
        self._enabled = tuple(r.plot_id for r in self._rows if r.enabled)
        self._choices = PlotChoices(report.plots, self._enabled)
        self._mode = MODE_FULL
        self._custom: frozenset[str] = frozenset(
            p.plot_id
            for p in report.plots
            if p.plot_id in self._enabled and p.default_selected
        )

    @property
    def rows(self) -> tuple[PlotRow, ...]:
        """Return plot descriptions in the original review order."""
        return self._rows

    @property
    def mode(self) -> str:
        """Return the active Full or Custom selection mode."""
        return self._mode

    @property
    def selected_ids(self) -> tuple[str, ...]:
        """Selected enabled plot ids in report order."""
        chosen = set(self._enabled) if self._mode == MODE_FULL else self._custom
        return tuple(pid for pid in self._enabled if pid in chosen)

    @property
    def plot_choice_keys(self) -> dict[str, str]:
        """Expose only currently eligible file IDs to a web client."""
        return self._choices.portable_keys

    def save_choices(self, path: Path) -> None:
        """Store just the current selection for later review."""
        self._choices.save(path, self.selected_ids)

    def review_choices(self, path: Path) -> ChoicePreview:
        """Preview eligible plots without changing the active mode."""
        return self._choices.review(path)

    def set_mode(self, mode: str) -> None:
        """Choose Full or Custom while preserving the last custom selection."""
        if mode not in (MODE_FULL, MODE_CUSTOM):
            raise ValueError(f"unknown mode: {mode!r}")
        self._mode = mode

    def set_custom_selection(self, plot_ids: Iterable[str]) -> None:
        """Replace the Custom selection; withheld/unknown ids are rejected."""
        ids = frozenset(plot_ids)
        bad = sorted(ids - set(self._enabled))
        if bad:
            raise ValueError(f"plots cannot be selected: {bad}")
        self._custom = ids

    def can_export(self) -> bool:
        """Return whether the selection contains an enabled plot."""
        return bool(self.selected_ids)

    def select(self) -> PlotSelection:
        """Resolve the selection through ``select_plots``."""
        if not self.can_export():
            raise ValueError("no plots selected")
        ids: Collection[str] | None = (
            None if self._mode == MODE_FULL else self.selected_ids
        )
        return select_plots(self._report, ids)

    def export(self, out_dir: Path | str) -> dict[str, str]:
        """Export the selection as a package; return ``path -> sha256``."""
        return export_package(self.select().report, out_dir)

    def export_handout(self, path: Path | str) -> int:
        """Print exactly the current rows without expanding the plot registry."""
        from .lesson_pdf import export_lesson_pdf

        return export_lesson_pdf(self._report, self.selected_ids, Path(path))
