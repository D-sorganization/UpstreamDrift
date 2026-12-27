"""Portable, local plot preferences for validated swing reports (#17701).

Only registry keys cross the file boundary. Resolve those keys again for
each report, independently of its athlete, engines, units or display text.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass
import json
from pathlib import Path

from .contract import PlotDescriptor
from .plots import PLOT_REGISTRY
from .policy import ADVERTISED

_SCHEMA = "upstreamdrift.plot-choices.v1"
_LIMIT = 4096
_INVALID = "Choose a valid version 1 swing plot choices file."


@dataclass(frozen=True)
class ChoicePreview:
    """Local IDs in report order and registry titles for confirmation."""

    plot_ids: tuple[str, ...]
    available: tuple[str, ...]
    unavailable: tuple[str, ...]


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError(_INVALID)
    return fields


def _read(path: Path) -> tuple[str, ...]:
    if not path.is_file():
        raise ValueError(_INVALID)
    with path.open("rb") as stream:
        raw = stream.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise ValueError(_INVALID)
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError(_INVALID) from exc
    if (
        not isinstance(data, dict)
        or data.keys() != {"schema", "plots"}
        or data["schema"] != _SCHEMA
    ):
        raise ValueError(_INVALID)
    ids = data["plots"]
    if (
        not isinstance(ids, list)
        or not ids
        or not all(isinstance(pid, str) and pid in PLOT_REGISTRY for pid in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(_INVALID)
    return tuple(ids)


def _key(plot: PlotDescriptor) -> str | None:
    """Match native builder and canonical identifiers by quantity and kind."""
    if plot.quantity_id in ADVERTISED and plot.render == "values":
        for spec in PLOT_REGISTRY.values():
            if (
                plot.quantity_id == spec.quantity_id
                # The v1 full example supplies clubhead_path as scatter.
                # A preference selects the quantity, never a rendering style.
                and (
                    plot.kind == spec.kind
                    or (
                        plot.plot_id == spec.plot_id == "clubhead_path"
                        and plot.kind == "scatter"
                    )
                )
                and plot.plot_id in (spec.plot_id, f"{spec.quantity_id}_plot")
            ):
                return spec.plot_id
    return None


class PlotChoices:
    """Bind unambiguous, enabled rows to portable keys for one report."""

    def __init__(
        self, plots: Iterable[PlotDescriptor], enabled: Collection[str]
    ) -> None:
        pairs = [
            (plot.plot_id, key)
            for plot in plots
            if plot.plot_id in enabled and (key := _key(plot)) is not None
        ]
        counts = Counter(key for _, key in pairs)
        self._keys = {pid: key for pid, key in pairs if counts[key] == 1}

    @property
    def portable_keys(self) -> dict[str, str]:
        """Return a copy of the local-ID to file-ID mapping for web use."""
        return dict(self._keys)

    def save(self, path: Path, selected: tuple[str, ...]) -> None:
        """Write a new file only when every selected plot can be reproduced."""
        if not selected or not set(selected).issubset(self._keys):
            raise ValueError("Select one or more unambiguous supported plots.")
        ids = [self._keys[pid] for pid in selected]
        payload = json.dumps({"schema": _SCHEMA, "plots": ids}) + "\n"
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload)

    def review(self, path: Path) -> ChoicePreview:
        """Account for every requested choice without changing any selection."""
        choices = _read(path)
        matched = {pid: key for pid, key in self._keys.items() if key in choices}
        skipped = [key for key in choices if key not in matched.values()]
        return ChoicePreview(
            tuple(matched),
            tuple(PLOT_REGISTRY[key].title for key in matched.values()),
            tuple(PLOT_REGISTRY[key].title for key in skipped),
        )
