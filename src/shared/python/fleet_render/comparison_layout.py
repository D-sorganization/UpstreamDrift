"""Split-panel layout and showcase entry for comparison presets (#18130)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from src.shared.python.fleet_render.showcase_regenerator import PresetEntry
from src.shared.python.showcase.comparison_preset import ComparisonPresetSpec

COMPARISON_RUN: Final[str] = "comparison"
_MARGIN: Final[float] = 0.01
_TOP: Final[float] = 0.075
_BOTTOM: Final[float] = 0.18


@dataclass(frozen=True, slots=True)
class SplitPane:
    """Pixel rectangle and caption of one golfer's panel."""

    swing_id: str
    caption: str
    x: int
    y: int
    width: int
    height: int


def split_panes(spec: ComparisonPresetSpec) -> tuple[SplitPane, SplitPane]:
    """Return equal, non-overlapping panels: reference left, other right.

    Both panels show the same camera at the same size, so framing matches.
    """
    gap = max(2, round(spec.width * _MARGIN))
    width = (spec.width - 3 * gap) // 2
    y = round(spec.height * _TOP)
    height = spec.height - y - round(spec.height * _BOTTOM)
    left, right = (
        SplitPane(s.swing_id, s.caption, gap + i * (width + gap), y, width, height)
        for i, s in enumerate((spec.reference, spec.other))
    )
    return left, right


def comparison_entry(spec: ComparisonPresetSpec, preset_relpath: str) -> PresetEntry:
    """Return the regenerator entry; views keep face-on before down the line."""
    return PresetEntry(spec.preset_id, preset_relpath, (COMPARISON_RUN,), spec.views)
