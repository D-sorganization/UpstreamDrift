"""Segment highlight and show/hide state (#18488).

Display only: hiding a segment never changes any computed momentum value.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


def _names(segments: tuple[str, ...]) -> frozenset[str]:
    if any(not isinstance(s, str) or not s for s in segments):
        raise ValueError("segment names must be non-empty strings")
    return frozenset(segments)


@dataclass(frozen=True)
class SegmentVisibility:
    """Immutable selection: highlighted full, others dimmed, hidden absent.

    With nothing highlighted every shown segment is drawn at full opacity.
    """

    highlighted: frozenset[str] = frozenset()
    hidden: frozenset[str] = frozenset()
    dim_alpha: float = 0.2

    def __post_init__(self) -> None:
        if not 0.0 <= self.dim_alpha <= 1.0:
            raise ValueError("dim_alpha must be within [0, 1]")

    def highlight(self, *segments: str) -> SegmentVisibility:
        """Return a copy that also highlights ``segments``."""
        return replace(self, highlighted=self.highlighted | _names(segments))

    def hide(self, *segments: str) -> SegmentVisibility:
        """Return a copy that also hides ``segments``."""
        return replace(self, hidden=self.hidden | _names(segments))

    def show(self, *segments: str) -> SegmentVisibility:
        """Return a copy with ``segments`` no longer hidden."""
        return replace(self, hidden=self.hidden - _names(segments))

    def alpha(self, segment: str) -> float:
        """Opacity in [0, 1] for one segment; 0 means do not draw."""
        if segment in self.hidden:
            return 0.0
        if self.highlighted and segment not in self.highlighted:
            return self.dim_alpha
        return 1.0
