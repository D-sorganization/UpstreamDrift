"""Shadow Tracker tool package (ST-11, #10134)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._embed_adapter import ShadowTrackerAdapter

if TYPE_CHECKING:
    from .gui import ShadowTrackerReviewModel, ShadowTrackerWidget

_LAZY_GUI = ("ShadowTrackerReviewModel", "ShadowTrackerWidget")


def __getattr__(name: str) -> Any:
    """Lazy-load PyQt6 GUI classes so headless submodules stay Qt-free."""
    if name in _LAZY_GUI:
        from . import gui

        return getattr(gui, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ShadowTrackerAdapter",
    "ShadowTrackerReviewModel",
    "ShadowTrackerWidget",
]
