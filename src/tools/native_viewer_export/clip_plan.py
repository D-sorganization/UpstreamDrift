"""One clip set of an export run and the output paths of its views."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.tools.native_viewer_export.core import SwingInput


def clip_name(swing: SwingInput, engine: str, view: str, suffix: str = "") -> str:
    """File name of one clip: ``<swing>_<engine>_<view><suffix>.mp4``."""
    return f"{swing.swing}_{engine}_{view}{suffix}.mp4"


@dataclass(frozen=True)
class ClipPlan:
    """One clip set: playback ``speed`` over an optional swing ``window``."""

    suffix: str
    speed: float
    window: tuple[float, float] | None = None
    trunk_motion: dict[str, Any] | None = None  # disclosed on frames and sidecar


def clip_paths_of(
    swing: SwingInput, engine: str, views: list[str], plan: ClipPlan, out_dir: Path
) -> dict[str, Path]:
    """Output path of every view of one clip set, keyed by view and suffix."""
    return {
        f"{n}{plan.suffix}": out_dir / clip_name(swing, engine, n, plan.suffix)
        for n in views
    }
