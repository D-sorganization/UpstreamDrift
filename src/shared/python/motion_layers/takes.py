"""Takes: what plays, what is held, and hard-cut rewinds (#18140)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Preset:
    """Which layers move, with the words shown to the user."""

    label: str
    help_text: str
    pivot_moves: bool
    arms_move: bool


PRESETS = MappingProxyType(
    {
        "arms": Preset(
            "Chest Held, Arms and Club Move",
            "Motion relative to the thorax. The shoulder girdle is included, so "
            "this is not isolated arm lift or an independent arm contribution.",
            False,
            True,
        ),
        "pivot": Preset(
            "Pivot Moves, Arms Held to Chest",
            "Legs, pelvis, trunk and head move. The shoulder girdle, arms and "
            "club keep one pose relative to the thorax.",
            True,
            False,
        ),
        "full": Preset("Full Swing", "Both layers share the source clock.", True, True),
    }
)


@dataclass(frozen=True, slots=True)
class Take:
    """One continuous clip: (start, end) source seconds for each layer's clock."""

    label: str
    pivot: tuple[float, float]
    arms: tuple[float, float]
    play_s: float
    hold_start_s: float = 0.0
    hold_end_s: float = 0.0
    note: str = ""

    def __post_init__(self) -> None:
        values = (
            *self.pivot,
            *self.arms,
            self.play_s,
            self.hold_start_s,
            self.hold_end_s,
        )
        if not all(map(math.isfinite, values)):
            raise ValueError("take times must be finite")
        if self.pivot[1] < self.pivot[0] or self.arms[1] < self.arms[0]:
            raise ValueError("a take cannot run backwards; rewind with a new take")
        if self.play_s <= 0 or min(self.hold_start_s, self.hold_end_s) < 0:
            raise ValueError("play_s must be positive and holds nonnegative")


@dataclass(frozen=True, slots=True)
class ReplayFrame:
    """One video frame. ``hard_cut`` marks a jump from the previous frame."""

    take: int
    pivot_time_s: float
    arm_time_s: float
    hard_cut: bool = False


def preset_take(
    preset: str,
    start_s: float,
    end_s: float,
    *,
    rate: float,
    freeze_s: float | None = None,
    hold_start_s: float = 0.0,
    hold_end_s: float = 0.0,
) -> Take:
    """A take of ``preset`` at ``rate`` times real speed.

    The held layer stays at ``freeze_s`` (default ``start_s``).
    """
    if not 0 < rate < math.inf:
        raise ValueError("rate must be positive and finite")
    chosen, moving = PRESETS[preset], (start_s, end_s)
    held = (start_s, start_s) if freeze_s is None else (freeze_s, freeze_s)
    return Take(
        chosen.label,
        moving if chosen.pivot_moves else held,
        moving if chosen.arms_move else held,
        (end_s - start_s) / rate,
        hold_start_s,
        hold_end_s,
        chosen.help_text,
    )


def _clock(span: tuple[float, float], part: float) -> float:
    """Time at ``part`` (0 to 1) of ``span``: exact at both ends, never outside."""
    start, end = span
    return end if part == 1.0 else min(end, start + part * (end - start))


def schedule(takes: Sequence[Take], *, fps: float) -> tuple[ReplayFrame, ...]:
    """Video frames of ``takes`` in order. A jump between takes is never blended."""
    if not (takes and 0 < fps < math.inf):
        raise ValueError("schedule needs takes and a positive fps")
    frames: list[ReplayFrame] = []
    for index, take in enumerate(takes):
        steps = max(1, round(take.play_s * fps))
        parts = [0.0] * round(take.hold_start_s * fps)
        parts += [i / steps for i in range(steps + 1)]
        parts += [1.0] * round(take.hold_end_s * fps)
        for i, part in enumerate(parts):
            pivot, arms = _clock(take.pivot, part), _clock(take.arms, part)
            last = frames[-1] if frames and i == 0 else None
            cut = last is not None and (pivot, arms) != (
                last.pivot_time_s,
                last.arm_time_s,
            )
            frames.append(ReplayFrame(index, pivot, arms, cut))
    return tuple(frames)
