"""GIF specs, run-state contract, lower-third rows (#16466); carry is ``predicted``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import shlex
from typing import Final, NamedTuple

MAX_DT_S: Final[float] = 0.002


class RunStateError(ValueError):
    """Logged states break the no-interpolation showcase contract."""


@dataclass(frozen=True)
class HeroGifSpec:
    width: int = 800
    height: int = 450
    frames: int = 120
    fps: int = 24
    max_dt_s: float = MAX_DT_S


@dataclass(frozen=True)
class ForcesGifSpec:
    left_fraction: float = 0.6
    units: tuple[str, str] = ("N", "N·m")


HERO_SPEC: Final[HeroGifSpec] = HeroGifSpec()
FORCES_SPEC: Final[ForcesGifSpec] = ForcesGifSpec()


class LowerThird(NamedTuple):
    metric_row: str
    provenance_row: str


def validate_run_states(timestamps_s: tuple[float, ...], *, interpolated: bool) -> None:
    """Require real logged states: monotonic, ``dt <= 0.002``, no interpolation."""
    if interpolated:
        raise RunStateError(
            "run states must be real logged MuJoCo states, not interpolated"
        )
    if len(timestamps_s) < 2 or not all(math.isfinite(t) for t in timestamps_s):
        raise RunStateError("run states need at least two finite timestamps")
    for earlier, later in zip(timestamps_s, timestamps_s[1:], strict=False):
        dt = later - earlier
        if dt <= 0:
            raise RunStateError(
                f"timestamps must be strictly monotonic: {timestamps_s}"
            )
        if dt > MAX_DT_S:
            raise RunStateError(
                f"run-state dt {dt:.6f} s exceeds the {MAX_DT_S} s ceiling"
            )


def ffmpeg_palette_commands(
    frame_pattern: str, output_gif: str, fps: int
) -> tuple[str, str]:
    """Two-pass palette commands (``stats_mode=diff``), returned unexecuted."""
    if fps <= 0:
        raise ValueError(f"fps must be positive: {fps}")
    first = shlex.join(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            frame_pattern,
            "-vf",
            "palettegen=stats_mode=diff",
            "palette.png",
        ]
    )
    second = shlex.join(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            frame_pattern,
            "-i",
            "palette.png",
            "-lavfi",
            "paletteuse",
            "-loop",
            "0",
            output_gif,
        ]
    )
    return first, second


def lower_third_rows(metrics: Mapping[str, float], *, provenance: str) -> LowerThird:
    """Build lower-third text from run outputs; carry stays ``predicted``."""
    required = ("ball_speed_mps", "launch_deg", "spin_rpm", "carry_m")
    missing = [k for k in required if k not in metrics]
    if missing:
        raise RunStateError(f"run output is missing metric(s): {missing}")
    if not provenance.strip():
        raise RunStateError("lower-third provenance row must not be empty")
    row = (
        f"speed {metrics['ball_speed_mps']:.1f} m/s · launch {metrics['launch_deg']:.1f}° · "
        f"spin {metrics['spin_rpm']:.0f} rpm · carry {metrics['carry_m']:.1f} m (predicted)"
    )
    return LowerThird(metric_row=row, provenance_row=provenance)
