"""Headless Shot Lab showcase inputs for Desktop and Web video export."""

from dataclasses import dataclass, field

from .shot_lab import Scenario
from .shot_presets import preset
from .shot_sampling import Spreads, sample

_SHAPES = ("fade", "draw", "low", "high")
_MAX_ATTEMPTS = 10_000


def _spread_lines(spreads: Spreads) -> tuple[str, ...]:
    """Include all input SDs, even when a source has zero variability."""
    if not isinstance(spreads, Spreads):
        raise TypeError("spreads must be a Spreads record")
    lines = []
    for label, sd in spreads.labels().items():
        if isinstance(sd, bool):
            raise TypeError("spreads must be numeric, not boolean")
        name, unit = label.removeprefix("Assumed ").rsplit(" ", 1)
        lines.append(f"{name.title()} {sd} {unit}")
    return tuple(lines)


@dataclass(frozen=True, slots=True, kw_only=True)
class PresetClip:
    """Derive immutable attempts and disclosure text from one preset request."""

    name: str
    spreads: Spreads
    seed: int
    count: int
    left: bool = False
    attempts: tuple[Scenario, ...] = field(init=False, repr=False)
    burn_in_lines: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.left, bool):
            raise TypeError("left must be a boolean")
        if type(self.seed) is not int:
            raise TypeError("seed must be an integer")
        if type(self.count) is not int or not 1 <= self.count <= _MAX_ATTEMPTS:
            raise ValueError(f"count must be an integer in [1, {_MAX_ATTEMPTS}]")
        spread_lines = _spread_lines(self.spreads)
        base = preset(self.name, left=self.left)
        attempts = sample(base, self.spreads, seed=self.seed, count=self.count)
        noun = "attempt" if len(attempts) == 1 else "attempts"
        lines = (
            f"{self.name.title()} | {'Left' if self.left else 'Right'}-Handed",
            "Simulated | Golfer does not adapt",
            "Assumed variability | distance unvalidated (#15443)",
            f"Seed {self.seed} | {len(attempts)} {noun}",
            f"Transfer fraction (assumed) | Alignment {base.alignment_gain} "
            f"| Grip {base.grip_gain}",
            "Input SD Before Truncation",
            *spread_lines,
        )
        object.__setattr__(self, "attempts", tuple(attempts))
        object.__setattr__(self, "burn_in_lines", lines)


def showcase_clips(
    *, spreads: Spreads, seed: int, count: int, left: bool = False
) -> tuple[PresetClip, ...]:
    """Pair all four preset distributions by replaying the same random draws."""
    return tuple(
        PresetClip(name=name, spreads=spreads, seed=seed, count=count, left=left)
        for name in _SHAPES
    )
