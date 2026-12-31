"""Independent assumed Gaussian setup and residual spreads, truncated at 3 SD."""

from dataclasses import dataclass, fields, replace
from math import isfinite
from random import Random
from statistics import NormalDist

from .shot_lab import Scenario

_NORMAL = NormalDist()


@dataclass(frozen=True)
class Spreads:
    """Pre-truncation standard deviations, never estimates from captures."""

    aim_deg: float = 1
    open_deg: float = 1
    strong_deg: float = 2
    ball_mm: float = 10
    residual_face_deg: float = 0.5
    residual_path_deg: float = 0.5
    strike_toe_mm: float = 4
    strike_high_mm: float = 3

    def __post_init__(self) -> None:
        for name, value in self.labels().items():
            if not isfinite(value) or value < 0:
                raise ValueError(name)

    def labels(self) -> dict[str, float]:
        """Map display labels with units to assumed pre-truncation standard deviations."""
        return {
            "Assumed " + f.name.replace("_", " "): getattr(self, f.name)
            for f in fields(self)
        }


def _offset(
    rng: Random, sd: float, center: float = 0, limit: float = float("inf")
) -> float:
    """Condition on feasible setup bounds without piling samples at the ends."""
    u = rng.random()
    if not sd:
        return center
    lo = _NORMAL.cdf(max(-3, (-limit - center) / sd))
    hi = _NORMAL.cdf(min(3, (limit - center) / sd))
    if lo == hi:
        raise ValueError("spread exceeds numeric resolution")
    return center + sd * _NORMAL.inv_cdf(lo + u * (hi - lo))


def sample(
    s: Scenario,
    spreads: Spreads,
    *,
    seed: int,
    count: int,
    setup: bool = True,
    residual: bool = True,
) -> list[Scenario]:
    """Draw setup then additive residuals with paired draws across ablations."""
    if count < 1 or not isinstance(seed, int):
        raise ValueError("positive count and integer seed required")
    rng = Random(seed)
    shots = []
    for _ in range(count):
        offsets = replace(
            s,
            aim_deg=_offset(rng, spreads.aim_deg, s.aim_deg, 10),
            open_deg=_offset(rng, spreads.open_deg, s.open_deg, 10),
            strong_deg=_offset(rng, spreads.strong_deg, s.strong_deg, 20),
            ball_mm=_offset(rng, spreads.ball_mm, s.ball_mm, 75),
        )
        base = offsets if setup else s
        noisy = replace(
            base,
            residual_face_deg=_offset(
                rng, spreads.residual_face_deg, base.residual_face_deg
            ),
            residual_path_deg=_offset(
                rng, spreads.residual_path_deg, base.residual_path_deg
            ),
            strike_toe_mm=_offset(rng, spreads.strike_toe_mm, base.strike_toe_mm),
            strike_high_mm=_offset(rng, spreads.strike_high_mm, base.strike_high_mm),
        )
        shots.append(noisy if residual else base)
    return shots
