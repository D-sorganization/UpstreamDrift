"""Planning arithmetic for the paired shaft study (MPL-12, DV-17187).

This module computes; it does not decide. Every number is an argument, nothing
here is a measurement, and a design that passes these checks is not an approval
to collect data. The study itself is deferred.

Block order uses SHA-256 ordering, as the split plan does, because a random
generator's permutations may change between library versions and the order must
stay reproducible after its digest is pinned.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import NormalDist
from typing import ClassVar, Final

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
)
from src.shared.python.prediction_validation.measurement import (
    MIN_SHOTS_PER_CONDITION,
)
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
)
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    EvidenceRung,
    record_digest,
    require_count,
    require_finite,
    require_open_fraction,
    require_text,
    require_text_tuple,
)

__all__ = [
    "MIN_SHAFTS",
    "DesignCheck",
    "MinimumCheck",
    "PairedStudyDesign",
    "block_order",
    "block_order_digest",
    "change_noise_floor",
    "clusters",
    "detectable_change",
    "meets_preregistered_minimums",
    "scored_units",
    "shots_for_noise_floor",
]

#: DV-17187: one calibration shaft and at least two held-out shafts.
MIN_SHAFTS: Final = 3
_SCORED_UNIT: Final = "block_by_held_out_shaft"
_CLUSTER: Final = "block"
#: Stops rounding error from adding a shot to an exact whole number.
_RELATIVE_ROUNDING: Final = 1e-12


@dataclass(frozen=True)
class PairedStudyDesign(ContractRecord):
    """Planned size and seed of a paired shaft study.

    Attributes:
        shaft_ids: Shafts, at least :data:`MIN_SHAFTS`.
        blocks: Number of blocks; every shaft is hit once per block.
        shots_per_shaft_per_block: Shots in one visit to a shaft. At least two,
            because a measured change needs a sample variance on each side.
        seed: Seed of the block order.
        calibration_shaft: Shaft the model is fitted on; empty selects the
            first of ``shaft_ids``. All others are held out.
    """

    schema: ClassVar[str] = "ud-paired-study-design/v1"

    shaft_ids: tuple[str, ...]
    blocks: int
    shots_per_shaft_per_block: int
    seed: int
    calibration_shaft: str = ""

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        shafts = require_text_tuple(self.shaft_ids, "shaft_ids")
        if len(set(shafts)) != len(shafts) or len(shafts) < MIN_SHAFTS:
            raise ContractError(
                f"shaft_ids needs at least {MIN_SHAFTS} different shafts, got {shafts}"
            )
        calibration = self.calibration_shaft or shafts[0]
        if calibration not in shafts:
            raise ContractError(f"calibration shaft {calibration!r} is not in {shafts}")
        self._normalise(
            shaft_ids=shafts,
            calibration_shaft=calibration,
            blocks=require_count(self.blocks, "blocks", 1),
            shots_per_shaft_per_block=require_count(
                self.shots_per_shaft_per_block,
                "shots_per_shaft_per_block",
                MIN_SHOTS_PER_CONDITION,
            ),
            seed=require_count(self.seed, "seed", 0),
        )

    @property
    def held_out_shafts(self) -> tuple[str, ...]:
        """Every shaft except the calibration shaft."""
        return tuple(s for s in self.shaft_ids if s != self.calibration_shaft)


def _shuffled(items: Iterable[str], key: str) -> list[str]:
    """Order ``items`` by the SHA-256 of ``key`` and the item."""
    return sorted(
        items,
        key=lambda item: (hashlib.sha256(f"{key}:{item}".encode()).hexdigest(), item),
    )


def block_order(design: PairedStudyDesign) -> tuple[tuple[str, ...], ...]:
    """Return the order of the shafts in each block, fixed by the seed.

    Blocks are taken in groups of as many blocks as there are shafts. Each group
    is a cyclic Latin square: the shafts are put in a seeded order, the rows are
    that order rotated by each possible offset, and the rows are run in a second
    seeded order. A shaft thus has every position exactly once per full group. A
    last partial group uses distinct rows, so for any shaft and position the
    counts differ by at most one over the study.

    The square balances position, not which shaft precedes which. Each group
    draws a new shaft order so that one succession is not fixed for the study.
    """
    size = len(design.shaft_ids)
    order: list[tuple[str, ...]] = []
    for group in range(math.ceil(design.blocks / size)):
        key = f"{design.seed}:group-{group}"
        base = _shuffled(design.shaft_ids, f"{key}:shafts")
        offsets = _shuffled(map(str, range(size)), f"{key}:rows")
        order += [(*base[int(k) :], *base[: int(k)]) for k in offsets]
    return tuple(order[: design.blocks])


def block_order_digest(design: PairedStudyDesign) -> str:
    """Return the SHA-256 of the design and its order, to pin before collection."""
    return record_digest(
        {
            "design": design.to_dict(),
            "block_order": [list(block) for block in block_order(design)],
        }
    )


def scored_units(design: PairedStudyDesign) -> int:
    """Return the scored units per quantity: blocks times held-out shafts."""
    return design.blocks * len(design.held_out_shafts)


def clusters(design: PairedStudyDesign) -> int:
    """Return the independent clusters: the blocks."""
    return design.blocks


@dataclass(frozen=True)
class MinimumCheck(ContractRecord):
    """One pre-registered minimum compared with the planned count."""

    name: str
    required: int
    planned: int

    def __post_init__(self) -> None:
        """Validate the fields."""
        require_text(self.name, "name")
        self._normalise(
            required=require_count(self.required, "required", 1),
            planned=require_count(self.planned, "planned", 0),
        )

    @property
    def met(self) -> bool:
        """Whether the plan reaches the minimum."""
        return self.planned >= self.required


@dataclass(frozen=True)
class DesignCheck(ContractRecord):
    """Every pre-registered minimum of the paired-study rung.

    It counts planned units only. Excluded shots can still leave a study short.
    """

    checks: tuple[MinimumCheck, ...]

    def __post_init__(self) -> None:
        """Refuse an empty check, which would pass without testing anything."""
        if not self.checks:
            raise ContractError("a design check needs at least one minimum")

    @classmethod
    def _decode(cls, values: dict[str, object]) -> dict[str, object]:
        return {"checks": MinimumCheck._decode_many(values["checks"], "checks")}

    @property
    def ok(self) -> bool:
        """Whether every minimum is met."""
        return all(check.met for check in self.checks)


def meets_preregistered_minimums(
    design: PairedStudyDesign, preregistration: PreRegistration
) -> DesignCheck:
    """Compare the design with the paired-study minimums.

    A minimum that is not met is reported, not raised, so that a planner sees
    all of them at once.

    Raises:
        PreRegistrationError: If the document counts another unit or cluster
            than this module does.
    """
    rule = preregistration.rungs[EvidenceRung.PAIRED_STUDY.value]
    if (rule.scored_unit, rule.cluster) != (_SCORED_UNIT, _CLUSTER):
        raise PreRegistrationError(
            f"this design counts {_SCORED_UNIT!r} by {_CLUSTER!r}, the "
            f"pre-registration {rule.scored_unit!r} by {rule.cluster!r}"
        )
    return DesignCheck(
        (
            MinimumCheck("min_units", rule.min_units, scored_units(design)),
            MinimumCheck("min_clusters", rule.min_clusters, clusters(design)),
        )
    )


def _positive(value: object, name: str) -> float:
    number = require_finite(value, name)
    if number <= 0.0:
        raise ContractError(f"{name} must be positive, got {number}")
    return number


def change_noise_floor(
    repeatability_sd: float, shots_per_shaft_per_block: int
) -> float:
    """Return the standard error of one measured change between two shafts.

    ``sd * sqrt(2 / n)`` for ``n`` independent shots on each shaft with equal
    variance.
    """
    deviation = _positive(repeatability_sd, "repeatability_sd")
    shots = require_count(shots_per_shaft_per_block, "shots_per_shaft_per_block", 1)
    return deviation * math.sqrt(2.0 / shots)


def shots_for_noise_floor(repeatability_sd: float, target_noise_sd: float) -> int:
    """Return the fewest shots per shaft and block that reach a noise floor.

    This is the smallest ``n`` with ``sd * sqrt(2 / n) <= target``. The answer
    can be one shot, which :class:`PairedStudyDesign` does not accept.
    """
    deviation = _positive(repeatability_sd, "repeatability_sd")
    target = _positive(target_noise_sd, "target_noise_sd")
    exact = 2.0 * (deviation / target) ** 2
    return max(1, math.ceil(exact * (1.0 - _RELATIVE_ROUNDING)))


def detectable_change(
    repeatability_sd: float,
    shots: int,
    blocks: int,
    *,
    confidence: float,
    power: float,
) -> float:
    """Return the smallest true change a two-sided test would usually detect.

    For the mean of the block differences between one held-out shaft and the
    calibration shaft, with ``z`` the standard normal quantile::

        (z((1 + confidence) / 2) + z(power)) * sd * sqrt(2 / (shots * blocks))

    Assumptions: independent shots, equal and known variance on both shafts, a
    true change that is the same in every block, and no carry-over from one
    shaft to the next. The normal approximation is optimistic when the variance
    must be estimated from few blocks. Randomised blocks protect against slow
    drift and fatigue. They do not protect against the golfer adapting to a
    shaft, which would be part of the measured change.

    Args:
        repeatability_sd: Shot-to-shot standard deviation in SI units.
        shots: Shots per shaft and block.
        blocks: Number of blocks.
        confidence: Two-sided confidence level, in (0, 1).
        power: Probability of detecting the change; above ``1 - confidence``,
            which is reached without any change at all.
    """
    level = require_open_fraction(confidence, "confidence")
    wanted = require_open_fraction(power, "power")
    if wanted + level <= 1.0:
        raise ContractError(
            f"power {wanted} must exceed the false-positive rate {1.0 - level:g}"
        )
    n_blocks = require_count(blocks, "blocks", 1)
    standard_error = change_noise_floor(repeatability_sd, shots) / math.sqrt(n_blocks)
    normal = NormalDist()
    quantiles = normal.inv_cdf((1.0 + level) / 2.0) + normal.inv_cdf(wanted)
    return quantiles * standard_error
