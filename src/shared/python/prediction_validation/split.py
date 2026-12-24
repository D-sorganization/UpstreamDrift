"""Calibration and held-out splits with leak refusal (epic #17175).

In the two hash modes, membership follows only from the unit ids, the seed, the
fraction and the mode. A recorded plan can therefore be rebuilt, and a
hand-edited one is refused. A study that holds out whole conditions by design
declares its membership instead. Nothing can rebuild that, so what protects it is
the digest that the pre-registration pins.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import ClassVar

from src.shared.python.prediction_validation.errors import (
    ContractError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    SplitMode,
    SplitRole,
    require_count,
    require_enum,
    require_open_fraction,
    require_sha256,
    require_text,
    require_text_tuple,
)

__all__ = [
    "SplitPlan",
    "assert_disjoint",
    "assert_no_duplicate_content",
    "build_split",
    "declared_split",
    "verify_plan",
]


@dataclass(frozen=True)
class SplitPlan(ContractRecord):
    """Which units calibrate and which are held out.

    Attributes:
        calibration_ids: Units a fit may read, sorted.
        held_out_ids: Units only the scorecard may read, sorted.
        mode: What was held out.
        seed: Seed of the hash ordering; ``None`` for a declared membership.
        held_out_fraction: Requested held-out fraction; ``None`` for a declared
            membership.
    """

    schema: ClassVar[str] = "ud-prediction-split-plan/v1"

    calibration_ids: tuple[str, ...]
    held_out_ids: tuple[str, ...]
    mode: SplitMode
    seed: int | None
    held_out_fraction: float | None

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        for name in ("calibration_ids", "held_out_ids"):
            ids = require_text_tuple(getattr(self, name), name)
            if not ids or len(set(ids)) != len(ids):
                raise ContractError(f"{name} must be non-empty and unique")
            self._normalise(**{name: tuple(sorted(ids))})
        self._normalise(mode=require_enum(SplitMode, self.mode, "mode"))
        if self.mode is SplitMode.DECLARED_BY_DESIGN:
            if (self.seed, self.held_out_fraction) != (None, None):
                raise ContractError("a declared membership has no seed or fraction")
        else:
            self._normalise(
                seed=require_count(self.seed, "seed", 0),
                held_out_fraction=require_open_fraction(
                    self.held_out_fraction, "held_out_fraction"
                ),
            )
        assert_disjoint(self)

    @property
    def split_digest(self) -> str:
        """Digest of the membership and the settings behind it."""
        return self.digest()

    def role_of(self, unit_id: str) -> SplitRole:
        """Return the role of ``unit_id``.

        Raises:
            ContractError: If the unit is not part of the plan.
        """
        if unit_id in self.calibration_ids:
            return SplitRole.CALIBRATION
        if unit_id in self.held_out_ids:
            return SplitRole.HELD_OUT
        raise ContractError(f"unit {unit_id!r} is not part of the split plan")


def assert_disjoint(plan: SplitPlan) -> None:
    """Raise :class:`SplitLeakError` if a unit has both roles."""
    shared = sorted(set(plan.calibration_ids) & set(plan.held_out_ids))
    if shared:
        raise SplitLeakError(f"units in both roles: {shared[:5]}")


def assert_no_duplicate_content(
    plan: SplitPlan, content_digest_by_unit: Mapping[str, str]
) -> None:
    """Refuse a plan where the same content sits in both roles under two ids.

    Args:
        plan: Split plan.
        content_digest_by_unit: SHA-256 of each unit's data.

    Raises:
        SplitLeakError: If content is shared across roles, or a unit has no
            digest, because then nothing shows it is not a copy.
        ContractError: If a digest is malformed.
    """
    missing = [
        unit
        for unit in (*plan.calibration_ids, *plan.held_out_ids)
        if unit not in content_digest_by_unit
    ]
    if missing:
        raise SplitLeakError(f"units without a content digest: {missing[:5]}")

    def content(unit: str) -> str:
        return require_sha256(content_digest_by_unit[unit], f"content of {unit!r}")

    calibration = {content(unit): unit for unit in plan.calibration_ids}
    for unit in plan.held_out_ids:
        twin = calibration.get(content(unit))
        if twin is not None:
            raise SplitLeakError(
                f"held-out {unit!r} has the same content as calibration {twin!r}"
            )


def build_split(
    unit_ids_by_subject: Mapping[str, Sequence[str]],
    *,
    held_out_fraction: float,
    seed: int,
    mode: SplitMode | str,
) -> SplitPlan:
    """Split units by hash order, independent of the order of the inputs.

    ``within_subject`` holds out ``ceil(fraction * n)`` units of every subject;
    ``by_subject`` holds out that share of whole subjects.

    Args:
        unit_ids_by_subject: Unit ids per subject; ids are unique overall.
        held_out_fraction: Share to hold out, in (0, 1).
        seed: Seed of the ordering, at least 0.
        mode: One of the two hash modes.

    Raises:
        ContractError: If the settings or ids are invalid, or a group is too
            small to keep a member in each role. The fraction is never adjusted
            to make a small group fit.
    """
    split_mode = require_enum(SplitMode, mode, "mode")
    if split_mode is SplitMode.DECLARED_BY_DESIGN:
        raise ContractError("a declared membership is not computed; it is declared")
    fraction = require_open_fraction(held_out_fraction, "held_out_fraction")
    seed = require_count(seed, "seed", 0)
    units = _checked_units(unit_ids_by_subject)
    held_out: list[str] = []
    if split_mode is SplitMode.WITHIN_SUBJECT:
        for subject, ids in units.items():
            held_out += _held_out_part(ids, fraction, seed, f"subject {subject!r}")
    else:
        for subject in _held_out_part(units, fraction, seed, "the set of subjects"):
            held_out += units[subject]
    everything = {unit for ids in units.values() for unit in ids}
    return SplitPlan(
        calibration_ids=tuple(everything.difference(held_out)),
        held_out_ids=tuple(held_out),
        mode=split_mode,
        seed=seed,
        held_out_fraction=fraction,
    )


def declared_split(
    calibration_ids: Iterable[str], held_out_ids: Iterable[str]
) -> SplitPlan:
    """Return a plan whose membership the study design fixes.

    For studies that hold out whole conditions: the shafts of a paired study, or
    the conditions of a synthetic one.

    Raises:
        ContractError: If a side is empty or repeats a unit.
        SplitLeakError: If a unit is on both sides.
    """
    return SplitPlan(
        calibration_ids=tuple(calibration_ids),
        held_out_ids=tuple(held_out_ids),
        mode=SplitMode.DECLARED_BY_DESIGN,
        seed=None,
        held_out_fraction=None,
    )


def verify_plan(
    plan: SplitPlan, unit_ids_by_subject: Mapping[str, Sequence[str]]
) -> None:
    """Rebuild a recorded plan from its settings and compare the membership.

    Raises:
        SplitLeakError: If the recorded membership is not the one the settings
            produce for these units.
        ContractError: If these units cannot be split under the settings, or the
            membership was declared and so cannot be rebuilt.
    """
    if plan.seed is None or plan.held_out_fraction is None:
        raise ContractError("a declared membership cannot be rebuilt from settings")
    rebuilt = build_split(
        unit_ids_by_subject,
        held_out_fraction=plan.held_out_fraction,
        seed=plan.seed,
        mode=plan.mode,
    )
    if rebuilt != plan:
        moved = set(rebuilt.held_out_ids) ^ set(plan.held_out_ids)
        moved |= set(rebuilt.calibration_ids) ^ set(plan.calibration_ids)
        raise SplitLeakError(
            f"recorded split differs from its settings for {sorted(moved)[:5]}"
        )


def _checked_units(
    unit_ids_by_subject: Mapping[str, Sequence[str]],
) -> dict[str, tuple[str, ...]]:
    if not isinstance(unit_ids_by_subject, Mapping) or not unit_ids_by_subject:
        raise ContractError("unit_ids_by_subject must be a non-empty mapping")
    units: dict[str, tuple[str, ...]] = {}
    seen: set[str] = set()
    for subject, value in unit_ids_by_subject.items():
        require_text(subject, "subject id")
        ids = require_text_tuple(value, f"units of {subject!r}")
        if not ids:
            raise ContractError(f"subject {subject!r} has no units")
        if len(set(ids)) != len(ids) or not seen.isdisjoint(ids):
            raise ContractError(f"unit ids of subject {subject!r} are not unique")
        seen.update(ids)
        units[subject] = ids
    return units


def _held_out_part(
    items: Iterable[str], fraction: float, seed: int, group: str
) -> list[str]:
    """Return the first ``ceil(fraction * n)`` items in seeded hash order."""
    ordered = sorted(
        items,
        key=lambda item: (hashlib.sha256(f"{seed}:{item}".encode()).hexdigest(), item),
    )
    # Exact decimal arithmetic: in floats 0.07 * 100 exceeds 7 and would give 8.
    count = math.ceil(Fraction(repr(fraction)) * len(ordered))
    if count >= len(ordered):
        raise ContractError(
            f"{group} has {len(ordered)} member(s); holding out {count} leaves "
            "none for calibration"
        )
    return ordered[:count]
