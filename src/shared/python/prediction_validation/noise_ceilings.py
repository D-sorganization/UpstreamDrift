"""The registered noise ceilings: where they come from and what they say (#17175).

A ceiling is a number that the owner decides, and nothing in this repository knows the
right one. Two mistakes in it are easy: another unit, and a guess far above the noise.
Four things make them harder.

- A ceiling typed on the command line carries its unit (:func:`typed_ceiling`).
- A ceiling that no study could exceed is refused (:func:`unbinding_ceilings`).
- Every command that handles a ceiling shows it in a second, familiar unit and as a
  share of the plausible range of its quantity (:func:`ceiling_lines`).
- The document says whether the ceilings were computed from pilot repeat blocks or
  typed by a person (:class:`NoiseCeilingBasis`).

None of these can tell a ceiling that is a few times too large from a right one.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Final, Self

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.outcome_chain_stages import (
    RAD_S_PER_RPM,
)
from src.shared.python.prediction_validation.plausible_values import PlausibleRange
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    ContractRecord,
    plain_number,
    require_finite,
    require_positive,
    require_sha256,
)

__all__ = [
    "BY_HAND",
    "MAX_CEILING_FACTOR",
    "PILOT",
    "UNDECIDED",
    "NoiseCeilingBasis",
    "ceiling_facts",
    "ceiling_lines",
    "familiar",
    "missing_ceilings",
    "require_ceiling_factor",
    "typed_ceiling",
    "unbinding_ceilings",
]

UNDECIDED: Final = "undecided"
BY_HAND: Final = "entered_by_hand"
PILOT: Final = "pilot_repeat_blocks"

#: Largest admitted ratio of a ceiling to the noise of the pilot. With 12 repeat blocks
#: in the pilot and in the study, 3 times the pilot's noise blocks one of seven honest
#: quantities in 0.2 % of studies (test_pilot_ceiling_costs.py), so nothing honest needs
#: more. It can be 4 times the true noise and stops gross errors only.
MAX_CEILING_FACTOR: Final = 3.0
_FACTOR_ROUNDING: Final = 1e-9

#: Unit that launch monitors and people use, and its size in the SI unit.
_FAMILIAR: Final[Mapping[str, tuple[str, float]]] = MappingProxyType(
    {
        "m/s": ("mph", 0.44704),
        "rad": ("deg", math.pi / 180.0),
        "rad/s": ("rpm", RAD_S_PER_RPM),
        "m": ("yd", 0.9144),
    }
)


def require_ceiling_factor(value: object) -> float:
    """Return a factor from 1 to :data:`MAX_CEILING_FACTOR`.

    Raises:
        ContractError: If it is anything else.
    """
    factor = require_finite(value, "the ceiling factor")
    if not 1.0 <= factor <= MAX_CEILING_FACTOR:
        raise ContractError(
            f"the ceiling factor must lie between 1 and {MAX_CEILING_FACTOR:g}, got "
            f"{factor:g}: below 1 an honest study is blocked more often than not, and "
            "a ceiling far above the noise stops nothing"
        )
    return factor


@dataclass(frozen=True)
class NoiseCeilingBasis(ContractRecord):
    """How the noise ceilings of a pre-registration were found.

    Attributes:
        source: :data:`UNDECIDED`, :data:`BY_HAND` or :data:`PILOT`.
        factor: The owner's ratio of every ceiling to the noise of the pilot.
        pilot_noise_sd: Standard deviation of a null change of the pilot, by quantity,
            in SI units.
        pilot_digest: Digest of the pilot's calibration records. A study may not use
            the same records again.

    The last three are ``None`` unless the source is :data:`PILOT`.
    """

    _optional: ClassVar[tuple[str, ...]] = ("factor", "pilot_noise_sd", "pilot_digest")

    source: str
    factor: float | None
    pilot_noise_sd: Mapping[str, float] | None = field(hash=False)
    pilot_digest: str | None

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        if self.source not in (UNDECIDED, BY_HAND, PILOT):
            raise ContractError(
                f"the source of the noise ceilings must be {UNDECIDED!r}, {BY_HAND!r} "
                f"or {PILOT!r}, got {self.source!r}"
            )
        if self.source != PILOT:
            stated = [n for n in self._optional if getattr(self, n) is not None]
            if stated:
                raise ContractError(
                    f"{', '.join(stated)} must be null unless the noise ceilings come "
                    "from a pilot"
                )
            return
        noise = self.pilot_noise_sd
        if not isinstance(noise, Mapping) or not noise:
            raise ContractError("pilot_noise_sd must map quantities to the pilot noise")
        self._normalise(
            factor=require_ceiling_factor(self.factor),
            pilot_noise_sd=MappingProxyType(
                {
                    name: require_positive(noise[name], f"pilot_noise_sd[{name!r}]")
                    for name in sorted(noise)
                }
            ),
            pilot_digest=require_sha256(self.pilot_digest, "pilot_digest"),
        )

    @classmethod
    def from_pilot(cls, noise: Mapping[str, float], factor: float, digest: str) -> Self:
        """Return the basis of ceilings that are ``factor`` times ``noise``."""
        return cls(PILOT, factor, noise, digest)

    @classmethod
    def without_pilot(cls, *, decided: bool) -> Self:
        """Return the basis of ceilings that a person typed, or of none."""
        return cls(BY_HAND if decided else UNDECIDED, None, None, None)

    @classmethod
    def of(cls, value: object) -> Self:
        """Return a basis that is a record already or its document."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ContractError(f"noise_ceiling_basis must be an object, got {value!r}")
        return cls.from_dict(value)

    def ceilings(self) -> dict[str, float]:
        """Return the ceilings of a pilot by quantity; empty for another source."""
        if self.factor is None or self.pilot_noise_sd is None:
            return {}
        return {name: self.factor * sd for name, sd in self.pilot_noise_sd.items()}

    def restricted(self, quantities: Iterable[str]) -> Self:
        """Return the basis for some of the quantities."""
        if self.source != PILOT or self.pilot_noise_sd is None:
            return self
        noise = {name: self.pilot_noise_sd[name] for name in quantities}
        return type(self)(self.source, self.factor, noise, self.pilot_digest)

    def check(self, ceilings: Mapping[str, float | None]) -> None:
        """Refuse ceilings that did not come about as stated.

        Raises:
            ContractError: If a ceiling is there although the source is undecided, or
                is not the stated multiple of the pilot noise.
        """
        if self.source == UNDECIDED:
            entered = [name for name, value in ceilings.items() if value is not None]
            if entered:
                raise ContractError(
                    f"max_noise_sd has a value for {', '.join(entered)}, but "
                    f"noise_ceiling_basis says {UNDECIDED!r}; enter ceilings with "
                    "pin-split, which records where they come from"
                )
        if self.source != PILOT:
            return
        expected = self.ceilings()
        if set(expected) != set(ceilings):
            raise ContractError("pilot_noise_sd and max_noise_sd name other quantities")
        for name, value in expected.items():
            stated = ceilings[name]
            if stated is None or not math.isclose(
                stated, value, rel_tol=_FACTOR_ROUNDING
            ):
                raise ContractError(
                    f"max_noise_sd of {name} is not {self.factor:g} times the noise of "
                    "the pilot, as noise_ceiling_basis says"
                )

    def sentence(self) -> str:
        """Return in words where the ceilings come from."""
        if self.source == PILOT:
            return (
                f"{self.factor:g} times the noise of pilot repeat blocks (records "
                f"digest {self.pilot_digest})"
            )
        if self.source == BY_HAND:
            return "entered by hand; no pilot stands behind them"
        return "not decided"


def typed_ceiling(quantity: str, text: str) -> float:
    """Return a ceiling that a person typed with its unit, in the registered unit.

    ``15rad/s`` and ``143rpm`` are ceilings of a back spin. The unit is the registered
    one of the quantity or the familiar one that every ceiling is shown in.

    Raises:
        ContractError: If the quantity is unknown, the unit is missing or belongs to
            another quantity, or the number is not a plain one.
    """
    if quantity not in SCORED_QUANTITIES:
        raise ContractError(f"{quantity!r} is not a scored quantity")
    unit = SCORED_QUANTITIES[quantity]
    other, size = _FAMILIAR[unit]
    sizes = {unit: 1.0, other: size}
    known = {*_FAMILIAR, *(name for name, _ in _FAMILIAR.values())}
    # The longest one, because "rpm" ends with "m" too.
    stated = max((u for u in known if text.endswith(u)), key=len, default="")
    if stated not in sizes:
        problem = f"{stated} is no unit of it" if stated else "it states no known unit"
        raise ContractError(
            f"{quantity} {text[:40]!r}: {problem}; write the number and its unit "
            f"without a space, in {unit} or {other}"
        )
    try:
        return plain_number(text.removesuffix(stated)) * sizes[stated]
    except ValueError as exc:
        raise ContractError(f"{quantity} {text[:40]!r}: {exc}") from exc


def missing_ceilings(ceilings: Mapping[str, float | None]) -> str | None:
    """Return which ceilings are missing before signing, or ``None``."""
    missing = [name for name, value in ceilings.items() if value is None]
    if not missing:
        return None
    return (
        f"paired_study.max_noise_sd is null for {', '.join(missing)}; decide every "
        "noise ceiling before signing (step 3 of the paired study runbook)"
    )


def unbinding_ceilings(
    ceilings: Mapping[str, float | None], ranges: Mapping[str, PlausibleRange]
) -> str | None:
    """Return which ceilings no study could exceed, or ``None``.

    Every admitted value lies in its plausible range, so the means of two visits differ
    by at most the width of that range. The noise is the root of the mean square of such
    differences and therefore at most the width too. It reaches the width if every
    repeat block jumps from one end to the other, so no smaller bound holds for every
    study.
    """
    unbinding = [
        f"{name} ({value:g} {SCORED_QUANTITIES[name]}, its range is "
        f"{ranges[name].width:g} wide)"
        for name, value in ceilings.items()
        if value is not None and value >= ranges[name].width
    ]
    if not unbinding:
        return None
    return (
        f"the noise ceiling can never be exceeded for {', '.join(unbinding)}: the "
        "noise of a change cannot be larger than the width of the plausible range. A "
        "ceiling is a standard deviation in SI units"
    )


def familiar(value: float, unit: str) -> str:
    """Return ``value`` with its SI unit and, in brackets, a familiar one."""
    text = f"{value:.4g} {unit}"
    if unit not in _FAMILIAR:
        return text
    name, size = _FAMILIAR[unit]
    return f"{text} ({value / size:.4g} {name})"


def ceiling_facts(
    ceilings: Mapping[str, float | None], ranges: Mapping[str, PlausibleRange]
) -> dict[str, dict[str, Any]]:
    """Return every ceiling with its unit and its share of the plausible range."""
    return {
        name: {
            "ceiling": value,
            "unit": SCORED_QUANTITIES[name],
            "share_of_range": None if value is None else value / ranges[name].width,
        }
        for name, value in ceilings.items()
    }


def ceiling_lines(
    ceilings: Mapping[str, float | None],
    ranges: Mapping[str, PlausibleRange],
    basis: NoiseCeilingBasis,
) -> list[str]:
    """Return every ceiling as a person should read it before signing.

    The lines hold each value in the unit it is registered in, in the unit that launch
    monitors print, and as a share of the width of the plausible range.
    """
    lines = [f"noise ceilings: {basis.sentence()}"]
    for name, value in ceilings.items():
        unit, allowed = SCORED_QUANTITIES[name], ranges[name]
        if value is None:
            lines.append(f"noise ceiling {name}: not decided, in {unit}")
            continue
        share = 100.0 * value / allowed.width
        lines.append(
            f"noise ceiling {name}: {familiar(value, unit)}, {share:.2g} % of the "
            f"width of its plausible range, {allowed.lowest:g} to {allowed.highest:g} "
            f"{unit}"
        )
    return lines
