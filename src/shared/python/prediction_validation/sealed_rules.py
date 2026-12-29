"""The rules every seal of a study used, and what changed between seals (#17175).

Sealing reports the noise of the calibration data. Whoever then changes a noise ceiling
or a registered feature, signs again and seals again has decided with that noise in
view. No held-out value was read, so the study stays confirmatory, but a ceiling that
was raised after its noise was known bounds nothing. Software cannot tell a corrected
mistake from a loosened rule. It writes down what every seal used (:class:`SealEntry`),
and the scorecard and the report say what differs (:class:`RuleChange`).

A seal that was refused because of the noise counts as well, because it reported the
same numbers. What stays unseen: noise that somebody looked at before the first seal,
with ``noise-floor`` for example, and seals in another directory.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final, Self

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.noise_ceilings import NoiseCeilingBasis
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    ContractRecord,
    require_enum,
    require_finite_mapping,
    require_positive,
    require_records,
    require_sha256,
    require_text,
    require_text_tuple,
)

if TYPE_CHECKING:
    from src.shared.python.prediction_validation.preregistration import (
        PreRegistration,
    )

__all__ = ["RuleChange", "RuleChangeKind", "SealEntry", "rule_changes"]


class RuleChangeKind(StrEnum):
    """What differs between the rules of two seals of one study."""

    DOCUMENT = "document_changed"
    CEILING_RAISED = "ceiling_raised"
    CEILING_LOWERED = "ceiling_lowered"
    QUANTITY_REMOVED = "quantity_removed"
    QUANTITY_ADDED = "quantity_added"
    FEATURE_REMOVED = "feature_removed"
    FEATURE_ADDED = "feature_added"


_AFTER: Final = "after an earlier seal of this study had reported the noise of its"
_SENTENCES: Final[Mapping[RuleChangeKind, str]] = {
    RuleChangeKind.DOCUMENT: (
        "The pre-registration was replaced {after} calibration data. The earlier one "
        "has the digest {name}."
    ),
    RuleChangeKind.CEILING_RAISED: (
        "The noise ceiling of {name} was raised from {before} to {later} {unit} "
        "{after} calibration data. Take it that this ceiling bounded nothing."
    ),
    RuleChangeKind.CEILING_LOWERED: (
        "The noise ceiling of {name} was lowered from {before} to {later} {unit} "
        "{after} calibration data."
    ),
    RuleChangeKind.QUANTITY_REMOVED: (
        "The quantity {name} was removed from the registration {after} calibration "
        "data. Its noise ceiling was {before} {unit}."
    ),
    RuleChangeKind.QUANTITY_ADDED: (
        "The quantity {name}, with the noise ceiling {later} {unit}, was added to the "
        "registration {after} calibration data."
    ),
    RuleChangeKind.FEATURE_REMOVED: (
        "The kinematic feature {name} was removed from the registration {after} "
        "calibration data."
    ),
    RuleChangeKind.FEATURE_ADDED: (
        "The kinematic feature {name} was added to the registration {after} "
        "calibration data."
    ),
}
#: Which of the two ceilings a kind of change states.
_BOTH: Final = (RuleChangeKind.CEILING_RAISED, RuleChangeKind.CEILING_LOWERED)
_BEFORE: Final = (*_BOTH, RuleChangeKind.QUANTITY_REMOVED)
_LATER: Final = (*_BOTH, RuleChangeKind.QUANTITY_ADDED)


@dataclass(frozen=True)
class RuleChange(ContractRecord):
    """One difference between the rules of an earlier seal and those of this one.

    Attributes:
        kind: What was changed.
        name: Quantity or feature; for a replaced document the digest of the earlier
            pre-registration.
        before: Noise ceiling of the earlier seal in SI units, where it applies.
        after: Noise ceiling of this seal in SI units, where it applies.
    """

    kind: RuleChangeKind
    name: str
    before: float | None = None
    after: float | None = None

    def __post_init__(self) -> None:
        """Validate that the values belong to the kind of change."""
        kind = require_enum(RuleChangeKind, self.kind, "rule change kind")
        self._normalise(kind=kind, name=require_text(self.name, "rule change name"))
        if kind is RuleChangeKind.DOCUMENT:
            require_sha256(self.name, "rule change name")
        for name, kinds in (("before", _BEFORE), ("after", _LATER)):
            value = getattr(self, name)
            if (value is None) is (kind in kinds):
                raise ContractError(f"{name} does not belong to a {kind.value} change")
            if value is not None:
                self._normalise(**{name: require_positive(value, name)})
        if kind in (*_BEFORE, *_LATER) and self.name not in SCORED_QUANTITIES:
            raise ContractError(f"{self.name!r} is not a scored quantity")
        if self.before is not None and self.after is not None:
            raised = self.after > self.before
            if self.after == self.before or raised is not (
                kind is RuleChangeKind.CEILING_RAISED
            ):
                raise ContractError(f"the ceilings contradict {kind.value}")

    def sentence(self) -> str:
        """Return the change in words."""
        before, later = (
            "" if value is None else f"{value:g}" for value in (self.before, self.after)
        )
        name = self.name
        if self.kind is not RuleChangeKind.DOCUMENT:
            name = " ".join(name.replace("_", " ").split())
        return _SENTENCES[self.kind].format(
            name=name,
            before=before,
            later=later,
            unit=SCORED_QUANTITIES.get(self.name, ""),
            after=_AFTER,
        )


@dataclass(frozen=True)
class SealEntry(ContractRecord):
    """What one run of the sealing used, written to the log of its directory.

    Attributes:
        study_id: Study that was sealed.
        manifest_digest: The seal, or ``None`` for an entry written before the noise
            was shown, whether that run was then blocked, failed or completed.
        preregistration_digest: Body digest of the signed pre-registration.
        export_digests: Digest of every raw export of the study, sorted.
        max_noise_sd: Noise ceiling of every scored quantity in SI units.
        noise_ceiling_basis: Where these ceilings come from.
        kinematic_features: Registered features of the regression baseline.
        rule_changes: What differs from every earlier entry of the same study.
    """

    study_id: str
    manifest_digest: str | None
    preregistration_digest: str
    export_digests: tuple[str, ...]
    max_noise_sd: Mapping[str, float] = field(hash=False)
    noise_ceiling_basis: NoiseCeilingBasis
    kinematic_features: tuple[str, ...]
    rule_changes: tuple[RuleChange, ...] = ()

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        require_text(self.study_id, "study_id")
        if self.manifest_digest is not None:
            require_sha256(self.manifest_digest, "manifest_digest")
        require_sha256(self.preregistration_digest, "preregistration_digest")
        exports = require_text_tuple(self.export_digests, "export_digests")
        for digest in exports:
            require_sha256(digest, "export_digests")
        ceilings = require_finite_mapping(self.max_noise_sd, "max_noise_sd")
        unknown = set(ceilings) - set(SCORED_QUANTITIES)
        if unknown:
            raise ContractError(f"max_noise_sd names {sorted(unknown)}")
        basis = NoiseCeilingBasis.of(self.noise_ceiling_basis)
        basis.check(ceilings)
        self._normalise(
            export_digests=tuple(sorted(set(exports))),
            max_noise_sd=ceilings,
            noise_ceiling_basis=basis,
            kinematic_features=require_text_tuple(
                self.kinematic_features, "kinematic_features"
            ),
            rule_changes=require_records(self.rule_changes, RuleChange, "rule_changes"),
        )

    @classmethod
    def of(
        cls,
        study_id: str,
        preregistration: PreRegistration,
        export_digests: Sequence[str],
        manifest_digest: str | None,
    ) -> Self:
        """Return the entry of a run under ``preregistration``, not yet compared."""
        rules = preregistration.paired_study
        regression = preregistration.kinematic_regression
        return cls(
            study_id=study_id,
            manifest_digest=manifest_digest,
            preregistration_digest=preregistration.body_digest(),
            export_digests=tuple(export_digests),
            max_noise_sd=require_finite_mapping(rules.max_noise_sd, "max_noise_sd"),
            noise_ceiling_basis=rules.noise_ceiling_basis,
            kinematic_features=regression.features,
        )

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        changes = RuleChange._decode_many(values["rule_changes"], "rule_changes")
        return {**values, "rule_changes": changes}

    def is_same_study(self, other: SealEntry) -> bool:
        """Whether both name one study or share a raw export."""
        return self.study_id == other.study_id or not set(
            self.export_digests
        ).isdisjoint(other.export_digests)


def _differences(earlier: SealEntry, now: SealEntry) -> Iterator[RuleChange]:
    """Yield what ``now`` has different from ``earlier``."""
    if earlier.preregistration_digest == now.preregistration_digest:
        return
    yield RuleChange(RuleChangeKind.DOCUMENT, earlier.preregistration_digest)
    old, new = earlier.max_noise_sd, now.max_noise_sd
    for name in sorted({*old, *new}):
        before, after = old.get(name), new.get(name)
        if before is None:
            yield RuleChange(RuleChangeKind.QUANTITY_ADDED, name, None, after)
        elif after is None:
            yield RuleChange(RuleChangeKind.QUANTITY_REMOVED, name, before, None)
        elif after != before:
            raised = after > before
            kind = (
                RuleChangeKind.CEILING_RAISED
                if raised
                else RuleChangeKind.CEILING_LOWERED
            )
            yield RuleChange(kind, name, before, after)
    features, others = earlier.kinematic_features, now.kinematic_features
    for name in sorted(set(features) - set(others)):
        yield RuleChange(RuleChangeKind.FEATURE_REMOVED, name)
    for name in sorted(set(others) - set(features)):
        yield RuleChange(RuleChangeKind.FEATURE_ADDED, name)


def rule_changes(
    entry: SealEntry, earlier: Sequence[SealEntry]
) -> tuple[RuleChange, ...]:
    """Return how the rules of ``entry`` differ from every earlier seal of its study.

    Every earlier entry counts and not only the last one, so that a ceiling cannot be
    raised in two steps with the first step unsaid. Each difference is stated once.
    """
    found = (
        change
        for before in earlier
        if entry.is_same_study(before)
        for change in _differences(before, entry)
    )
    return tuple(dict.fromkeys(found))
