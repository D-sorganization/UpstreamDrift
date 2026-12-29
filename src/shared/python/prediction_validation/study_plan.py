"""Signed plan of the paired shaft study (epic #17175, MPL-12).

The plan fixes every shot that must exist before the first one is hit: golfers,
shafts with the digests of their bench records, instruments, epochs and blocks.
Its body digest excludes the sign-off block, as in the pre-registration.

A block that contains a held-out shaft is a *scored* block and all its shots are
held out, the reference shaft's included. Every other block is a *calibration*
block. One with two visits to the reference shaft is a *repeat* block: the change
between those visits is truly zero, which measures the noise of a scored change.

An epoch is the interval between two events that can move an instrument's zero
or gain, so its blocks are consecutive in the plan, which lists blocks in the
order they are run.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import groupby
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Final, Self
from urllib.parse import quote

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
)
from src.shared.python.prediction_validation.measurement import (
    MIN_SHOTS_PER_CONDITION,
    cell_unit_id,
)
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    RungRule,
)
from src.shared.python.prediction_validation.schema_validation import (
    validate_document,
)
from src.shared.python.prediction_validation.sign_off import (
    SignedRecord,
    SignOff,
    read_signed_document,
    with_signature,
)
from src.shared.python.prediction_validation.split import SplitPlan, declared_split
from src.shared.python.prediction_validation.study_design import (
    DesignCheck,
    MinimumCheck,
    PairedStudyDesign,
    block_order,
    block_order_digest,
)
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    EvidenceRung,
    SplitRole,
    is_scorable_quantity,
    require_count,
    require_enum,
    require_positive,
    require_records,
    require_sha256,
    require_text,
    require_text_tuple,
)

__all__ = [
    "BLOCK_CLUSTER",
    "MAX_VISITS",
    "SCORED_UNIT",
    "STUDY_PLAN_SCHEMA_NAME",
    "BlockPlan",
    "EpochPlan",
    "InstrumentChannel",
    "InstrumentPlan",
    "Observation",
    "ShaftPlan",
    "ShaftRole",
    "StudyPlan",
    "load_study_plan",
    "paired_split",
    "signed_study_plan",
]

STUDY_PLAN_SCHEMA_NAME: Final = "prediction-study-plan-v1"
#: The only scored unit a plan of this form produces.
SCORED_UNIT: Final = "block_by_held_out_shaft"
#: Registered cluster rule for a study with one golfer.
BLOCK_CLUSTER: Final = "block"
_SUBJECT_CLUSTER: Final = "subject"
#: Visits to one shaft in one block.
MAX_VISITS: Final = 2


class ShaftRole(StrEnum):
    """What a shaft is used for."""

    REFERENCE = "reference"
    CALIBRATION = "calibration"
    HELD_OUT = "held_out"


class Observation(StrEnum):
    """Whether an instrument observes a quantity or computes it from a model.

    Comparing a prediction with a derived quantity compares two models, for
    example the carry distance of a launch monitor that does not see the landing.
    """

    DIRECT = "direct"
    DERIVED = "derived"


@dataclass(frozen=True)
class ShaftPlan(ContractRecord):
    """One shaft: serial number, role and digest of its bench record."""

    shaft_id: str
    role: ShaftRole
    bench_record_digest: str

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        require_text(self.shaft_id, "shaft_id")
        self._normalise(role=require_enum(ShaftRole, self.role, "role"))
        require_sha256(
            self.bench_record_digest, f"bench_record_digest of {self.shaft_id}"
        )


@dataclass(frozen=True)
class InstrumentChannel(ContractRecord):
    """How one instrument reports one quantity.

    Attributes:
        observation: ``direct`` or ``derived``.
        shot_sd: Per-shot standard deviation of the instrument in SI units, or
            ``None`` if unknown. It is recorded, not used: the noise of a
            measured change comes from the repeat blocks.
        shot_sd_source: Where that number is from; given exactly when it is.
    """

    observation: Observation
    shot_sd: float | None
    shot_sd_source: str | None

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        self._normalise(
            observation=require_enum(Observation, self.observation, "observation")
        )
        if (self.shot_sd is None) != (self.shot_sd_source is None):
            raise ContractError("shot_sd and shot_sd_source must be given together")
        if self.shot_sd is not None:
            self._normalise(shot_sd=require_positive(self.shot_sd, "shot_sd"))
            require_text(self.shot_sd_source, "shot_sd_source")


@dataclass(frozen=True)
class InstrumentPlan(ContractRecord):
    """One instrument and how it reports each quantity."""

    instrument_id: str
    channels: Mapping[str, InstrumentChannel]

    def __post_init__(self) -> None:
        """Validate and freeze the fields."""
        require_text(self.instrument_id, "instrument_id")
        if not isinstance(self.channels, Mapping) or not self.channels:
            raise ContractError(f"{self.instrument_id}: channels must not be empty")
        for name, channel in self.channels.items():
            if not is_scorable_quantity(name):
                raise ContractError(f"{name!r} is not a scored quantity")
            if not isinstance(channel, InstrumentChannel):
                raise ContractError(f"{name}: not an InstrumentChannel")
        self._normalise(channels=MappingProxyType(dict(self.channels)))

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        channels = {
            name: InstrumentChannel.from_dict(channel)
            for name, channel in values["channels"].items()
        }
        return {**values, "channels": channels}


@dataclass(frozen=True)
class EpochPlan(ContractRecord):
    """Interval between two events that can move an instrument's zero or gain.

    Set-up, alignment, relocation and a power cycle all end an epoch.
    """

    epoch_id: str
    instrument_id: str

    def __post_init__(self) -> None:
        """Validate the fields."""
        require_text(self.epoch_id, "epoch_id")
        require_text(self.instrument_id, "instrument_id")


@dataclass(frozen=True)
class BlockPlan(ContractRecord):
    """One block: a golfer hits a sequence of shafts inside one epoch.

    Attributes:
        block_id: Identifier of the block.
        epoch_id: The one epoch the block lies in.
        golfer_id: Who hits it.
        shaft_sequence: Shafts in the order they are hit. Only the reference shaft
            may occur twice, and only in a calibration block.
        shots_per_shaft: Shots in one visit to a shaft, warm-up included.
        warm_up_shots: How many of the first shots of a visit are dropped.
    """

    block_id: str
    epoch_id: str
    golfer_id: str
    shaft_sequence: tuple[str, ...]
    shots_per_shaft: int
    warm_up_shots: int

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        for name in ("block_id", "epoch_id", "golfer_id"):
            require_text(getattr(self, name), name)
        shafts = require_text_tuple(self.shaft_sequence, "shaft_sequence")
        if not shafts or max(Counter(shafts).values()) > MAX_VISITS:
            raise ContractError(
                f"{self.block_id}: a block needs shafts, each hit at most {MAX_VISITS} "
                "times"
            )
        self._normalise(
            shaft_sequence=shafts,
            shots_per_shaft=require_count(self.shots_per_shaft, "shots_per_shaft", 1),
            warm_up_shots=require_count(self.warm_up_shots, "warm_up_shots", 0),
        )

    @property
    def kept_shots(self) -> int:
        """Shots per visit that are not warm-up."""
        return self.shots_per_shaft - self.warm_up_shots

    @property
    def visits(self) -> tuple[tuple[str, int], ...]:
        """``(shaft, visit)`` in the order they are hit; the first visit is 0."""
        order = self.shaft_sequence
        return tuple((s, order[:i].count(s)) for i, s in enumerate(order))

    def _ids(self, shaft_id: str, visit: int, indices: range) -> tuple[str, ...]:
        prefix = "/".join(quote(part, safe="") for part in (self.block_id, shaft_id))
        start = visit * self.shots_per_shaft
        return tuple(f"{prefix}/{start + index:03d}" for index in indices)

    def shot_ids(self, shaft_id: str, visit: int = 0) -> tuple[str, ...]:
        """Return the ids of the kept shots of one visit, in order.

        An id is ``<block>/<shaft>/<index>`` with both names percent-encoded. The
        index counts the shots with this shaft in this block from 000, warm-up
        included, and runs on in a second visit. A measurement record of the shot is
        called ``<shot id>#<quantity>``.
        """
        kept = range(self.warm_up_shots, self.shots_per_shaft)
        return self._ids(shaft_id, visit, kept)

    def warm_up_ids(self, shaft_id: str, visit: int = 0) -> tuple[str, ...]:
        """Return the ids of the dropped shots of one visit."""
        return self._ids(shaft_id, visit, range(self.warm_up_shots))


def paired_split(golfer_ids: Iterable[str], shafts: Sequence[ShaftPlan]) -> SplitPlan:
    """Return the split of a paired study: whole shafts are held out.

    It depends on the golfer and shaft ids and the shaft roles only, so its
    ``split_digest`` can be pinned in the pre-registration before the plan, which
    cites the pre-registration, is finished.
    """
    cells: dict[bool, list[str]] = {True: [], False: []}
    for golfer in golfer_ids:
        for shaft in shafts:
            held_out = shaft.role is ShaftRole.HELD_OUT
            cells[held_out].append(cell_unit_id(golfer, shaft.shaft_id))
    return declared_split(cells[False], cells[True])


def _require_unique(names: Iterable[str], what: str) -> None:
    repeated = [name for name, count in Counter(names).items() if count > 1]
    if repeated:
        raise ContractError(f"{what} are repeated: {sorted(repeated)}")


@dataclass(frozen=True)
class StudyPlan(SignedRecord):
    """Everything a paired shaft study fixes before collection.

    Attributes:
        study_id: Identifier of the study.
        protocol_id: Protocol of the pre-registration.
        preregistration_digest: Body digest of that pre-registration.
        golfers: Pseudonymous ids.
        head_id: The one head fitted to every shaft.
        shafts: One reference shaft, any calibration shafts and the held-out ones.
        instruments: Instruments with what each observes directly.
        epochs: Instrument epochs.
        blocks: Blocks in the order they are run.
        scored_shots_per_shaft: Shots averaged per visit in a scored block: the
            first valid ones after warm-up. Further shots are spares.
        randomisation_seed: Seed of the shaft order in the scored blocks.
        block_order_digest: :func:`~.study_design.block_order_digest` of
            :attr:`design`.
        sign_off: The only block outside :meth:`body_digest`.

    Raises:
        ContractError: If the parts contradict each other.
    """

    schema: ClassVar[str] = "ud-prediction-study-plan/v1"
    document_kind: ClassVar[str] = "study plan"
    name_field: ClassVar[str] = "study_id"

    study_id: str
    protocol_id: str
    preregistration_digest: str
    golfers: tuple[str, ...]
    head_id: str
    shafts: tuple[ShaftPlan, ...]
    instruments: tuple[InstrumentPlan, ...]
    epochs: tuple[EpochPlan, ...]
    blocks: tuple[BlockPlan, ...]
    scored_shots_per_shaft: int
    randomisation_seed: int
    block_order_digest: str

    def __post_init__(self) -> None:
        """Validate the fields and how they refer to each other."""
        for name in ("study_id", "protocol_id", "head_id"):
            require_text(getattr(self, name), name)
        require_sha256(self.preregistration_digest, "preregistration_digest")
        require_sha256(self.block_order_digest, "block_order_digest")
        if not isinstance(self.sign_off, SignOff):
            raise ContractError("sign_off must be a SignOff")
        self._normalise(
            golfers=require_text_tuple(self.golfers, "golfers"),
            shafts=require_records(self.shafts, ShaftPlan, "shafts"),
            instruments=require_records(
                self.instruments, InstrumentPlan, "instruments"
            ),
            epochs=require_records(self.epochs, EpochPlan, "epochs"),
            blocks=require_records(self.blocks, BlockPlan, "blocks"),
            scored_shots_per_shaft=require_count(
                self.scored_shots_per_shaft,
                "scored_shots_per_shaft",
                MIN_SHOTS_PER_CONDITION,
            ),
            randomisation_seed=require_count(
                self.randomisation_seed, "randomisation_seed", 0
            ),
        )
        self._check_names()
        self._check_epochs()
        self._check_blocks()
        self._check_order()

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Self:
        """Build the plan from a JSON document; the sign-off is not verified.

        Raises:
            ContractError: If the document violates the schema or a rule here.
        """
        validate_document(STUDY_PLAN_SCHEMA_NAME, document)
        return super().from_dict(document)

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return values | {
            "shafts": ShaftPlan._decode_many(values["shafts"], "shafts"),
            "instruments": InstrumentPlan._decode_many(
                values["instruments"], "instruments"
            ),
            "epochs": EpochPlan._decode_many(values["epochs"], "epochs"),
            "blocks": BlockPlan._decode_many(values["blocks"], "blocks"),
            "sign_off": SignOff.from_dict(values["sign_off"]),
        }

    def _check_names(self) -> None:
        _require_unique(self.golfers, "golfers")
        _require_unique((s.shaft_id for s in self.shafts), "shafts")
        _require_unique((i.instrument_id for i in self.instruments), "instruments")
        _require_unique((e.epoch_id for e in self.epochs), "epochs")
        _require_unique((b.block_id for b in self.blocks), "blocks")
        roles = Counter(shaft.role for shaft in self.shafts)
        if roles[ShaftRole.REFERENCE] != 1 or roles[ShaftRole.HELD_OUT] < 1:
            raise ContractError(
                "a plan needs exactly one reference shaft and at least one held-out "
                f"shaft, got {dict(roles)}"
            )

    def _check_epochs(self) -> None:
        known = {item.instrument_id for item in self.instruments}
        for epoch in self.epochs:
            if epoch.instrument_id not in known:
                raise ContractError(f"{epoch.epoch_id}: unknown instrument")
        epochs = {epoch.epoch_id for epoch in self.epochs}
        runs = [name for name, _ in groupby(block.epoch_id for block in self.blocks)]
        if set(runs) != epochs:
            raise ContractError(
                f"epochs and blocks disagree: {sorted(set(runs) ^ epochs)}"
            )
        # An epoch that resumes after another one would cross the event between.
        _require_unique(runs, "epochs, which must be consecutive blocks,")

    def _check_blocks(self) -> None:
        shafts = {shaft.shaft_id for shaft in self.shafts}
        for block in self.blocks:
            if block.golfer_id not in self.golfers:
                raise ContractError(f"{block.block_id}: unknown golfer")
            unknown = set(block.shaft_sequence) - shafts
            if unknown:
                raise ContractError(
                    f"{block.block_id}: unknown shafts {sorted(unknown)}"
                )
            if block.kept_shots < self.scored_shots_per_shaft:
                raise ContractError(
                    f"{block.block_id}: {block.kept_shots} shots after warm-up, "
                    f"fewer than the {self.scored_shots_per_shaft} that are scored"
                )
            again = {shaft for shaft, visit in block.visits if visit}
            if again and (again, self.role_of(block)) != (
                {self.reference_shaft_id},
                SplitRole.CALIBRATION,
            ):
                raise ContractError(
                    f"{block.block_id}: only the reference shaft may be hit twice, and "
                    f"only in a calibration block, got {sorted(again)}"
                )
        fitted = {s.shaft_id for s in self.shafts if s.role is not ShaftRole.HELD_OUT}
        for golfer in self.golfers:
            own = [b for b in self.calibration_blocks if b.golfer_id == golfer]
            hit = {shaft for block in own for shaft in block.shaft_sequence}
            if hit != fitted:
                raise ContractError(
                    f"golfer {golfer} has no calibration block on "
                    f"{sorted(fitted - hit)}"
                )
            if not any(b.golfer_id == golfer for b in self.scored_blocks):
                raise ContractError(f"golfer {golfer} has no scored block")

    def _check_order(self) -> None:
        design = self.design
        if len({block.shots_per_shaft for block in self.scored_blocks}) != 1:
            raise ContractError("scored blocks must plan the same number of shots")
        planned = tuple(block.shaft_sequence for block in self.scored_blocks)
        if planned != block_order(design):
            raise ContractError(
                "the shaft order of the scored blocks is not the one the "
                "randomisation seed gives"
            )
        if self.block_order_digest != block_order_digest(design):
            raise ContractError("block_order_digest is not that of the design")

    @property
    def reference_shaft_id(self) -> str:
        """The shaft every change is measured against."""
        (name,) = (s.shaft_id for s in self.shafts if s.role is ShaftRole.REFERENCE)
        return name

    @property
    def held_out_shaft_ids(self) -> tuple[str, ...]:
        """Shafts whose effect is predicted, in plan order."""
        return tuple(s.shaft_id for s in self.shafts if s.role is ShaftRole.HELD_OUT)

    def role_of(self, block: BlockPlan) -> SplitRole:
        """Return the split role of every shot of ``block``."""
        scored = set(block.shaft_sequence) & set(self.held_out_shaft_ids)
        return SplitRole.HELD_OUT if scored else SplitRole.CALIBRATION

    def blocks_of(self, role: SplitRole) -> tuple[BlockPlan, ...]:
        """Return the blocks of one split role, in plan order."""
        return tuple(block for block in self.blocks if self.role_of(block) is role)

    @property
    def warm_up_ids(self) -> frozenset[str]:
        """Every shot that is dropped by its place in the visit, of both roles."""
        return frozenset(
            shot
            for block in self.blocks
            for shaft, visit in block.visits
            for shot in block.warm_up_ids(shaft, visit)
        )

    @property
    def scored_blocks(self) -> tuple[BlockPlan, ...]:
        """Blocks with held-out shafts."""
        return self.blocks_of(SplitRole.HELD_OUT)

    @property
    def calibration_blocks(self) -> tuple[BlockPlan, ...]:
        """Blocks without a held-out shaft."""
        return self.blocks_of(SplitRole.CALIBRATION)

    @property
    def repeat_blocks(self) -> tuple[BlockPlan, ...]:
        """Calibration blocks with two visits to the reference shaft.

        Each gives one null change per quantity, hence one degree of freedom.
        """
        reference = self.reference_shaft_id
        return tuple(
            block
            for block in self.calibration_blocks
            if block.shaft_sequence.count(reference) == MAX_VISITS
        )

    @property
    def design(self) -> PairedStudyDesign:
        """The scored blocks as a design that fixes their shaft order."""
        reference = self.reference_shaft_id
        scored = self.scored_blocks
        return PairedStudyDesign(
            shaft_ids=(reference, *self.held_out_shaft_ids),
            blocks=len(scored),
            shots_per_shaft_per_block=scored[0].shots_per_shaft,
            seed=self.randomisation_seed,
            calibration_shaft=reference,
        )

    @property
    def split(self) -> SplitPlan:
        """The declared split; its digest does not depend on the pre-registration."""
        return paired_split(self.golfers, self.shafts)

    @property
    def targets(self) -> tuple[tuple[str, str], ...]:
        """``(golfer, held-out shaft)`` pairs, in the order receipts are sealed."""
        return tuple(
            (golfer, shaft)
            for golfer in self.golfers
            for shaft in self.held_out_shaft_ids
        )

    @property
    def planned_units(self) -> int:
        """Scored units per quantity if no shot is lost."""
        return len(self.scored_blocks) * len(self.held_out_shaft_ids)

    @property
    def population(self) -> str:
        """Who and what a claim from this study covers: the sample, no more."""
        return (
            f"golfers {', '.join(self.golfers)} with head {self.head_id}, reference "
            f"shaft {self.reference_shaft_id} and shafts "
            f"{', '.join(self.held_out_shaft_ids)} of study {self.study_id}"
        )

    def instrument_of(self, block: BlockPlan) -> InstrumentPlan:
        """Return the instrument of the block's epoch."""
        names = {epoch.epoch_id: epoch.instrument_id for epoch in self.epochs}
        wanted = names[block.epoch_id]
        (found,) = (i for i in self.instruments if i.instrument_id == wanted)
        return found

    def verify_against(self, preregistration: PreRegistration) -> None:
        """Refuse a plan that is not registered under ``preregistration``.

        The plan may be stricter than the registered minimums, never looser.

        Raises:
            PreRegistrationError: If either sign-off block is invalid, the plan
                cites another document, its split is not the pinned one, a noise
                ceiling is not decided, or it is smaller than the registered minimums.
        """
        self.verify_pin()
        preregistration.verify_pin()
        cited = (self.protocol_id, self.preregistration_digest)
        if cited != (preregistration.protocol_id, preregistration.body_digest()):
            raise PreRegistrationError(
                f"study plan {self.study_id} cites another pre-registration"
            )
        rung = preregistration.rungs[EvidenceRung.PAIRED_STUDY.value]
        if rung.split_digest is None:
            raise PreRegistrationError(
                "the pre-registration does not pin the declared split plan"
            )
        if rung.split_digest != self.split.split_digest:
            raise PreRegistrationError(
                "the split of the study plan is not the one the pre-registration pins"
            )
        open_ceilings = preregistration.ceiling_problem()
        if open_ceilings is not None:
            raise PreRegistrationError(open_ceilings)
        self._check_cluster_rule(rung)
        self._check_instruments(preregistration)
        self._check_minimums(preregistration)

    def _check_cluster_rule(self, rung: RungRule) -> None:
        """Refuse blocks of several golfers as clusters, and one golfer as one."""
        expected = BLOCK_CLUSTER if len(self.golfers) == 1 else _SUBJECT_CLUSTER
        if (rung.scored_unit, rung.cluster) != (SCORED_UNIT, expected):
            raise PreRegistrationError(
                f"a plan with {len(self.golfers)} golfers is scored as "
                f"{SCORED_UNIT!r} clustered by {expected!r}, the pre-registration "
                f"says {rung.scored_unit!r} by {rung.cluster!r}"
            )

    def _check_instruments(self, preregistration: PreRegistration) -> None:
        for instrument in self.instruments:
            silent = set(preregistration.scored_quantities) - set(instrument.channels)
            if silent:
                raise PreRegistrationError(
                    f"instrument {instrument.instrument_id} does not say how it "
                    f"reports {sorted(silent)}"
                )

    def minimums(self, preregistration: PreRegistration) -> DesignCheck:
        """Return the planned counts beside every registered minimum."""
        rung = preregistration.rungs[EvidenceRung.PAIRED_STUDY.value]
        rules = preregistration.paired_study
        blocks = self.scored_blocks
        n_clusters = len(blocks if len(self.golfers) == 1 else self.golfers)
        freedom = "min_null_change_degrees_of_freedom"
        required = rules.min_null_change_degrees_of_freedom
        shots = self.scored_shots_per_shaft
        return DesignCheck(
            (
                MinimumCheck("min_units", rung.min_units, self.planned_units),
                MinimumCheck("min_clusters", rung.min_clusters, n_clusters),
                MinimumCheck(freedom, required, len(self.repeat_blocks)),
                MinimumCheck("min_scored_shots", rules.min_scored_shots, shots),
            )
        )

    def _check_minimums(self, preregistration: PreRegistration) -> None:
        checks = self.minimums(preregistration).checks
        short = [
            f"{check.name} is {check.required}, planned {check.planned}"
            for check in checks
            if not check.met
        ]
        if short:
            raise PreRegistrationError(
                f"study plan {self.study_id} is smaller than registered: "
                f"{'; '.join(short)}"
            )


def load_study_plan(path: Path, preregistration: PreRegistration) -> StudyPlan:
    """Load a plan and verify it against its pre-registration.

    A draft loads; sealing and scoring need a signed one.

    Raises:
        PredictionValidationError: If the file cannot be read or is malformed, or
            :meth:`StudyPlan.verify_against` refuses it.
    """
    plan = StudyPlan.from_dict(read_signed_document(path, StudyPlan.document_kind))
    plan.verify_against(preregistration)
    return plan


def signed_study_plan(
    document: Mapping[str, Any], *, signed_by: str, signed_on: str
) -> dict[str, Any]:
    """Return a signed and pinned copy; any earlier sign-off is replaced.

    For the repository owner, and for building signed fixtures in tests.

    Raises:
        PredictionValidationError: If the document, signer or date is invalid.
    """
    signed = with_signature(
        document,
        StudyPlan.from_dict(document).body_digest(),
        signed_by=signed_by,
        signed_on=signed_on,
    )
    StudyPlan.from_dict(signed).verify_pin()
    return signed
