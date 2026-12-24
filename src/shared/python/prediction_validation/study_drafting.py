"""Unsigned study-plan draft of a paired shaft study (epic #17175, MPL-12).

A person describes the study in a few numbers; every block, shaft order and shot
id follows from them and the seed, so the same description gives the same plan.
:class:`~.study_plan.StudyPlan` and ``verify_against`` check what the library
enforces. The rest follows the collection protocol and is listed by
:func:`design_summary`: repeat blocks spread over the session and the three visit
orders used equally often. What is only good practice is printed there as advice.

Nothing here signs: the draft is the owner's to sign.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.study_design import (
    MIN_SHAFTS,
    PairedStudyDesign,
    _shuffled,
    block_order,
    block_order_digest,
)
from src.shared.python.prediction_validation.study_noise import admitted_losses
from src.shared.python.prediction_validation.study_plan import (
    ShaftPlan,
    ShaftRole,
    StudyPlan,
    paired_split,
)
from src.shared.python.prediction_validation.vocabulary import (
    EvidenceRung,
    require_count,
    require_text,
)

__all__ = [
    "REPEAT_PLACEMENTS",
    "StudyDescription",
    "design_summary",
    "draft_plan",
    "registration_problem",
]

#: Repeat blocks among the scored blocks, or before them with the calibration.
REPEAT_PLACEMENTS: Final = ("spread", "first")
_HELD_OUT_MINIMUM: Final = MIN_SHAFTS - 1


@dataclass(frozen=True, kw_only=True)
class StudyDescription:
    """What a person states about a study. Block counts are per golfer.

    Attributes:
        calibration_shaft: Second fitted shaft, or ``None`` to fit on the
            reference shaft alone.
        scored_shots: Shots averaged per visit, after warm-up.
        spare_shots: Further shots per visit that replace excluded ones.
        epoch_ids: Instrument epochs in the order they happen: one for the whole
            study, or the same number for every golfer.
        derived_quantities: Scored quantities the instrument computes rather
            than observes.
        repeat_placement: One of :data:`REPEAT_PLACEMENTS`.
    """

    study_id: str
    golfers: tuple[str, ...]
    head_id: str
    reference_shaft: str
    held_out_shafts: tuple[str, ...]
    calibration_shaft: str | None
    scored_blocks: int
    calibration_blocks: int
    repeat_blocks: int
    scored_shots: int
    spare_shots: int
    warm_up_shots: int
    instrument_id: str
    epoch_ids: tuple[str, ...]
    derived_quantities: tuple[str, ...]
    seed: int
    repeat_placement: str = REPEAT_PLACEMENTS[0]

    def __post_init__(self) -> None:
        """Validate what the plan itself would not name clearly."""
        for name in ("study_id", "head_id", "reference_shaft", "instrument_id"):
            require_text(getattr(self, name), name)
        for name, minimum in (
            ("scored_blocks", 1),
            ("calibration_blocks", 0),
            ("repeat_blocks", 0),
            ("scored_shots", 1),
            ("spare_shots", 0),
            ("warm_up_shots", 0),
            ("seed", 0),
        ):
            require_count(getattr(self, name), name, minimum)
        if not self.golfers or len(set(self.golfers)) != len(self.golfers):
            raise ContractError(f"golfers must be named once each: {self.golfers}")
        if len(self.held_out_shafts) < _HELD_OUT_MINIMUM:
            raise ContractError(
                f"a study needs at least {_HELD_OUT_MINIMUM} held-out shafts, got "
                f"{list(self.held_out_shafts)}"
            )
        names = [shaft for shaft, _ in self.shaft_roles]
        if len(set(names)) != len(names):
            raise ContractError(f"a shaft has one role; named twice in {names}")
        epochs = self.epoch_ids
        if (
            not epochs
            or len(set(epochs)) != len(epochs)
            or (len(epochs) != 1 and len(epochs) % len(self.golfers))
        ):
            raise ContractError(
                "give one epoch id, or the same number of different epoch ids for "
                f"each of {len(self.golfers)} golfers, got {list(epochs)}"
            )
        if self.repeat_placement not in REPEAT_PLACEMENTS:
            raise ContractError(
                f"repeat_placement {self.repeat_placement!r} is not one of "
                f"{list(REPEAT_PLACEMENTS)}"
            )

    @property
    def shaft_roles(self) -> tuple[tuple[str, ShaftRole], ...]:
        """``(shaft, role)``: reference, calibration, then held out."""
        fitted = [(self.reference_shaft, ShaftRole.REFERENCE)]
        if self.calibration_shaft is not None:
            fitted.append((self.calibration_shaft, ShaftRole.CALIBRATION))
        held = ((shaft, ShaftRole.HELD_OUT) for shaft in self.held_out_shafts)
        return (*fitted, *held)


def _repeat_orders(description: StudyDescription) -> list[tuple[str, ...]]:
    """Return one visit order per repeat block of the study, in run order."""
    total = description.repeat_blocks * len(description.golfers)
    reference, other = description.reference_shaft, description.calibration_shaft
    if other is None:
        return [(reference, reference)] * total
    orders = (
        (reference, reference, other),
        (other, reference, reference),
        (reference, other, reference),
    )
    if total % len(orders):
        raise ContractError(
            f"{total} repeat blocks cannot use the {len(orders)} visit orders equally "
            f"often; take a multiple of {len(orders)} over the study"
        )
    found: list[tuple[str, ...]] = []
    for group in range(total // len(orders)):
        key = f"{description.seed}:repeat-{group}"
        found += [orders[int(k)] for k in _shuffled(("0", "1", "2"), key)]
    return found


def _calibration_orders(
    description: StudyDescription, golfer: str
) -> list[tuple[str, ...]]:
    """Return the shaft order of every plain calibration block of a golfer."""
    reference, other = description.reference_shaft, description.calibration_shaft
    if other is None:
        return [(reference,)] * description.calibration_blocks
    orders = ((reference, other), (other, reference))
    first = int(_shuffled(("0", "1"), f"{description.seed}:calibration:{golfer}")[0])
    return [
        orders[(first + index) % len(orders)]
        for index in range(description.calibration_blocks)
    ]


Sequenced = tuple[str, tuple[str, ...]]


def _session(
    description: StudyDescription,
    scored: Sequence[Sequenced],
    repeats: Sequence[Sequenced],
    calibration: Sequence[Sequenced],
) -> list[Sequenced]:
    """Return one golfer's blocks in the order they are run."""
    if description.repeat_placement == "first" or not repeats:
        return [*calibration, *repeats, *scored]
    total = len(scored) + len(repeats)
    slots = {(2 * i + 1) * total // (2 * len(repeats)) for i in range(len(repeats))}
    spread, others = iter(repeats), iter(scored)
    mixed = [next(spread if slot in slots else others) for slot in range(total)]
    return [*calibration, *mixed]


def _blocks(description: StudyDescription) -> list[dict[str, Any]]:
    """Return every block document in run order."""
    orders = block_order(_design(description))
    repeats = _repeat_orders(description)
    shots = (
        description.scored_shots + description.spare_shots + description.warm_up_shots
    )
    per_golfer = len(description.epoch_ids) // len(description.golfers) or 1
    blocks = []
    for index, golfer in enumerate(description.golfers):

        def named(
            kind: str, sequences: Sequence[tuple[str, ...]], golfer: str = golfer
        ) -> list[Sequenced]:
            return [
                (f"{golfer}-{kind}-{number:02d}", sequence)
                for number, sequence in enumerate(sequences, start=1)
            ]

        start, count = index * description.scored_blocks, description.scored_blocks
        repeat_start = index * description.repeat_blocks
        session = _session(
            description,
            named("scored", orders[start : start + count]),
            named("rep", repeats[repeat_start:][: description.repeat_blocks]),
            named("cal", _calibration_orders(description, golfer)),
        )
        first = 0 if len(description.epoch_ids) == 1 else index * per_golfer
        for position, (name, sequence) in enumerate(session):
            epoch = first + position * per_golfer // len(session)
            blocks.append(
                {
                    "block_id": name,
                    "epoch_id": description.epoch_ids[epoch],
                    "golfer_id": golfer,
                    "shaft_sequence": list(sequence),
                    "shots_per_shaft": shots,
                    "warm_up_shots": description.warm_up_shots,
                }
            )
    return blocks


def _design(description: StudyDescription) -> PairedStudyDesign:
    """The design of the scored blocks of all golfers, which fixes their order."""
    return PairedStudyDesign(
        shaft_ids=(description.reference_shaft, *description.held_out_shafts),
        blocks=description.scored_blocks * len(description.golfers),
        shots_per_shaft_per_block=description.scored_shots
        + description.spare_shots
        + description.warm_up_shots,
        seed=description.seed,
        calibration_shaft=description.reference_shaft,
    )


def _instrument(
    description: StudyDescription, preregistration: PreRegistration
) -> dict[str, Any]:
    derived = description.derived_quantities
    channels = {
        name: {
            "observation": "derived" if name in derived else "direct",
            "shot_sd": None,
            "shot_sd_source": None,
        }
        for name in dict.fromkeys((*preregistration.scored_quantities, *derived))
    }
    return {"instrument_id": description.instrument_id, "channels": channels}


def _document(
    description: StudyDescription,
    preregistration: PreRegistration,
    bench_digests: Mapping[str, str],
) -> dict[str, Any]:
    named = [shaft for shaft, _ in description.shaft_roles]
    if set(bench_digests) != set(named):
        raise ContractError(
            "one bench record per shaft is needed: missing or extra records for "
            f"{sorted(set(bench_digests) ^ set(named))}"
        )
    return {
        "schema": StudyPlan.schema,
        "study_id": description.study_id,
        "protocol_id": preregistration.protocol_id,
        "preregistration_digest": preregistration.body_digest(),
        "golfers": list(description.golfers),
        "head_id": description.head_id,
        "shafts": [
            {
                "shaft_id": shaft,
                "role": role.value,
                "bench_record_digest": bench_digests[shaft],
            }
            for shaft, role in description.shaft_roles
        ],
        "instruments": [_instrument(description, preregistration)],
        "epochs": [
            {"epoch_id": epoch, "instrument_id": description.instrument_id}
            for epoch in description.epoch_ids
        ],
        "blocks": _blocks(description),
        "scored_shots_per_shaft": description.scored_shots,
        "randomisation_seed": description.seed,
        "block_order_digest": block_order_digest(_design(description)),
        "sign_off": {
            "status": "draft",
            "signed_by": None,
            "signed_on": None,
            "pinned_digest": None,
        },
    }


def _calibration_freedom(plan: StudyPlan, golfer: str) -> int:
    """Pooled degrees of freedom of one golfer's calibration if no shot is lost."""
    own = [b for b in plan.calibration_blocks if b.golfer_id == golfer]
    shots = sum(len(b.shaft_sequence) * b.kept_shots for b in own)
    return shots - len({shaft for b in own for shaft in b.shaft_sequence})


def _check_calibration(plan: StudyPlan) -> None:
    """Refuse a plan whose calibration could not be fitted even with every shot."""
    # Imported on use: the calibration loads SciPy.
    from src.shared.python.prediction_validation.calibration import (
        _MIN_POOLED_FREEDOM,
    )

    for golfer in plan.golfers:
        freedom = _calibration_freedom(plan, golfer)
        if freedom < _MIN_POOLED_FREEDOM:
            raise ContractError(
                f"golfer {golfer} has {freedom} pooled calibration degrees of freedom "
                f"per quantity, the fit needs {_MIN_POOLED_FREEDOM}; add calibration "
                "blocks or shots"
            )


def _require_registrable(plan: StudyPlan, preregistration: PreRegistration) -> None:
    """Apply every registered check, whether or not the split is pinned yet."""
    preregistration.verify_pin()
    document = preregistration.to_dict()
    document["rungs"][EvidenceRung.PAIRED_STUDY.value]["split_digest"] = paired_split(
        plan.golfers, plan.shafts
    ).split_digest
    document["sign_off"] = dict.fromkeys(document["sign_off"]) | {"status": "draft"}
    pinned = PreRegistration.from_dict(document)
    replace(plan, preregistration_digest=pinned.body_digest()).verify_against(pinned)


def draft_plan(
    description: StudyDescription,
    preregistration: PreRegistration,
    bench_digests: Mapping[str, str],
) -> StudyPlan:
    """Return the unsigned plan of ``description``.

    The plan is checked against every registered rule except that the
    pre-registration has pinned its split, which needs the plan's shafts first;
    see :func:`registration_problem`.

    Args:
        description: What the person states.
        preregistration: Document the plan will cite.
        bench_digests: Digest of the bench record of every shaft.

    Raises:
        PredictionValidationError: If the description cannot make a plan that is
            registrable and follows the protocol.
    """
    document = _document(description, preregistration, bench_digests)
    plan = StudyPlan.from_dict(document)
    _check_calibration(plan)
    _require_registrable(plan, preregistration)
    return plan


def registration_problem(
    plan: StudyPlan, preregistration: PreRegistration
) -> str | None:
    """Return why ``plan-status`` would not verify the plan, or ``None``."""
    try:
        plan.verify_against(preregistration)
    except PreRegistrationError as exc:
        return " ".join(str(exc).split())
    return None


def _golfer_lines(plan: StudyPlan, golfer: str) -> list[str]:
    blocks = [b for b in plan.blocks if b.golfer_id == golfer]
    visits: Counter[str] = Counter()
    shots = 0
    for block in blocks:
        visits.update(block.shaft_sequence)
        shots += len(block.shaft_sequence) * block.shots_per_shaft
    per_shaft = ", ".join(f"{shaft} {count}" for shaft, count in visits.items())
    orders = Counter(
        "-".join(b.shaft_sequence) for b in plan.repeat_blocks if b.golfer_id == golfer
    )
    return [
        f"golfer {golfer}: {len(blocks)} blocks, {sum(visits.values())} visits, "
        f"{shots} shots, warm-up included",
        f"  visits by shaft: {per_shaft}",
        "  repeat visit orders: "
        + (", ".join(f"{k} x{v}" for k, v in sorted(orders.items())) or "none"),
        f"  calibration degrees of freedom: {_calibration_freedom(plan, golfer)} "
        "if no shot is lost (30 needed)",
        "  blocks in run order: " + " ".join(b.block_id for b in blocks),
    ]


def _advice(plan: StudyPlan) -> list[str]:
    """Return what nothing requires but a person may want to change."""
    lines = []
    shared = Counter((b.golfer_id, b.epoch_id) for b in plan.repeat_blocks)
    for (golfer, epoch), count in sorted(shared.items()):
        if count == 1:
            lines.append(
                f"advice: golfer {golfer}, epoch {epoch}: one repeat block. It gives "
                "its degree of freedom, but the published between-block diagnostic "
                "needs two of a golfer in one epoch"
            )
    if all(shaft.role is not ShaftRole.CALIBRATION for shaft in plan.shafts):
        lines.append(
            "advice: without a calibration shaft a repeat block is two reference "
            "visits, so the protocol's three visit orders cannot be used and the "
            "visits are not spaced like those of a scored block"
        )
    return lines


def design_summary(plan: StudyPlan, preregistration: PreRegistration) -> list[str]:
    """Return lines a person checks against the lab schedule."""
    checks = {c.name: c for c in plan.minimums(preregistration).checks}
    freedom = checks["min_null_change_degrees_of_freedom"]
    units, clusters = checks["min_units"], checks["min_clusters"]
    rules = preregistration.paired_study
    spare = min(
        freedom.planned - freedom.required,
        admitted_losses(freedom.planned, rules.min_repeat_block_yield),
    )
    shots = plan.blocks[0]
    lines = [
        f"study {plan.study_id}: seed {plan.randomisation_seed}, "
        f"{shots.shots_per_shaft} shots per visit of which {shots.warm_up_shots} "
        f"warm-up and {plan.scored_shots_per_shaft} scored",
    ]
    for golfer in plan.golfers:
        lines += _golfer_lines(plan, golfer)
    lines += [
        f"scored blocks: {len(plan.scored_blocks)}; units {units.planned} "
        f"(registered minimum {units.required}); clusters {clusters.planned} "
        f"(registered minimum {clusters.required})",
        f"repeat blocks: {freedom.planned}, one degree of freedom each (registered "
        f"minimum {freedom.required}); {spare} may be lost before a quantity is "
        f"blocked (registered yield {rules.min_repeat_block_yield:g})",
    ]
    if spare == 0:
        lines.append("  no spare: one lost visit in a repeat block stops the study")
    derived = sorted(
        name
        for instrument in plan.instruments
        for name, channel in instrument.channels.items()
        if channel.observation == "derived"
    )
    if derived:
        lines.append(
            f"derived, so never scored, and no claim can be promoted: {derived}"
        )
    lines.append(
        "not checked by the software, but planned here from the protocol: repeat "
        "blocks, unless collected first, are spread among the scored blocks; the "
        "repeat visit orders are used equally often over the study. Left to the lab: "
        "fixed rest between shaft changes, a shaft-neutral warm-up, not telling the "
        "golfer a prediction."
    )
    return lines + _advice(plan)
