"""``ud-sim predict study``: write the documents that the study commands read.

None of these commands signs, and none reads a held-out value: the raw exports
are only hashed, and a held-out shot file is written empty and read by ``score``
alone. Each takes command-line arguments or a filled file another one wrote;
the method is in ``src.shared.python.prediction_validation``.

Exit codes: 0 written; 1 (``plan-draft`` only) written but not yet verifiable
against the pre-registration; 2 refused input, nothing written.

The package is imported inside the functions so that building the parser stays
cheap.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.sim_run.predict_inputs import (
    CLUB_CHOICES,
    FLIGHT_MODELS,
    PLANTS,
    build_plant,
)
from src.sim_run.predict_preregistration_command import write_output
from src.sim_run.predict_study_inputs import (
    calibration_sheets,
    SheetContext,
    check_target,
    json_text,
    read_bench_records,
    read_data_manifest,
    read_plan,
    read_preregistration,
    read_records,
    setup_document,
    StudySetup,
    typed_count,
    typed_number,
)

if TYPE_CHECKING:
    from src.shared.python.prediction_validation.noise_ceilings import (
        NoiseCeilingBasis,
    )
    from src.shared.python.prediction_validation.preregistration import (
        PreRegistration,
    )
    from src.shared.python.prediction_validation.study_plan import StudyPlan

__all__ = ["AUTHORING_COMMANDS", "add_authoring_commands"]

#: Files of ``shot-files``.
_LOG_FILE: Final = "collection-log.csv"
_CALIBRATION_FILE: Final = "calibration-shots.csv"
_HELD_OUT_FILE: Final = "held-out-shots.csv"
_NONE: Final = "none"
_HEAD_OPTIONS: Final = ("head_mass_kg", "static_loft_rad")
#: Given together, they compute the noise ceilings.
_PILOT_OPTIONS: Final = (
    "pilot_plan",
    "pilot_data_manifest",
    "pilot_calibration",
    "ceiling_factor",
)

_Option = tuple[str, dict[str, Any]]
#: A sub-command: parsed arguments in, exit code out.
_Handler = Callable[[argparse.Namespace], int]


def _required(flag: str, text: str, **more: Any) -> _Option:
    return flag, {"required": True, "help": text, **more}


def _optional(flag: str, text: str, **more: Any) -> _Option:
    return flag, {"help": text, **more}


def _path(flag: str, text: str, **more: Any) -> _Option:
    return _required(flag, text, type=Path, **more)


_PLAN: Final = _path("--plan", "study plan JSON")
_PREREGISTRATION: Final = _optional(
    "--preregistration",
    "pre-registration (default: the committed one)",
    type=Path,
)
_BENCH: Final = _path("--bench", "one bench record per shaft", nargs="+")
_OUT: Final = _path("--out", "file to write")
_FORCE: Final = _optional(
    "--force", "overwrite an existing --out file", action="store_true"
)
_PLANT: Final = _required("--plant", "plant that will predict", choices=PLANTS)
_CLUB: Final = _optional(
    "--club", "club of the grip-driven plant", choices=CLUB_CHOICES,
    default=CLUB_CHOICES[0],
)  # fmt: skip


def _count(flag: str, text: str) -> _Option:
    return _required(flag, text, type=typed_count)


_PLAN_DRAFT: Final[tuple[_Option, ...]] = (
    _required("--study-id", "identifier of the study"),
    _required("--golfer", "pseudonymous golfer ids", nargs="+"),
    _required("--head-id", "the one head fitted to every shaft"),
    _required("--reference-shaft", "shaft every change is measured against"),
    _optional("--calibration-shaft", "second fitted shaft (the owner's decision)"),
    _required("--held-out-shaft", "shafts to be predicted, at least two", nargs="+"),
    _count("--scored-blocks", "scored blocks per golfer"),
    _count("--calibration-blocks", "calibration blocks per golfer, repeats apart"),
    _count("--repeat-blocks", "repeat blocks per golfer"),
    _count("--scored-shots", "shots scored per visit"),
    _count("--spare-shots", "further kept shots per visit"),
    _count("--warm-up-shots", "shots dropped at the start of a visit"),
    _required("--instrument-id", "launch monitor"),
    _required(
        "--epoch-id",
        "instrument epochs in order: one, or the same number per golfer",
        nargs="+",
    ),
    _required(
        "--derived",
        f"quantities the instrument computes rather than observes, or '{_NONE}'",
        nargs="+",
    ),
    _count("--seed", "seed of the shaft and visit orders"),
    _optional(
        "--repeat-placement",
        "repeat blocks among the scored blocks, or before them",
        choices=("spread", "first"),
        default="spread",
    ),
    _BENCH,
    _PREREGISTRATION,
    _OUT,
    _FORCE,
)


def _plan_draft(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation import study_drafting
    from src.shared.python.prediction_validation.bench_record import (
        require_bench_evidence,
    )
    from src.shared.python.prediction_validation.errors import ContractError

    check_target(args.out, force=args.force)
    derived = tuple(args.derived)
    if _NONE in derived and len(derived) > 1:
        raise ContractError(f"--derived takes quantities or '{_NONE}', not both")
    records = [require_bench_evidence(r) for r in read_bench_records(args.bench)]
    digests = {record.shaft_id: record.digest() for record in records}
    if len(digests) != len(records):
        raise ContractError("--bench holds two records of one shaft")
    description = study_drafting.StudyDescription(
        study_id=args.study_id,
        golfers=tuple(args.golfer),
        head_id=args.head_id,
        reference_shaft=args.reference_shaft,
        held_out_shafts=tuple(args.held_out_shaft),
        calibration_shaft=args.calibration_shaft,
        scored_blocks=args.scored_blocks,
        calibration_blocks=args.calibration_blocks,
        repeat_blocks=args.repeat_blocks,
        scored_shots=args.scored_shots,
        spare_shots=args.spare_shots,
        warm_up_shots=args.warm_up_shots,
        instrument_id=args.instrument_id,
        epoch_ids=tuple(args.epoch_id),
        derived_quantities=() if derived == (_NONE,) else derived,
        seed=args.seed,
        repeat_placement=args.repeat_placement,
    )
    rules = read_preregistration(args.preregistration)
    plan = study_drafting.draft_plan(description, rules, digests)
    problem = study_drafting.registration_problem(plan, rules)
    write_output(json_text(plan.to_dict()), args.out, force=args.force)
    lines = study_drafting.design_summary(plan, rules)
    lines += [
        f"wrote the unsigned draft {args.out}",
        f"split_digest: {plan.split.split_digest}",
        f"verified: {problem is None}",
    ]
    if problem is not None:
        lines.append(f"problem: {problem}")
    sys.stdout.write("\n".join(lines) + "\n")
    return 0 if problem is None else 1


def _ceiling(text: str) -> tuple[str, float]:
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.noise_ceilings import typed_ceiling

    name, _, value = text.partition("=")
    try:
        return name, typed_ceiling(name, value)
    except ContractError as exc:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not QUANTITY=NUMBER with a unit: {exc}"
        ) from exc


def _noise_floor(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.noise_basis import (
        noise_floor_lines,
    )

    sheets = calibration_sheets(args.plan, args.preregistration, args.data_manifest)
    records = read_records(args.calibration, sheets)
    lines = noise_floor_lines(
        sheets.plan, sheets.preregistration, sheets.manifest, records
    )
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


def _decided_ceilings(
    args: argparse.Namespace, rules: PreRegistration, plan: StudyPlan
) -> tuple[dict[str, Any], list[str]]:
    """Return what the options change in ``paired_study``, and what to tell.

    The ceilings are computed from a pilot or typed. The document says which.
    """
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.noise_basis import pilot_basis
    from src.shared.python.prediction_validation.noise_ceilings import (
        NoiseCeilingBasis,
    )

    typed = dict(args.max_noise_sd or ())
    if len(typed) != len(args.max_noise_sd or ()):
        raise ContractError("--max-noise-sd names one quantity twice")
    stated = [getattr(args, name) is not None for name in _PILOT_OPTIONS]
    if any(stated) and (typed or not all(stated)):
        flags = ", ".join(f"--{name.replace('_', '-')}" for name in _PILOT_OPTIONS)
        raise ContractError(f"give all of {flags}, or --max-noise-sd, not a mixture")
    before = rules.paired_study.max_noise_sd
    if all(stated):
        sheets = calibration_sheets(
            args.pilot_plan, args.preregistration, args.pilot_data_manifest
        )
        basis, freedom = pilot_basis(
            sheets.plan,
            rules,
            sheets.manifest,
            read_records(args.pilot_calibration, sheets),
            study=plan,
            factor=args.ceiling_factor,
        )
        fewest = min(freedom.values())
        told = [
            f"computed from at least {fewest} null changes of the pilot, which know "
            f"the noise to about {100.0 / (2.0 * fewest) ** 0.5:.0f} %"
        ]
        if any(value is not None for value in before.values()):
            told.append("the ceilings that were in the document are replaced")
        return _basis_fields(basis.ceilings(), basis), told
    if not typed:
        return {}, []
    basis = NoiseCeilingBasis.without_pilot(decided=True)
    earlier = rules.paired_study.noise_ceiling_basis
    told = (
        ["the document no longer refers to its pilot, because a ceiling was typed"]
        if earlier.pilot_digest is not None
        else []
    )
    return _basis_fields({**before, **typed}, basis), told


def _basis_fields(
    ceilings: Mapping[str, float | None], basis: NoiseCeilingBasis
) -> dict[str, Any]:
    return {"max_noise_sd": dict(ceilings), "noise_ceiling_basis": basis.to_dict()}


def _pin_split(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.noise_ceilings import (
        ceiling_lines,
        unbinding_ceilings,
    )
    from src.shared.python.prediction_validation.preregistration import (
        PreRegistration,
    )

    check_target(args.out, force=args.force)
    plan = read_plan(args.plan)
    rules = read_preregistration(args.preregistration)
    rules.verify_pin()
    if rules.is_signed:
        raise ContractError(
            "the pre-registration is signed; a signed document is not edited"
        )
    document = rules.to_dict()
    document["rungs"]["paired_study"]["split_digest"] = plan.split.split_digest
    decided, told = _decided_ceilings(args, rules, plan)
    document["paired_study"] |= decided
    pinned = PreRegistration.from_dict(document)
    ceilings, ranges = pinned.paired_study.max_noise_sd, pinned.plausible_ranges
    unbinding = unbinding_ceilings(ceilings, ranges)
    if unbinding is not None:
        raise ContractError(unbinding)
    lines = ceiling_lines(ceilings, ranges, pinned.paired_study.noise_ceiling_basis)
    write_output(json_text(pinned.to_dict()), args.out, force=args.force)
    missing = pinned.ceiling_problem()
    sys.stdout.write(
        f"wrote the unsigned {args.out}\n"
        f"preregistration_digest: {pinned.body_digest()}\n"
        + "".join(f"{line}\n" for line in (*lines, *told))
        + (f"not ready to be signed: {missing}\n" if missing else "")
        + "Compare every ceiling with your measurement, unit by unit, before signing.\n"
        + "The owner signs it; then run plan-draft again against the signed copy.\n"
    )
    return 0


def _write_new_files(directory: Path, texts: dict[str, str]) -> None:
    """Write files that hold typed data later, so none is ever replaced."""
    from src.shared.python.prediction_validation.errors import ContractError

    if directory.exists() and not directory.is_dir():
        raise ContractError(f"{directory} is not a directory")
    for name in texts:
        if (directory / name).exists():
            raise ContractError(
                f"{directory / name} exists and may hold typed data; it is never "
                "overwritten"
            )
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        write_output(text, directory / name, force=False)


def _shot_files(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.study_collection import (
        collection_log_text,
    )
    from src.shared.python.prediction_validation.study_shot_files import (
        shot_file_text,
    )
    from src.shared.python.prediction_validation.vocabulary import (
        SplitRole,
        require_text,
    )

    plan = read_plan(args.plan)
    rules = read_preregistration(args.preregistration)
    stated = {
        "dataset_id": require_text(args.dataset_id, "--dataset-id"),
        "rights_status": require_text(args.rights_status, "--rights-status"),
    }
    texts = {_LOG_FILE: collection_log_text(plan)}
    for name, role in (
        (_CALIBRATION_FILE, SplitRole.CALIBRATION),
        (_HELD_OUT_FILE, SplitRole.HELD_OUT),
    ):
        texts[name] = shot_file_text(plan, rules, role, **stated)
    _write_new_files(args.out, texts)
    sys.stdout.write(f"wrote {', '.join(texts)} in {args.out}\n")
    return 0


def _data_manifest(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.study_collection import (
        data_manifest_from,
    )

    check_target(args.out, force=args.force)
    manifest = data_manifest_from(
        read_plan(args.plan),
        read_preregistration(args.preregistration),
        args.collection_log,
        args.exports,
    )
    write_output(json_text(manifest.to_dict()), args.out, force=args.force)
    lines = [f"export {item.name}: {item.sha256}" for item in manifest.exports]
    lines += [f"exclusions {rule}: {n}" for rule, n in manifest.counts().items()]
    lines += [
        f"relocated visits: {len(manifest.relocated_visits)}",
        f"ambiguous shots: {len(manifest.ambiguous_shots)}",
        f"wrote {args.out}",
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


def _conditions(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.study_seal_inputs import (
        conditions_from_bench,
    )

    check_target(args.out, force=args.force)
    plant = build_plant(args.plant, args.club, FLIGHT_MODELS[0])
    head = {
        name: getattr(args, name)
        for name in _HEAD_OPTIONS
        if getattr(args, name) is not None
    }
    conditions = conditions_from_bench(
        plant, read_plan(args.plan), read_bench_records(args.bench), head
    )
    write_output(json_text(conditions), args.out, force=args.force)
    lines = [f"{shaft}: {values}" for shaft, values in conditions.items()]
    sys.stdout.write("\n".join([*lines, f"wrote {args.out}"]) + "\n")
    return 0


def _parameter(text: str) -> tuple[str, tuple[float, float, float]]:
    name, separator, numbers = text.partition("=")
    try:
        start, low, high = (typed_number(part) for part in numbers.split(","))
    except (ValueError, argparse.ArgumentTypeError):
        separator = ""
    if not name or not separator:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=START,LOW,HIGH")
    return name, (start, low, high)


def _fit_settings(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.study_seal_inputs import (
        fit_settings_for,
    )

    check_target(args.out, force=args.force)
    parameters = dict(args.parameter)
    if len(parameters) != len(args.parameter):
        raise ContractError("--parameter names one parameter twice")
    plant = build_plant(args.plant, args.club, FLIGHT_MODELS[0])
    settings = fit_settings_for(plant, parameters)
    document = setup_document(StudySetup({}, settings, 0))["fit_settings"]
    write_output(json_text(document), args.out, force=args.force)
    sys.stdout.write(f"wrote {args.out}\n")
    return 0


def _bench_sheet(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.bench_sheet import bench_sheet_text

    check_target(args.out, force=False)
    text = bench_sheet_text(
        args.shaft_id,
        stations=args.stations,
        torsion_stations=args.torsion_stations,
    )
    _write_new_files(args.out.parent, {args.out.name: text})
    sys.stdout.write(f"wrote {args.out}\n")
    return 0


def _bench_record(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.bench_sheet import (
        bench_record_from_sheet,
    )

    check_target(args.out, force=args.force)
    record = bench_record_from_sheet(args.sheet, args.raw_data)
    write_output(json_text(record.to_dict()), args.out, force=args.force)
    sys.stdout.write(f"wrote {args.out}\nbench_record_digest: {record.digest()}\n")
    return 0


#: Name: summary, description, options, handler.
_COMMANDS: Final[dict[str, tuple[str, str, tuple[_Option, ...], _Handler]]] = {
    "bench-sheet": (
        "Write an empty bench record sheet of one shaft",
        "Writes a CSV to fill in. It is never overwritten.",
        (
            _required("--shaft-id", "identifier marked on the shaft"),
            _count("--stations", "bending stiffness stations, at least 2"),
            _optional(
                "--torsion-stations",
                "torsion stations (default 0: one value over a gauge length)",
                type=typed_count,
                default=0,
            ),
            _OUT,
        ),
        _bench_sheet,
    ),
    "bench-record": (
        "Write a bench record from a filled sheet",
        "Hashes the raw data file; the digest is not typed.",
        (
            _path("--sheet", "filled bench sheet"),
            _path("--raw-data", "raw loads, deflections and twists"),
            _OUT,
            _FORCE,
        ),
        _bench_record,
    ),
    "plan-draft": (
        "Write an unsigned study plan from a short description",
        "Prints the design to check against the lab schedule. Exit codes: 0 "
        "verifies against the pre-registration; 1 written, not yet verifiable; 2 "
        "refused.",
        _PLAN_DRAFT,
        _plan_draft,
    ),
    "pin-split": (
        "Write an unsigned pre-registration copy that pins the plan's split",
        "Refuses a signed source and never writes the committed document. The noise "
        "ceilings are the owner's decision: they are computed here as a factor times "
        "the noise of a pilot, or entered by hand. The document records which.",
        (
            _PLAN,
            _PREREGISTRATION,
            _optional(
                "--max-noise-sd",
                "QUANTITY=NUMBER with its unit and no space, such as back_spin=15rad/s "
                "or back_spin=143rpm: noise ceiling typed by hand, the largest "
                "admitted standard deviation of a null change",
                action="append",
                type=_ceiling,
            ),
            _optional("--pilot-plan", "study plan JSON of the pilot", type=Path),
            _optional(
                "--pilot-data-manifest", "data manifest JSON of the pilot", type=Path
            ),
            _optional(
                "--pilot-calibration",
                "filled calibration files of the pilot",
                type=Path,
                nargs="+",
            ),
            _optional(
                "--ceiling-factor",
                "every ceiling is this times the noise of the pilot, from 1 to 3; with 12 "
                "repeat blocks in pilot and study, 1.5 blocks an honest quantity of seven "
                "in 47 %% of studies and 2.5 in 1 %%",
                type=typed_number,
            ),
            _OUT,
            _FORCE,
        ),
        _pin_split,
    ),
    "noise-floor": (
        "Print the noise of the repeat blocks of a calibration file",
        "Writes nothing and needs no signature. For pilot repeat blocks, from which "
        "the owner can choose the noise ceilings.",
        (
            _PLAN,
            _PREREGISTRATION,
            _path("--data-manifest", "data manifest JSON of the pilot"),
            _path("--calibration", "filled calibration files", nargs="+"),
        ),
        _noise_floor,
    ),
    "shot-files": (
        "Write the empty collection log and shot files of a plan",
        "Writes CSV files without data into --out. They are never overwritten.",
        (
            _PLAN,
            _PREREGISTRATION,
            _required("--dataset-id", "dataset the measurements belong to"),
            _required("--rights-status", "usage rights of the measurements"),
            _path("--out", "directory to write into"),
        ),
        _shot_files,
    ),
    "data-manifest": (
        "Write the data manifest from the collection log and the raw exports",
        "Hashes every file of --exports without parsing it. Takes no shot file.",
        (
            _PLAN,
            _PREREGISTRATION,
            _path("--collection-log", "filled collection log"),
            _path("--exports", "directory of the raw instrument exports"),
            _OUT,
            _FORCE,
        ),
        _data_manifest,
    ),
    "conditions": (
        "Write the conditions of every shaft from its bench record",
        "Head properties are not on a bench record; state those the plant takes.",
        (
            _PLAN,
            _BENCH,
            _PLANT,
            _CLUB,
            _optional("--head-mass-kg", "head mass of the study's head", type=float),
            _optional("--static-loft-rad", "static loft of that head", type=float),
            _OUT,
            _FORCE,
        ),
        _conditions,
    ),
    "fit-settings": (
        "Write the start values and bounds of the calibration fit",
        "One --parameter for every fitted subject parameter of the plant.",
        (
            _PLANT,
            _CLUB,
            _required(
                "--parameter",
                "NAME=START,LOW,HIGH",
                action="append",
                type=_parameter,
            ),
            _OUT,
            _FORCE,
        ),
        _fit_settings,
    ),
}

AUTHORING_COMMANDS: Final[dict[str, _Handler]] = {
    name: spec[3] for name, spec in _COMMANDS.items()
}


def add_authoring_commands(commands: argparse._SubParsersAction, scope: str) -> None:
    """Register these commands under ``ud-sim predict study``."""
    for name, (summary, detail, options, _) in _COMMANDS.items():
        parser = commands.add_parser(
            name, help=summary, description=f"{detail} {scope}"
        )
        for flag, settings in options:
            parser.add_argument(flag, **settings)
