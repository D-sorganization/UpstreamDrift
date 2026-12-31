"""``ud-sim predict study``: the paired shaft study, from files (#17175, MPL-12).

Command line only. These are owner-run, file-based and long-running operations,
and signing must never be reachable remotely, so there is no REST route and no
MCP tool.

``plan-status`` reads, ``plan-sign`` is the owner's signature, ``seal`` predicts
without held-out data, ``score`` reads it once the library has verified the
seal, and ``verify`` computes a stored scorecard again. The commands that write the documents these read are in
``predict_study_authoring``. Every method decision lives in
``src.shared.python.prediction_validation``; the file layouts are described in
``predict_study_inputs``.

Exit codes: 0 done; 1 blocked, not verified, not promoted or not the same; 2 refused
input.

The package is imported inside the functions so that building the parser stays
cheap.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.sim_run.predict_inputs import (
    CLUB_CHOICES,
    FLIGHT_MODELS,
    MAX_DOCUMENT_BYTES,
    PLANTS,
    build_plant,
)
from src.sim_run.predict_preregistration_command import (
    read_document,
    write_output,
)
from src.sim_run.predict_study_authoring import (
    AUTHORING_COMMANDS,
    add_authoring_commands,
)
from src.sim_run.predict_study_inputs import (
    calibration_sheets,
    PLANT_FILE,
    RECEIPTS_FILE,
    SEAL_FILE,
    SETUP_FILE,
    SheetContext,
    StudySetup,
    check_samples,
    check_target,
    json_text,
    read_bench_records,
    read_conditions,
    read_data_manifest,
    read_fit_settings,
    read_plan,
    read_preregistration,
    read_records,
    read_scorecard,
    read_seal,
    setup_document,
    typed_count,
)

if TYPE_CHECKING:
    from src.shared.python.prediction_validation.paired_study import (
        PairedStudyInputs,
        SealingResult,
        StudyResult,
    )
    from src.shared.python.prediction_validation.preregistration import (
        PreRegistration,
    )
    from src.shared.python.prediction_validation.study_plan import StudyPlan

__all__ = ["REPORT_FILE", "SCORECARD_FILE", "add_study_command", "study_command"]

SCORECARD_FILE: Final = "paired-study-scorecard.json"
REPORT_FILE: Final = "paired-study-report.md"

_SCOPE: Final = (
    "Command line only: these are owner-run, file-based, long-running operations "
    "and signing must never be reachable remotely, so there is no REST route and "
    "no MCP tool. Software results are not physical validation; the tests use "
    "forged provenance on a manufactured plant and no study has been run."
)
_SUMMARIES: Final = {
    "plan-status": "Show whether a study plan is well formed, signed and pinned",
    "plan-sign": "Write a signed copy of a study plan (repository owner only)",
    "seal": "Predict every held-out shaft and seal the predictions",
    "score": "Verify the seal, then read the held-out data and score it",
    "verify": "Compute a stored scorecard again from the study files",
}
_DETAILS: Final = {
    "plan-status": (
        "Writes nothing. Exit codes: 0 the plan verifies against the "
        "pre-registration (signed or not); 1 it does not; 2 unreadable."
    ),
    "plan-sign": (
        "Signing is the repository owner's act; no automated agent may run it. "
        "Exit codes: 0 written; 2 refused."
    ),
    "seal": (
        "Takes no held-out data. Writes into --out. The rules it used go to the "
        "unblinding log there, also if blocked, and score reports which of them were "
        "changed since an earlier seal of the study. Prints the "
        "null change of every repeat block and every noise ceiling beside the noise, "
        "from calibration data alone. Exit codes: 0 "
        "sealed; 1 blocked, no seal written; 2 refused."
    ),
    "score": (
        "The unblinding log is kept in the --seal directory and is never "
        "overwritten by a flag. Keep one seal directory per study. Exit codes: "
        "0 the claim tier is validated; 1 it is not (scorecard and report are "
        "still written); 2 refused."
    ),
    "verify": (
        "Takes the files of score and the scorecard it wrote. Writes nothing, and is "
        "no new reading: a seal or data without a completed reading in the log is "
        "refused. Under other versions of Python, NumPy or SciPy the last digit of a "
        "number, and with it a digest, can differ although nothing was changed. Exit "
        "codes: 0 the stored scorecard is what the files give; 1 it is not; 2 refused."
    ),
}


def _path_option(
    parser: argparse.ArgumentParser, flag: str, text: str, **more: Any
) -> None:
    more.setdefault("required", True)
    parser.add_argument(flag, type=Path, help=text, **more)


def _add_command(
    commands: argparse._SubParsersAction, name: str
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        name, help=_SUMMARIES[name], description=f"{_DETAILS[name]} {_SCOPE}"
    )
    _path_option(parser, "--plan", "study plan JSON")
    _path_option(
        parser,
        "--preregistration",
        "pre-registration (default: the committed one)",
        required=False,
    )
    return parser


_RECORDS_HELP: Final = "filled shot files (.csv) or records JSON; several are merged"


def _add_data_options(parser: argparse.ArgumentParser) -> None:
    _path_option(parser, "--data-manifest", "study data manifest JSON")
    _path_option(
        parser,
        "--calibration",
        f"calibration data: {_RECORDS_HELP}",
        nargs="+",
    )


def _add_seal(commands: argparse._SubParsersAction) -> None:
    parser = _add_command(commands, "seal")
    _add_data_options(parser)
    _path_option(parser, "--bench", "one bench record per shaft", nargs="+")
    _path_option(parser, "--conditions", "condition parameters by shaft id")
    _path_option(parser, "--fit-settings", "initial_guess and bounds of the fit")
    _path_option(parser, "--out", "seal directory, one per study")
    parser.add_argument("--plant", required=True, choices=PLANTS)
    parser.add_argument("--club", choices=CLUB_CHOICES, default=CLUB_CHOICES[0])
    parser.add_argument(
        "--flight-model", choices=FLIGHT_MODELS, default=FLIGHT_MODELS[0]
    )
    parser.add_argument(
        "--samples",
        type=typed_count,
        default=None,
        help="parameter draws per prediction (default: the library's)",
    )
    parser.add_argument(
        "--force", action="store_true", help="replace an existing seal (not the log)"
    )


def _add_reading(
    commands: argparse._SubParsersAction, name: str
) -> argparse.ArgumentParser:
    """Add a command that reads the held-out data of a seal."""
    parser = _add_command(commands, name)
    _add_data_options(parser)
    _path_option(parser, "--seal", "directory written by seal")
    _path_option(
        parser,
        "--held-out",
        f"held-out data: {_RECORDS_HELP}",
        nargs="+",
    )
    _path_option(
        parser,
        "--exports",
        "directory of the raw exports, to hash them again",
        required=False,
    )
    return parser


def _add_score(commands: argparse._SubParsersAction) -> None:
    parser = _add_reading(commands, "score")
    _path_option(parser, "--out", "directory for the scorecard and the report")
    parser.add_argument(
        "--force", action="store_true", help="replace an existing scorecard and report"
    )


def add_study_command(subparsers: argparse._SubParsersAction) -> None:
    """Register ``study`` and its sub-commands under ``ud-sim predict``."""
    group = subparsers.add_parser(
        "study",
        help="Run the paired shaft study from files (command line only)",
        description=_SCOPE,
    )
    commands = group.add_subparsers(dest="study_command", required=True)
    status = _add_command(commands, "plan-status")
    status.add_argument("--format", choices=("text", "json"), default="text")
    sign = _add_command(commands, "plan-sign")
    sign.add_argument("--signed-by", required=True, help="who accepts the plan")
    sign.add_argument("--signed-on", required=True, help="date as YYYY-MM-DD")
    _path_option(sign, "--out", "signed copy to write")
    sign.add_argument(
        "--force", action="store_true", help="overwrite an existing --out file"
    )
    _add_seal(commands)
    _add_score(commands)
    verify = _add_reading(commands, "verify")
    _path_option(verify, "--scorecard", f"stored scorecard, {SCORECARD_FILE}")
    add_authoring_commands(commands, _SCOPE)


def _check_directory(directory: Path, names: tuple[str, ...], *, force: bool) -> None:
    """Refuse before any work whatever could not be written after it."""
    from src.shared.python.prediction_validation.errors import ContractError

    for part in (directory, *directory.parents):
        if part.exists() and not part.is_dir():
            raise ContractError(f"{part} is not a directory")
    for name in names:
        check_target(directory / name, force=force)


def _check_log(directory: Path) -> None:
    """Apply the size and depth limits of the command to the log as well."""
    from src.shared.python.prediction_validation.sealing import UNBLINDING_LOG_NAME

    path = directory / UNBLINDING_LOG_NAME
    if path.exists():
        read_document(path)


def _status_report(plan: StudyPlan, rules: PreRegistration) -> dict[str, Any]:
    from src.shared.python.prediction_validation.errors import PreRegistrationError
    from src.shared.python.prediction_validation.noise_ceilings import ceiling_facts

    study_rules = rules.paired_study
    try:
        plan.verify_against(rules)
        problem = None
    except PreRegistrationError as exc:
        problem = " ".join(str(exc).split())
    signed, rules_signed = plan.sign_off, rules.sign_off
    return {
        "study_id": plan.study_id,
        "protocol_id": plan.protocol_id,
        "state": str(signed.status),
        "signed_by": signed.signed_by,
        "signed_on": signed.signed_on,
        "preregistration_state": str(rules_signed.status),
        "preregistration_digest": rules.body_digest(),
        "plan_digest": plan.body_digest(),
        "split_digest": plan.split.split_digest,
        "golfers": len(plan.golfers),
        "blocks": len(plan.blocks),
        "scored_blocks": len(plan.scored_blocks),
        "calibration_blocks": len(plan.calibration_blocks),
        "repeat_blocks": len(plan.repeat_blocks),
        "targets": len(plan.targets),
        "planned_units": plan.planned_units,
        "open_noise_ceilings": list(rules.open_noise_ceilings),
        "noise_ceilings": ceiling_facts(
            study_rules.max_noise_sd, rules.plausible_ranges
        ),
        "noise_ceiling_basis": study_rules.noise_ceiling_basis.to_dict(),
        "verified": problem is None,
        "problem": problem,
    }


def _plan_status(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.noise_ceilings import ceiling_lines

    plan = read_plan(args.plan)
    rules = read_preregistration(args.preregistration)
    report = _status_report(plan, rules)
    if args.format == "json":
        sys.stdout.write(json_text(report))
    else:
        shown = report.keys() - {"noise_ceilings", "noise_ceiling_basis"}
        lines = [f"{k}: {v}" for k, v in report.items() if v is not None and k in shown]
        study_rules = rules.paired_study
        lines += ceiling_lines(
            study_rules.max_noise_sd,
            rules.plausible_ranges,
            study_rules.noise_ceiling_basis,
        )
        sys.stdout.write("\n".join(lines) + "\n")
    return 0 if report["verified"] else 1


def _plan_sign(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.study_plan import (
        StudyPlan,
        signed_study_plan,
    )

    check_target(args.out, force=args.force)
    rules = read_preregistration(args.preregistration)
    signed = signed_study_plan(
        read_plan(args.plan).to_dict(),
        signed_by=args.signed_by,
        signed_on=args.signed_on,
    )
    StudyPlan.from_dict(signed).verify_against(rules)
    write_output(json_text(signed), args.out, force=args.force)
    sys.stdout.write(f"wrote {args.out}\n")
    return 0


def _sheets(args: argparse.Namespace) -> SheetContext:
    """Read the rules of the study and run their software self-check."""
    return calibration_sheets(args.plan, args.preregistration, args.data_manifest)


def _study(
    args: argparse.Namespace,
    plant: dict[str, str],
    setup: StudySetup,
    sheets: SheetContext,
) -> PairedStudyInputs:
    """Read what both phases share. None of it holds a held-out outcome."""
    from src.shared.python.prediction_validation.paired_study import (
        PairedStudyInputs,
    )

    return PairedStudyInputs(
        plan=sheets.plan,
        preregistration=sheets.preregistration,
        plant=build_plant(plant["plant"], plant["club"], plant["flight_model"]),
        data_manifest=sheets.manifest,
        calibration=read_records(args.calibration, sheets),
        conditions=setup.conditions,
        settings=setup.settings,
        n_samples=setup.samples,
    )


def _blocked(sealed: SealingResult, rules: PreRegistration) -> int:
    reasons = " ".join("; ".join(sealed.blockers).split())
    _write_noise_basis(sealed, rules)
    sys.stderr.write(f"ud-sim predict study seal: blocked: {reasons}\n")
    return 1


def _write_noise_basis(sealed: SealingResult, rules: PreRegistration) -> None:
    """Show what the noise is made of and its ceiling; all of it is calibration data."""
    from src.shared.python.prediction_validation.noise_basis import (
        ceiling_comparison,
        repeat_block_table,
    )

    if sealed.repeat_blocks:
        lines = [
            "null change of every repeat block, and excluded shots (first, second visit):",
            *repeat_block_table(sealed.repeat_blocks),
            "",
            *ceiling_comparison(sealed.repeat_blocks, rules.paired_study.max_noise_sd),
        ]
        lines += [change.sentence() for change in sealed.rule_changes]
        sys.stdout.write("\n".join(lines) + "\n")


def _seal(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation import paired_study
    from src.shared.python.prediction_validation.errors import ContractError

    samples = paired_study.DEFAULT_SAMPLES if args.samples is None else args.samples
    check_samples(samples)
    names = (SEAL_FILE, RECEIPTS_FILE, PLANT_FILE, SETUP_FILE)
    _check_directory(args.out, names, force=args.force)
    plant = {
        "plant": args.plant,
        "club": args.club,
        "flight_model": args.flight_model,
    }
    _check_log(args.out)
    # Before the conditions: they hold what was measured on the shafts.
    sheets = _sheets(args)
    setup = StudySetup(
        read_conditions(args.conditions), read_fit_settings(args.fit_settings), samples
    )
    study = _study(args, plant, setup, sheets)
    sealed = paired_study.seal_predictions(
        study, read_bench_records(args.bench), args.out
    )
    if sealed.manifest is None:
        return _blocked(sealed, study.preregistration)
    receipts = json_text([receipt.to_dict() for receipt in sealed.receipts])
    if len(receipts.encode("utf-8")) > MAX_DOCUMENT_BYTES:
        raise ContractError("the receipts are too large to be read back by score")
    # The manifest last: without it the other files are no seal.
    for name, text in (
        (PLANT_FILE, json_text(plant)),
        (SETUP_FILE, json_text(setup_document(setup))),
        (RECEIPTS_FILE, receipts),
        (SEAL_FILE, json_text(sealed.manifest.to_dict())),
    ):
        write_output(text, args.out / name, force=args.force)
    _write_noise_basis(sealed, study.preregistration)
    blocked = sum(bool(receipt.blockers) for receipt in sealed.receipts)
    sys.stdout.write(
        f"sealed {len(sealed.receipts)} receipts ({blocked} blocked) in {args.out}\n"
        f"manifest_digest: {sealed.manifest.manifest_digest}\n"
        "Send this digest to someone else before the held-out data is read.\n"
    )
    return 0


def _result(args: argparse.Namespace, *, recompute: bool) -> StudyResult:
    """Score the study of the given files, or compute a logged result again."""
    from src.shared.python.prediction_validation import paired_study
    from src.shared.python.prediction_validation.vocabulary import SplitRole

    sealed = read_seal(args.seal)
    _check_log(args.seal)
    study = _study(args, sealed.plant, sealed.setup, _sheets(args))
    sheets = SheetContext(
        study.plan, study.preregistration, study.data_manifest, SplitRole.HELD_OUT
    )
    return paired_study.score_study(
        study,
        sealed.manifest,
        sealed.receipts,
        # Not called until the library has verified the seal.
        lambda: read_records(args.held_out, sheets),
        args.seal,
        export_directory=args.exports,
        recompute=recompute,
    )


def _verify(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.scorecard import Scorecard

    # A document whose conclusions contradict its own numbers is refused here.
    stored = Scorecard.from_dict(read_scorecard(args.scorecard)).to_dict()
    result = _result(args, recompute=True)
    scorecard = result.scorecard
    again = scorecard.to_dict()
    changed = [name for name, value in again.items() if stored[name] != value]
    tier = scorecard.tier_decision.tier
    sys.stdout.write(
        f"recomputed verdict: {scorecard.verdict}\n"
        f"evidence use: {result.unblinding.evidence_use}\n"
        f"recomputed claim tier: {tier}\n"
        + (
            f"DIFFERENT: the stored scorecard has another {', '.join(changed)}\n"
            if changed
            else "identical: the stored scorecard is what the study files give\n"
        )
    )
    return 1 if changed else 0


def _score(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation import report
    from src.shared.python.prediction_validation.vocabulary import ClaimTier

    _check_directory(args.out, (SCORECARD_FILE, REPORT_FILE), force=args.force)
    result = _result(args, recompute=False)
    for name, text in (
        (SCORECARD_FILE, report.render_scorecard_json(result.scorecard)),
        (REPORT_FILE, result.report),
    ):
        write_output(text, args.out / name, force=args.force)
    scorecard, unblinding = result.scorecard, result.unblinding
    decision = scorecard.tier_decision
    tier = decision.tier
    sys.stdout.write(
        f"verdict: {scorecard.verdict}\n"
        f"evidence use: {unblinding.evidence_use}\n"
        f"claim tier: {tier}\n"
        f"wrote {SCORECARD_FILE} and {REPORT_FILE} in {args.out}\n"
    )
    return 0 if tier is ClaimTier.VALIDATED else 1


def study_command(args: argparse.Namespace) -> int:
    """Run a ``study`` sub-command; refusals propagate to ``predict_command``."""
    handlers = {
        **AUTHORING_COMMANDS,
        "plan-status": _plan_status,
        "plan-sign": _plan_sign,
        "seal": _seal,
        "score": _score,
        "verify": _verify,
    }
    return handlers[args.study_command](args)
