"""``ud-sim predict``: headless prediction receipts (MPL-14, #17189; MPL-15, #17190).

A thin adapter over ``src.shared.python.prediction_validation``: it reads JSON,
calls the package and writes what the package returned, undecorated. Every
method decision (sampling, blocking, scoring) lives in the package.

The package and the physics stack are imported inside the command functions, so
that building the ``ud-sim`` parser loads neither.

Exit codes follow the rest of ``ud-sim``: 0 answered, 1 refused (a ``blocked``
receipt, which is still written in full, or a failed software rung) and 2 for
invalid input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.sim_run.predict_inputs import (
    CLUB_CHOICES,
    DEFAULT_POPULATION,
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    FLIGHT_MODELS,
    PLANTS,
    build_plant,
    build_settings,
    parse_estimate,
    parse_intervention,
    parse_noise_model,
)
from src.sim_run.predict_preregistration_command import (
    add_preregistration_command,
    check_output,
    preregistration_command,
    read_document,
    write_output,
)
from src.sim_run.predict_study_command import add_study_command, study_command

if TYPE_CHECKING:
    from src.shared.python.prediction_validation.plant import (
        ParameterEstimate,
        PredictionPlant,
    )
    from src.shared.python.prediction_validation.prediction import (
        PredictionSettings,
    )
    from src.shared.python.prediction_validation.receipt import PredictionReceipt

__all__ = [
    "FLIGHT_MODELS",
    "add_predict_command",
    "predict_command",
    "require_one_estimate",
]

SWEEP_SCHEMA: Final = "ud-prediction-sweep/v1"

_RECEIPT_EXIT_HELP: Final = (
    "Exit codes: 0 predicted; 1 blocked (the receipt is still written in full, "
    "with its reasons and no numbers); 2 invalid input."
)
_PLANT_HELP: Final = (
    "The manufactured plant is test equipment with invented coefficients and "
    "needs --estimate. The grip_driven_shaft plant replays a synthetic "
    "demonstration input, not a measured swing, and uses the declared (assumed) "
    "prior unless --estimate is given; one simulation takes several seconds, two "
    "or more per sample."
)


def _add_prediction_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--plant", required=True, choices=PLANTS)
    parser.add_argument(
        "--estimate", type=Path, default=None, help="parameter-estimate JSON file"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLES,
        help=f"parameter draws (default: {DEFAULT_SAMPLES})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"seed of the draws (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--population", default=DEFAULT_POPULATION, help="who the claims cover"
    )
    parser.add_argument(
        "--noise-model",
        type=Path,
        default=None,
        help=(
            "JSON file with shots_baseline, shots_intervention and repeatability_sd "
            "(per-shot SD by quantity, SI units); adds predictive intervals"
        ),
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="output file (default: stdout)"
    )
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing --out file"
    )
    parser.add_argument(
        "--club",
        choices=CLUB_CHOICES,
        default=CLUB_CHOICES[0],
        help="club of the grip_driven_shaft case (default: driver)",
    )
    parser.add_argument(
        "--flight-model",
        choices=FLIGHT_MODELS,
        default=FLIGHT_MODELS[0],
        help="flight model of the grip_driven_shaft case",
    )


def add_predict_command(subparsers: argparse._SubParsersAction) -> None:
    """Register ``predict`` and its sub-commands on the ``ud-sim`` parser."""
    predict = subparsers.add_parser(
        "predict",
        help="Predict the effect of an equipment change (experimental)",
        description=(
            "Predict measurable outcome changes for a declared intervention. "
            "Every claim is experimental: nothing here is physical validation. "
            "The interval level is the committed pre-registration's."
        ),
    )
    commands = predict.add_subparsers(dest="predict_command", required=True)
    for name, flag, text in (
        ("run", "--intervention", "one intervention-spec JSON file"),
        ("sweep", "--interventions", "JSON list of intervention specs"),
    ):
        parser = commands.add_parser(
            name,
            help=f"Write prediction receipts for {text}",
            description=f"{_PLANT_HELP} {_RECEIPT_EXIT_HELP}",
        )
        parser.add_argument(flag, type=Path, required=True, help=text)
        _add_prediction_options(parser)
    check = commands.add_parser(
        "self-check",
        help="Run the synthetic software rung",
        description=(
            "Score a manufactured study against the committed pre-registration. "
            "A pass shows the software recovers a known answer; it says nothing "
            "about golfers. Exit codes: 0 passed; 1 not passed; 2 error."
        ),
    )
    check.add_argument("--format", choices=("markdown", "json"), default="markdown")
    add_preregistration_command(commands)
    add_study_command(commands)


def _inputs(
    args: argparse.Namespace,
) -> tuple[PredictionPlant, ParameterEstimate, PredictionSettings]:
    document = None if args.estimate is None else read_document(args.estimate)
    estimate = parse_estimate(document, args.plant)
    plant = build_plant(args.plant, args.club, args.flight_model)
    noise = None if args.noise_model is None else read_document(args.noise_model)
    settings = build_settings(
        args.samples,
        args.seed,
        args.population,
        noise_model=parse_noise_model(noise, plant),
    )
    return plant, estimate, settings


def require_one_estimate(
    receipts: tuple[PredictionReceipt, ...], estimate: ParameterEstimate
) -> None:
    """Refuse a sweep whose points do not all come from ``estimate`` (MPL-15).

    Raises:
        ContractError: If a receipt names another calibration or source.
    """
    from src.shared.python.prediction_validation.errors import ContractError

    expected = (estimate.calibration_digest, estimate.source)
    for receipt in receipts:
        if (receipt.calibration_digest, receipt.parameter_source) != expected:
            raise ContractError("the sweep receipts do not share one calibration")


def _emit(document: dict[str, Any], out: Path | None, force: bool) -> None:
    text = json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if out is None:
        sys.stdout.write(text)
        return
    write_output(text, out, force=force)


def _check_out(args: argparse.Namespace) -> None:
    """Refuse an unwritable ``--out`` before any simulation is paid for."""
    if args.out is not None:
        check_output(args.out, force=args.force)


def _run(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.prediction import (
        predict_intervention,
    )

    _check_out(args)
    spec = parse_intervention(read_document(args.intervention))
    plant, estimate, settings = _inputs(args)
    receipt = predict_intervention(plant, estimate, spec, settings)
    _emit(receipt.to_dict(), args.out, args.force)
    return 1 if receipt.blockers else 0


def _sweep(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.prediction import predict_sweep

    _check_out(args)
    documents = read_document(args.interventions)
    if not isinstance(documents, list):
        raise ContractError(f"{args.interventions} must hold a JSON list of specs")
    specs = [parse_intervention(document) for document in documents]
    plant, estimate, settings = _inputs(args)
    receipts = predict_sweep(plant, estimate, specs, settings)
    require_one_estimate(receipts, estimate)
    _emit(
        {
            "schema": SWEEP_SCHEMA,
            "calibration_digest": estimate.calibration_digest,
            "parameter_source": estimate.source,
            "receipts": [receipt.to_dict() for receipt in receipts],
        },
        args.out,
        args.force,
    )
    return 1 if any(receipt.blockers for receipt in receipts) else 0


def _self_check(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation import report
    from src.shared.python.prediction_validation import synthetic_validation as rung
    from src.shared.python.prediction_validation.errors import ScoringRefusedError
    from src.shared.python.prediction_validation.preregistration import (
        load_preregistration,
    )

    config = rung.reference_synthetic_config(load_preregistration())
    result = rung.run_synthetic_validation(config)
    render = (
        report.render_scorecard_json
        if args.format == "json"
        else report.render_scorecard_markdown
    )
    sys.stdout.write(render(result.scorecard))
    # What the rung leaves untested; on stderr so that JSON stdout stays pure.
    sys.stderr.write(result.restriction.note + "\n")
    try:
        rung.require_software_rung_passed(result)
    except ScoringRefusedError as exc:
        sys.stderr.write(f"ud-sim predict self-check: {exc}\n")
        return 1
    return 0


def predict_command(args: argparse.Namespace) -> int:
    """Dispatch a ``predict`` sub-command and return the process exit code."""
    from src.shared.python.prediction_validation.errors import (
        PredictionValidationError,
    )

    handlers = {
        "run": _run,
        "sweep": _sweep,
        "self-check": _self_check,
        "preregistration": preregistration_command,
        "study": study_command,
    }
    try:
        return handlers[args.predict_command](args)
    except (OSError, PredictionValidationError) as exc:
        # A plain ValueError is a defect, not an input error: let it propagate.
        message = " ".join(str(exc).split())
        sys.stderr.write(f"ud-sim predict {args.predict_command}: {message}\n")
        return 2
