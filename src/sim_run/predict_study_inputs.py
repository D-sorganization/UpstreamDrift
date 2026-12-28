"""Read the files of ``ud-sim predict study`` into the package's records.

Every file goes through the bounded reader of ``ud-sim predict`` (size, depth,
text and number limits). A layout is the ``to_dict`` document of a library
record, or a JSON list or object of such documents:

* plan, pre-registration, data manifest, bench record: the record's document;
* calibration and held-out records: a filled shot file (``.csv``, see
  ``study_shot_files``), or JSON with ``measurements`` (outcome measurement
  documents), ``kinematics`` (features by shot id) and ``kinematic_units`` (unit by
  feature, as registered), the parts of ``StudyRecords``. The records of one role may be split over several files,
  for example one per session, because one file is limited in size;
* conditions: the plant's condition parameters by shaft id;
* fit settings: ``initial_guess`` and ``bounds`` of ``CalibrationSettings``;
* seal directory: see :data:`SEAL_FILE`, :data:`RECEIPTS_FILE`,
  :data:`PLANT_FILE` and :data:`SETUP_FILE`.

The package is imported inside the functions so that building the parser stays
cheap.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from src.sim_run.predict_preregistration_command import (
    check_output,
    read_document,
)

if TYPE_CHECKING:
    from src.shared.python.prediction_validation.bench_record import (
        ShaftBenchRecord,
    )
    from src.shared.python.prediction_validation.calibration import (
        CalibrationSettings,
    )
    from src.shared.python.prediction_validation.measurement import (
        OutcomeMeasurement,
    )
    from src.shared.python.prediction_validation.preregistration import (
        PreRegistration,
    )
    from src.shared.python.prediction_validation.receipt import PredictionReceipt
    from src.shared.python.prediction_validation.sealing import SealedPredictions
    from src.shared.python.prediction_validation.study_plan import StudyPlan
    from src.shared.python.prediction_validation.study_records import (
        StudyDataManifest,
        StudyRecords,
    )
    from src.shared.python.prediction_validation.vocabulary import SplitRole

__all__ = [
    "PLANT_FILE",
    "RECEIPTS_FILE",
    "SEAL_FILE",
    "SETUP_FILE",
    "SealDirectory",
    "SheetContext",
    "StudySetup",
    "check_target",
    "json_text",
    "read_bench_records",
    "read_conditions",
    "read_data_manifest",
    "read_fit_settings",
    "read_plan",
    "read_preregistration",
    "read_records",
    "read_scorecard",
    "read_seal",
    "check_samples",
    "setup_document",
    "typed_count",
    "typed_number",
]

#: ``SealedPredictions`` document.
SEAL_FILE: Final = "prediction-seal.json"
#: List of ``PredictionReceipt`` documents in the order of the plan's targets.
RECEIPTS_FILE: Final = "prediction-receipts.json"
#: ``plant``, ``club`` and ``flight_model`` the receipts were made with. A wrong
#: value cannot pass: every receipt names its plant and version.
PLANT_FILE: Final = "study-plant.json"
#: As for ``predict run``.
_MAX_SAMPLES: Final = 100_000
_PLANT_KEYS: Final = ("plant", "club", "flight_model")
#: ``conditions``, ``fit_settings`` and ``samples`` the receipts were made with.
#: The seal pins their digests, so ``score`` refuses an edited file.
SETUP_FILE: Final = "study-setup.json"
_SETUP_KEYS: Final = ("conditions", "fit_settings", "samples")


class StudySetup(NamedTuple):
    """How the predictions are made, besides the plan and the plant."""

    conditions: dict[str, dict[str, float]]
    settings: CalibrationSettings
    samples: int


class SheetContext(NamedTuple):
    """What the shot files of one split role are read against."""

    plan: StudyPlan
    preregistration: PreRegistration
    manifest: StudyDataManifest
    role: SplitRole


def typed_number(text: str) -> float:
    """Return a number of the command line, an ``argparse`` type."""
    from src.shared.python.prediction_validation.vocabulary import plain_number

    try:
        return plain_number(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def typed_count(text: str) -> int:
    """Return a whole number of the command line, an ``argparse`` type."""
    from src.shared.python.prediction_validation.vocabulary import plain_count

    try:
        return plain_count(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def check_target(out: Path, *, force: bool) -> None:
    """Refuse an output that may not be written, the unblinding log above all."""
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.sealing import UNBLINDING_LOG_NAME

    names = {out.name.casefold(), out.resolve().name.casefold()}
    if UNBLINDING_LOG_NAME.casefold() in names:
        raise ContractError(f"{out} is an unblinding log, which is never overwritten")
    check_output(out, force=force)


def json_text(document: object) -> str:
    """Return a document as the study commands write it."""
    return json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n"


class SealDirectory(NamedTuple):
    """Content of a seal directory."""

    manifest: SealedPredictions
    receipts: tuple[PredictionReceipt, ...]
    plant: dict[str, str]
    setup: StudySetup


def _object(path: Path, keys: Sequence[str] | None = None) -> dict[str, Any]:
    """Read a JSON object, with exactly ``keys`` if they are given."""
    from src.shared.python.prediction_validation.errors import ContractError

    document = read_document(path)
    if not isinstance(document, dict):
        raise ContractError(f"{path} must hold a JSON object")
    if keys is not None and set(document) != set(keys):
        raise ContractError(f"{path} must hold exactly the keys {list(keys)}")
    return document


def _signed(path: Path, kind: str) -> dict[str, Any]:
    """Read a document that is signed, or about to be."""
    from src.shared.python.prediction_validation.sign_off import (
        read_signed_document,
    )

    _object(path)  # the limits, before anything else reads the file
    # The library's reader also refuses a repeated key.
    document: dict[str, Any] = read_signed_document(path, kind)
    return document


def read_plan(path: Path) -> StudyPlan:
    """Read a study plan; the sign-off is not verified.

    Raises:
        PredictionValidationError: If the file is not a study plan.
        OSError: If it cannot be read.
    """
    from src.shared.python.prediction_validation.study_plan import StudyPlan

    return StudyPlan.from_dict(_signed(path, StudyPlan.document_kind))


def read_preregistration(path: Path | None) -> PreRegistration:
    """Read a pre-registration, by default the committed one; not verified.

    Raises:
        PredictionValidationError: If the file is not a pre-registration.
        OSError: If it cannot be read.
    """
    from src.shared.python.prediction_validation import preregistration as rules

    source = rules.DEFAULT_PREREGISTRATION_PATH if path is None else path
    return rules.PreRegistration.from_dict(
        _signed(source, rules.PreRegistration.document_kind)
    )


def read_scorecard(path: Path) -> dict[str, Any]:
    """Read a stored scorecard document; nothing it says is checked here.

    Raises:
        PredictionValidationError: If the file holds no JSON object.
        OSError: If it cannot be read.
    """
    return _object(path)


def read_data_manifest(path: Path) -> StudyDataManifest:
    """Read the data manifest written at collection time.

    Raises:
        PredictionValidationError: If the file is not a data manifest.
        OSError: If it cannot be read.
    """
    from src.shared.python.prediction_validation.study_records import (
        StudyDataManifest,
    )

    return StudyDataManifest.from_dict(_object(path))


def calibration_sheets(
    plan: Path, preregistration: Path | None, data_manifest: Path
) -> SheetContext:
    """Read what the calibration files of a study are checked against.

    Every command that reads calibration or pilot shots calls this first, so the
    software self-check of the rules runs here, while those files are still closed.

    Raises:
        PredictionValidationError: If a file is not what it should be, or the software
            self-check did not pass.
        OSError: If a file cannot be read.
    """
    from src.shared.python.prediction_validation.synthetic_validation import (
        software_rung_digest,
    )
    from src.shared.python.prediction_validation.vocabulary import SplitRole

    study_plan = read_plan(plan)
    rules = read_preregistration(preregistration)
    software_rung_digest(rules)
    return SheetContext(
        study_plan,
        rules,
        read_data_manifest(data_manifest),
        SplitRole.CALIBRATION,
    )


def read_records(
    paths: Sequence[Path], sheets: SheetContext | None = None
) -> StudyRecords:
    """Read the measurement records of one split role from one or more files.

    Args:
        paths: Records documents, or shot files ending in ``.csv``.
        sheets: What shot files are read against; needed for any ``.csv``.

    Raises:
        PredictionValidationError: If a file is not what its name says or holds shots
            of the other split role, which is found before any value is used, a value
            lies outside its registered plausible range, or two
            files hold kinematics of the same shot or state other units.
        OSError: If a file cannot be read.
    """
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.measurement import (
        OutcomeMeasurement,
    )
    from src.shared.python.prediction_validation.study_records import StudyRecords

    measurements: list[OutcomeMeasurement] = []
    kinematics: dict[str, Any] = {}
    units: dict[str, str] = {}
    filled = [path for path in paths if path.suffix.casefold() == ".csv"]
    documents = [(p, _records_document(p)) for p in paths if p not in filled]
    if sheets is not None:
        for path, document in documents:
            _check_role(path, document, sheets)
    if filled:
        from src.shared.python.prediction_validation.study_shot_files import (
            read_shot_files,
        )

        if sheets is None:
            raise ContractError(f"{filled[0]}: a shot file needs its study plan")
        records = read_shot_files(filled, *sheets)
        measurements += records.measurements
        kinematics |= {shot: dict(v) for shot, v in records.kinematics.items()}
        units |= records.kinematic_units
    for path, document in documents:
        rows, features = document["measurements"], document["kinematics"]
        stated = document["kinematic_units"]
        for name in units.keys() & stated.keys():
            if units[name] != stated[name]:
                raise ContractError(f"{path}: {name} has another unit in another file")
        units |= stated
        if kinematics.keys() & features.keys():
            raise ContractError(f"{path}: a shot has kinematics in two files")
        own = [OutcomeMeasurement.from_dict(row) for row in rows]
        if sheets is not None:
            _check_ranges(path, own, document, sheets)
        measurements += own
        kinematics |= features
    return StudyRecords(tuple(measurements), kinematics, units)


def _check_ranges(
    path: Path,
    measurements: Sequence[OutcomeMeasurement],
    document: dict[str, Any],
    sheets: SheetContext,
) -> None:
    """Refuse a value outside its registered range while the file is known by name."""
    from src.shared.python.prediction_validation.plausible_values import (
        require_plausible,
    )
    from src.shared.python.prediction_validation.vocabulary import (
        require_finite_mapping,
    )

    features = {
        shot: require_finite_mapping(values, f"kinematics of {shot}")
        for shot, values in document["kinematics"].items()
    }
    rules = sheets.preregistration
    registered = rules.kinematic_regression.feature_units
    stated = document["kinematic_units"]
    if any(stated.get(name) != unit for name, unit in registered.items()):
        features = {}  # another unit is refused as such, see StudyRecords
    require_plausible(
        sheets.plan, rules, measurements, features, sheets.role, str(path)
    )


def _records_document(path: Path) -> dict[str, Any]:
    """Read one records document and check its layout, but no value."""
    from src.shared.python.prediction_validation.errors import ContractError

    document = _object(path, ("measurements", "kinematics", "kinematic_units"))
    rows = document["measurements"]
    maps = (document["kinematics"], document["kinematic_units"])
    if not isinstance(rows, list) or not all(isinstance(item, dict) for item in maps):
        raise ContractError(
            f"{path}: measurements must be a list, kinematics and kinematic_units "
            "objects"
        )
    if not all(isinstance(row, dict) for row in rows):
        raise ContractError(f"{path}: a measurement is not an object")
    return document


def _check_role(path: Path, document: dict[str, Any], sheets: SheetContext) -> None:
    """Refuse shots of the other split role by their names, before any value."""
    from src.shared.python.prediction_validation.errors import SplitLeakError
    from src.shared.python.prediction_validation.fill_in import planned_shots
    from src.shared.python.prediction_validation.study_records import listed

    plan, role = sheets.plan, sheets.role
    other = {
        shot.shot_id
        for shot in planned_shots(plan)
        if plan.role_of(shot.block) is not role
    }
    foreign = [shot for shot in document["kinematics"] if shot in other]
    for index, row in enumerate(document["measurements"]):
        shot = str(row.get("measurement_id")).split("#", maxsplit=1)[0]
        if shot in other or row.get("split_role") != role.value:
            foreign.append(shot if shot in other else f"measurement {index}")
    if foreign:
        raise SplitLeakError(
            f"{path} is read as {role.value} data and holds shots that are not: "
            f"{listed(foreign)}; refused before any value is used"
        )


def read_bench_records(paths: Sequence[Path]) -> tuple[ShaftBenchRecord, ...]:
    """Read one bench record per file, schema and record rules applied.

    Raises:
        PredictionValidationError: If a file is not a bench record.
        OSError: If a file cannot be read.
    """
    from src.shared.python.prediction_validation.bench_record import (
        BENCH_RECORD_SCHEMA_NAME,
        ShaftBenchRecord,
    )
    from src.shared.python.prediction_validation.schema_validation import (
        validate_document,
    )

    records = []
    for path in paths:
        document = _object(path)
        validate_document(BENCH_RECORD_SCHEMA_NAME, document)
        records.append(ShaftBenchRecord.from_dict(document))
    return tuple(records)


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def read_conditions(path: Path) -> dict[str, dict[str, float]]:
    """Read the plant's condition parameters by shaft id.

    Raises:
        PredictionValidationError: If the file is not that.
        OSError: If it cannot be read.
    """
    return _conditions(path, _object(path))


def _conditions(path: Path, document: object) -> dict[str, dict[str, float]]:
    from src.shared.python.prediction_validation.errors import ContractError

    if not isinstance(document, dict):
        raise ContractError(f"{path}: conditions must be an object")
    for shaft, condition in document.items():
        if not isinstance(condition, dict) or not all(map(_number, condition.values())):
            raise ContractError(f"{path}: {shaft!r} must map names to numbers")
    return document


def read_fit_settings(path: Path) -> CalibrationSettings:
    """Read the start point and bounds of every golfer's fit.

    Nothing else can be set: weights come from the calibration shots and the
    acceptance tolerances of the fit are the library's.

    Raises:
        PredictionValidationError: If the file is not that.
        OSError: If it cannot be read.
    """
    return _fit_settings(path, _object(path))


def _fit_settings(path: Path, document: object) -> CalibrationSettings:
    from src.shared.python.prediction_validation.calibration import (
        CalibrationSettings,
    )
    from src.shared.python.prediction_validation.errors import ContractError

    if not isinstance(document, dict) or set(document) != {"initial_guess", "bounds"}:
        raise ContractError(
            f"{path} must hold exactly the keys ['initial_guess', 'bounds']"
        )
    guess, bounds = document["initial_guess"], document["bounds"]
    if not isinstance(guess, dict) or not all(map(_number, guess.values())):
        raise ContractError(f"{path}: initial_guess must map names to numbers")
    if not isinstance(bounds, dict) or not all(
        isinstance(pair, list) and len(pair) == 2 and all(map(_number, pair))
        for pair in bounds.values()
    ):
        raise ContractError(f"{path}: bounds must map names to [low, high]")
    return CalibrationSettings(
        initial_guess=guess,
        bounds={name: (pair[0], pair[1]) for name, pair in bounds.items()},
    )


def setup_document(setup: StudySetup) -> dict[str, Any]:
    """Return the document of :data:`SETUP_FILE`."""
    settings = setup.settings
    return {
        "conditions": setup.conditions,
        "fit_settings": {
            "initial_guess": dict(settings.initial_guess),
            "bounds": {name: list(pair) for name, pair in settings.bounds.items()},
        },
        "samples": setup.samples,
    }


def _read_setup(path: Path) -> StudySetup:
    from src.shared.python.prediction_validation.errors import ContractError

    document = _object(path, _SETUP_KEYS)
    samples = document["samples"]
    if not isinstance(samples, int) or isinstance(samples, bool):
        raise ContractError(f"{path}: samples must be a whole number")
    return StudySetup(
        _conditions(path, document["conditions"]),
        _fit_settings(path, document["fit_settings"]),
        check_samples(samples),
    )


def check_samples(samples: int) -> int:
    """Return ``samples`` unless a prediction with so many would not end.

    Raises:
        ContractError: If it is above the limit.
    """
    from src.shared.python.prediction_validation.errors import ContractError

    if samples > _MAX_SAMPLES:
        raise ContractError(f"samples must be at most {_MAX_SAMPLES}")
    return samples


def read_seal(directory: Path) -> SealDirectory:
    """Read the seal, the receipts and what they were made with.

    Whether they belong to each other and to the study is for
    ``score_study`` to decide.

    Raises:
        PredictionValidationError: If a file is malformed.
        OSError: If a file is missing or cannot be read.
    """
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.receipt import PredictionReceipt
    from src.shared.python.prediction_validation.sealing import SealedPredictions

    manifest = SealedPredictions.from_dict(_object(directory / SEAL_FILE))
    documents = read_document(directory / RECEIPTS_FILE)
    if not isinstance(documents, list) or not all(
        isinstance(item, dict) for item in documents
    ):
        raise ContractError(f"{RECEIPTS_FILE} must hold a list of receipts")
    receipts = tuple(PredictionReceipt.from_dict(item) for item in documents)
    plant = _object(directory / PLANT_FILE, _PLANT_KEYS)
    if not all(isinstance(value, str) for value in plant.values()):
        raise ContractError(f"{PLANT_FILE} must hold text values")
    setup = _read_setup(directory / SETUP_FILE)
    return SealDirectory(manifest, receipts, plant, setup)
