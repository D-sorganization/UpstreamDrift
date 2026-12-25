"""Read, limit and build the inputs of a prediction from documents and names.

Shared by ``ud-sim predict``, ``POST /api/prediction/receipts`` and the MCP tool
``predict_intervention`` so that all accept the same documents and build the same
plants. It holds no method
logic. The package and the physics stack are imported inside the functions, so
importing this module is cheap.
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from src.shared.python.prediction_validation.receipt import NoiseModel
    from src.shared.python.prediction_validation.intervention import InterventionSpec
    from src.shared.python.prediction_validation.plant import (
        ParameterEstimate,
        PredictionPlant,
    )
    from src.shared.python.prediction_validation.prediction import (
        PredictionSettings,
    )
    from src.shared.python.prediction_validation.prerequisites import (
        Prerequisite,
    )

__all__ = [
    "CLUB_CHOICES",
    "DEFAULT_POPULATION",
    "DEFAULT_SAMPLES",
    "DEFAULT_SEED",
    "FLIGHT_MODELS",
    "MAX_DOCUMENT_BYTES",
    "MAX_DOCUMENT_DEPTH",
    "PLANTS",
    "SYNCHRONOUS_PLANTS",
    "ServerConfigurationError",
    "build_plant",
    "build_settings",
    "check_document_limits",
    "load_document",
    "parse_estimate",
    "parse_intervention",
    "parse_noise_model",
    "receipt_from_request",
]

_LOG = logging.getLogger(__name__)

PLANTS: Final = ("manufactured", "grip_driven_shaft")
CLUB_CHOICES: Final = ("driver", "iron_7")
#: Values of ``FlightModelChoice``; spelled out so that parsers import nothing.
FLIGHT_MODELS: Final = ("waterloo_penner", "rust_ball_flight")
DEFAULT_SAMPLES: Final = 200
DEFAULT_SEED: Final = 0
DEFAULT_POPULATION: Final = "unspecified: no population was declared"
#: Time of impact on the clock of the synthetic reference grip track.
_REFERENCE_IMPACT_TIME_S: Final = 0.0
#: Plants cheap enough to simulate inside a REST request or an MCP call. One
#: grip-driven simulation takes several seconds and each draw needs two, so that
#: plant is only answered there when it is blocked.
SYNCHRONOUS_PLANTS: Final = ("manufactured",)
#: Largest input document, in bytes, and deepest nesting of one.
MAX_DOCUMENT_BYTES: Final = 1_000_000
MAX_DOCUMENT_DEPTH: Final = 32
#: Largest integer in a document: anything longer has no float value.
_MAX_INTEGER_BITS: Final = 1023
#: Most draws of one command, and of one synchronous request.
_MAX_SAMPLES: Final = 100_000
_MAX_REQUEST_SAMPLES: Final = 5000
_REQUIRED_KEYS: Final = frozenset({"plant", "intervention"})
_OPTIONAL_KEYS: Final = frozenset(
    {
        "estimate",
        "noise_model",
        "samples",
        "seed",
        "population",
        "club",
        "flight_model",
    }
)
# A whole string (even an unterminated one, so that the scan stays linear) or a
# bracket.
_NESTING_TOKEN: Final = re.compile(
    rb'"[^"\\]*(?:\\.[^"\\]*)*(?:"|\\?\Z)|[\[\]{}]', re.DOTALL
)


class ServerConfigurationError(RuntimeError):
    """A file of the server, not of the caller, could not be used."""


def _too_deep(source: str) -> str:
    return f"{source} is nested more than {MAX_DOCUMENT_DEPTH} levels deep"


def _too_large(source: str) -> str:
    return f"{source} is larger than {MAX_DOCUMENT_BYTES} bytes"


def load_document(data: bytes, source: str) -> Any:
    """Parse one input document within the size and nesting limits.

    Args:
        data: Raw bytes; size and nesting are checked before they are parsed.
        source: What to call the document in a refusal.

    Raises:
        ContractError: If the document is too large or deep, is not JSON, or repeats
            a key.
    """
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.vocabulary import unique_keys

    if len(data) > MAX_DOCUMENT_BYTES:
        raise ContractError(_too_large(source))
    depth = 0
    for match in _NESTING_TOKEN.finditer(data):
        token = match.group()
        if token in (b"[", b"{"):
            depth += 1
            if depth > MAX_DOCUMENT_DEPTH:
                raise ContractError(_too_deep(source))
        elif token in (b"]", b"}"):
            depth -= 1
    try:
        text = data.decode("utf-8")
        document = json.loads(text, object_pairs_hook=unique_keys)
    except (ValueError, RecursionError) as exc:
        # ValueError covers bad syntax, bad UTF-8 and over-long integers.
        raise ContractError(f"{source} is not valid JSON: {exc}") from exc
    check_document_limits(document, source)
    return document


def _scalar_size(value: object, source: str) -> int:
    """Return the approximate JSON length of a scalar, refusing unusable ones."""
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.vocabulary import MAX_MAGNITUDE

    if isinstance(value, str):
        try:
            return len(value.encode("utf-8")) + 2
        except UnicodeEncodeError as exc:
            raise ContractError(f"{source} holds text that is not Unicode") from exc
    if isinstance(value, int) and value.bit_length() > _MAX_INTEGER_BITS:
        raise ContractError(f"{source} holds an integer that is too large")
    if isinstance(value, float) and not math.isfinite(value):
        raise ContractError(f"{source} holds a non-finite number")
    if isinstance(value, int | float) and abs(value) > MAX_MAGNITUDE:
        # Larger numbers overflow in sums of squares long before they are infinite.
        raise ContractError(f"{source} holds a number larger than {MAX_MAGNITUDE:g}")
    return 4


def check_document_limits(document: object, source: str) -> None:
    """Apply the limits of :func:`load_document` to an already parsed document.

    The walk is iterative and stops at the first limit, so that a hostile
    object can neither exhaust the stack nor be traversed without end.

    Raises:
        ContractError: If the document is too large or deep, or holds text or a
            number that cannot be written back as JSON.
    """
    from src.shared.python.prediction_validation.errors import ContractError

    size = 0
    pending: list[tuple[object, int]] = [(document, 1)]
    while pending:
        node, depth = pending.pop()
        if isinstance(node, dict | list | tuple):
            if depth > MAX_DOCUMENT_DEPTH:
                raise ContractError(_too_deep(source))
            if isinstance(node, dict):
                size += sum(_scalar_size(key, source) for key in node)
                node = list(node.values())
            size += len(node) + 2
            pending.extend((child, depth + 1) for child in node)
        else:
            size += _scalar_size(node, source)
        if size > MAX_DOCUMENT_BYTES:
            raise ContractError(_too_large(source))


def parse_intervention(document: Any) -> InterventionSpec:
    """Validate a document against its schema and build the spec.

    Raises:
        ContractError: If the document is not a valid intervention spec.
    """
    from src.shared.python.prediction_validation.intervention import InterventionSpec
    from src.shared.python.prediction_validation.schema_validation import (
        validate_document,
    )

    validate_document("prediction-intervention-spec-v1", document)
    return InterventionSpec.from_dict(document)


def parse_estimate(document: Any, plant_name: str) -> ParameterEstimate:
    """Build the estimate from a document, or the plant's declared prior.

    Args:
        document: Parsed parameter estimate, or ``None`` if none was supplied.
        plant_name: One of :data:`PLANTS`.

    Raises:
        ContractError: If the document is not a parameter estimate, or none was
            supplied for the manufactured plant.
    """
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.plant import ParameterEstimate

    if document is not None:
        # ``source`` is looked up in a set, which an array would crash.
        if not isinstance(document, dict) or not isinstance(
            document.get("source"), str
        ):
            raise ContractError("the document is not a parameter estimate")
        return ParameterEstimate.from_dict(document)
    if plant_name != "grip_driven_shaft":
        raise ContractError(
            "the manufactured plant needs a parameter estimate (--estimate): there "
            "is no prior for a manufactured subject"
        )
    from src.shared.python.prediction_validation.outcome_chain import declared_prior

    return declared_prior()


def parse_noise_model(document: Any, plant: PredictionPlant) -> NoiseModel | None:
    """Build the shot-noise model behind predictive intervals, if one is given.

    Args:
        document: ``shots_baseline``, ``shots_intervention`` and
            ``repeatability_sd`` (per-shot SD by outcome quantity, SI units), or
            ``None``.
        plant: The plant whose outcomes the noise belongs to.

    Raises:
        ContractError: If a field is missing, unknown or out of range, or no
            or an unpredicted quantity is named.
    """
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.receipt import NoiseModel

    if document is None:
        return None
    model = NoiseModel.from_dict(document)
    foreign = sorted(set(model.repeatability_sd) - set(plant.outcome_quantities))
    if foreign or not model.repeatability_sd:
        raise ContractError(
            "noise_model.repeatability_sd must name outcomes of the plant "
            f"{list(plant.outcome_quantities)}, got unknown {foreign}"
        )
    return model


def build_plant(name: str, club: str, flight_model: str) -> PredictionPlant:
    """Return the named plant.

    ``club`` and ``flight_model`` describe the grip-driven case only; its grip
    track and head are synthetic demonstration inputs, not a measured swing.

    Args:
        name: One of :data:`PLANTS`.
        club: One of :data:`CLUB_CHOICES`.
        flight_model: One of :data:`FLIGHT_MODELS`.

    Raises:
        ContractError: On an unknown name, club or flight model.
        PredictionValidationError: If the flight model cannot run here.
    """
    from src.shared.python.prediction_validation.errors import ContractError

    for value, choices in (
        (name, PLANTS),
        (club, CLUB_CHOICES),
        (flight_model, FLIGHT_MODELS),
    ):
        if value not in choices:
            raise ContractError(f"{value!r} is not one of {list(choices)}")
    if name == "manufactured":
        from src.shared.python.prediction_validation.manufactured_plant import (
            ManufacturedPlant,
        )

        return ManufacturedPlant()
    return _grip_driven_plant(club, flight_model)


def _grip_driven_plant(club: str, flight_model: str) -> PredictionPlant:
    from src.shared.python.core.physics_constants import (
        DRIVER_LOFT_TYPICAL_DEG,
        IRON_7_LOFT_DEG,
    )
    from src.shared.python.motion_matching.club_models import DRIVER, IRON_7
    from src.shared.python.prediction_validation import outcome_chain as chain

    # Surface name to catalogue club and nominal loft in degrees.
    clubs = {
        "driver": (DRIVER, DRIVER_LOFT_TYPICAL_DEG),
        "iron_7": (IRON_7, IRON_7_LOFT_DEG),
    }
    spec, loft_deg = clubs[club]
    case = chain.GripDrivenCase(
        track=chain.reference_grip_track(),
        club=spec,
        head=chain.reference_head_geometry(math.radians(float(loft_deg))),
        impact_time_s=_REFERENCE_IMPACT_TIME_S,
        flight_model=chain.FlightModelChoice(flight_model),
    )
    return chain.GripDrivenShaftPlant(case)


def build_settings(
    samples: int,
    seed: int,
    population: str,
    *,
    noise_model: NoiseModel | None = None,
    prerequisites: tuple[Prerequisite, ...] | None = None,
) -> PredictionSettings:
    """Return the settings, at the committed pre-registration's interval level.

    Raises:
        PredictionValidationError: If a value is out of range or the
            pre-registration cannot be loaded.
    """
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.prediction import (
        PredictionSettings,
    )
    from src.shared.python.prediction_validation.preregistration import (
        load_preregistration,
    )

    # Anything but a whole number is refused by the settings themselves.
    if isinstance(samples, int) and samples > _MAX_SAMPLES:
        raise ContractError(f"samples must be at most {_MAX_SAMPLES}")
    return PredictionSettings(
        n_samples=samples,
        seed=seed,
        interval_level=load_preregistration().interval_level,
        population=population,
        noise_model=noise_model,
        prerequisites=prerequisites,
    )


def _server_fault(exc: Exception) -> ServerConfigurationError:
    """Log the detail, which may name server paths, and return a bare refusal."""
    _LOG.error("prediction configuration unusable", exc_info=exc)
    return ServerConfigurationError(
        "the server's prediction configuration could not be used; see the server log"
    )


def _server_prerequisites(
    plant: PredictionPlant, given: tuple[Prerequisite, ...] | None
) -> tuple[Prerequisite, ...] | None:
    """Read the server's own files first, so that their faults are not the caller's.

    Returns:
        The prerequisites to gate on; ``None`` if the plant needs none.

    Raises:
        ServerConfigurationError: If a schema, the pre-registration or the
            ledger cannot be used.
    """
    from src.shared.python.prediction_validation import preregistration
    from src.shared.python.prediction_validation import prerequisites as ledger
    from src.shared.python.prediction_validation.schema_validation import (
        load_schema,
        schemas_dir,
    )

    try:
        for path in schemas_dir().glob("prediction-*.json"):
            load_schema(path.stem)
        preregistration.load_preregistration()
        if given is None and plant.required_prerequisites:
            return ledger.load_prerequisites()
    except (OSError, ValueError) as exc:
        raise _server_fault(exc) from exc
    return given


def _request_plant(name: str, request: dict[str, Any]) -> PredictionPlant:
    from src.shared.python.prediction_validation.errors import ContractError

    try:
        return build_plant(
            name,
            request.get("club", CLUB_CHOICES[0]),
            request.get("flight_model", FLIGHT_MODELS[0]),
        )
    except ContractError:
        raise
    except (OSError, ValueError) as exc:
        raise _server_fault(exc) from exc


def _require_synchronous(
    plant: PredictionPlant,
    name: str,
    prerequisites: tuple[Prerequisite, ...] | None,
) -> None:
    """Refuse to start a slow simulation inside a request.

    A plant that a prerequisite blocks costs no simulation, so it passes and
    gets its blocked receipt.
    """
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.prerequisites import blockers_for

    if name in SYNCHRONOUS_PLANTS:
        return
    required = plant.required_prerequisites
    if required and blockers_for(required, prerequisites):
        return
    raise ContractError(
        f"a {name} prediction takes minutes and does not run inside a request; "
        f"run `ud-sim predict run --plant {name}`"
    )


def receipt_from_request(
    request: dict[str, Any],
    *,
    prerequisites: tuple[Prerequisite, ...] | None = None,
) -> dict[str, Any]:
    """Answer one request document with a receipt, predicted or blocked.

    Args:
        request: ``plant`` and ``intervention``, optionally ``estimate``,
            ``noise_model``, ``samples``, ``seed``, ``population``, ``club`` and
            ``flight_model``.
        prerequisites: Audit findings to gate on; ``None`` reads the committed
            ledger. Not part of the request: no caller of REST or MCP sets it.

    Raises:
        PredictionValidationError: On any invalid input, including more samples
            than a request may ask for and an unblocked slow plant.
        ServerConfigurationError: If a file of the server cannot be used.
    """
    from src.shared.python.prediction_validation.errors import ContractError
    from src.shared.python.prediction_validation.prediction import (
        predict_intervention,
    )

    check_document_limits(request, "request")
    keys = set(request)
    missing = sorted(_REQUIRED_KEYS - keys)
    unknown = sorted(map(str, keys - _REQUIRED_KEYS - _OPTIONAL_KEYS))
    if missing or unknown:
        raise ContractError(f"missing {missing}, unknown {unknown}")
    name = request["plant"]
    if not isinstance(name, str) or name not in PLANTS:
        raise ContractError(f"plant must be one of {list(PLANTS)}")
    samples = request.get("samples", DEFAULT_SAMPLES)
    if isinstance(samples, int) and samples > _MAX_REQUEST_SAMPLES:
        raise ContractError(f"samples must be at most {_MAX_REQUEST_SAMPLES}")
    plant = _request_plant(name, request)
    gate = _server_prerequisites(plant, prerequisites)
    spec = parse_intervention(request["intervention"])
    estimate = parse_estimate(request.get("estimate"), name)
    settings = build_settings(
        samples,
        request.get("seed", DEFAULT_SEED),
        request.get("population", DEFAULT_POPULATION),
        noise_model=parse_noise_model(request.get("noise_model"), plant),
        prerequisites=gate,
    )
    _require_synchronous(plant, name, gate)
    return predict_intervention(plant, estimate, spec, settings).to_dict()
