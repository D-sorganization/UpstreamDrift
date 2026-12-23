"""R11 (#12691) chain-shaft parity receipt: registry and recomputed verifier.

Split out of ``club_shaft_chain`` for the 1200-line file budget (CLAUDE.md);
``club_shaft_chain`` re-exports every public name in this module so the
historical import path stays canonical.

The committed receipt records per-engine differences, but a recorded verdict
is not evidence: :func:`verify_chain_receipt` recomputes pass/fail from the
raw values, under both the evidence gate's absolute bound and a relative
bound against the peak deflection, and refuses malformed, unsealed, stale or
self-contradictory receipts (#16962 P0-1/P0-2). The absolute bound is the
pre-existing gate bound (1e-8 m); it is not loosened. Recorded coordinate
errors reach 5.6e-6 rad (Drake/Pinocchio, whole impact window); the
coordinate bound keeps an order of magnitude over that without approaching
the forged-record scale.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.shared.python.motion_matching.same_input.five_engine_flex_parity_contract import (
    EngineShaftTrace,
    FiveEngineParityReport,
    evaluate_five_engine_parity,
)

#: Engines whose spec adapters apply the chain's joint springs and pass the
#: chain parity gate (MuJoCo #12686; OpenSim, MyoSuite, Drake and Pinocchio
#: #12691).
CHAIN_ENGINES: frozenset[str] = frozenset(
    {"mujoco", "opensim", "myosuite", "drake", "pinocchio"}
)

#: Absolute deflection-difference bound, metres (pre-existing gate bound).
RECEIPT_DEFLECTION_ATOL_M = 1e-8
#: Deflection difference relative to the peak clubhead deflection.
RECEIPT_DEFLECTION_REL_TOL = 1e-7
#: Whole-window coordinate-error bound, radians (evidence gate only; the
#: replay parity tolerance stays in ``test_flex_shaft_parity.py``).
RECEIPT_COORDINATE_ATOL_RAD = 1e-4
RECEIPT_REFERENCE_ENGINE = "mujoco"
#: Pinned provenance tags of the R11 evidence document (#16962 P0-1).
RECEIPT_SCHEMA = "r11-chain-shaft-evidence/v1"
RECEIPT_COORDINATE_FRAME = "z_up_rh"
RECEIPT_UNITS = "SI"
#: Physical SI envelope for the peak clubhead deflection (#16962 P0-2): at
#: least a measurable bend, at most half the 0.891 m exposed span. A larger
#: scale silently widens :data:`RECEIPT_DEFLECTION_REL_TOL`, a smaller one
#: lauds an unexcited rigid run and can overflow the quotient to inf.
RECEIPT_MIN_SCALE_M = 1e-4
RECEIPT_MAX_SCALE_M = 0.50
#: Coordinate errors above one full turn are solver garbage, not evidence.
RECEIPT_MAX_COORDINATE_RAD = 2.0 * math.pi
#: sha256 of the empty string: a placeholder, never an acceptable seal.
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
#: sha256 of the canonical R11 shaft-spec block (Stiff flex, 4 links,
#: midpoint lumping, SI). Regenerate this constant and re-seal the receipt
#: together whenever the shaft calibration intentionally changes (#16962).
RECEIPT_SHAFT_SPEC_SHA256 = (
    "d66586d8b73db6d5f5b8ce260d75b32a94005ed9f6cdebdba6f98c0a6aa1d519"
)


def _canonical_receipt_json(payload: Mapping[str, Any]) -> bytes:
    """RFC-8259 canonical bytes of a receipt: sorted keys, no NaN/Infinity.

    ``ensure_ascii`` plus the strict ASCII encode rejects lone UTF-16
    surrogates; ``allow_nan=False`` rejects non-finite records.
    """
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _sha256_hex(digest: object, field: str) -> str:
    """``digest`` as a lowercase 64-char hex seal (never the empty-string hash)."""
    if (
        type(digest) is not str
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
    ):
        raise ValueError(
            f"r11_chain_receipt.{field} must be a lowercase 64-char hex sha256"
        )
    if digest == EMPTY_SHA256:
        raise ValueError(
            f"r11_chain_receipt.{field} must seal content, not the empty string"
        )
    return digest


def seal_chain_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``receipt`` carrying a recomputed ``receipt_sha256``.

    Precondition: the receipt minus its seal is RFC-8259 encodable.
    Postcondition: :func:`verify_chain_receipt` accepts the returned copy if
    and only if it accepts this one; resealing an already-sealed receipt is
    idempotent.
    """
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    sealed = dict(body)
    sealed["receipt_sha256"] = hashlib.sha256(_canonical_receipt_json(body)).hexdigest()
    return sealed


def _receipt_number(value: object, field: str) -> float:
    """One receipt field as a finite float (DbC: bool/NaN/inf/wrong-type out).

    ``bool``/``np.bool_`` are refused where a number is expected; JSON-native
    ``int``/``float`` (and NumPy scalar) types only, so ``Fraction`` or str
    subclasses cannot smuggle non-canonical values; ``-0.0`` normalizes to
    ``0.0`` to keep digests canonical.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"r11_chain_receipt.{field} must be a number, got {type(value).__name__}"
        )
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"r11_chain_receipt.{field} overflows a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"r11_chain_receipt.{field} must be finite, got {number!r}")
    return 0.0 if number == 0.0 else number


def _receipt_nonnegative(value: object, field: str) -> float:
    """``_receipt_number`` additionally requiring a non-negative value."""
    number = _receipt_number(value, field)
    if number < 0.0:
        raise ValueError(f"r11_chain_receipt.{field} must be >= 0, got {number!r}")
    return number


def _check_provenance_tags(receipt: Mapping[str, Any]) -> None:
    """Refuse stale or provenance-free documents (schema/frame/unit pins)."""
    for tag, pinned in (
        ("schema", RECEIPT_SCHEMA),
        ("coordinate_frame", RECEIPT_COORDINATE_FRAME),
        ("units", RECEIPT_UNITS),
    ):
        if receipt.get(tag) != pinned:
            raise ValueError(
                f"r11_chain_receipt.{tag} must be {pinned!r}, "
                f"got {receipt.get(tag)!r} (stale or provenance-free receipt)"
            )


def _check_window_engines_refusal(
    receipt: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Validate the impact-window/engines shape and the refusal string.

    Returns the ``(window, engines)`` mappings after requiring exactly
    :data:`CHAIN_ENGINES` (plain-str names) and a strict-UTF-8 ``refusal``
    that names Simscape and no chain engine.
    """
    window = receipt.get("impact_window")
    if not isinstance(window, Mapping):
        raise ValueError("r11_chain_receipt.impact_window must be a mapping")
    engines = window.get("engines")
    if not isinstance(engines, Mapping):
        raise ValueError("r11_chain_receipt.impact_window.engines must be a mapping")
    if set(engines) != set(CHAIN_ENGINES):
        raise ValueError(
            "r11_chain_receipt engines must cover exactly CHAIN_ENGINES; "
            f"missing {sorted(set(CHAIN_ENGINES) - set(engines))}, "
            f"unexpected {sorted(set(engines) - set(CHAIN_ENGINES))}"
        )
    if any(type(name) is not str for name in engines):
        raise ValueError("r11_chain_receipt engine names must be plain strings")
    refusal = receipt.get("refusal")
    if not isinstance(refusal, str):
        raise ValueError("r11_chain_receipt.refusal must be a string")
    try:
        refusal.encode("utf-8", "strict")
    except UnicodeEncodeError as exc:
        raise ValueError(
            "r11_chain_receipt.refusal must not contain lone surrogates"
        ) from exc
    lowered = refusal.lower()
    if "simscape" not in lowered or any(name in lowered for name in CHAIN_ENGINES):
        raise ValueError(
            "r11_chain_receipt.refusal must name simscape and no chain engine"
        )
    return window, engines


def _check_window_horizon(
    receipt: Mapping[str, Any], window: Mapping[str, Any]
) -> float:
    """Require a two-frame impact horizon; return ``bundle.dt_s``.

    The committed R11 run never recorded ``impact_window.frame_count``, so the
    verifier derives the bound from ``window_s_from_impact`` and ``dt_s``
    instead of fabricating a count; an explicit ``frame_count`` (when present)
    must be an integer >= 2.
    """
    bundle = receipt.get("bundle")
    if not isinstance(bundle, Mapping):
        raise ValueError("r11_chain_receipt.bundle must be a mapping")
    dt_s = _receipt_number(bundle.get("dt_s"), "bundle.dt_s")
    if dt_s <= 0.0:
        raise ValueError(f"r11_chain_receipt.bundle.dt_s must be > 0, got {dt_s!r}")
    horizon = window.get("window_s_from_impact")
    if (
        isinstance(horizon, (str, bytes))
        or not isinstance(horizon, Sequence)
        or len(horizon) != 2
    ):
        raise ValueError(
            "r11_chain_receipt.impact_window.window_s_from_impact "
            "must be a two-element sequence"
        )
    t_start = _receipt_number(horizon[0], "impact_window.window_s_from_impact[0]")
    t_end = _receipt_number(horizon[1], "impact_window.window_s_from_impact[1]")
    if t_end <= t_start:
        raise ValueError(
            "r11_chain_receipt.impact_window.window_s_from_impact "
            f"must end after it starts, got {[t_start, t_end]!r}"
        )
    frame_count = window.get("frame_count")
    if frame_count is None:
        implied_frames = int((t_end - t_start) / dt_s) + 1
    else:
        if (
            isinstance(frame_count, bool)
            or not isinstance(frame_count, (int, np.integer))
            or frame_count < 2
        ):
            raise ValueError(
                "r11_chain_receipt.impact_window.frame_count must be an integer >= 2"
            )
        implied_frames = int(frame_count)
    if implied_frames < 2:
        raise ValueError(
            "r11_chain_receipt.impact_window.window_s_from_impact must cover "
            f"at least two frames at bundle.dt_s={dt_s!r} s (got {implied_frames})"
        )
    return dt_s


def _check_scale_and_shaft_spec(
    receipt: Mapping[str, Any], window: Mapping[str, Any], dt_s: float
) -> float:
    """Return the deflection scale after the envelope and spec-digest pins."""
    scale = _receipt_number(
        window.get("max_clubhead_deflection_m"),
        "impact_window.max_clubhead_deflection_m",
    )
    if not RECEIPT_MIN_SCALE_M <= scale <= RECEIPT_MAX_SCALE_M:
        raise ValueError(
            "r11_chain_receipt.impact_window.max_clubhead_deflection_m must be "
            f"within [{RECEIPT_MIN_SCALE_M}, {RECEIPT_MAX_SCALE_M}] m, got {scale!r}"
        )
    shaft_spec = receipt.get("shaft_spec")
    if not isinstance(shaft_spec, Mapping):
        raise ValueError("r11_chain_receipt.shaft_spec must be a mapping")
    if _receipt_number(shaft_spec.get("dt_s"), "shaft_spec.dt_s") != dt_s:
        raise ValueError("r11_chain_receipt.shaft_spec.dt_s must equal bundle.dt_s")
    spec_sha256 = _sha256_hex(receipt.get("shaft_spec_sha256"), "shaft_spec_sha256")
    canonical_spec = hashlib.sha256(
        _canonical_receipt_json(dict(shaft_spec))
    ).hexdigest()
    if (
        canonical_spec != RECEIPT_SHAFT_SPEC_SHA256
        or spec_sha256 != RECEIPT_SHAFT_SPEC_SHA256
    ):
        raise ValueError(
            "r11_chain_receipt.shaft_spec does not match the canonical R11 "
            "shaft model (stale shaft spec or forged digest)"
        )
    return scale


def _recompute_engine_verdicts(
    engines: Mapping[str, Any], scale: float
) -> tuple[dict[str, Any], bool]:
    """Recompute the per-engine tolerances; return the verdict entries.

    Each entry carries the finite (and ``-0.0``-normalized) differences, the
    recomputed ``relative_difference`` and its own ``within_tolerance`` flag;
    the tuple's second element is the conjunction over all engines.
    """
    verdict_engines: dict[str, Any] = {}
    all_within = True
    for name in sorted(CHAIN_ENGINES):
        entry = engines[name]
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"r11_chain_receipt.impact_window.engines.{name} must be a mapping"
            )
        difference = _receipt_nonnegative(
            entry.get("max_deflection_difference_vs_mujoco_m"),
            f"impact_window.engines.{name}.max_deflection_difference_vs_mujoco_m",
        )
        coordinate = _receipt_nonnegative(
            entry.get("max_coordinate_error_vs_reference_rad"),
            f"impact_window.engines.{name}.max_coordinate_error_vs_reference_rad",
        )
        if coordinate > RECEIPT_MAX_COORDINATE_RAD:
            raise ValueError(
                f"r11_chain_receipt.impact_window.engines.{name} coordinate error "
                f"exceeds one turn ({RECEIPT_MAX_COORDINATE_RAD} rad), got "
                f"{coordinate!r}"
            )
        if name == RECEIPT_REFERENCE_ENGINE and difference != 0.0:
            raise ValueError(
                "r11_chain_receipt mujoco self-difference must be exactly 0.0"
            )
        relative = difference / scale
        if not math.isfinite(relative):
            raise ValueError(
                "r11_chain_receipt.impact_window.engines."
                f"{name} relative_difference overflows a float "
                f"({difference!r} m / {scale!r} m)"
            )
        within = (
            difference <= RECEIPT_DEFLECTION_ATOL_M
            and relative <= RECEIPT_DEFLECTION_REL_TOL
            and coordinate <= RECEIPT_COORDINATE_ATOL_RAD
        )
        all_within = all_within and within
        verdict_engines[name] = {
            "deflection_difference_m": difference,
            "relative_difference": relative,
            "coordinate_error_rad": coordinate,
            "within_tolerance": within,
        }
    return verdict_engines, all_within


def _check_seal(receipt: Mapping[str, Any]) -> None:
    """Require a well-formed ``receipt_sha256`` over the rest of the document."""
    seal = _sha256_hex(receipt.get("receipt_sha256"), "receipt_sha256")
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    if hashlib.sha256(_canonical_receipt_json(body)).hexdigest() != seal:
        raise ValueError(
            "r11_chain_receipt.receipt_sha256 does not seal the receipt "
            "(tampered or stale evidence document)"
        )


def _check_recorded_fail_contradiction(
    receipt: Mapping[str, Any], all_within: bool
) -> None:
    """Fail closed when a recorded fail contradicts a passing recompute."""
    recorded_verdict = receipt.get("verdict")
    recorded_fail = receipt.get("pass") is False or (
        type(recorded_verdict) is str and recorded_verdict.strip().lower() == "fail"
    )
    if recorded_fail and all_within:
        raise ValueError(
            "r11_chain_receipt records a fail while the raw values recompute "
            "to pass (provenance contradiction, #16962)"
        )


def verify_chain_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute the R11 (#12691) impact-window verdict from raw values.

    Preconditions (``ValueError`` otherwise): ``receipt`` is a mapping with
    the pinned provenance tags (:data:`RECEIPT_SCHEMA`,
    :data:`RECEIPT_COORDINATE_FRAME`, :data:`RECEIPT_UNITS`), a ``bundle``
    whose ``dt_s`` the ``impact_window.window_s_from_impact`` horizon spans
    by at least two frames, a ``shaft_spec`` block matching the canonical
    R11 shaft model (:data:`RECEIPT_SHAFT_SPEC_SHA256`) and a matching
    ``shaft_spec_sha256``, and a ``receipt_sha256`` seal over the rest of
    the document (RFC-8259 canonical JSON, :data:`EMPTY_SHA256` refused).
    The ``engines`` cover exactly :data:`CHAIN_ENGINES` with str names, the
    ``max_clubhead_deflection_m`` scale lies inside the physical envelope
    [:data:`RECEIPT_MIN_SCALE_M`, :data:`RECEIPT_MAX_SCALE_M`] m, per-engine
    deflection differences and coordinate errors are finite non-negative
    JSON numbers with the MuJoCo self-difference exactly 0.0 and no
    coordinate error above :data:`RECEIPT_MAX_COORDINATE_RAD`, and a
    ``refusal`` string names Simscape and no chain engine. A recorded
    ``"pass": false`` or ``"verdict": "fail"`` that contradicts a passing
    recompute is a provenance error, not a silent flip.

    Postcondition: ``pass`` is ``True`` only when every engine is within
    both deflection bounds (absolute and relative to the peak deflection)
    and the coordinate bound; every reported ``relative_difference`` is
    finite and non-negative (``-0.0`` normalized); each engine entry reports
    its own within-tolerance flag.
    """
    if not isinstance(receipt, Mapping):
        raise ValueError("receipt must be a mapping (r11_chain_receipt)")
    _check_provenance_tags(receipt)
    window, engines = _check_window_engines_refusal(receipt)
    dt_s = _check_window_horizon(receipt, window)
    scale = _check_scale_and_shaft_spec(receipt, window, dt_s)
    verdict_engines, all_within = _recompute_engine_verdicts(engines, scale)
    _check_seal(receipt)
    _check_recorded_fail_contradiction(receipt, all_within)
    return {
        "pass": all_within,
        "scale_m": scale,
        "reference_engine": RECEIPT_REFERENCE_ENGINE,
        "engines": verdict_engines,
    }


def verify_chain_receipt_with_five_engine_parity(
    receipt: Mapping[str, Any],
    reference: EngineShaftTrace,
    engines: Mapping[str, EngineShaftTrace],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Gate the R11 receipt and the five-engine trace parity together (#12691).

    The receipt verifier covers :data:`CHAIN_ENGINES` on deflection and
    coordinate summaries and refuses Simscape; the trace contract adds the
    Simscape (R2025b) roster member plus grip, head-speed and f1 relative
    gates at ``CHAIN_RTOL``. Neither verdict substitutes for the other.

    Preconditions: ``receipt`` passes :func:`verify_chain_receipt`, and
    ``reference``/``engines``/``config`` satisfy
    :func:`evaluate_five_engine_parity`. Raises ``ValueError`` when the
    recomputed receipt verdict is not a pass, or on any parity breach.
    Postcondition: ``pass`` is True only when both recomputations pass.
    """
    receipt_verdict = verify_chain_receipt(receipt)
    if receipt_verdict["pass"] is not True:
        raise ValueError(
            "r11_chain_receipt recomputes to fail; five-engine parity "
            "cannot override the receipt verdict"
        )
    report: FiveEngineParityReport = evaluate_five_engine_parity(
        reference, engines, config
    )
    return {
        "pass": report.passed is True,
        "receipt": receipt_verdict,
        "five_engine_report": report,
    }
