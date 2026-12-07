"""Gated H2 radius-lock matched-phase perturbation sweep (CF/CP WP-4, #16014).

Simulates hypothetical matched-phase H2 radius-lock constraint perturbations
strictly gated by WP-2 qualification criteria. Every exported payload carries
``provenance_tag="model_scenario"`` and ``observational_claim=False``, and every
sweep row publishes the baseline and modelled locked radii its deltas were
derived from, so its arithmetic can be re-run without this module.

The rows are a closed-form sensitivity illustration, not a swept measurement:
what that means, and which constants it rests on, are published with the payload
as ``SWEEP_DERIVATION`` and ``PHASE_CONDITION_PROVENANCE``.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Final, Literal, NoReturn

from src.config.parity_tolerances_loader import (
    ParityToleranceError,
    registered_maximum,
)
from src.shared.python.biomechanics.cf_cp_uncertainty_ledger import (
    ObservableUncertaintySummary,
    PropagatedUncertaintyReport,
)

MODEL_SCENARIO_PROVENANCE: Final[Literal["model_scenario"]] = "model_scenario"
#: The recorded budget the qualification bounds are read from (#16049). Kept as
#: a constant so an exported verdict can name the contract that judged it.
CF_CP_BUDGET: Final[str] = "cf_cp_qualification"
#: Name of the versioned file the bounds were read from, carried on every
#: verdict so an exported qualification states its own contract.
_BOUNDS_RECORD: Final[str] = "parity_tolerances.yaml"
#: The recorded numbers, read once at import. A budget a gate copies by hand is
#: a budget the drift check can never see being widened, which is why #16049
#: made the record importable; the review bought ``QB(1e18, 1.0, 1e18, 1e-9)``
#: and got a qualification, so these four thresholds no longer live here.
_REGISTERED_POWER_RESIDUAL_J: Final[float] = registered_maximum(
    CF_CP_BUDGET, "power_residual_j"
)
_REGISTERED_ATTRITION_RATE: Final[float] = registered_maximum(
    CF_CP_BUDGET, "attrition_rate"
)
_REGISTERED_KAPPA_CV: Final[float] = registered_maximum(CF_CP_BUDGET, "kappa_cv")
#: What that governed ceiling actually binds. The wave carries three unrelated
#: kappas — WP-1 curvature ``kappa_h`` (1/m), WP-2 ``kappa_h`` as an
#: ``ObservableUncertaintySummary`` and WP-3 Cohen's kappa — so a bound named
#: ``kappa_cv`` governs nothing until its referent is stated where the
#: comparison happens; bound to the wrong one the gate silently judges a
#: different quantity. The producer is ``cf_cp_uncertainty_ledger`` (#16029);
#: the gate re-derives the ratio from ``PropagatedUncertaintyReport.kappa_h``
#: rather than crediting a number, or any sibling summary, typed beside the
#: producer's name.
KAPPA_CV_DEFINITION: Final[str] = (
    "coefficient of variation of WP-2's kappa_h uncertainty summary "
    "(kappa_h.std / kappa_h.mean), produced by cf_cp_uncertainty_ledger "
    "(#16029); not Cohen's kappa, not WP-1 curvature kappa_h"
)
#: The only origins a ``kappa_cv`` claim may name.
#:
#: Accepting any non-blank string leaves the control decorative: a caller can
#: type ``"trust me"``, or name the very referent ``KAPPA_CV_DEFINITION`` exists
#: to rule out (WP-3's Cohen's kappa), and the reading is credited all the same.
#: An attribution must come from this set, and the gate measures whether the
#: named producer resolves on the branch instead of taking the claim on faith.
#: A named producer that does not resolve is refused as well (PR #16031
#: review). Resolving is necessary, not sufficient: once #16029 landed, naming
#: it beside a typed ratio qualified the gate, so the reading must arrive as
#: that producer's ``PropagatedUncertaintyReport`` and recompute from its
#: ``kappa_h``. A free ``ObservableUncertaintySummary`` does not say which of
#: the four observables it summarises.
KAPPA_CV_PRODUCERS: Final[tuple[str, ...]] = ("cf_cp_uncertainty_ledger",)
#: How every row of this sweep was produced, published with the payload so a
#: consumer of the export can tell a closed-form illustration from a run whose
#: measured input was merely omitted. ``provenance_tag`` already refuses to call
#: the numbers observational, but it does not say why they are not.
SWEEP_DERIVATION: Final[str] = (
    "closed-form sensitivity illustration: each row follows from one modelled "
    "eff_r per phase, so the sweep carries one free parameter per phase rather "
    "than one observation per row, and no measured radius is read here"
)
#: Which numbers that derivation rests on, and where they came from. Naming them
#: is the review's alternative to anchoring the sweep empirically (#16014
#: finding 3): until a capture supplies the radii these are modelling choices,
#: and the payload has to say so instead of leaving it to a source audit.
PHASE_CONDITION_PROVENANCE: Final[str] = (
    "model-internal assumption, no empirical or literature source: the "
    "_DEFAULT_PHASE_CONDITIONS table and its contraction_ratio and "
    "release_lag_gain_deg columns are chosen for the illustration, not measured"
)
_REGISTERED_WORK_DENOMINATOR_J: Final[float] = registered_maximum(
    CF_CP_BUDGET, "work_denominator_floor_j"
)
VALID_SWEEP_PHASES: Final[tuple[str, ...]] = (
    "early_downswing",
    "mid_downswing",
    "late_release",
)
GateStatus = Literal["qualified", "blocked_unqualified"]
#: WP-2's audit vocabulary, mirroring ``cf_cp_uncertainty_ledger._WORK_STATUSES``
#: at #16029 branch head 980379181d. WP-2 is unmerged, so this branch cannot
#: import it; a status outside this set was never produced by the ledger and
#: is refused as a caller error. Replace with an import post-merge.
WP2_WORK_STATUSES: Final[tuple[str, ...]] = (
    "resolved",
    "below_resolution_floor",
    "closure_violation",
)
#: Mirrors ``PREREGISTERED_CF_CP_TOLERANCES["closure_relative_residual"]`` and
#: ``["work_floor_j"]`` at the same head — the contract WP-2 derives
#: ``"resolved"`` from, re-checked here instead of accepted on assertion.
WP2_CLOSURE_RELATIVE_RESIDUAL: Final[float] = 0.02
WP2_WORK_FLOOR_J: Final[float] = 1.0
#: Which published telemetry each governed threshold judges. One table for the
#: pairing, read both by the evaluator that decides and by the verdict that
#: reports the decision, so a criterion added to one cannot be left unbound in
#: the exported payload.
_GOVERNED_CEILINGS: Final[tuple[tuple[str, str], ...]] = (
    ("power_balance_residual_j", "max_power_residual_j"),
    ("attrition_rate", "max_attrition_rate"),
    ("kappa_cv", "max_kappa_cv"),
)
#: Opposite direction: a lower value is the loosening here. The record stores it
#: under ``max``, which is why ``QualificationBounds`` compares it separately.
_WORK_DENOMINATOR_CRITERION: Final[tuple[str, str]] = (
    "work_denominator_j",
    "min_work_denominator_j",
)
#: WP-2's closure contract, mirrored because #16029 is unmerged. Not
#: caller-adjustable anywhere on this branch, so a verdict has to publish
#: exactly these numbers rather than any width it prefers.
_MIRRORED_WP2_CONTRACT: Final[tuple[tuple[str, float], ...]] = (
    ("closure_relative_residual", WP2_CLOSURE_RELATIVE_RESIDUAL),
    ("work_floor_j", WP2_WORK_FLOOR_J),
)
#: Which provenance every verdict has to publish, and what it has to say. The
#: gate fills all three in, so this only binds hand-built payloads — which is
#: the whole point of the class. Checking ``record`` alone left the other two
#: decorative: a verdict could omit them, or name a sibling budget whose numbers
#: never judged the ceilings beside it, and the export would still read as a
#: qualification from ``parity_tolerances.yaml``.
_REQUIRED_PROVENANCE: Final[tuple[tuple[str, str], ...]] = (
    ("record", _BOUNDS_RECORD),
    ("budget", CF_CP_BUDGET),
    ("kappa_cv_definition", KAPPA_CV_DEFINITION),
)

__all__ = [
    "MODEL_SCENARIO_PROVENANCE",
    "CF_CP_BUDGET",
    "KAPPA_CV_DEFINITION",
    "KAPPA_CV_PRODUCERS",
    "SWEEP_DERIVATION",
    "PHASE_CONDITION_PROVENANCE",
    "VALID_SWEEP_PHASES",
    "WP2_CLOSURE_RELATIVE_RESIDUAL",
    "WP2_WORK_FLOOR_J",
    "WP2_WORK_STATUSES",
    "H2PerturbationSweepReport",
    "H2PhaseSweepSample",
    "PhaseLockCondition",
    "QualificationBounds",
    "QualificationGateResult",
    "QualificationInput",
    "evaluate_wp2_qualification_gate",
    "export_model_scenario_dict",
    "run_gated_h2_radius_lock_sweep",
]


def _require_finite(value: float, label: str) -> float:
    """Validate that a numeric value is finite and return it as float."""
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return numeric


def _not_looser_than_record(bound: str, value: float, recorded: float) -> None:
    """Refuse a ceiling raised past what ``parity_tolerances.yaml`` records.

    Tighter and equal are legal; this only stops the permissive direction, so
    an exported qualification cannot be one the caller negotiated.
    """
    if value > recorded:
        raise ParityToleranceError(
            f"{bound} {value!r} is looser than the recorded "
            f"{CF_CP_BUDGET}.{bound} maximum {recorded!r}; change it in "
            "parity_tolerances.yaml with an approved "
            "parity_capability_changelog.yaml entry instead"
        )


def _json_safe(value: float) -> float | str:
    """Return a number when JSON can carry it, otherwise its readable form.

    Recorded telemetry must stay serialisable under ``allow_nan=False``, which
    the module already relies on, so a non-finite reading that the gate is
    busy reporting as a violation cannot also poison the payload.
    """
    numeric = float(value)
    return numeric if math.isfinite(numeric) else repr(numeric)


def _json_number(value: object) -> float | None:
    """Return the published value as a number, or None when it never was one.

    Used to re-check a payload against its own fields, where a coerced
    ``"4.5"`` or an absent key is a claim the verdict cannot support rather than
    a number to compare.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _validate_phase_and_lock(phase_name: str, lock_strength: float) -> float:
    """Validate phase membership and lock_strength in [0, 1]."""
    if phase_name not in VALID_SWEEP_PHASES:
        raise ValueError(f"Unsupported phase_name {phase_name!r}")
    strength = _require_finite(lock_strength, "lock_strength")
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"lock_strength must be in [0, 1], got {strength}")
    return strength


@dataclass(frozen=True)
class QualificationBounds:
    """Thresholds governing WP-2 qualification before H2 scenario sweeps.

    Every default is the number recorded in ``parity_tolerances.yaml`` under
    ``cf_cp_qualification`` (read through #16049's loader), and a caller may
    only tighten it. The #16031 review bought a qualification with
    ``QB(1e18, 1.0, 1e18, 1e-9)``, which returned ``passed=True`` over 999 J of
    residual work; against a registered ceiling and a registered floor that
    object can no longer be constructed.
    """

    max_power_residual_j: float = _REGISTERED_POWER_RESIDUAL_J
    max_attrition_rate: float = _REGISTERED_ATTRITION_RATE
    max_kappa_cv: float = _REGISTERED_KAPPA_CV
    min_work_denominator_j: float = _REGISTERED_WORK_DENOMINATOR_J

    def __post_init__(self) -> None:
        """Validate that qualification bounds are finite and physically valid."""
        res = _require_finite(self.max_power_residual_j, "max_power_residual_j")
        attr = _require_finite(self.max_attrition_rate, "max_attrition_rate")
        cv = _require_finite(self.max_kappa_cv, "max_kappa_cv")
        denom = _require_finite(self.min_work_denominator_j, "min_work_denominator_j")
        if res < 0.0 or cv < 0.0 or not 0.0 <= attr <= 1.0 or denom <= 0.0:
            raise ValueError("Invalid qualification bounds")
        _not_looser_than_record("power_residual_j", res, _REGISTERED_POWER_RESIDUAL_J)
        _not_looser_than_record("attrition_rate", attr, _REGISTERED_ATTRITION_RATE)
        _not_looser_than_record("kappa_cv", cv, _REGISTERED_KAPPA_CV)
        # Opposite direction: this criterion is a floor, so dropping it is the
        # permissive move. require_within_registered_budget only models
        # ceilings, hence the explicit comparison against the recorded value.
        if denom < _REGISTERED_WORK_DENOMINATOR_J:
            raise ParityToleranceError(
                f"min_work_denominator_j {denom!r} is below the recorded "
                f"{CF_CP_BUDGET}.work_denominator_floor_j "
                f"{_REGISTERED_WORK_DENOMINATOR_J!r}; change it in "
                "parity_tolerances.yaml with an approved "
                "parity_capability_changelog.yaml entry instead"
            )


@dataclass(frozen=True)
class QualificationInput:
    """WP-2 qualification telemetry evaluated fail-closed before sweeping."""

    power_balance_residual_j: float
    attrition_rate: float
    kappa_cv: float
    work_denominator_j: float
    work_ledger_status: str
    #: Names the WP-2 reading ``kappa_cv`` came from. Empty means "the caller
    #: typed a ratio", which is not qualification evidence. The gate blocks on
    #: it rather than ``__post_init__``, because which readings count is the
    #: gate's decision, like finiteness and range.
    kappa_cv_source: str = ""
    #: The WP-2 run ``kappa_cv`` must recompute from. The gate reads
    #: ``PropagatedUncertaintyReport.kappa_h`` (``std / mean``) and ignores every
    #: other observable on that report. ``None``, or a free
    #: ``ObservableUncertaintySummary``, means the caller did not hand over the
    #: run: a summary of that type is also what ``psi_hub`` is, so the gate
    #: blocks it instead of guessing which observable it came from.
    kappa_h_summary: (
        PropagatedUncertaintyReport | ObservableUncertaintySummary | None
    ) = None

    def __post_init__(self) -> None:
        """Require genuine numeric telemetry and an explicitly reported status.

        Finiteness and range stay the gate's decision so every threshold
        remains visible in its violations; this boundary only refuses values
        that are not numbers at all and statuses the ledger can never emit.
        Without it a coercible ``"4.5"`` reached the comparisons unexamined,
        and the old ``work_ledger_status`` default turned a WP-2 run that
        never reported a verdict into an earned ``"resolved"`` qualification.
        """
        for name, value in (
            ("power_balance_residual_j", self.power_balance_residual_j),
            ("attrition_rate", self.attrition_rate),
            ("kappa_cv", self.kappa_cv),
            ("work_denominator_j", self.work_denominator_j),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}")
        if not isinstance(self.kappa_cv_source, str):
            raise ValueError(
                f"kappa_cv_source must name a WP-2 reading, "
                f"got {self.kappa_cv_source!r}"
            )
        carrier = self.kappa_h_summary
        if carrier is not None and not isinstance(
            carrier, (PropagatedUncertaintyReport, ObservableUncertaintySummary)
        ):
            raise ValueError(
                "kappa_h_summary must be the PropagatedUncertaintyReport "
                f"cf_cp_uncertainty_ledger produced, got {carrier!r}"
            )
        status = self.work_ledger_status
        if not isinstance(status, str) or not status.strip():
            raise ValueError(
                f"work_ledger_status must report a WP-2 status, got {status!r}"
            )
        if status not in WP2_WORK_STATUSES:
            raise ValueError(
                f"work_ledger_status {status!r} is not a WP-2 verdict; "
                f"expected one of {WP2_WORK_STATUSES}"
            )


class _ReadOnlyDict(dict[str, Any]):
    """A ``dict`` that refuses mutation once built.

    ``MappingProxyType`` would match the sibling WP modules, but
    ``dataclasses.asdict`` deep-copies non-dict mappings and a mappingproxy
    cannot be copied, so ``asdict(verdict)`` would raise. ``asdict`` rebuilds a
    ``dict`` subclass through its constructor, which this class leaves alone.
    """

    __slots__ = ()

    def __setitem__(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        raise _read_only()

    def __delitem__(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        raise _read_only()

    # ``|=`` would mutate in place; NoReturn cannot mirror ``__or__``'s type.
    def __ior__(self, *_args: Any, **_kwargs: Any) -> NoReturn:  # type: ignore[misc]
        raise _read_only()

    def clear(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        """Refuse in-place clearing of a validated verdict mapping."""
        raise _read_only()

    def pop(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        """Refuse popping entries from a validated verdict mapping."""
        raise _read_only()

    def popitem(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        """Refuse removing items from a validated verdict mapping."""
        raise _read_only()

    def setdefault(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        """Refuse inserting defaults into a validated verdict mapping."""
        raise _read_only()

    def update(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        """Refuse updating entries in a validated verdict mapping."""
        raise _read_only()


def _read_only() -> TypeError:
    """The refusal every ``_ReadOnlyDict`` mutator raises."""
    return TypeError("a validated qualification verdict is read-only")


#: The verdict fields frozen after construction, so a holder cannot rewrite
#: what ``__post_init__`` already validated.
_VERDICT_MAPPINGS: Final[tuple[str, ...]] = (
    "applied_bounds",
    "evaluated_inputs",
    "bounds_source",
)


#: Slack for re-deriving ``kappa_cv`` from a published ``kappa_h`` summary.
#: Matches the ledger's own ``_DERIVATION_RTOL``: float64 arithmetic only.
_KAPPA_CV_DERIVATION_RTOL: Final[float] = 1e-9


def _kappa_cv_binding_violation(
    kappa_cv: object, mean: object, std: object
) -> str | None:
    """Say why ``kappa_cv`` is not ``std / mean`` of its ``kappa_h`` summary.

    Shared by the evaluator and the verdict that reports it, so a qualified
    payload is re-derived by the same rule that decided it. ``None`` means the
    ratio is bound; every other outcome (a missing summary, a non-positive mean,
    a ratio that disagrees) fails closed.
    """
    cv, mu, sigma = (_json_number(v) for v in (kappa_cv, mean, std))
    if mu is None or sigma is None:
        return (
            "kappa_cv carries no kappa_h summary from cf_cp_uncertainty_ledger, "
            "so the ratio is still a number typed beside the producer's name"
        )
    if mu <= 0.0:
        return (
            f"kappa_h summary has no positive mean ({mu!r}), so kappa_cv "
            "(std / mean) is undefined"
        )
    derived = sigma / mu
    if cv is None or not math.isclose(cv, derived, rel_tol=_KAPPA_CV_DERIVATION_RTOL):
        return (
            f"kappa_cv {kappa_cv!r} disagrees with its kappa_h summary "
            f"({derived:.12g} from std {sigma:g} / mean {mu:g})"
        )
    return None


def _absent_producer_violation(source: str) -> str:
    """State why a registered producer that does not resolve is not evidence."""
    return (
        f"kappa_cv_source {source!r} does not resolve on this branch "
        "(cf_cp_uncertainty_ledger arrives with #16029), so the reading has "
        "no WP-2 producer behind it"
    )


@dataclass(frozen=True)
class QualificationGateResult:
    """Outcome of the WP-2 qualification gate."""

    passed: bool
    gate_status: GateStatus
    violations: tuple[str, ...] = ()
    applied_bounds: Mapping[str, float] = field(default_factory=dict)
    evaluated_inputs: Mapping[str, object] = field(default_factory=dict)
    bounds_source: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Enforce consistency between passed flag, gate_status, and violations.

        The mappings are frozen before anything is judged: the checks below run
        once, so a mapping left writable let a holder publish ``qualified``
        beside a 9999 J residual and a 1e18 ceiling (PR #16031 review).
        """
        for name in _VERDICT_MAPPINGS:
            object.__setattr__(self, name, _ReadOnlyDict(getattr(self, name)))
        expected: GateStatus = "qualified" if self.passed else "blocked_unqualified"
        if self.gate_status != expected:
            raise ValueError(f"gate_status {self.gate_status!r} inconsistent")
        if self.passed and self.violations:
            raise ValueError("qualified gate cannot carry violations")
        if not self.passed and not self.violations:
            raise ValueError("blocked_unqualified gate must record violations")
        if not self.applied_bounds:
            raise ValueError(
                "a qualification verdict must name the thresholds that judged it "
                f"and the record they came from ({_BOUNDS_RECORD})"
            )
        for key, authority in _REQUIRED_PROVENANCE:
            published = self.bounds_source.get(key)
            if published != authority:
                raise ValueError(
                    "a qualification verdict must name the thresholds that judged "
                    f"it and where they came from: bounds_source[{key!r}] has to be "
                    f"{authority!r}, not {published!r}"
                )
        self._attest_to_the_record()
        if self.passed:
            self._pass_claim_matches_its_payload()

    def _attest_to_the_record(self) -> None:
        """Re-check the thresholds this verdict publishes against their authority.

        Presence was the rule, so content was never judged: a verdict could
        publish the review's bought ``1e18`` ceilings beside a
        ``bounds_source["record"]`` naming the file it did not consult, or
        satisfy "name the thresholds" with one unrelated key.
        ``QualificationBounds`` is the single authority on what
        ``parity_tolerances.yaml`` permits, so the verdict is checked by
        rebuilding that object from its own numbers rather than by restating the
        comparison here.
        """
        governed: dict[str, float] = {}
        for _, bound_key in _GOVERNED_CEILINGS + (_WORK_DENOMINATOR_CRITERION,):
            published = _json_number(self.applied_bounds.get(bound_key))
            if published is None:
                raise ValueError(
                    f"a qualification verdict must publish {bound_key} as the number "
                    f"that judged it, not {self.applied_bounds.get(bound_key)!r}"
                )
            governed[bound_key] = published
        QualificationBounds(**governed)
        for bound_key, authority in _MIRRORED_WP2_CONTRACT:
            published = _json_number(self.applied_bounds.get(bound_key))
            if published is None or published != authority:
                raise ValueError(
                    f"{bound_key} {self.applied_bounds.get(bound_key)!r} is not the "
                    f"WP-2 contract value this gate applies ({authority:g})"
                )

    def _pass_claim_matches_its_payload(self) -> None:
        """Refuse a pass that contradicts the telemetry travelling with it.

        Directional on purpose: a blocked verdict exists to publish readings
        that breach its bounds, so only ``passed=True`` is re-derived here.
        Every rule the evaluator applies to a ``"resolved"`` qualification is
        re-derived, not the subset that happens to be a threshold comparison —
        each governed reading inside ``0..ceiling``, the denominator floor, and
        the closure pair that produces the status string. Re-reading only the
        label let a payload certify 14 J of residual on a 120 J denominator,
        which the gate on this same branch refuses.
        """
        breaches: list[str] = []
        for field_name, bound_key in _GOVERNED_CEILINGS:
            value = _json_number(self.evaluated_inputs.get(field_name))
            limit = self.applied_bounds[bound_key]
            if value is None or value < 0.0 or value > limit:
                breaches.append(
                    f"{field_name} {self.evaluated_inputs.get(field_name)!r} is not "
                    f"inside 0..{bound_key} {limit:g}"
                )
        floor_name, floor_key = _WORK_DENOMINATOR_CRITERION
        denominator = _json_number(self.evaluated_inputs.get(floor_name))
        floor = self.applied_bounds[floor_key]
        if denominator is None or denominator < floor:
            breaches.append(
                f"{floor_name} {self.evaluated_inputs.get(floor_name)!r} "
                f"under {floor_key} {floor:g}"
            )
        residual = _json_number(self.evaluated_inputs.get("power_balance_residual_j"))
        status = self.evaluated_inputs.get("work_ledger_status")
        if status != "resolved":
            breaches.append(f"work_ledger_status {status!r} is not 'resolved'")
        elif residual is not None and denominator is not None and denominator > 0.0:
            # WP-2 derives "resolved" from this pair, so a pass has to re-derive
            # it rather than re-read the label. Re-checking the published numbers
            # instead of the WP-2 constants keeps the payload the authority and
            # adds no second copy of the contract: _attest_to_the_record already
            # refused any verdict that spoofed them. 14 J on 120 J is a 0.117
            # relative residual, which the evaluator blocks and this payload used
            # to certify.
            budget = self.applied_bounds["closure_relative_residual"]
            ledger_floor = self.applied_bounds["work_floor_j"]
            if denominator < ledger_floor or abs(residual) / denominator > budget:
                breaches.append(
                    f"work_ledger_status 'resolved' contradicts the WP-2 closure "
                    f"contract published with it: residual {residual:g} on "
                    f"denominator {denominator:g} (floor {ledger_floor:g} J, budget "
                    f"{budget:g} relative)"
                )
        source = self.evaluated_inputs.get("kappa_cv_source")
        if not isinstance(source, str) or source not in KAPPA_CV_PRODUCERS:
            breaches.append(
                f"kappa_cv_source {source!r} names no registered producer "
                f"({', '.join(KAPPA_CV_PRODUCERS)})"
            )
        else:
            published = self.evaluated_inputs.get("kappa_cv_producer_importable")
            measured = _kappa_cv_producer_importable(source)
            if published is not measured:
                breaches.append(
                    f"kappa_cv_producer_importable {published!r} was not "
                    "measured by the import system"
                )
            elif not measured:
                breaches.append(_absent_producer_violation(source))
            else:
                unbound = _kappa_cv_binding_violation(
                    self.evaluated_inputs.get("kappa_cv"),
                    self.evaluated_inputs.get("kappa_h_mean"),
                    self.evaluated_inputs.get("kappa_h_std"),
                )
                if unbound is not None:
                    breaches.append(unbound)
                elif self.evaluated_inputs.get("kappa_h_origin") != _KAPPA_H_ORIGIN:
                    breaches.append(
                        "kappa_h_origin "
                        f"{self.evaluated_inputs.get('kappa_h_origin')!r} is not "
                        f"{_KAPPA_H_ORIGIN!r}"
                    )
        if breaches:
            raise ValueError(
                "a qualified verdict cannot contradict its own payload: "
                + "; ".join(breaches)
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the outcome together with the bounds that decided it.

        A qualification is only interpretable next to the thresholds that
        produced it, so the applied bounds and the telemetry they judged
        travel with the verdict instead of being reconstructible only by
        whoever held the ``QualificationBounds`` object. The provenance tags
        are emitted here too: this class is exported and the gate returns it
        directly, so a verdict serialised without a sweep report would
        otherwise contradict the module docstring's promise.
        """
        return {
            "provenance_tag": MODEL_SCENARIO_PROVENANCE,
            "observational_claim": False,
            "passed": self.passed,
            "gate_status": self.gate_status,
            "violations": list(self.violations),
            "applied_bounds": dict(self.applied_bounds),
            "evaluated_inputs": dict(self.evaluated_inputs),
            "bounds_source": dict(self.bounds_source),
        }


@dataclass(frozen=True)
class PhaseLockCondition:
    """Baseline kinematics and H2 radius-lock coupling parameters for one phase."""

    phase_name: str
    lock_strength: float = 1.0
    baseline_clubhead_speed_mps: float = 42.0
    baseline_radius_m: float = 0.85
    contraction_ratio: float = 0.08
    speed_exponent: float = 1.0
    release_lag_gain_deg: float = 5.5

    def __post_init__(self) -> None:
        """Validate phase name, lock strength bounds, and kinematic parameters."""
        _validate_phase_and_lock(self.phase_name, self.lock_strength)
        speed = _require_finite(self.baseline_clubhead_speed_mps, "baseline_speed")
        radius = _require_finite(self.baseline_radius_m, "baseline_radius_m")
        ratio = _require_finite(self.contraction_ratio, "contraction_ratio")
        _require_finite(self.speed_exponent, "speed_exponent")
        _require_finite(self.release_lag_gain_deg, "release_lag_gain_deg")
        if speed <= 0.0 or radius <= 0.0 or not 0.0 < ratio < 0.9:
            raise ValueError("Invalid phase kinematic parameters")


@dataclass(frozen=True)
class H2PhaseSweepSample:
    """Single deterministic sample from an H2 matched-phase radius-lock sweep.

    The radii the row was derived from travel with it: ``curvature_delta_inv_m``
    is computed from them, so publishing both lets a reader re-derive the
    curvature delta and recover the contraction ratio behind it without this
    module's private constants. They are modelled geometry, never a measurement.
    """

    phase_name: str
    lock_strength: float
    baseline_clubhead_speed_mps: float
    perturbed_clubhead_speed_mps: float
    speed_delta_mps: float
    release_angle_delta_deg: float
    curvature_delta_inv_m: float
    baseline_radius_m: float
    modelled_locked_radius_m: float

    def __post_init__(self) -> None:
        """Validate finiteness, lock bounds, speed delta and radius consistency."""
        _validate_phase_and_lock(self.phase_name, self.lock_strength)
        base = _require_finite(self.baseline_clubhead_speed_mps, "baseline_speed")
        pert = _require_finite(self.perturbed_clubhead_speed_mps, "perturbed_speed")
        delta = _require_finite(self.speed_delta_mps, "speed_delta_mps")
        _require_finite(self.release_angle_delta_deg, "release_angle_delta_deg")
        _require_finite(self.curvature_delta_inv_m, "curvature_delta_inv_m")
        if (
            base <= 0.0
            or pert < 0.0
            or not math.isclose(delta, pert - base, abs_tol=1e-9)
        ):
            raise ValueError("Invalid speed values or speed_delta_mps mismatch")

        for label, radius in (
            ("baseline_radius_m", self.baseline_radius_m),
            ("modelled_locked_radius_m", self.modelled_locked_radius_m),
        ):
            if not math.isfinite(radius) or radius <= 0.0:
                raise ValueError(
                    f"{label} {radius!r} must be a finite positive radius in metres"
                )
        if self.modelled_locked_radius_m > self.baseline_radius_m:
            raise ValueError(
                "modelled_locked_radius_m "
                f"{self.modelled_locked_radius_m!r} exceeds baseline_radius_m "
                f"{self.baseline_radius_m!r}: a radius lock contracts the radius"
            )
        # A curvature delta no published radius pair produces is exactly the
        # self-confirming number the WP-4 review objected to (#16014).
        recomputed = (1.0 / self.modelled_locked_radius_m) - (
            1.0 / self.baseline_radius_m
        )
        if not math.isclose(
            self.curvature_delta_inv_m,
            recomputed,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "curvature_delta_inv_m "
                f"{self.curvature_delta_inv_m!r} disagrees with the published radii "
                f"({recomputed:.12g} from {self.baseline_radius_m!r} m to "
                f"{self.modelled_locked_radius_m!r} m)"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this sample with the provenance the module promises."""
        payload = asdict(self)
        payload["provenance_tag"] = MODEL_SCENARIO_PROVENANCE
        payload["observational_claim"] = False
        return payload


@dataclass(frozen=True)
class H2PerturbationSweepReport:
    """Report returned by the gated H2 radius-lock matched-phase sweep."""

    provenance_tag: Literal["model_scenario"]
    gate: QualificationGateResult
    samples: tuple[H2PhaseSweepSample, ...] = ()

    def __post_init__(self) -> None:
        """Enforce model_scenario provenance and that the rows match the claim.

        ``export_model_scenario_dict`` derives ``sweep_executed`` from the pass
        flag, so a qualified report with no rows told a reader the sweep ran when
        it produced nothing to read. A verdict on its own serialises through
        ``QualificationGateResult.to_dict``, which carries the same tags.
        """
        if self.provenance_tag != MODEL_SCENARIO_PROVENANCE:
            raise ValueError(f"provenance_tag must be {MODEL_SCENARIO_PROVENANCE!r}")
        if not self.gate.passed and self.samples:
            raise ValueError("blocked sweep report must not contain samples")
        if self.gate.passed and not self.samples:
            raise ValueError(
                "qualified sweep report must contain the samples it claims to have "
                "swept; export a verdict alone with QualificationGateResult.to_dict"
            )

    def to_dict(self) -> dict[str, Any]:
        """Export the report using strict model-scenario provenance tagging."""
        return export_model_scenario_dict(self)


#: Phase baselines for the default sweep. Model-internal assumptions with no
#: capture or literature anchor — stated here and published as
#: ``PHASE_CONDITION_PROVENANCE`` so neither a reader of this file nor of an
#: exported scenario has to infer it from the absence of a source.
_DEFAULT_PHASE_CONDITIONS: Final[dict[str, PhaseLockCondition]] = {
    name: PhaseLockCondition(name, 1.0, spd, rad, ratio, exp, lag)
    for name, spd, rad, ratio, exp, lag in (
        ("early_downswing", 24.0, 0.72, 0.04, 0.85, 3.0),
        ("mid_downswing", 35.0, 0.82, 0.08, 1.00, 5.5),
        ("late_release", 44.0, 0.94, 0.14, 1.15, 9.0),
    )
}


def _kappa_cv_producer_importable(producer: str) -> bool:
    """Whether the named producer actually resolves on this branch.

    Measured through the import system rather than read back from the claim, so
    a payload cannot certify its own provenance. ``find_spec`` raises instead of
    returning None when a parent package is missing, which still means "no
    producer here".
    """
    try:
        return (
            importlib.util.find_spec(f"src.shared.python.biomechanics.{producer}")
            is not None
        )
    except (ImportError, ValueError):
        return False


def _work_ledger_violations(q_input: QualificationInput) -> list[str]:
    """Return the work-ledger status and closure violations for ``q_input``.

    Postcondition: empty iff the ledger is ``resolved`` and, where residual and
    denominator are finite, the residual closes within the WP-2 contract.
    """
    if q_input.work_ledger_status != "resolved":
        return [
            f"work_ledger_status must be 'resolved', got {q_input.work_ledger_status!r}"
        ]
    res = float(q_input.power_balance_residual_j)
    denom = float(q_input.work_denominator_j)
    if not (math.isfinite(res) and math.isfinite(denom)):
        return []
    frac = abs(res) / denom if denom > 0.0 else 1.0
    if denom < WP2_WORK_FLOOR_J or frac > WP2_CLOSURE_RELATIVE_RESIDUAL:
        return [
            "work_ledger_status 'resolved' contradicts the WP-2 "
            f"closure contract: residual {res:g} on denominator "
            f"{denom:g} (floor {WP2_WORK_FLOOR_J:g} J, budget "
            f"{WP2_CLOSURE_RELATIVE_RESIDUAL:g} relative)"
        ]
    return []


#: Published when the credited moments were taken from the report's kappa_h.
#: A pass that omits it reopens the hole where any summary of the same type
#: could stand in for that attribute.
_KAPPA_H_ORIGIN: Final[str] = "PropagatedUncertaintyReport.kappa_h"


def _credited_kappa_moments(
    q_input: QualificationInput,
) -> tuple[float | None, float | None]:
    """Return the mean and std the gate is allowed to bind ``kappa_cv`` to.

    Postcondition: both values come from ``PropagatedUncertaintyReport.kappa_h``,
    or both are ``None``. A free summary is not read: it has no observable name,
    and ``psi_hub`` is the same type.
    """
    carrier = q_input.kappa_h_summary
    if isinstance(carrier, PropagatedUncertaintyReport):
        return float(carrier.kappa_h.mean), float(carrier.kappa_h.std)
    return None, None


def _free_summary_violation(carrier: object) -> str | None:
    """Refuse a summary that was not taken off the report's ``kappa_h``."""
    if isinstance(carrier, ObservableUncertaintySummary):
        return (
            "kappa_cv must be read from PropagatedUncertaintyReport.kappa_h; "
            "a free ObservableUncertaintySummary does not say which observable "
            "it summarises"
        )
    return None


def _kappa_cv_attribution_violation(
    q_input: QualificationInput,
    source: str,
    kappa_mean: object,
    kappa_std: object,
) -> tuple[str | None, bool]:
    """Judge the ``kappa_cv`` attribution against the producer registry.

    Returns ``(violation, producer_importable)``; ``violation`` is ``None`` only
    when ``source`` names a registered, importable producer whose ``kappa_h``
    summary binds the claimed ``kappa_cv``.
    """
    if not source:
        return (
            "kappa_cv is unattributed: name cf_cp_uncertainty_ledger and pass "
            "its kappa_h summary, because a bare ratio typed at the call site "
            "is not WP-2 evidence",
            False,
        )
    if source not in KAPPA_CV_PRODUCERS:
        return (
            f"kappa_cv_source {q_input.kappa_cv_source!r} names no registered "
            f"producer; accepted: {', '.join(KAPPA_CV_PRODUCERS)}",
            False,
        )
    if not _kappa_cv_producer_importable(source):
        return _absent_producer_violation(source), False
    identity = _free_summary_violation(q_input.kappa_h_summary)
    if identity is not None:
        return identity, True
    return _kappa_cv_binding_violation(q_input.kappa_cv, kappa_mean, kappa_std), True


def evaluate_wp2_qualification_gate(
    q_input: QualificationInput, bounds: QualificationBounds | None = None
) -> QualificationGateResult:
    """Evaluate WP-2 qualification criteria fail-closed."""
    active = bounds if bounds is not None else QualificationBounds()
    violations: list[str] = []
    checks = tuple(
        (field_name, getattr(q_input, field_name), getattr(active, bound_key))
        for field_name, bound_key in _GOVERNED_CEILINGS
    )
    for name, raw_val, max_val in checks:
        val = float(raw_val)
        if not math.isfinite(val):
            violations.append(f"{name} is non-finite: {raw_val!r}")
        elif val < 0.0:
            violations.append(f"{name} is negative: {val}")
        elif val > max_val:
            violations.append(f"{name} ({val}) exceeds max ({max_val})")

    denom = float(q_input.work_denominator_j)
    if not math.isfinite(denom):
        violations.append(
            f"work_denominator_j is non-finite: {q_input.work_denominator_j!r}"
        )
    elif denom < active.min_work_denominator_j:
        violations.append(
            f"work_denominator_j ({denom}) < min ({active.min_work_denominator_j})"
        )
    violations.extend(_work_ledger_violations(q_input))

    source = q_input.kappa_cv_source.strip()
    raw_mean, raw_std = _credited_kappa_moments(q_input)
    kappa_mean = None if raw_mean is None else _json_safe(raw_mean)
    kappa_std = None if raw_std is None else _json_safe(raw_std)
    kappa_violation, producer_importable = _kappa_cv_attribution_violation(
        q_input, source, kappa_mean, kappa_std
    )
    if kappa_violation is not None:
        violations.append(kappa_violation)

    passed = not violations
    status: GateStatus = "qualified" if passed else "blocked_unqualified"
    return QualificationGateResult(
        passed=passed,
        gate_status=status,
        violations=tuple(violations),
        applied_bounds={
            "max_power_residual_j": float(active.max_power_residual_j),
            "max_attrition_rate": float(active.max_attrition_rate),
            "max_kappa_cv": float(active.max_kappa_cv),
            "min_work_denominator_j": float(active.min_work_denominator_j),
            "closure_relative_residual": WP2_CLOSURE_RELATIVE_RESIDUAL,
            "work_floor_j": WP2_WORK_FLOOR_J,
        },
        evaluated_inputs={
            "power_balance_residual_j": _json_safe(q_input.power_balance_residual_j),
            "attrition_rate": _json_safe(q_input.attrition_rate),
            "kappa_cv": _json_safe(q_input.kappa_cv),
            # The matched form, not the raw claim: the registry test above runs
            # on ``source``, so publishing the untrimmed string writes a
            # producer name that ``KAPPA_CV_PRODUCERS`` itself rejects and an
            # audit filtering qualified verdicts by producer loses the rows the
            # registry exists to vouch for.
            "kappa_cv_source": source,
            "kappa_cv_producer_importable": producer_importable,
            "kappa_h_mean": kappa_mean,
            "kappa_h_std": kappa_std,
            "kappa_h_origin": (
                _KAPPA_H_ORIGIN
                if isinstance(q_input.kappa_h_summary, PropagatedUncertaintyReport)
                else None
            ),
            "work_denominator_j": _json_safe(q_input.work_denominator_j),
            "work_ledger_status": q_input.work_ledger_status,
        },
        bounds_source={
            "record": _BOUNDS_RECORD,
            "budget": CF_CP_BUDGET,
            "kappa_cv_definition": KAPPA_CV_DEFINITION,
        },
    )


def _simulate_phase_lock_sample(
    condition: PhaseLockCondition, lock_strength: float
) -> H2PhaseSweepSample:
    """Compute deterministic H2 radius-lock response for one phase and strength."""
    strength = _require_finite(lock_strength, "lock_strength")
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"lock_strength must be in [0, 1], got {strength}")
    eff_strength = strength * condition.lock_strength
    base_r = condition.baseline_radius_m
    eff_r = base_r * (1.0 - condition.contraction_ratio * eff_strength)
    base_v = condition.baseline_clubhead_speed_mps
    try:
        pert_v = base_v * ((eff_r / base_r) ** condition.speed_exponent)
    except OverflowError as exc:
        # The exponent is only required to be finite and the radius ratio is
        # below one, so a large negative exponent overflows here rather than
        # failing this module's own ValueError contract.
        raise ValueError(
            f"phase_lock speed_exponent {condition.speed_exponent:g} overflows "
            f"for radius ratio {eff_r / base_r:.6g} (#16014)"
        ) from exc
    return H2PhaseSweepSample(
        phase_name=condition.phase_name,
        lock_strength=strength,
        baseline_clubhead_speed_mps=base_v,
        perturbed_clubhead_speed_mps=pert_v,
        speed_delta_mps=pert_v - base_v,
        release_angle_delta_deg=-condition.release_lag_gain_deg
        * eff_strength
        * (base_r / eff_r),
        curvature_delta_inv_m=(1.0 / eff_r) - (1.0 / base_r),
        baseline_radius_m=base_r,
        modelled_locked_radius_m=eff_r,
    )


def _validated_axes(
    phases: Sequence[str], lock_strengths: Sequence[float]
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Return the sweep axes once they are known to be usable at all.

    These are preconditions of the sweep, not of qualification, so they are
    checked ahead of the gate. Validating them only when WP-2 happens to pass
    hides a caller error behind a blocked verdict, which reads as a clean
    refusal to sweep rather than as the malformed request it is.
    """
    if not phases or not lock_strengths:
        raise ValueError("phases and lock_strengths must be non-empty")
    for phase in phases:
        if phase not in VALID_SWEEP_PHASES:
            raise ValueError(f"Unsupported phase {phase!r}")
    strengths = tuple(
        _require_finite(strength, "lock_strength") for strength in lock_strengths
    )
    for strength in strengths:
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"lock_strength must be in [0, 1], got {strength}")
    return tuple(phases), strengths


def run_gated_h2_radius_lock_sweep(
    q_input: QualificationInput,
    bounds: QualificationBounds | None = None,
    phases: Sequence[str] = VALID_SWEEP_PHASES,
    lock_strengths: Sequence[float] = (0.25, 0.5, 1.0),
    phase_conditions: Mapping[str, PhaseLockCondition] | None = None,
) -> H2PerturbationSweepReport:
    """Run deterministic H2 radius-lock sweep only when WP-2 gate passes."""
    axes, strengths = _validated_axes(phases, lock_strengths)
    gate = evaluate_wp2_qualification_gate(q_input, bounds)
    if not gate.passed:
        return H2PerturbationSweepReport(MODEL_SCENARIO_PROVENANCE, gate, ())

    conditions = {**_DEFAULT_PHASE_CONDITIONS, **(phase_conditions or {})}
    samples: list[H2PhaseSweepSample] = []
    for phase in axes:
        condition = conditions[phase]
        if condition.phase_name != phase:
            raise ValueError(
                f"phase_conditions[{phase!r}] mismatch: {condition.phase_name!r}"
            )
        for strength in strengths:
            samples.append(_simulate_phase_lock_sample(condition, strength))

    return H2PerturbationSweepReport(MODEL_SCENARIO_PROVENANCE, gate, tuple(samples))


def export_model_scenario_dict(report: H2PerturbationSweepReport) -> dict[str, Any]:
    """Serialize an H2 perturbation sweep report with strict non-observational tags.

    The derivation statements travel with the payload rather than living only in
    the change fragment: a reader of the JSON is the one who would otherwise
    mistake nine rows for nine measurements, and would have to open this file to
    learn they are one closed form sampled three times.
    """
    if not isinstance(report, H2PerturbationSweepReport):
        raise TypeError("report must be an H2PerturbationSweepReport")
    if report.provenance_tag != MODEL_SCENARIO_PROVENANCE:
        raise ValueError("report provenance_tag must be 'model_scenario'")
    return {
        "provenance_tag": MODEL_SCENARIO_PROVENANCE,
        "observational_claim": False,
        "sweep_executed": report.gate.passed,
        "sweep_derivation": SWEEP_DERIVATION,
        "phase_condition_provenance": PHASE_CONDITION_PROVENANCE,
        "gate": report.gate.to_dict(),
        "samples": [sample.to_dict() for sample in report.samples],
    }
