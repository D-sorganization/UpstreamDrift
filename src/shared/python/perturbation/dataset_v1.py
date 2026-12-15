"""``swing-perturbation-dataset-v1`` row contract and validator (#16159 P0).

Rows pin one anchor, the coefficient basis and order, torque/rate authority,
pointwise residuals, constraint margins, deterministic impact + flight outputs,
evidence level and reject reason. Encodes the panel rules: accepted proposals
must pass native simulator replay; rejected rows stay with a reason; residuals
carry the ADR-0062 ``zvcf/2`` tag and per-row engine capability; the P1-vs-P2
adoption metric is frozen here, before either planner exists.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np

from src.shared.python.simulation_backends.zvcf_v2 import (
    AdapterCapability,
    CounterfactualId,
)

from .trial_evidence import (
    ImpactObservation,
    SampledInput,
    _readonly_array,
    _require_digest,
    _require_stable_id,
    _validate_samples,
)

PERTURBATION_DATASET_SCHEMA_ID = "swing-perturbation-dataset-v1"
_COMMIT40 = re.compile(r"^[0-9a-f]{40}$")

EvidenceLevel = Literal[
    "synthetic", "native_sim", "open_loop_replay", "physical_qualified"
]
EVIDENCE_LEVELS: frozenset[str] = frozenset(get_args(EvidenceLevel))
NATIVE_REPLAY_EVIDENCE_LEVELS: frozenset[str] = EVIDENCE_LEVELS - {"synthetic"}

#: Frozen P1-vs-P2 adoption metric; the gate cannot be retuned afterwards.
ADOPTION_METRIC_ID = "replay-qualified-target-success-per-simulator-call/v1"


def _require_level(value: object, name: str, allowed: frozenset[str]) -> None:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}")


def _require_finite_vector(
    values: object, name: str, length: int | None = None, positive: bool = False
) -> None:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of numbers")
    if length is not None and len(values) != length:
        raise ValueError(f"{name} must align with the coefficient order ({length})")
    if not all(np.isfinite(value) for value in values):
        raise ValueError(f"{name} must be finite")
    if positive and any(value <= 0.0 for value in values):
        raise ValueError(f"{name} must be strictly positive")


def _check_samples(values: object, name: str) -> None:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of SampledInput")
    _validate_samples(tuple(values), name)


@dataclass(frozen=True)
class AnchorPin:
    """Pins one dataset to a cold-replay-qualified anchor and model revision."""

    anchor_id: str
    anchor_commit: str
    model_hash: str
    basis_id: str
    engine_id: str
    capability: AdapterCapability

    def __post_init__(self) -> None:
        _require_stable_id(self.anchor_id, "anchor_id")
        if not _COMMIT40.fullmatch(str(self.anchor_commit)):
            raise ValueError("anchor_commit must be a 40-character lowercase sha")
        _require_digest(self.model_hash, "model_hash")
        _require_stable_id(self.basis_id, "basis_id (phase-local normalized basis)")
        _require_stable_id(self.engine_id, "engine_id")
        if not isinstance(self.capability, AdapterCapability):
            raise TypeError("capability must be an ADR-0062 AdapterCapability")


@dataclass(frozen=True)
class CoefficientVector:
    """Phase-local normalized coefficients with their pinned application order."""

    order: tuple[str, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if isinstance(self.order, (str, bytes)) or not isinstance(self.order, Sequence):
            raise TypeError("order must be a sequence of coefficient names")
        for name in self.order:
            _require_stable_id(name, "coefficient name")
        if len(set(self.order)) != len(self.order):
            raise ValueError("coefficient order names must be unique")
        _require_finite_vector(self.values, "coefficient values", len(self.order))


@dataclass(frozen=True)
class TorqueBounds:
    """Torque-actuated authority per coefficient; rate bounds keep torque-only scope."""

    abs_torque_Nm: tuple[float, ...]
    abs_torque_rate_Nm_s: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.abs_torque_Nm) != len(self.abs_torque_rate_Nm_s):
            raise ValueError("torque and torque-rate bounds must cover the same joints")
        _require_finite_vector(self.abs_torque_Nm, "abs_torque_Nm", positive=True)
        _require_finite_vector(
            self.abs_torque_rate_Nm_s, "abs_torque_rate_Nm_s", positive=True
        )


@dataclass(frozen=True)
class ResidualReport:
    """Convergence/KKT totals plus the pointwise ZVCF v2 diagnostic (#16152)."""

    convergence: float
    kkt: float
    zvcf_pointwise: np.ndarray
    counterfactual_id: CounterfactualId

    def __post_init__(self) -> None:
        for name, value in (("convergence", self.convergence), ("kkt", self.kkt)):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} residual must be finite and non-negative")
        array = _readonly_array(self.zvcf_pointwise, "zvcf_pointwise", 1)
        object.__setattr__(self, "zvcf_pointwise", array)
        if not isinstance(self.counterfactual_id, CounterfactualId):
            raise TypeError("counterfactual_id must be an ADR-0062 CounterfactualId")
        if self.counterfactual_id is not CounterfactualId.ZVCF_V2:
            raise ValueError(
                f"residuals must be tagged zvcf/2, got {self.counterfactual_id.value!r}"
            )


@dataclass(frozen=True)
class PerturbationRow:
    """One retained dataset row, accepted or rejected."""

    row_id: str
    kind: Literal["baseline", "perturbation"]
    anchor: AnchorPin
    coefficients: CoefficientVector
    control_delta: tuple[float, ...]
    torque_bounds: TorqueBounds
    residuals: ResidualReport | None
    constraint_margins: tuple[SampledInput, ...]
    impact: ImpactObservation | None
    flight: tuple[SampledInput, ...]
    evidence_level: EvidenceLevel
    accepted: bool
    reject_reason: str | None
    schema: str = PERTURBATION_DATASET_SCHEMA_ID

    def __post_init__(self) -> None:
        if self.schema != PERTURBATION_DATASET_SCHEMA_ID:
            raise ValueError(f"schema must be {PERTURBATION_DATASET_SCHEMA_ID!r}")
        _require_stable_id(self.row_id, "row_id")
        _require_level(self.kind, "kind", frozenset({"baseline", "perturbation"}))
        if not isinstance(self.anchor, AnchorPin):
            raise TypeError("anchor must be an AnchorPin")
        if not isinstance(self.coefficients, CoefficientVector):
            raise TypeError("coefficients must be a CoefficientVector")
        if not isinstance(self.torque_bounds, TorqueBounds):
            raise TypeError("torque_bounds must be a TorqueBounds")
        length = len(self.coefficients.order)
        if len(self.torque_bounds.abs_torque_Nm) != length:
            raise ValueError(f"torque_bounds must match coefficient order ({length})")
        _require_finite_vector(self.control_delta, "control_delta", length)
        if self.kind == "baseline" and any(self.control_delta):
            raise ValueError("baseline rows must carry an all-zero control_delta")
        if self.kind == "perturbation" and not any(self.control_delta):
            raise ValueError("perturbation rows must carry a non-zero control_delta")
        if self.residuals is not None and not isinstance(
            self.residuals, ResidualReport
        ):
            raise TypeError("residuals must be a ResidualReport or None")
        _check_samples(self.constraint_margins, "constraint_margins")
        _check_samples(self.flight, "flight")
        if self.impact is not None and not isinstance(self.impact, ImpactObservation):
            raise TypeError("impact must be an ImpactObservation or None")
        _require_level(self.evidence_level, "evidence_level", EVIDENCE_LEVELS)
        if type(self.accepted) is not bool:
            raise TypeError("accepted must be bool")
        if not self.accepted:
            if (
                not isinstance(self.reject_reason, str)
                or not self.reject_reason.strip()
            ):
                raise ValueError("rejected rows must retain a non-empty reject_reason")
            return
        if self.reject_reason is not None:
            raise ValueError("reject_reason must be None when accepted is True")
        if self.evidence_level not in NATIVE_REPLAY_EVIDENCE_LEVELS:
            raise ValueError(
                f"accepted rows require a native-replay level, got {self.evidence_level!r}"
            )
        if self.residuals is None:
            raise ValueError("accepted rows require residuals from the replay")
        if self.impact is None:
            raise ValueError("accepted rows require the deterministic impact state")
        if not self.flight:
            raise ValueError("accepted rows require deterministic flight outputs")


def training_eligible_rows(
    rows: Iterable[PerturbationRow],
) -> tuple[PerturbationRow, ...]:
    """Loader-level P2 gate (#16159): native-replayed accepted rows only.

    Enforced here rather than by convention, so a synthetic or rejected row
    cannot reach a trainer even if a producer writes it.
    """
    return tuple(
        row
        for row in rows
        if row.accepted and row.evidence_level in NATIVE_REPLAY_EVIDENCE_LEVELS
    )


def adoption_success_per_simulator_call(
    qualified_targets: int, simulator_calls: int
) -> float:
    """The frozen ``ADOPTION_METRIC_ID``: success per call, training included.

    ``simulator_calls`` must count every call a learned planner charged, so it
    cannot win the P1-vs-P2 gate by hiding its data cost.
    """
    for name, value in (
        ("qualified_targets", qualified_targets),
        ("simulator_calls", simulator_calls),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise TypeError(f"{name} must be a non-negative int")
    if simulator_calls == 0 or qualified_targets > simulator_calls:
        raise ValueError("simulator_calls must be positive and cover qualified_targets")
    return qualified_targets / simulator_calls


def _require_coefficient_order(order: object) -> None:
    if isinstance(order, (str, bytes)) or not isinstance(order, Sequence):
        raise TypeError("coefficient_order must be a sequence of coefficient names")
    if not order:
        raise ValueError("coefficient_order must not be empty")
    for name in order:
        _require_stable_id(name, "coefficient name")
    if len(set(order)) != len(order):
        raise ValueError("coefficient_order names must be unique")


def _signed_direction(row: PerturbationRow) -> tuple[int, int] | None:
    """Map a one-at-a-time perturbation row to ``(coefficient index, sign)``."""
    nonzero = [index for index, value in enumerate(row.control_delta) if value != 0.0]
    if len(nonzero) != 1:
        return None
    index = nonzero[0]
    return index, 1 if row.control_delta[index] > 0.0 else -1


@dataclass(frozen=True)
class SwingPerturbationDataset:
    """One ``swing-perturbation-dataset-v1`` document (#16159 P0).

    Invariants: every row is pinned to the document anchor and coefficient
    order, row ids are unique, and exactly one all-zero baseline row exists.
    Rejected rows are retained; the verified-wave gate decides which count.
    """

    dataset_id: str
    anchor: AnchorPin
    coefficient_order: tuple[str, ...]
    rows: tuple[PerturbationRow, ...]
    schema: str = PERTURBATION_DATASET_SCHEMA_ID

    def __post_init__(self) -> None:
        if self.schema != PERTURBATION_DATASET_SCHEMA_ID:
            raise ValueError(f"schema must be {PERTURBATION_DATASET_SCHEMA_ID!r}")
        _require_stable_id(self.dataset_id, "dataset_id")
        if not isinstance(self.anchor, AnchorPin):
            raise TypeError("anchor must be an AnchorPin")
        _require_coefficient_order(self.coefficient_order)
        if not isinstance(self.rows, tuple) or not self.rows:
            raise ValueError("rows must be a non-empty tuple of PerturbationRow")
        if any(not isinstance(row, PerturbationRow) for row in self.rows):
            raise TypeError("rows must contain PerturbationRow")
        if len({row.row_id for row in self.rows}) != len(self.rows):
            raise ValueError("row_id values must be unique")
        for row in self.rows:
            if row.anchor != self.anchor:
                raise ValueError(f"row {row.row_id!r} is pinned to another anchor")
            if row.coefficients.order != self.coefficient_order:
                raise ValueError(f"row {row.row_id!r} uses another coefficient order")
        if sum(row.kind == "baseline" for row in self.rows) != 1:
            raise ValueError("a dataset carries exactly one baseline row")
        if any(self.baseline.coefficients.values):
            raise ValueError("the baseline row must carry all-zero coefficients")

    @property
    def baseline(self) -> PerturbationRow:
        """The single unperturbed row."""
        return next(row for row in self.rows if row.kind == "baseline")

    @property
    def accepted_rows(self) -> tuple[PerturbationRow, ...]:
        return tuple(row for row in self.rows if row.accepted)

    @property
    def rejected_rows(self) -> tuple[PerturbationRow, ...]:
        return tuple(row for row in self.rows if not row.accepted)

    @property
    def training_rows(self) -> tuple[PerturbationRow, ...]:
        """Rows a P2 trainer may see (native-replayed accepted rows only)."""
        return training_eligible_rows(self.rows)

    def signed_design_gaps(self) -> tuple[str, ...]:
        """Missing ``+``/``-`` one-at-a-time accepted rows per coefficient."""
        covered = {
            direction
            for row in self.accepted_rows
            if row.kind == "perturbation"
            if (direction := _signed_direction(row)) is not None
        }
        return tuple(
            f"{name}{label}"
            for index, name in enumerate(self.coefficient_order)
            for sign, label in ((1, "+"), (-1, "-"))
            if (index, sign) not in covered
        )


def require_verified_perturbation_wave(dataset: SwingPerturbationDataset) -> None:
    """P0 acceptance: one replayed baseline plus both signs of each coefficient.

    The first verified dataset is 1 baseline + 8 signed torque-only
    perturbations over 4 phase-local coefficients, i.e. ``2 * len(order)``
    one-at-a-time rows. Rejected rows are retained but never satisfy the wave.
    """
    if not isinstance(dataset, SwingPerturbationDataset):
        raise TypeError("dataset must be a SwingPerturbationDataset")
    if not dataset.baseline.accepted:
        raise ValueError("the baseline row must be accepted after native replay")
    gaps = dataset.signed_design_gaps()
    if gaps:
        raise ValueError(
            "verified wave is missing accepted signed rows: " + ", ".join(gaps)
        )
