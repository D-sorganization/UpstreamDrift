"""Cross-model comparison of per-level lumbar loads (SPN-14b, #12770).

Composes finished SPN-13a receipts, one per arm, into pairwise lumbar deltas
with an attribution label.  It runs no solver and adds no coupling or load
code: tables and deltas come from :mod:`~.study_aggregation`.

Two arms can differ in ``distribution``, ``geometry``, ``muscles`` and
``passive_stiffness``.  A pair is attributed to a factor only when that is its
single difference, else it is ``confounded``.  Different base models always
differ in geometry and muscles together, so no cross-model pair is attributed.

Fail-closed rules (:class:`ComparisonIntegrityError`):

* compared arms share every input hash, every request setting that is not
  bound to the model, and the code and solver versions;
* arms of one base model also share the model-bound settings, and share the
  segmental model hash exactly when their passive stiffness is the same;
* arms that are ``unavailable`` or not ``pass`` are listed, never compared.

``base_model`` and ``passive_stiffness`` are declared by the caller.  The hashes
prove that a passive variant is a different file, not that only its passive
elements changed; that its own couplers are unchanged rests on the same
declaration.  ``scientific_status`` is always ``unqualified``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from src.engines.physics_engines.opensim.python.spine.spn14b_same_swing_runner import (
    LUMBAR_LEVELS,
)
from src.engines.physics_engines.opensim.python.spine.study_aggregation import (
    VariantDelta,
    aggregate_receipts,
    compare,
)
from src.engines.physics_engines.opensim.python.spine.study_receipt import (
    SpineStudyReceipt,
    load_receipt,
)
from src.shared.python.contracts import ensure

__all__ = [
    "ArmRecord",
    "ArmPair",
    "ComparisonArm",
    "ComparisonIntegrityError",
    "CrossModelReport",
    "build_cross_model_comparison",
]

CONFOUNDED = "confounded"
_MODEL_ROLE = "segmental_model"
#: The asset manifest is hashed only for licensed arms.
_UNSHARED_ROLES = (_MODEL_ROLE, "config:spine_model_assets.json")
#: Free to differ; the model file is checked by hash, not by name.
_FILE_FIELDS = ("study_id", "model", "asset_id")
_LAW_FIELDS = ("coupling_law_id", "restrict_law_to_model")
_MODEL_BOUND_FIELDS = (
    "model_id",
    "torso_alignment",
    "muscle_model_policy",
    "unlock_driven_coordinates",
)
_VERSIONS = ("code_version", "opensim_version", "scipy_version", "numpy_version")


class ComparisonIntegrityError(ValueError):
    """Two arms do not hold fixed what the comparison design requires."""


@dataclass(frozen=True)
class ComparisonArm:
    """One requested arm: a receipt, or the reason why there is none.

    Preconditions: non-empty ids and exactly one of ``receipt_path`` and
    ``unavailable_reason`` (``ValueError``); a ``bool`` state (``TypeError``).
    """

    arm_id: str
    base_model: str
    passive_stiffness: bool
    receipt_path: Path | None = None
    unavailable_reason: str = ""

    def __post_init__(self) -> None:
        for name in ("arm_id", "base_model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.passive_stiffness, bool):
            raise TypeError("passive_stiffness must be a bool")
        if not isinstance(self.unavailable_reason, str):
            raise TypeError("unavailable_reason must be a string")
        if self.receipt_path is not None and not isinstance(self.receipt_path, Path):
            raise TypeError("receipt_path must be a Path or None")
        if (self.receipt_path is None) != bool(self.unavailable_reason.strip()):
            raise ValueError("give exactly one of receipt_path, unavailable_reason")


@dataclass(frozen=True)
class ArmRecord:
    """Status of one requested arm; law and hash are ``None`` if unavailable."""

    arm_id: str
    base_model: str
    passive_stiffness: bool
    status: str
    reasons: tuple[str, ...]
    law: str | None = None
    request_sha256: str | None = None


@dataclass(frozen=True)
class ArmPair:
    """Lumbar deltas (variant minus baseline) of two arms and their attribution."""

    baseline: str
    variant: str
    differing_factors: tuple[str, ...]
    attribution: str
    deltas: tuple[VariantDelta, ...]
    unmatched: tuple[tuple[str, str, str, str, str], ...]


@dataclass(frozen=True)
class CrossModelReport:
    """Every requested arm, and every pair of ``pass`` arms."""

    arms: tuple[ArmRecord, ...]
    pairs: tuple[ArmPair, ...]
    note: str
    scientific_status: str = "unqualified"
    is_acceptance: bool = False


@dataclass(frozen=True)
class _Run:
    arm: ComparisonArm
    path: Path
    receipt: SpineStudyReceipt


def _shared_inputs(receipt: SpineStudyReceipt) -> list[tuple[str, str]]:
    return sorted(
        (r.role, r.sha256) for r in receipt.inputs if r.role not in _UNSHARED_ROLES
    )


def _model_sha(run: _Run) -> str:
    found = [r.sha256 for r in run.receipt.inputs if r.role == _MODEL_ROLE]
    if len(found) != 1:
        raise ComparisonIntegrityError(
            f"{run.arm.arm_id}: expected one hashed segmental model, got {len(found)}"
        )
    return found[0]


def _check_pair(left: _Run, right: _Run) -> None:
    """Refuse a pair that varies anything the design holds fixed."""
    pair = f"{left.arm.arm_id} vs {right.arm.arm_id}"
    if _shared_inputs(left.receipt) != _shared_inputs(right.receipt):
        raise ComparisonIntegrityError(f"{pair}: input hashes differ")
    for name in _VERSIONS:
        if getattr(left.receipt, name) != getattr(right.receipt, name):
            raise ComparisonIntegrityError(f"{pair}: {name} differs")
    same_base = left.arm.base_model == right.arm.base_model
    same_passive = left.arm.passive_stiffness == right.arm.passive_stiffness
    free = {*_FILE_FIELDS, *_LAW_FIELDS}
    if not same_base:
        free.update(_MODEL_BOUND_FIELDS)
    a, b = left.receipt.request, right.receipt.request
    changed = sorted(k for k in (set(a) | set(b)) - free if a.get(k) != b.get(k))
    if changed:
        raise ComparisonIntegrityError(f"{pair}: request fields differ: {changed}")
    same_file = _model_sha(left) == _model_sha(right)
    if same_file != (same_base and same_passive):
        raise ComparisonIntegrityError(
            f"{pair}: segmental model hashes are {'equal' if same_file else 'different'}"
            ", which contradicts the declared base_model and passive_stiffness"
        )


def _distribution_identity(run: _Run) -> tuple[str | None, str | None]:
    """Law and source of a run, without the hash of the run's own model.

    The drive versions couplers read from a model ``sha256:<model hash>``, so a
    passive variant of one model would otherwise never share its law.  Any other
    version is kept and still counts as a difference.
    """
    receipt = run.receipt
    law, source = receipt.law, receipt.distribution_source
    if receipt.request.get("coupling_law_id") is not None:
        return law, source
    stamp = f"@sha256:{_model_sha(run)[:12]}"
    return (
        law and law.removesuffix(stamp),
        source and source.removesuffix(stamp),
    )


def _same_distribution(left: _Run, right: _Run) -> bool:
    if _distribution_identity(left) != _distribution_identity(right):
        return False
    # Couplers extracted from two different models are never one common law.
    receipt = left.receipt
    return (
        left.arm.base_model == right.arm.base_model
        or receipt.request.get("coupling_law_id") is not None
    )


def _differing_factors(left: _Run, right: _Run) -> tuple[str, ...]:
    factors = [] if _same_distribution(left, right) else ["distribution"]
    if left.arm.base_model != right.arm.base_model:
        factors += ["geometry", "muscles"]
    if left.arm.passive_stiffness != right.arm.passive_stiffness:
        factors.append("passive_stiffness")
    return tuple(factors)


def _pair(left: _Run, right: _Run) -> ArmPair:
    _check_pair(left, right)
    names = left.arm.arm_id, right.arm.arm_id
    factors = _differing_factors(left, right)
    if not factors:
        raise ComparisonIntegrityError(f"{names[0]} vs {names[1]}: no factor differs")
    result = compare(
        aggregate_receipts([left.path]), {names[1]: aggregate_receipts([right.path])}
    )
    return ArmPair(
        baseline=names[0],
        variant=names[1],
        differing_factors=factors,
        attribution=factors[0] if len(factors) == 1 else CONFOUNDED,
        deltas=tuple(d for d in result.deltas if d.level in LUMBAR_LEVELS),
        unmatched=tuple(u for u in result.unmatched if u[2] in LUMBAR_LEVELS),
    )


def _record(arm: ComparisonArm, receipt: SpineStudyReceipt | None) -> ArmRecord:
    head = arm.arm_id, arm.base_model, arm.passive_stiffness
    if receipt is None:
        return ArmRecord(*head, "unavailable", (arm.unavailable_reason,))
    outcome = receipt.status, receipt.status_reasons
    return ArmRecord(*head, *outcome, receipt.law, receipt.request_sha256)


def build_cross_model_comparison(arms: Sequence[ComparisonArm]) -> CrossModelReport:
    """Compare every pair of ``pass`` arms; list every requested arm.

    Raises:
        TypeError / ValueError: wrong entry type, duplicate id, under two arms.
        ComparisonIntegrityError: a pair breaks the design (module docstring).
        AggregationIntegrityError: a loads artifact fails its hash check.

    Postconditions: one record per arm in request order; a pair is labelled
    with a factor only if it is the pair's single difference.
    """
    if not all(isinstance(arm, ComparisonArm) for arm in arms):
        raise TypeError("arms must be ComparisonArm instances")
    ids = [arm.arm_id for arm in arms]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate arm_id: {sorted(ids)}")
    if len(ids) < 2:
        raise ValueError("a comparison needs at least two arms")
    records: list[ArmRecord] = []
    runs: list[_Run] = []
    for arm in arms:
        path = arm.receipt_path
        receipt = None if path is None else load_receipt(path)
        records.append(_record(arm, receipt))
        if path is not None and receipt is not None and receipt.status == "pass":
            runs.append(_Run(arm, path, receipt))
    pairs = tuple(_pair(left, right) for left, right in combinations(runs, 2))
    note = "" if pairs else "no pair: a comparison needs at least two pass arms"
    ensure(len(records) == len(ids), "every requested arm is reported", records)
    return CrossModelReport(tuple(records), pairs, note)
