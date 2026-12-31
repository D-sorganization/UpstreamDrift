"""Frozen Z-up hand loads on the club in N, m and N m. No trajectory superposition."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np

DEFAULT_FORCE_TOL_N = DEFAULT_MOMENT_TOL_NM = 1e-6
DEFAULT_REL_TOL = 1e-9
MAX_METADATA_DEPTH = 16
Vec = tuple[float, float, float]


class WrenchContractError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _number(v: Any) -> float:
    if isinstance(v, (bool, np.bool_)):
        raise WrenchContractError("BOOL_NUMERIC")
    if not isinstance(v, (int, float, np.integer, np.floating)):
        raise WrenchContractError("INVALID_NUMBER")
    try:
        x = float(v)
    except OverflowError as e:
        raise WrenchContractError("NON_FINITE") from e
    if not math.isfinite(x):
        raise WrenchContractError("NON_FINITE")
    return x or 0.0


def _vec(v: Any) -> Vec:
    if (
        not isinstance(v, (tuple, list, np.ndarray))
        or (isinstance(v, np.ndarray) and v.ndim != 1)
        or len(v) != 3
    ):
        raise WrenchContractError("INVALID_VECTOR")
    return _number(v[0]), _number(v[1]), _number(v[2])


def _metadata(data: Mapping[str, Any]) -> Mapping[str, Any]:
    def freeze(v: Any, parents: tuple[int, ...]) -> Any:
        if id(v) in parents or len(parents) > MAX_METADATA_DEPTH:
            raise WrenchContractError("METADATA_CYCLE_OR_DEPTH")
        path = (*parents, id(v))
        if isinstance(v, Mapping):
            if not all(isinstance(k, str) for k in v):
                raise WrenchContractError("INVALID_METADATA")
            return MappingProxyType({k: freeze(x, path) for k, x in v.items()})
        if isinstance(v, (tuple, list)):
            return tuple(freeze(x, path) for x in v)
        if v is None or isinstance(v, (str, bool)):
            return v
        number = _number(v)
        return v if isinstance(v, int) else number

    if not isinstance(data, Mapping):
        raise WrenchContractError("INVALID_METADATA")
    return freeze(data, ())


class LoadProvenance(str, Enum):
    MEASURED_ACTUAL = "MEASURED_ACTUAL"
    MODELED_COUNTERFACTUAL = "MODELED_COUNTERFACTUAL"


def _named(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True, slots=True)
class AllocationProvenance:
    label: LoadProvenance
    solver_name: str
    sensor_evidence_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, LoadProvenance) or not _named(self.solver_name):
            raise WrenchContractError("INVALID_PROVENANCE")
        if self.label is LoadProvenance.MEASURED_ACTUAL and not _named(
            self.sensor_evidence_id
        ):
            raise WrenchContractError("INVALID_PROVENANCE")


def _require_provenance(value: object) -> AllocationProvenance:
    if not isinstance(value, AllocationProvenance):
        raise WrenchContractError("INVALID_PROVENANCE")
    value.__post_init__()
    return value


@dataclass(frozen=True, slots=True)
class _Origin:
    grip_origin_id: str
    grip_origin_m: Vec

    def __post_init__(self) -> None:
        if not _named(self.grip_origin_id):
            raise WrenchContractError("ORIGIN_MISMATCH")
        object.__setattr__(self, "grip_origin_m", _vec(self.grip_origin_m))


@dataclass(frozen=True, slots=True)
class Wrench6D(_Origin):
    force_n: Vec
    moment_nm: Vec
    frame_id: str = "z_up_rh"
    convention: str = "force_on_club"

    def __post_init__(self) -> None:
        _Origin.__post_init__(self)
        if self.frame_id != "z_up_rh" or self.convention != "force_on_club":
            raise WrenchContractError("INVALID_FRAME")
        object.__setattr__(self, "force_n", _vec(self.force_n))
        object.__setattr__(self, "moment_nm", _vec(self.moment_nm))


@dataclass(frozen=True, slots=True)
class TwoHandWrenchAllocation(_Origin):
    r_lead_m: Vec
    f_lead_n: Vec
    tau_lead_couple_nm: Vec
    r_trail_m: Vec
    f_trail_n: Vec
    tau_trail_couple_nm: Vec
    provenance: AllocationProvenance
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _Origin.__post_init__(self)
        _require_provenance(self.provenance)
        for name in self.__slots__:
            if name not in ("metadata", "provenance"):
                object.__setattr__(self, name, _vec(getattr(self, name)))
        object.__setattr__(self, "metadata", _metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class TwoHandReconstruction:
    net_force_n: Vec
    moment_from_forces_nm: Vec
    moment_from_couples_nm: Vec
    total_moment_nm: Vec

    def __post_init__(self) -> None:
        for name in self.__slots__:
            object.__setattr__(self, name, _vec(getattr(self, name)))


def transport_wrench(
    w: Wrench6D, target_origin_id: str, target_origin_m: Vec
) -> Wrench6D:
    """Return the same force with its moment transported to a new origin."""
    _require_wrench(w)
    shift = np.subtract(w.grip_origin_m, _vec(target_origin_m))
    return Wrench6D(
        target_origin_id,
        target_origin_m,
        w.force_n,
        _vec(w.moment_nm + np.cross(shift, w.force_n)),
    )


def reconstruct_two_hand_wrench(a: TwoHandWrenchAllocation) -> TwoHandReconstruction:
    """Reconstruct net force and total moment from a two-hand allocation."""
    o = np.array(a.grip_origin_m)
    arms = np.cross(a.r_lead_m - o, a.f_lead_n) + np.cross(a.r_trail_m - o, a.f_trail_n)
    couples = np.add(a.tau_lead_couple_nm, a.tau_trail_couple_nm)
    return TwoHandReconstruction(
        _vec(np.add(a.f_lead_n, a.f_trail_n)),
        _vec(arms),
        _vec(couples),
        _vec(arms + couples),
    )


@dataclass(frozen=True, slots=True)
class WrenchDecompositionManifest(_Origin):
    """Release moment includes gravity and is projected on release_axis_unit."""

    w_full: Wrench6D
    w_ztcf: Wrench6D
    w_zvcf: Wrench6D
    w_gravity: Wrench6D
    two_hand: TwoHandReconstruction
    release_axis_unit: Vec
    m_release_nm: float
    force_residual_n: float
    moment_residual_nm: float
    force_tol_n: float
    moment_tol_nm: float
    provenance: AllocationProvenance
    metadata: Mapping[str, Any]
    force_rtol: float = DEFAULT_REL_TOL
    moment_rtol: float = DEFAULT_REL_TOL

    def __post_init__(self) -> None:
        _Origin.__post_init__(self)
        object.__setattr__(self, "metadata", _metadata(self.metadata))
        _require_provenance(self.provenance)
        _terms(self, self.w_full, self.w_ztcf, self.w_zvcf, self.w_gravity)

    def to_manifest_dict(self) -> dict[str, Any]:
        """Return detached JSON data."""
        verify_wrench_manifest(self)
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        return json.loads(
            json.dumps(data, default=_encode, allow_nan=False, sort_keys=True)
        )


def _encode(value: Any) -> Any:
    return dict(value) if isinstance(value, Mapping) else asdict(value)


def _require_wrench(w: object) -> None:
    if not isinstance(w, Wrench6D):
        raise WrenchContractError("INVALID_WRENCH")
    w.__post_init__()


def _terms(origin: _Origin, *terms: Wrench6D) -> tuple[Wrench6D, ...]:
    _Origin.__post_init__(origin)
    for w in terms:
        _require_wrench(w)
    if (
        any(w.grip_origin_id != origin.grip_origin_id for w in terms)
        or np.ptp([w.grip_origin_m for w in (origin, *terms)], axis=0).max() > 1e-12
    ):
        raise WrenchContractError("ORIGIN_MISMATCH")
    return terms


def _closure_residual_and_scale(
    full: Vec, drift: Vec, control: Vec, gravity: Vec, net: Vec
) -> tuple[float, float]:
    grip = _vec(np.add(drift, control))
    res = max(math.dist(full, _vec(np.add(grip, gravity))), math.dist(net, grip))
    scale = max(
        math.hypot(*full),
        math.hypot(*drift) + math.hypot(*control) + math.hypot(*gravity),
        math.hypot(*net),
    )
    return _number(res), _number(scale)


def _evidence(
    terms: tuple[Wrench6D, ...],
    hands: TwoHandReconstruction,
    unit: Vec,
    t: WrenchClosureTolerances,
    code: str,
) -> tuple[float, float, float]:
    full, d, c, g = terms
    fr, fs = _closure_residual_and_scale(
        full.force_n, d.force_n, c.force_n, g.force_n, hands.net_force_n
    )
    mr, ms = _closure_residual_and_scale(
        full.moment_nm, d.moment_nm, c.moment_nm, g.moment_nm, hands.total_moment_nm
    )
    if (
        fr > t.force_tol_n + t.force_rtol * fs
        or mr > t.moment_tol_nm + t.moment_rtol * ms
    ):
        raise WrenchContractError(code)
    return _number(np.dot(full.moment_nm, unit)), fr, mr


def verify_and_build_wrench_manifest(
    *,
    w_full: Wrench6D,
    w_ztcf: Wrench6D,
    w_zvcf: Wrench6D,
    w_gravity: Wrench6D,
    allocation: TwoHandWrenchAllocation,
    release_axis: Vec,
    tolerances: WrenchClosureTolerances | None = None,
) -> WrenchDecompositionManifest:
    """Check both full and non-gravity hand closure at one grip origin."""
    terms = _terms(allocation, w_full, w_ztcf, w_zvcf, w_gravity)
    t = WrenchClosureTolerances() if tolerances is None else tolerances
    if not isinstance(t, WrenchClosureTolerances):
        raise WrenchContractError("INVALID_TOLERANCE")
    t.__post_init__()
    axis = _vec(release_axis)
    length = _number(math.hypot(*axis))
    if length <= 1e-12:
        raise WrenchContractError("DEGENERATE_AXIS")
    unit = _vec(np.divide(axis, length))
    hands = reconstruct_two_hand_wrench(allocation)

    release, fr, mr = _evidence(terms, hands, unit, t, "CLOSURE_RESIDUAL")
    return WrenchDecompositionManifest(
        w_full.grip_origin_id,
        w_full.grip_origin_m,
        w_full,
        w_ztcf,
        w_zvcf,
        w_gravity,
        hands,
        unit,
        release,
        fr,
        mr,
        t.force_tol_n,
        t.moment_tol_nm,
        allocation.provenance,
        allocation.metadata,
        t.force_rtol,
        t.moment_rtol,
    )


@dataclass(frozen=True, slots=True)
class WrenchClosureTolerances:
    """Absolute and norm-scaled relative closure tolerances for a wrench split."""

    force_tol_n: float = DEFAULT_FORCE_TOL_N
    moment_tol_nm: float = DEFAULT_MOMENT_TOL_NM
    force_rtol: float = DEFAULT_REL_TOL
    moment_rtol: float = DEFAULT_REL_TOL

    def __post_init__(self) -> None:
        for name in self.__slots__:
            value = _number(getattr(self, name))
            if not (0 <= value <= 0.01 if name.endswith("rtol") else 0 < value <= 10):
                raise WrenchContractError("INVALID_TOLERANCE")
            object.__setattr__(self, name, value)


def verify_wrench_manifest(
    manifest: WrenchDecompositionManifest,
    *,
    force_rtol: float | None = None,
    moment_rtol: float | None = None,
) -> WrenchDecompositionManifest:
    """Check closure and couple sum. Individual hand inputs are unavailable."""
    m = manifest
    if not isinstance(m, WrenchDecompositionManifest) or not isinstance(
        m.two_hand, TwoHandReconstruction
    ):
        raise WrenchContractError("FORGED_MANIFEST")
    _metadata(m.metadata)
    _require_provenance(m.provenance)
    terms = _terms(m, m.w_full, m.w_ztcf, m.w_zvcf, m.w_gravity)
    t = WrenchClosureTolerances(
        m.force_tol_n, m.moment_tol_nm, m.force_rtol, m.moment_rtol
    )
    if force_rtol is not None or moment_rtol is not None:
        t = WrenchClosureTolerances(
            t.force_tol_n,
            t.moment_tol_nm,
            t.force_rtol if force_rtol is None else force_rtol,
            t.moment_rtol if moment_rtol is None else moment_rtol,
        )
    unit = _vec(m.release_axis_unit)
    h = m.two_hand
    h.__post_init__()
    total = _vec(np.add(h.moment_from_forces_nm, h.moment_from_couples_nm))
    scale = max(1.0, math.hypot(*total), math.hypot(*h.total_moment_nm))
    if (
        abs(math.hypot(*unit) - 1) > 1e-9
        or math.dist(total, h.total_moment_nm) > 1e-12 * scale
    ):
        raise WrenchContractError("FORGED_MANIFEST")
    expected = _evidence(terms, h, unit, t, "FORGED_MANIFEST")
    stored = (m.m_release_nm, m.force_residual_n, m.moment_residual_nm)
    if any(
        not math.isclose(_number(x), y, abs_tol=1e-12)
        for x, y in zip(stored, expected, strict=True)
    ):
        raise WrenchContractError("FORGED_MANIFEST")
    return m
