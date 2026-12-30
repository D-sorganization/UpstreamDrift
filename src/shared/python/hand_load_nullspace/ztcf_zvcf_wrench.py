"""Frozen Z-up hand loads on the club in N, m and N m. No trajectory superposition."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np

DEFAULT_FORCE_TOL_N = DEFAULT_MOMENT_TOL_NM = 1e-6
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


def _metadata(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise WrenchContractError("INVALID_METADATA")
    stack: list[tuple[Any, frozenset[int]]] = [(data, frozenset())]
    while stack:
        item, parents = stack.pop()
        if id(item) in parents or len(parents) > MAX_METADATA_DEPTH:
            raise WrenchContractError("METADATA_CYCLE_OR_DEPTH")
        ancestors = parents | {id(item)}
        if isinstance(item, dict):
            if not all(isinstance(k, str) for k in item):
                raise WrenchContractError("INVALID_METADATA")
            item = list(item.values())
        if isinstance(item, (tuple, list)):
            stack.extend((v, ancestors) for v in item)
        elif item is not None and not isinstance(item, (str, bool)):
            _number(item)
    return json.loads(
        json.dumps(data, allow_nan=False, sort_keys=True),
        parse_float=lambda x: float(x) or 0.0,
    )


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
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _Origin.__post_init__(self)
        if not isinstance(self.provenance, AllocationProvenance):
            raise WrenchContractError("INVALID_PROVENANCE")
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


def transport_wrench(
    w: Wrench6D, target_origin_id: str, target_origin_m: Vec
) -> Wrench6D:
    shift = np.subtract(w.grip_origin_m, _vec(target_origin_m))
    return Wrench6D(
        target_origin_id,
        target_origin_m,
        w.force_n,
        _vec(w.moment_nm + np.cross(shift, w.force_n)),
    )


def reconstruct_two_hand_wrench(a: TwoHandWrenchAllocation) -> TwoHandReconstruction:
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
    metadata: dict[str, Any]

    def to_manifest_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self), allow_nan=False, sort_keys=True))


def verify_and_build_wrench_manifest(
    *,
    w_full: Wrench6D,
    w_ztcf: Wrench6D,
    w_zvcf: Wrench6D,
    w_gravity: Wrench6D,
    allocation: TwoHandWrenchAllocation,
    release_axis: Vec,
    force_tol_n: float = DEFAULT_FORCE_TOL_N,
    moment_tol_nm: float = DEFAULT_MOMENT_TOL_NM,
) -> WrenchDecompositionManifest:
    terms = (w_full, w_ztcf, w_zvcf, w_gravity, allocation)
    if (
        len({w.grip_origin_id for w in terms}) != 1
        or np.ptp([w.grip_origin_m for w in terms], axis=0).max() > 1e-12
    ):
        raise WrenchContractError("ORIGIN_MISMATCH")
    ft, mt = _number(force_tol_n), _number(moment_tol_nm)
    if min(ft, mt) <= 0:
        raise WrenchContractError("INVALID_TOLERANCE")
    axis = _vec(release_axis)
    length = _number(math.hypot(*axis))
    if length <= 1e-12:
        raise WrenchContractError("DEGENERATE_AXIS")
    unit = _vec(np.divide(axis, length))
    hands = reconstruct_two_hand_wrench(allocation)

    def residual(full: Vec, drift: Vec, control: Vec, gravity: Vec, net: Vec) -> float:
        grip = _vec(np.add(drift, control))
        return max(math.dist(full, _vec(np.add(grip, gravity))), math.dist(net, grip))

    full, d, c, g = w_full, w_ztcf, w_zvcf, w_gravity
    fr = residual(full.force_n, d.force_n, c.force_n, g.force_n, hands.net_force_n)
    mr = residual(
        full.moment_nm, d.moment_nm, c.moment_nm, g.moment_nm, hands.total_moment_nm
    )
    if fr > ft or mr > mt:
        raise WrenchContractError("CLOSURE_RESIDUAL")
    return WrenchDecompositionManifest(
        w_full.grip_origin_id,
        w_full.grip_origin_m,
        w_full,
        w_ztcf,
        w_zvcf,
        w_gravity,
        hands,
        unit,
        _number(np.dot(w_full.moment_nm, unit)),
        fr,
        mr,
        ft,
        mt,
        allocation.provenance,
        _metadata(allocation.metadata),
    )
