"""Frozen Z-up hand loads on the club in N, m and N m. No trajectory superposition."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from enum import Enum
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


def _require_provenance(value: object) -> AllocationProvenance:
    if not isinstance(value, AllocationProvenance):
        raise WrenchContractError("INVALID_PROVENANCE")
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
    metadata: dict[str, Any] = field(default_factory=dict)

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
    """Frozen-state wrench split with its closure evidence and provenance.

    ``m_release_nm`` is the full wrench moment ``w_full.moment_nm``, gravity
    included, projected on ``release_axis_unit``. It is not the moment supplied
    by the hands, which is ``two_hand.total_moment_nm`` on the same axis.
    """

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
    force_rtol: float = DEFAULT_REL_TOL
    moment_rtol: float = DEFAULT_REL_TOL

    def to_manifest_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict view of this manifest."""
        return json.loads(json.dumps(asdict(self), allow_nan=False, sort_keys=True))


def _check_same_origin(terms: tuple[_Origin, ...]) -> None:
    if (
        len({w.grip_origin_id for w in terms}) != 1
        or np.ptp([w.grip_origin_m for w in terms], axis=0).max() > 1e-12
    ):
        raise WrenchContractError("ORIGIN_MISMATCH")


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


def _validate_tolerances(
    force_tol_n: float,
    moment_tol_nm: float,
    force_rtol: float,
    moment_rtol: float,
) -> tuple[float, float, float, float]:
    ft, mt = _number(force_tol_n), _number(moment_tol_nm)
    frt, mrt = _number(force_rtol), _number(moment_rtol)
    if min(ft, mt) <= 0 or min(frt, mrt) < 0:
        raise WrenchContractError("INVALID_TOLERANCE")
    return ft, mt, frt, mrt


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
    """Verify frozen-state wrench closure and build the decomposition manifest.

    Raises WrenchContractError on origin mismatch, invalid tolerances,
    missing provenance, a degenerate release axis, or a closure residual
    beyond the absolute plus norm-scaled relative tolerances.
    """
    provenance = _require_provenance(allocation.provenance)
    _check_same_origin((w_full, w_ztcf, w_zvcf, w_gravity, allocation))
    if tolerances is None:
        tolerances = WrenchClosureTolerances()
    elif not isinstance(tolerances, WrenchClosureTolerances):
        raise WrenchContractError("INVALID_TOLERANCE")
    ft, mt = tolerances.force_tol_n, tolerances.moment_tol_nm
    frt, mrt = tolerances.force_rtol, tolerances.moment_rtol
    axis = _vec(release_axis)
    length = _number(math.hypot(*axis))
    if length <= 1e-12:
        raise WrenchContractError("DEGENERATE_AXIS")
    unit = _vec(np.divide(axis, length))
    hands = reconstruct_two_hand_wrench(allocation)

    full, d, c, g = w_full, w_ztcf, w_zvcf, w_gravity
    fr, fscale = _closure_residual_and_scale(
        full.force_n, d.force_n, c.force_n, g.force_n, hands.net_force_n
    )
    mr, mscale = _closure_residual_and_scale(
        full.moment_nm, d.moment_nm, c.moment_nm, g.moment_nm, hands.total_moment_nm
    )
    if fr > ft + frt * fscale or mr > mt + mrt * mscale:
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
        provenance,
        _metadata(allocation.metadata),
        force_rtol=frt,
        moment_rtol=mrt,
    )


@dataclass(frozen=True, slots=True)
class WrenchClosureTolerances:
    """Absolute and norm-scaled relative closure tolerances for a wrench split."""

    force_tol_n: float = DEFAULT_FORCE_TOL_N
    moment_tol_nm: float = DEFAULT_MOMENT_TOL_NM
    force_rtol: float = DEFAULT_REL_TOL
    moment_rtol: float = DEFAULT_REL_TOL

    def __post_init__(self) -> None:
        ft, mt, frt, mrt = _validate_tolerances(
            self.force_tol_n, self.moment_tol_nm, self.force_rtol, self.moment_rtol
        )
        object.__setattr__(self, "force_tol_n", ft)
        object.__setattr__(self, "moment_tol_nm", mt)
        object.__setattr__(self, "force_rtol", frt)
        object.__setattr__(self, "moment_rtol", mrt)


def verify_wrench_manifest(
    manifest: WrenchDecompositionManifest,
    *,
    force_rtol: float | None = None,
    moment_rtol: float | None = None,
) -> WrenchDecompositionManifest:
    """Recompute residuals from a manifest and reject forged records.

    The force/couple split is not verified: only the sum of
    ``moment_from_forces_nm`` and ``moment_from_couples_nm`` is checked, because
    the manifest does not store the per-hand positions, forces and couples.
    """
    if not isinstance(manifest, WrenchDecompositionManifest) or not isinstance(
        manifest.two_hand, TwoHandReconstruction
    ):
        raise WrenchContractError("FORGED_MANIFEST")
    _require_provenance(manifest.provenance)
    _check_same_origin(
        (
            manifest,
            manifest.w_full,
            manifest.w_ztcf,
            manifest.w_zvcf,
            manifest.w_gravity,
        )
    )
    ft, mt, m_frt, m_mrt = _validate_tolerances(
        manifest.force_tol_n,
        manifest.moment_tol_nm,
        manifest.force_rtol,
        manifest.moment_rtol,
    )
    _, _, frt, mrt = _validate_tolerances(
        ft,
        mt,
        m_frt if force_rtol is None else force_rtol,
        m_mrt if moment_rtol is None else moment_rtol,
    )
    unit = _vec(manifest.release_axis_unit)
    if abs(math.hypot(*unit) - 1.0) > 1e-9:
        raise WrenchContractError("FORGED_MANIFEST")
    th = manifest.two_hand
    recomputed_total = _vec(np.add(th.moment_from_forces_nm, th.moment_from_couples_nm))
    th_scale = max(1.0, math.hypot(*recomputed_total), math.hypot(*th.total_moment_nm))
    if math.dist(th.total_moment_nm, recomputed_total) > 1e-12 * th_scale:
        raise WrenchContractError("FORGED_MANIFEST")
    full, d, c, g = (
        manifest.w_full,
        manifest.w_ztcf,
        manifest.w_zvcf,
        manifest.w_gravity,
    )
    fr, fscale = _closure_residual_and_scale(
        full.force_n, d.force_n, c.force_n, g.force_n, th.net_force_n
    )
    mr, mscale = _closure_residual_and_scale(
        full.moment_nm, d.moment_nm, c.moment_nm, g.moment_nm, th.total_moment_nm
    )
    expected_m_rel = _number(np.dot(full.moment_nm, unit))
    if (
        fr > ft + frt * fscale
        or mr > mt + mrt * mscale
        or not math.isclose(
            _number(manifest.force_residual_n), fr, rel_tol=1e-9, abs_tol=1e-12
        )
        or not math.isclose(
            _number(manifest.moment_residual_nm), mr, rel_tol=1e-9, abs_tol=1e-12
        )
        or not math.isclose(
            _number(manifest.m_release_nm), expected_m_rel, rel_tol=1e-9, abs_tol=1e-12
        )
    ):
        raise WrenchContractError("FORGED_MANIFEST")
    return manifest
