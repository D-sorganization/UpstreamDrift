"""Swing read-out of both wrists in wrist-sensor (wrist-IMU) quantities (#15275)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any

import numpy as np

from src.shared.python.anatomical_angles.full_body_v1 import (
    calibrate_neutral,
    full_body_v1_wrist_forearm,
    require_transverse_wrists,
    side_chain,
)
from src.shared.python.anatomical_angles.wrist import WristForearm, check_side
from src.shared.python.model_appearance.skinned_body import spec_body_poses

DEFAULT_LEAD_SIDE = "L"
MODEL_JOINT_OBSERVABILITY = "inferred: calibrated segment frames from model kinematics"
_ANGLE_KEYS: tuple[str, str, str] = ("flexion_deg", "ulnar_deg", "pronation_deg")
_RATE_KEYS: tuple[str, str, str] = (
    "flexion_rate_deg_s",
    "ulnar_rate_deg_s",
    "pronation_rate_deg_s",
)
_MAX_DEG, _MAX_RATE = 360.0, 10000.0


class WristAngleConvention(str, Enum):
    """Supported wrist and forearm sign/label conventions (#17834)."""

    ISB = "isb"
    WRIST_IMU_SIDECAR = "wrist_imu_sidecar"
    AMM = "amm"


class WristZeroReference(str, Enum):
    """Zero-reference baseline for reported wrist/forearm angles."""

    NEUTRAL = "neutral"
    ADDRESS = "address"


@dataclass(frozen=True)
class WristAxisSpec:
    """Axis metadata and sign multiplier relative to ISB Wu 2005."""

    attr: str
    title: str
    positive_label: str
    negative_label: str
    sign: float

    @property
    def ylabel(self) -> str:
        """Axis label with positive/negative poles in degrees."""
        return f"{self.positive_label} (+) / {self.negative_label} (-) (deg)"


@dataclass(frozen=True)
class WristConventionPreset:
    """Typed biomechanics convention preset for bilateral wrist angles."""

    convention: WristAngleConvention
    display_name: str
    axes: tuple[WristAxisSpec, WristAxisSpec, WristAxisSpec]
    default_zero_reference: WristZeroReference
    lead_color: str
    trail_color: str
    lead_linestyle: str = "-"
    trail_linestyle: str = "-"

    @property
    def signs(self) -> tuple[float, float, float]:
        """Per-axis sign multipliers relative to ISB Wu 2005."""
        return (self.axes[0].sign, self.axes[1].sign, self.axes[2].sign)


_FLX, _EXT = "Wrist Flexion and Extension", "Wrist Extension and Flexion"
_DEV, _PRO = "Wrist Radial and Ulnar Deviation", "Forearm Pronation and Supination"
_Row = tuple[str, str, str, float]


def _mk(
    c: WristAngleConvention,
    name: str,
    r: tuple[_Row, _Row, _Row],
    z: WristZeroReference,
    lc: str,
    tc: str,
    tls: str = "-",
) -> WristConventionPreset:
    axes = (
        WristAxisSpec(_ANGLE_KEYS[0], *r[0]),
        WristAxisSpec(_ANGLE_KEYS[1], *r[1]),
        WristAxisSpec(_ANGLE_KEYS[2], *r[2]),
    )
    return WristConventionPreset(c, name, axes, z, lc, tc, "-", tls)


_C, _Z = WristAngleConvention, WristZeroReference
WRIST_CONVENTION_PRESETS: dict[WristAngleConvention, WristConventionPreset] = {
    _C.ISB: _mk(
        _C.ISB,
        "ISB Wu 2005",
        (
            (_FLX, "Flexion", "Extension", 1.0),
            (_DEV, "Ulnar", "Radial", 1.0),
            (_PRO, "Pronation", "Supination", 1.0),
        ),
        _Z.NEUTRAL,
        "#1f77b4",
        "#d62728",
    ),
    _C.WRIST_IMU_SIDECAR: _mk(
        _C.WRIST_IMU_SIDECAR,
        "Wrist-IMU Sidecar",
        (
            (_EXT, "Extension (Cup)", "Flexion (Bow)", -1.0),
            (_DEV, "Radial (Cock)", "Ulnar (Uncock)", -1.0),
            ("Forearm Rotation", "CCW (Pronation)", "CW (Supination)", 1.0),
        ),
        _Z.ADDRESS,
        "#0d9488",
        "#7c3aed",
        "--",
    ),
    _C.AMM: _mk(
        _C.AMM,
        "AMM 3D Golf",
        (
            (_EXT, "Extension", "Flexion", -1.0),
            (_DEV, "Ulnar", "Radial", 1.0),
            (_PRO, "Pronation", "Supination", 1.0),
        ),
        _Z.NEUTRAL,
        "#1f77b4",
        "#d62728",
        "--",
    ),
}


def _resolve_enum(value: Any, enum_cls: type[Enum], label: str) -> Any:
    if isinstance(value, enum_cls):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{label} must be str or {enum_cls.__name__}")
    try:
        return enum_cls(value.strip().lower())
    except ValueError as exc:
        raise ValueError(
            f"unknown {label} {value!r}; expected {[m.value for m in enum_cls]}"
        ) from exc


def resolve_wrist_convention(
    convention: WristAngleConvention | str,
) -> WristConventionPreset:
    """Return the :class:`WristConventionPreset` for ``convention``."""
    return WRIST_CONVENTION_PRESETS[_resolve_enum(convention, _C, "convention")]


def resolve_zero_reference(
    zero_reference: WristZeroReference | str,
) -> WristZeroReference:
    """Validate and resolve a zero-reference mode (``neutral`` or ``address``)."""
    resolved: WristZeroReference = _resolve_enum(zero_reference, _Z, "zero_reference")
    return resolved


def _has_bool(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return True
    if isinstance(v, np.ndarray):
        return bool(v.dtype == np.bool_) or (
            v.dtype == object and _has_bool(v.tolist())
        )
    return (
        isinstance(v, Sequence)
        and not isinstance(v, (str, bytes))
        and any(_has_bool(x) for x in v)
    )


def _check_series(
    values: Any, name: str, limit: float, *, allow_nan: bool = False
) -> np.ndarray:
    if _has_bool(values):
        raise TypeError(f"{name} must not contain bool values")
    arr = np.array(values, dtype=float, copy=True)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"{name} must be non-empty 1D, got {arr.shape}")
    if allow_nan:
        if np.any(np.isinf(arr)):
            raise ValueError(f"{name} must not contain infinite values")
        finite = arr[np.isfinite(arr)]
        if finite.size and np.any(np.abs(finite) > limit):
            raise ValueError(f"{name} values out of range [-{limit}, {limit}]")
    else:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite values")
        if np.any(np.abs(arr) > limit):
            raise ValueError(f"{name} values out of range [-{limit}, {limit}]")
    return arr


def _check_index(value: Any, name: str, upper: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    idx = int(value)
    if not (0 <= idx < upper):
        raise ValueError(f"{name} {idx!r} out of range [0, {upper})")
    return idx


def _to_json_ready(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("i", "u"):
            return [int(v) for v in obj.tolist()]
        if obj.dtype.kind == "b":
            return [bool(v) for v in obj.tolist()]
        return [None if math.isnan(float(v)) else float(v) for v in obj.tolist()]
    if isinstance(obj, tuple):
        return [_to_json_ready(v) for v in obj]
    if hasattr(obj, "__dataclass_fields__"):
        return {f.name: _to_json_ready(getattr(obj, f.name)) for f in fields(obj)}
    return obj


@dataclass(frozen=True)
class SwingWristReadoutSettings:
    """Configuration for :func:`swing_wrist_readout`."""

    lead_side: str = DEFAULT_LEAD_SIDE
    dt_s: float | None = None
    address_frame: int = 0
    receipt_path: str = "spec_joint_kinematics"
    observability: str = MODEL_JOINT_OBSERVABILITY
    pelvis_body: str = "LowerTorso"
    trajectory_ndim: int = 2
    min_frames: int = 1
    rot_dim: int = 3
    min_dt_s: float = 0.0


@dataclass(frozen=True)
class SideWristReadout:
    """Per-side wrist and forearm series in degrees, absolute and vs. address.

    ``ill_conditioned`` is the per-frame conditioning flag of the underlying
    ISB Cardan decomposition (True where ``|ulnar| >= 60 deg``, #18545); it
    travels unchanged through convention and zero-reference conversion and
    never clamps or smooths the reported angles. ``None`` only for callers
    that build the record by hand without conditioning information.
    """

    role: str
    side: str
    flexion_deg: np.ndarray
    ulnar_deg: np.ndarray
    pronation_deg: np.ndarray
    flexion_rel_address_deg: np.ndarray
    ulnar_rel_address_deg: np.ndarray
    pronation_rel_address_deg: np.ndarray
    observability: str
    flexion_rate_deg_s: np.ndarray | None = None
    ulnar_rate_deg_s: np.ndarray | None = None
    pronation_rate_deg_s: np.ndarray | None = None
    address_offset_isb_deg: tuple[float, float, float] | None = None
    ill_conditioned: np.ndarray | None = None

    def as_mapping(self) -> dict[str, Any]:
        """Plain JSON-ready dictionary for this side."""
        return dict(_to_json_ready(self))


@dataclass(frozen=True)
class SwingWristReadout:
    """Both-wrist swing read-out in degrees with provenance and JSON export."""

    lead: SideWristReadout
    trail: SideWristReadout
    frame_index: np.ndarray
    time_s: np.ndarray | None
    lead_side: str
    trail_side: str
    address_frame: int
    observability: str
    convention: WristAngleConvention = WristAngleConvention.ISB
    zero_reference: WristZeroReference = WristZeroReference.NEUTRAL

    @property
    def ill_conditioned(self) -> np.ndarray:
        """Per-frame flag: True where the lead or trail read-out is ill-conditioned.

        Postcondition: a bool array aligned with ``frame_index``; all False
        when neither side carries conditioning information (#18545).
        """
        masks = [
            np.asarray(side.ill_conditioned, dtype=bool)
            for side in (self.lead, self.trail)
            if side.ill_conditioned is not None
        ]
        if not masks:
            return np.zeros(len(self.frame_index), dtype=bool)
        return np.logical_or.reduce(masks)

    def as_mapping(self) -> dict[str, Any]:
        """Plain JSON-ready representation of the read-out."""
        return dict(_to_json_ready(self))


@dataclass(frozen=True)
class WristConversionRequest:
    """Bundled conversion options for :func:`convert_wrist_angles`.

    DbC: ``rates`` is ``None`` or a 3-tuple aligned with flexion/ulnar/
    pronation; ``address_frame`` is a non-bool int (range-checked against
    the series length by :func:`convert_wrist_angles`).
    """

    source: WristAngleConvention | str = WristAngleConvention.ISB
    target: WristAngleConvention | str = WristAngleConvention.ISB
    rates: tuple[Any, Any, Any] | None = None
    source_zero_reference: WristZeroReference | str = WristZeroReference.NEUTRAL
    zero_reference: WristZeroReference | str = WristZeroReference.NEUTRAL
    address_frame: int = 0
    address_offset_isb_deg: Sequence[float] | None = None
    allow_nan: bool = False

    def __post_init__(self) -> None:
        """Validate the bundled request shape."""
        resolve_wrist_convention(self.source)
        resolve_wrist_convention(self.target)
        resolve_zero_reference(self.source_zero_reference)
        resolve_zero_reference(self.zero_reference)
        if not isinstance(self.allow_nan, bool):
            raise TypeError("allow_nan must be bool")
        if isinstance(self.address_frame, (bool, np.bool_)) or not isinstance(
            self.address_frame, (int, np.integer)
        ):
            raise TypeError("address_frame must be int, not bool")
        if self.address_frame < 0:
            raise ValueError("address_frame must be >= 0")
        if self.rates is not None and (
            not isinstance(self.rates, tuple) or len(self.rates) != 3
        ):
            raise ValueError("rates must be a 3-tuple (flexion, ulnar, pronation)")


_LEGACY_CONVERSION_KEYS = frozenset(
    {
        "source",
        "target",
        "flexion_rate_deg_s",
        "ulnar_rate_deg_s",
        "pronation_rate_deg_s",
        "source_zero_reference",
        "zero_reference",
        "address_frame",
        "address_offset_isb_deg",
        "allow_nan",
    }
)


def _coerce_conversion_request(
    request: WristConversionRequest | None, legacy: dict[str, Any]
) -> WristConversionRequest:
    """Resolve the request object or legacy keyword arguments."""
    if request is not None and not isinstance(request, WristConversionRequest):
        raise TypeError(f"request must be WristConversionRequest, got {type(request)}")
    unknown = sorted(set(legacy) - _LEGACY_CONVERSION_KEYS)
    if unknown:
        raise TypeError(f"unexpected keyword argument(s): {unknown}")
    if request is not None:
        if legacy:
            raise TypeError(
                "request and legacy keyword arguments are mutually exclusive"
            )
        return request
    rates = (
        legacy.get("flexion_rate_deg_s"),
        legacy.get("ulnar_rate_deg_s"),
        legacy.get("pronation_rate_deg_s"),
    )
    return WristConversionRequest(
        source=legacy.get("source", WristAngleConvention.ISB),
        target=legacy.get("target", WristAngleConvention.ISB),
        rates=None if all(r is None for r in rates) else rates,  # type: ignore[arg-type]
        source_zero_reference=legacy.get(
            "source_zero_reference", WristZeroReference.NEUTRAL
        ),
        zero_reference=legacy.get("zero_reference", WristZeroReference.NEUTRAL),
        address_frame=legacy.get("address_frame", 0),
        address_offset_isb_deg=legacy.get("address_offset_isb_deg"),
        allow_nan=legacy.get("allow_nan", False),
    )


def convert_wrist_angles(
    flexion_deg: Any,
    ulnar_deg: Any,
    pronation_deg: Any,
    request: WristConversionRequest | None = None,
    **legacy: Any,
) -> dict[str, Any]:
    """Losslessly convert wrist/forearm angles and rates between conventions.

    Accepts a :class:`WristConversionRequest` or the legacy keyword
    arguments (``source``, ``target``, ``*_rate_deg_s``,
    ``source_zero_reference``, ``zero_reference``, ``address_frame``,
    ``address_offset_isb_deg``, ``allow_nan``); mixing both raises ``TypeError``.
    """
    req = _coerce_conversion_request(request, legacy)
    sp, dp = resolve_wrist_convention(req.source), resolve_wrist_convention(req.target)
    sz = resolve_zero_reference(req.source_zero_reference)
    dz = resolve_zero_reference(req.zero_reference)
    ang = tuple(
        _check_series(v, k, _MAX_DEG, allow_nan=req.allow_nan)
        for k, v in zip(
            _ANGLE_KEYS, (flexion_deg, ulnar_deg, pronation_deg), strict=True
        )
    )
    n = len(ang[0])
    if any(len(a) != n for a in ang):
        raise ValueError("wrist angle series must have matching length")
    addr = _check_index(req.address_frame, "address_frame", n)
    if sz == _Z.ADDRESS:
        if req.address_offset_isb_deg is None:
            raise ValueError("address_offset_isb_deg required for address source")
        off = _check_series(
            req.address_offset_isb_deg, "address_offset_isb_deg", _MAX_DEG
        )
        if len(off) != 3:
            raise ValueError("address_offset_isb_deg must have length 3")
        isb = tuple(
            a * s + float(o) for a, s, o in zip(ang, sp.signs, off, strict=True)
        )
    else:
        isb = tuple(a * s for a, s in zip(ang, sp.signs, strict=True))
    addr_off = (float(isb[0][addr]), float(isb[1][addr]), float(isb[2][addr]))
    if dz == _Z.ADDRESS and not all(math.isfinite(v) for v in addr_off):
        raise ValueError(
            f"address sample at address_frame={addr} is indeterminate (NaN); "
            "cannot zero to address"
        )
    shift = addr_off if dz == _Z.ADDRESS else (0.0, 0.0, 0.0)
    out: dict[str, Any] = {
        k: (a - o) * s
        for k, a, o, s in zip(_ANGLE_KEYS, isb, shift, dp.signs, strict=True)
    }
    rates = req.rates if req.rates is not None else (None, None, None)
    for k, raw, s0, s1 in zip(_RATE_KEYS, rates, sp.signs, dp.signs, strict=True):
        if raw is None:
            out[k] = None
            continue
        r = _check_series(raw, k, _MAX_RATE, allow_nan=req.allow_nan)
        if len(r) != n:
            raise ValueError(f"{k} length {len(r)} != {n}")
        out[k] = r * (s0 * s1)
    out["convention"], out["zero_reference"] = dp.convention.value, dz.value
    out["address_offset_isb_deg"] = addr_off
    return out


def convert_swing_wrist_readout(
    readout: SwingWristReadout,
    convention: WristAngleConvention | str,
    *,
    zero_reference: WristZeroReference | str | None = None,
) -> SwingWristReadout:
    """Return a new :class:`SwingWristReadout` converted to ``convention``."""
    if not isinstance(readout, SwingWristReadout):
        raise TypeError(f"expected SwingWristReadout, got {type(readout).__name__}")
    dp = resolve_wrist_convention(convention)
    dz = (
        dp.default_zero_reference
        if zero_reference is None
        else resolve_zero_reference(zero_reference)
    )
    addr, t = readout.address_frame, readout.time_s

    def _side(s: SideWristReadout) -> SideWristReadout:
        r = (s.flexion_rate_deg_s, s.ulnar_rate_deg_s, s.pronation_rate_deg_s)
        if all(x is None for x in r) and t is not None and len(t) >= 2:
            r = (
                np.gradient(s.flexion_deg, t),
                np.gradient(s.ulnar_deg, t),
                np.gradient(s.pronation_deg, t),
            )
        c = convert_wrist_angles(
            s.flexion_deg,
            s.ulnar_deg,
            s.pronation_deg,
            source=readout.convention,
            target=dp.convention,
            flexion_rate_deg_s=r[0],
            ulnar_rate_deg_s=r[1],
            pronation_rate_deg_s=r[2],
            source_zero_reference=readout.zero_reference,
            zero_reference=dz,
            address_frame=addr,
            address_offset_isb_deg=s.address_offset_isb_deg,
            allow_nan=True,
        )
        f, u, p = c["flexion_deg"], c["ulnar_deg"], c["pronation_deg"]
        flag = None if s.ill_conditioned is None else s.ill_conditioned.copy()
        return SideWristReadout(
            s.role,
            s.side,
            f,
            u,
            p,
            f - f[addr],
            u - u[addr],
            p - p[addr],
            s.observability,
            c["flexion_rate_deg_s"],
            c["ulnar_rate_deg_s"],
            c["pronation_rate_deg_s"],
            c["address_offset_isb_deg"],
            flag,
        )

    return SwingWristReadout(
        _side(readout.lead),
        _side(readout.trail),
        readout.frame_index.copy(),
        None if t is None else t.copy(),
        readout.lead_side,
        readout.trail_side,
        addr,
        readout.observability,
        dp.convention,
        dz,
    )


def _short_rotations(
    spec: Mapping[str, Any], q_arr: np.ndarray, dim: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    from src.shared.python.motion_matching.execution.hand_anatomy_zero import (
        zero_wrists_on_hand_anatomy,
    )
    from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
        uses_skinned_hands,
    )

    # Calibrate on a straight hand. Reposing the saved samples with this
    # reference would erase exactly the grip offset we need to report.
    reference = zero_wrists_on_hand_anatomy(spec) if uses_skinned_hands(spec) else spec
    order = list(spec["coordinate_order"])
    neutral = {
        k.rsplit("/", 1)[-1]: v[:dim, :dim]
        for k, v in spec_body_poses(reference).items()
    }
    chains = (side_chain("L"), side_chain("R"))
    needed = {b for c in chains for b in (c.humerus, c.forearm_body, c.hand)}
    series = {b: np.empty((len(q_arr), dim, dim)) for b in needed}
    for i, row in enumerate(q_arr):
        poses = spec_body_poses(spec, dict(zip(order, row.tolist(), strict=True)))
        for full_name, mat in poses.items():
            if (short := full_name.rsplit("/", 1)[-1]) in series:
                series[short][i] = mat[:dim, :dim]
    return neutral, series


def _side_readout(
    role: str, side: str, wf: WristForearm, addr: int, obs: str
) -> SideWristReadout:
    f, u = wf.wrist.flexion_deg, wf.wrist.ulnar_deviation_deg
    p = wf.forearm.pronation_deg
    return SideWristReadout(
        role,
        side,
        f,
        u,
        p,
        f - f[addr],
        u - u[addr],
        p - p[addr],
        obs,
        ill_conditioned=wf.wrist.ill_conditioned,
    )


def swing_wrist_readout(
    spec: Mapping[str, Any],
    q_trajectory: Any,
    *,
    settings: SwingWristReadoutSettings | None = None,
) -> SwingWristReadout:
    """Compute per-frame lead/trail wrist and forearm angles in degrees.

    Preconditions: ``spec`` has ``coordinate_order`` and ``joints``; ``q_trajectory``
    is a finite ``(N, D)`` array. Postcondition: returns :class:`SwingWristReadout`
    whose per-side ``ill_conditioned`` flags frames with ``|ulnar| >= 60 deg``;
    the angles themselves are never clamped or smoothed (#18545).
    """
    if not isinstance(spec, Mapping):
        raise TypeError(f"spec must be a Mapping, got {type(spec).__name__}")
    if "coordinate_order" not in spec or "joints" not in spec:
        raise ValueError("spec must contain 'coordinate_order' and 'joints'")
    cfg = SwingWristReadoutSettings() if settings is None else settings
    lead = check_side(cfg.lead_side)
    trail = "R" if lead == "L" else "L"
    q_arr = np.asarray(q_trajectory, dtype=float)
    n_coords = len(spec["coordinate_order"])
    if q_arr.ndim != cfg.trajectory_ndim:
        raise ValueError(f"q_trajectory must be 2D, got shape {q_arr.shape}")
    if q_arr.shape[0] < cfg.min_frames:
        raise ValueError("q_trajectory must contain at least one frame")
    if q_arr.shape[1] != n_coords:
        raise ValueError(f"q_trajectory column count {q_arr.shape[1]} != {n_coords}")
    if not np.all(np.isfinite(q_arr)):
        raise ValueError("q_trajectory must contain only finite values")
    n_frames = q_arr.shape[0]
    if not (0 <= cfg.address_frame < n_frames):
        raise ValueError(f"address_frame {cfg.address_frame!r} out of range")
    time_s: np.ndarray | None = None
    if cfg.dt_s is not None:
        if not (math.isfinite(cfg.dt_s) and cfg.dt_s > cfg.min_dt_s):
            raise ValueError(f"dt_s must be finite and positive, got {cfg.dt_s!r}")
        time_s = np.arange(n_frames, dtype=float) * float(cfg.dt_s)

    require_transverse_wrists(spec)
    neutral, series = _short_rotations(spec, q_arr, cfg.rot_dim)
    pelvis = neutral.get(cfg.pelvis_body)
    cal_l = calibrate_neutral("L", neutral, pelvis_rotation=pelvis)
    cal_r = calibrate_neutral("R", neutral, pelvis_rotation=pelvis)
    by_side = {
        "L": full_body_v1_wrist_forearm(cal_l, series, receipt_path=cfg.receipt_path),
        "R": full_body_v1_wrist_forearm(cal_r, series, receipt_path=cfg.receipt_path),
    }
    addr, obs = cfg.address_frame, cfg.observability
    return SwingWristReadout(
        lead=_side_readout("lead", lead, by_side[lead], addr, obs),
        trail=_side_readout("trail", trail, by_side[trail], addr, obs),
        frame_index=np.arange(n_frames, dtype=int),
        time_s=time_s,
        lead_side=lead,
        trail_side=trail,
        address_frame=addr,
        observability=obs,
    )
