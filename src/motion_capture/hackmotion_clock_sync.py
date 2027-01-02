"""P0-B 2-tap wrist clock-sync and ADR-0041 bundle manifest contract."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Final, Literal

import numpy as np

from src.shared.python.contracts import ContractViolationError, ensure, require

SCHEMA_ID: Final[str] = "hackmotion_clock_sync_manifest/v1"
MAX_SYNC_UNCERTAINTY_THRESHOLD_S: Final[float] = 0.015
MAX_ABS_DRIFT_PPM: Final[float] = 500.0
_MAX_SCAN_DEPTH: Final[int] = 64
_CLOSURE_REL_TOL: Final[float] = 1e-11
# Keeps a relative closure allowance 1500x under the 15 ms acceptance threshold
# no matter how large the offsets (e.g. epoch-scale host clocks) grow.
_CLOSURE_ABS_CAP_S: Final[float] = 1e-5
EMPTY_SHA256: Final[str] = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)
SyncLabel = Literal["anchored_2tap", "anchored_1tap_offset_only", "unanchored"]
_MAC_RE = re.compile(
    r"(?:[0-9A-Fa-f]{2}[:.\- ,_/;|~\s]){5}[0-9A-Fa-f]{2}"
    r"|(?:[0-9A-Fa-f]{4}\.){2}[0-9A-Fa-f]{4}"
    r"|(?<![0-9A-Fa-f-])[0-9A-Fa-f]{12}(?![0-9A-Fa-f])"
)
_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_PATH_RE = re.compile(
    r"^(?:[/~\\])"
    r"|(?:^|[^\w./\\-])(?:/(?=[^\s/])|~[\w.-]*[/\\]|\.\.(?:[/\\]|$))"
    r"|(?:file://|[A-Za-z]:[/\\]|\\\\|(?:^|[/\\])\.\.(?:[/\\]|$)"
    r"|(?:^|[\s'\"])[A-Za-z]:(?![/\\]{2})[^\s/\\])"
)
_ENV_PATH_RE = re.compile(
    r"\$[A-Za-z_][A-Za-z0-9_]*[/\\]"
    r"|\$\{[A-Za-z_][A-Za-z0-9_]*\}"
    r"|%[A-Za-z_][A-Za-z0-9_]*%[/\\]"
)
_IPV6_LL_RE = re.compile(r"\bfe80::[0-9A-Fa-f:]+(?:%\w+)?", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HOSTNAME_RE = re.compile(
    r"\b(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"(?:local|lan|home|internal|corp|com|net|org|edu|gov|io|dev|app|ai)\b",
    re.IGNORECASE,
)
_REL_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_BAD_K_PARTS = (
    "serial",
    "bdaddr",
    "btaddr",
    "bluetoothaddress",
    "bleaddress",
    "bleaddr",
    "hwaddr",
    "hwaddress",
    "macaddress",
    "macid",
    "eui64",
    "eui48",
    "imei",
    "ethaddr",
    "ethaddress",
    "hardwareaddress",
    "physicaladdress",
    "nicaddress",
    "adapteraddress",
    "peripheraladdress",
    "deviceaddress",
    "deviceid",
    "hwid",
    "hardwareid",
    "serno",
    "imsi",
    "iccid",
    "meid",
)
_HW_ID_STEMS = frozenset(
    {
        "adapter",
        "advertising",
        "android",
        "bd",
        "bluetooth",
        "bt",
        "ble",
        "device",
        "eth",
        "ethernet",
        "factory",
        "hardware",
        "hw",
        "ieee",
        "lan",
        "mac",
        "nic",
        "peripheral",
        "physical",
        "usb",
        "wifi",
        "wireless",
        "wlan",
    }
)
_HW_ID_SUFFIXES = frozenset({"addr", "address", "guid", "id", "uid", "uuid"})
_IDENTIFIER_TOKENS = frozenset(
    {
        "aaid",
        "adid",
        "esn",
        "gaid",
        "iccid",
        "idfa",
        "idfv",
        "imsi",
        "meid",
        "msn",
        "sn",
    }
)
_BAD_EXT = frozenset({".c3d", ".mat", ".mp4", ".h5"})
_KINDS = frozenset({"start_tap", "end_tap", "mid_tap"})
_AUTH: Literal["host_perf_counter_ns"] = "host_perf_counter_ns"


class ClockSyncContractError(ContractViolationError, ValueError):
    """Raised when a HackMotion clock-sync or manifest contract is violated."""

    def __init__(self, msg: str, val: object = None, *, ct: str = "contract") -> None:
        super().__init__(ct, msg, val)


class ManifestSanitizationError(ClockSyncContractError):
    """Raised when a bundle manifest or metadata payload contains forbidden fields."""


def _guard(cond: bool, msg: str, val: object = None, *, post: bool = False) -> None:
    if not cond:
        ct = "post-condition" if post else "pre-condition"
        raise ClockSyncContractError(msg, val, ct=ct)
    (ensure if post else require)(cond, msg, val)


def _pos_int(val: object, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, int) or val <= 0:
        raise ClockSyncContractError(f"{name} must be >0 int", val, ct="pre-condition")
    require(True, name, val)
    return val


def _fin_f(
    val: object, name: str, *, non_neg: bool = True, json_num: bool = False
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise ClockSyncContractError(f"{name} not numeric", val, ct="pre-condition")
    if json_num and not isinstance(val, (int, float)):
        raise ClockSyncContractError(
            f"{name} not JSON numeric", val, ct="pre-condition"
        )
    try:
        fv = float(val)
    except OverflowError as exc:
        raise ClockSyncContractError(f"{name} outside float64 range", val) from exc
    _guard(math.isfinite(fv) and (not non_neg or fv >= 0.0), name, val)
    return 0.0 if fv == 0.0 else fv


def _ns_diff_s(a: int, b: int, name: str) -> float:
    try:
        val = float(a - b) * 1e-9
    except OverflowError as exc:
        raise ClockSyncContractError(f"{name} outside float64 range", a - b) from exc
    _guard(math.isfinite(val), f"{name} non-finite", val)
    return 0.0 if val == 0.0 else val


def _closure_budget(expected: float, *operands: float, time_base: float = 1.0) -> float:
    """Return the post-condition budget for a float closure check.

    ``time_base`` is the fit's own span in seconds, which sets the intended
    precision. Scaling a relative tolerance by the *operand magnitudes* instead
    lets an epoch-sized offset (1.7e9 s) widen a 1e-11 allowance to ~17 ms and
    hide a millisecond-scale mapping bug, so the relative term is capped well
    below the 15 ms acceptance threshold while the operands only contribute the
    float64 representation error they genuinely carry (~1e-16 relative).
    """
    magnitudes = max((abs(v) for v in (expected, *operands)), default=0.0)
    representable = 8.0 * float(np.finfo(np.float64).eps) * magnitudes
    relative = min(_CLOSURE_REL_TOL * max(abs(time_base), 1.0), _CLOSURE_ABS_CAP_S)
    return max(relative, representable)


def _uuid_str(val: object, name: str) -> str:
    if not isinstance(val, str):
        raise ClockSyncContractError(f"{name} must be str", val, ct="pre-condition")
    try:
        parsed = uuid.UUID(val)
    except ValueError as exc:
        raise ClockSyncContractError(f"{name} invalid UUID", val) from exc
    _guard(str(parsed) == val, f"{name} not canonical lowercase UUID", val)
    return val


def _bad_key(key: str) -> bool:
    """Return True when ``key`` is not a plain snake_case name or names a forbidden field."""
    if not _KEY_RE.fullmatch(key):
        return True
    flat = key.replace("_", "")
    if any(part in flat for part in _BAD_K_PARTS):
        return True
    if "macaddr" in flat or flat.endswith("mac") or flat == "mac":
        return True
    tokens = set(key.split("_"))
    if tokens & _IDENTIFIER_TOKENS:
        return True
    if tokens & _HW_ID_STEMS and tokens & _HW_ID_SUFFIXES:
        return True
    if any(
        flat.startswith(stem) and flat[len(stem) :] in _HW_ID_SUFFIXES
        for stem in _HW_ID_STEMS
    ):
        return True
    return (
        flat.startswith("raw")
        or flat.endswith("raw")
        or any(tok.startswith("raw") for tok in key.split("_"))
    )


def _scan(
    val: object, path: str, *, allow_manifest_root: bool = False, depth: int = 0
) -> None:
    """Fail closed: only plain JSON scalars, lists, tuples and snake_case-keyed mappings."""
    if depth > _MAX_SCAN_DEPTH:
        raise ManifestSanitizationError(f"max nesting depth exceeded at {path}")
    if isinstance(val, str):
        if (
            _MAC_RE.search(val)
            or _PATH_RE.search(val)
            or _ENV_PATH_RE.search(val)
            or _IPV6_LL_RE.search(val)
            or _EMAIL_RE.search(val)
            or _HOSTNAME_RE.search(val)
        ):
            raise ManifestSanitizationError(f"forbidden MAC/path at {path}")
    elif isinstance(val, Mapping):
        for k, v in val.items():
            if not isinstance(k, str):
                raise ManifestSanitizationError(f"non-str key at {path}")
            if allow_manifest_root and path == "$" and k == "contains_raw_capture":
                if v is not False:
                    raise ManifestSanitizationError(
                        "contains_raw_capture must be False"
                    )
                continue
            if _bad_key(k):
                raise ManifestSanitizationError(f"forbidden key {k!r} at {path}")
            _scan(v, f"{path}.{k}", depth=depth + 1)
    elif isinstance(val, (list, tuple)):
        for i, item in enumerate(val):
            _scan(item, f"{path}[{i}]", depth=depth + 1)
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise ManifestSanitizationError(f"non-finite number at {path}")
    elif val is not None and not isinstance(val, (bool, int)):
        raise ManifestSanitizationError(
            f"unsupported type {type(val).__name__} at {path}"
        )


def sanitize_manifest_mapping(payload: Mapping[str, object]) -> None:
    """Validate that a manifest mapping has no MACs, serials, bytes, or paths."""
    _guard(isinstance(payload, Mapping), "payload must be Mapping", payload)
    _scan(payload, "$")


@dataclass(frozen=True, slots=True)
class ClockSyncConfigV1:
    """Configuration for HackMotion 2-tap wrist clock-sync fitting."""

    min_anchor_span_ns: int = 5_000_000_000
    max_abs_drift_ppm: float = MAX_ABS_DRIFT_PPM
    prompt_jitter_s: float = 0.003
    sensor_peak_jitter_s: float = 0.004
    assumed_unanchored_drift_ppm: float = 100.0
    max_uncertainty_threshold_s: float = MAX_SYNC_UNCERTAINTY_THRESHOLD_S


@dataclass(frozen=True, slots=True)
class WristTapAnchorV1:
    """Single prompted wrist-tap synchronization anchor pair."""

    tap_index: int
    prompt_kind: Literal["start_tap", "end_tap", "mid_tap"]
    tap_rx_host_ns: int
    tap_sensor_ns: int


@dataclass(frozen=True, slots=True)
class ClockSyncModelV1:
    """Fitted wrist-tap clock synchronization model and ADR-0041 uncertainty."""

    sync_label: SyncLabel
    anchor_count: int
    ref_rx_host_ns: int | None
    ref_sensor_ns: int | None
    offset_at_ref_s: float | None
    drift_ppm: float | None
    residuals_s: tuple[float, ...]
    rms_residual_s: float | None
    max_abs_residual_s: float | None
    uncertainty_s: float | None
    meets_15ms_threshold: bool
    adr0041_timing_authority: Literal["host_perf_counter_ns"]
    prompt_jitter_s: float | None = None
    sensor_peak_jitter_s: float | None = None
    drift_growth_s: float | None = None
    end_rx_host_ns: int | None = None
    end_sensor_ns: int | None = None
    uncertainty_threshold_s: float | None = None
    anchor_pairs_ns: tuple[tuple[int, int], ...] = ()

    def map_sensor_ns_to_host_offset_s(self, sensor_ns: int) -> float:
        """Map a sensor ns timestamp to its host clock offset in seconds."""
        ns = _pos_int(sensor_ns, "sensor_ns")
        rs, off, dr = self.ref_sensor_ns, self.offset_at_ref_s, self.drift_ppm
        if self.sync_label == "unanchored" or rs is None or off is None or dr is None:
            raise ClockSyncContractError("cannot map unanchored", self.sync_label)
        rs_i = _pos_int(rs, "ref_sensor_ns")
        off_f = _fin_f(off, "offset_at_ref_s", non_neg=False)
        dr_f = _fin_f(dr, "drift_ppm", non_neg=False)
        _guard(abs(dr_f) <= MAX_ABS_DRIFT_PPM, "drift_ppm out of bounds", dr_f)
        dt = np.float64(_ns_diff_s(ns, rs_i, "dt"))
        m = _fin_f(
            float(np.float64(off_f) + np.float64(dr_f * 1e-6) * dt),
            "mapped_offset_s",
            non_neg=False,
        )
        return 0.0 if m == 0.0 else m


@dataclass(frozen=True, slots=True)
class BundleSwingEntryV1:
    """Sanitized swing artifact metadata entry in an ADR-0041 bundle manifest."""

    swing_id: str
    swing_mark_rx_host_ns: int
    estimated_impact_host_offset_s: float | None
    artifact_relpath: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class HackMotionBundleManifestV1:
    """Tamper-evident ADR-0041 bundle manifest for HackMotion capture sessions."""

    schema_id: str
    session_id: str
    bundle_created_rx_host_ns: int
    contains_raw_capture: Literal[False]
    clock_sync: ClockSyncModelV1
    swings: tuple[BundleSwingEntryV1, ...]
    metadata: Mapping[str, object]
    manifest_sha256: str


def _validate_clock_sync_inputs(
    taps: Sequence[WristTapAnchorV1],
    session_span_s: float,
    config: ClockSyncConfigV1,
) -> tuple[int, float, float, float, float, float, float]:
    """Validate config, session span, and tap anchor entries before fitting."""
    _guard(isinstance(config, ClockSyncConfigV1), "config must be ClockSyncConfigV1")
    _guard(
        isinstance(taps, Sequence) and not isinstance(taps, (str, bytes, bytearray)),
        "taps must be Sequence",
    )
    min_sp = _pos_int(config.min_anchor_span_ns, "min_anchor_span_ns")
    max_dr = _fin_f(config.max_abs_drift_ppm, "max_abs_drift_ppm")
    _guard(
        min_sp >= 1_000_000_000 and 0.0 < max_dr <= MAX_ABS_DRIFT_PPM, "bad span/drift"
    )
    pj = _fin_f(config.prompt_jitter_s, "pj")
    sj = _fin_f(config.sensor_peak_jitter_s, "sj")
    _guard(
        pj > 0.0 and sj > 0.0,
        "jitter terms must be positive for uncertainty_s",
        (pj, sj),
    )
    ud = _fin_f(config.assumed_unanchored_drift_ppm, "ud")
    _guard(ud > 0.0, "ud must be positive for drift_growth_s", ud)
    mt = _fin_f(config.max_uncertainty_threshold_s, "mt")
    _guard(0.0 < mt <= MAX_SYNC_UNCERTAINTY_THRESHOLD_S, "thresh > 0.015", mt)
    sp = _fin_f(session_span_s, "session_span_s")
    for i, t in enumerate(taps):
        _guard(isinstance(t, WristTapAnchorV1), "bad tap entry", t)
        b = isinstance(t.tap_index, (bool, np.bool_))
        _guard(not b and isinstance(t.tap_index, int) and t.tap_index >= 0, "bad idx")
        _guard(
            isinstance(t.prompt_kind, str) and t.prompt_kind in _KINDS,
            "invalid prompt_kind",
            t.prompt_kind,
        )
        _pos_int(t.tap_rx_host_ns, f"taps[{i}].rx")
        _pos_int(t.tap_sensor_ns, f"taps[{i}].s")
    indices = [t.tap_index for t in taps]
    _guard(len(set(indices)) == len(indices), "duplicate tap_index", indices)
    _guard(
        all(
            later > earlier
            for earlier, later in zip(indices, indices[1:], strict=False)
        ),
        "tap_index must increase with sequence position",
        indices,
    )
    kinds = [t.prompt_kind for t in taps]
    _guard(kinds.count("start_tap") <= 1, "duplicate start_tap", kinds)
    _guard(kinds.count("end_tap") <= 1, "duplicate end_tap", kinds)
    if len(taps) >= 2:
        # Prompt kinds describe the prompted boundary pair; a list that starts
        # with the end tap or stops at the start tap reads a backwards capture.
        _guard(kinds[0] == "start_tap", "start_tap must be the first anchor", kinds)
        _guard(kinds[-1] == "end_tap", "end_tap must be the last anchor", kinds)
    # A 1-tap fit has no second anchor, so its uncertainty includes the assumed
    # drift rate growth over the session. Defaulting that span to 0.0 would
    # silently drop the term and report a fit as meeting 15 ms when it does not.
    _guard(len(taps) != 1 or sp > 0.0, "1-tap fit needs session_span_s > 0", sp)
    return min_sp, max_dr, pj, sj, ud, mt, sp


def _solve_ols_pairs(
    pairs: Sequence[tuple[int, int]],
) -> tuple[float, float, tuple[float, ...], float, float, float]:
    """Compute OLS offset/drift/residuals from strictly monotonic (rx_ns, sensor_ns) pairs."""
    rrx, rs = pairs[0]
    dx = np.array([_ns_diff_s(s, rs, "dx") for _, s in pairs], dtype=np.float64)
    dy = np.array([_ns_diff_s(rx, rrx, "dy") for rx, _ in pairs], dtype=np.float64)
    xm, ym = np.mean(dx), np.mean(dy)
    xc, yc = dx - xm, dy - ym
    denom = _fin_f(float(np.sum(xc * xc)), "ols_denom")
    _guard(denom > 0.0, "degenerate tap span")
    beta = np.float64(np.sum(xc * yc) / denom)
    dr = _fin_f(
        float((beta - np.float64(1.0)) * np.float64(1e6)), "drift_ppm", non_neg=False
    )
    raw_ra = dy - (ym + beta * xc)
    dy_scale = float(np.max(np.abs(dy)))
    _guard(
        abs(math.fsum(float(r) for r in raw_ra)) <= 1e-11 * dy_scale,
        "OLS residuals not zero-mean",
        post=True,
    )
    ra = raw_ra - np.mean(raw_ra)
    res = tuple(0.0 if float(r) == 0.0 else float(r) for r in ra)
    rms = _fin_f(float(np.sqrt(np.mean(ra * ra))), "rms_residual_s")
    mr = _fin_f(float(np.max(np.abs(ra))), "max_abs_residual_s")
    ref_off = _ns_diff_s(rrx, rs, "ref_off")
    oz = _fin_f(
        float(np.float64(ref_off) + (ym - beta * xm)), "offset_at_ref_s", non_neg=False
    )
    return oz, 0.0 if dr == 0.0 else dr, res, rms, mr, dy_scale


def _fit_multi_tap_ols(
    taps: Sequence[WristTapAnchorV1],
    *,
    min_sp: int,
    max_dr: float,
    pj: float,
    sj: float,
    mt: float,
) -> ClockSyncModelV1:
    """Fit >=2-tap OLS clock offset and drift model with residual postconditions."""
    for p, c in zip(taps, taps[1:], strict=False):
        _guard(c.tap_rx_host_ns > p.tap_rx_host_ns, "rx_ns not monotonic")
        _guard(c.tap_sensor_ns > p.tap_sensor_ns, "sensor_ns not monotonic")
    _guard(taps[-1].tap_rx_host_ns - taps[0].tap_rx_host_ns >= min_sp, "span < min")
    pairs = tuple((t.tap_rx_host_ns, t.tap_sensor_ns) for t in taps)
    rrx, rs = pairs[0]
    oz, dz, res, rms, mr, dy_scale = _solve_ols_pairs(pairs)
    _guard(abs(dz) <= max_dr, "drift_ppm > max_abs_drift_ppm", dz)
    unc = _fin_f(math.hypot(rms, pj, sj), "uncertainty_s")
    m2 = ClockSyncModelV1(
        "anchored_2tap",
        len(taps),
        rrx,
        rs,
        oz,
        dz,
        res,
        rms,
        mr,
        unc,
        unc <= mt,
        _AUTH,
        prompt_jitter_s=pj,
        sensor_peak_jitter_s=sj,
        drift_growth_s=0.0,
        end_rx_host_ns=taps[-1].tap_rx_host_ns,
        end_sensor_ns=taps[-1].tap_sensor_ns,
        uncertainty_threshold_s=mt,
        anchor_pairs_ns=pairs,
    )
    for t, r in zip(taps, res, strict=True):
        mapped_off = m2.map_sensor_ns_to_host_offset_s(t.tap_sensor_ns)
        actual_off = _ns_diff_s(t.tap_rx_host_ns, t.tap_sensor_ns, "actual_off")
        _guard(
            abs((mapped_off + r) - actual_off)
            <= _closure_budget(actual_off, mapped_off, r, time_base=dy_scale),
            "bad map",
            post=True,
        )
    return m2


def fit_wrist_tap_clock_sync(
    taps: Sequence[WristTapAnchorV1],
    *,
    session_span_s: float = 0.0,
    config: ClockSyncConfigV1 = ClockSyncConfigV1(),
) -> ClockSyncModelV1:
    """Fit a 0-tap, 1-tap, or >=2-tap wrist clock-sync model."""
    min_sp, max_dr, pj, sj, ud, mt, sp = _validate_clock_sync_inputs(
        taps, session_span_s, config
    )
    if not taps:
        return ClockSyncModelV1(
            "unanchored", 0, None, None, None, None, (), None, None, None, False, _AUTH
        )
    if len(taps) == 1:
        t0 = taps[0]
        oz = _ns_diff_s(t0.tap_rx_host_ns, t0.tap_sensor_ns, "offset_at_ref_s")
        unc = _fin_f(math.hypot(pj, sj, (ud * 1e-6) * sp), "uncertainty_s")
        return ClockSyncModelV1(
            "anchored_1tap_offset_only",
            1,
            t0.tap_rx_host_ns,
            t0.tap_sensor_ns,
            oz,
            0.0,
            (0.0,),
            0.0,
            0.0,
            unc,
            unc <= mt,
            _AUTH,
            prompt_jitter_s=pj,
            sensor_peak_jitter_s=sj,
            drift_growth_s=(ud * 1e-6) * sp,
            uncertainty_threshold_s=mt,
            anchor_pairs_ns=((t0.tap_rx_host_ns, t0.tap_sensor_ns),),
        )
    return _fit_multi_tap_ols(taps, min_sp=min_sp, max_dr=max_dr, pj=pj, sj=sj, mt=mt)


def _check_anchor_binding(m: ClockSyncModelV1, res_vals: list[float]) -> None:
    """Bind offset, drift, and every residual to the sealed anchor pairs."""
    rx, rs = (
        _pos_int(m.ref_rx_host_ns, "ref_rx_host_ns"),
        _pos_int(m.ref_sensor_ns, "ref_sensor_ns"),
    )
    ref_off = _ns_diff_s(rx, rs, "ref_off")
    off = _fin_f(m.offset_at_ref_s, "offset_at_ref_s", non_neg=False, json_num=True)
    raw_pairs = m.anchor_pairs_ns
    _guard(isinstance(raw_pairs, tuple), "anchor_pairs_ns must be tuple", raw_pairs)
    _guard(len(raw_pairs) == m.anchor_count, "anchor_pairs_ns count mismatch", m)
    pairs: list[tuple[int, int]] = []
    for i, item in enumerate(raw_pairs):
        _guard(
            isinstance(item, tuple) and len(item) == 2,
            f"anchor_pairs_ns[{i}] must be 2-tuple",
            item,
        )
        pairs.append(
            (_pos_int(item[0], f"anchor[{i}].rx"), _pos_int(item[1], f"anchor[{i}].s"))
        )
    if m.sync_label == "anchored_1tap_offset_only":
        _guard(off == ref_off, "offset_at_ref_s not bound to its anchor", off)
        _guard(pairs == [(rx, rs)], "1-tap anchor_pairs_ns mismatch", pairs)
        _guard(
            m.end_rx_host_ns is None and m.end_sensor_ns is None,
            "1-tap model must not seal an end anchor",
            m,
        )
        return
    gap = (off + res_vals[0]) - ref_off
    _guard(
        math.isfinite(gap) and abs(gap) <= _closure_budget(ref_off, off, res_vals[0]),
        "offset_at_ref_s not bound to its anchor",
        gap,
    )
    erx = _pos_int(m.end_rx_host_ns, "end_rx_host_ns")
    es = _pos_int(m.end_sensor_ns, "end_sensor_ns")
    _guard(erx > rx and es > rs, "end anchor not after ref anchor", (erx, es))
    _guard(pairs[0] == (rx, rs), "ref anchor pair mismatch", pairs[0])
    _guard(pairs[-1] == (erx, es), "end anchor pair mismatch", pairs[-1])
    for prev, cur in zip(pairs, pairs[1:], strict=False):
        _guard(cur[0] > prev[0] and cur[1] > prev[1], "anchor pairs not monotonic", cur)
    drift = _fin_f(m.drift_ppm, "drift_ppm", non_neg=False, json_num=True)
    dx = _ns_diff_s(es, rs, "end_dx_s")
    mapped = float(np.float64(off) + np.float64(drift * 1e-6) * np.float64(dx))
    actual = _ns_diff_s(erx, es, "end_off_s")
    end_gap = (mapped + res_vals[-1]) - actual
    _guard(
        math.isfinite(end_gap)
        and abs(end_gap) <= _closure_budget(actual, mapped, res_vals[-1], time_base=dx),
        "drift_ppm not bound to its end anchor",
        end_gap,
    )
    exp_oz, exp_dr, exp_res, _, _, dy_scale = _solve_ols_pairs(pairs)
    _guard(
        abs(off - exp_oz) <= _closure_budget(exp_oz, off, time_base=dy_scale),
        "offset_at_ref_s does not match OLS anchor fit",
        off,
    )
    _guard(
        abs(drift - exp_dr) <= 1e-9 * max(abs(drift), abs(exp_dr)),
        "drift_ppm does not match OLS anchor fit",
        drift,
    )
    eps_tol = 8.0 * float(np.finfo(np.float64).eps) * max(dy_scale, 1.0)
    for i, (obs_r, exp_r) in enumerate(zip(res_vals, exp_res, strict=True)):
        tol = max(1e-9 * max(abs(obs_r), abs(exp_r)), eps_tol)
        _guard(
            abs(obs_r - exp_r) <= tol,
            f"residual[{i}] does not match OLS anchor fit",
            obs_r,
        )


def _check_residual_stats(m: ClockSyncModelV1, res_vals: list[float]) -> float:
    """Recompute rms/max from residuals (relative guards); return sealed rms."""
    rms = _fin_f(m.rms_residual_s, "rms_residual_s", json_num=True)
    mx = _fin_f(m.max_abs_residual_s, "max_abs_residual_s", json_num=True)
    exp_mx = max((abs(r) for r in res_vals), default=0.0)
    if exp_mx == 0.0:
        exp_rms = 0.0
    else:
        exp_rms = exp_mx * math.sqrt(
            math.fsum((r / exp_mx) ** 2 for r in res_vals) / len(res_vals)
        )
    _guard(
        math.isfinite(exp_rms)
        and abs(rms - exp_rms) <= 1e-9 * max(rms, exp_rms)
        and abs(mx - exp_mx) <= 1e-9 * max(mx, exp_mx),
        "rms/max_abs do not recompute from residuals",
        m,
    )
    if m.sync_label == "anchored_2tap" and exp_mx > 0.0:
        norm_sum = math.fsum(r / exp_mx for r in res_vals)
        norm_scale = math.fsum(abs(r) / exp_mx for r in res_vals)
        _guard(
            abs(norm_sum) <= 1e-9 * norm_scale,
            "2-tap residuals are not zero-mean",
            m,
        )
    return rms


def _check_uncertainty_and_threshold(
    m: ClockSyncModelV1, unc: float, rms: float
) -> None:
    """Recompute uncertainty_s from sealed jitter terms and check threshold flag."""
    pj = _fin_f(m.prompt_jitter_s, "prompt_jitter_s", json_num=True)
    sj = _fin_f(m.sensor_peak_jitter_s, "sensor_peak_jitter_s", json_num=True)
    _guard(
        pj > 0.0 and sj > 0.0,
        "jitter terms must be positive for uncertainty_s",
        (pj, sj),
    )
    dg = _fin_f(m.drift_growth_s, "drift_growth_s", json_num=True)
    _guard(
        m.sync_label == "anchored_1tap_offset_only" or dg == 0.0,
        "drift_growth_s must be zero for anchored_2tap",
        dg,
    )
    # The 15 ms gate is only honest for a 1-tap fit while the uncompensated
    # drift-growth term is still inside uncertainty_s. Zeroing it at seal time
    # turns a session that fails the gate into a verified pass.
    _guard(
        m.sync_label != "anchored_1tap_offset_only" or dg > 0.0,
        "drift_growth_s must be positive for anchored_1tap_offset_only",
        dg,
    )
    exp_unc = (
        math.hypot(pj, sj, dg)
        if m.sync_label == "anchored_1tap_offset_only"
        else math.hypot(rms, pj, sj)
    )
    _guard(
        math.isfinite(exp_unc) and abs(unc - exp_unc) <= 1e-9 * max(unc, exp_unc),
        "uncertainty_s does not recompute from sealed jitter terms",
        m,
    )
    _guard(unc >= rms, "uncertainty below rms residual", m)
    thr = _fin_f(m.uncertainty_threshold_s, "uncertainty_threshold_s", json_num=True)
    _guard(
        0.0 < thr <= MAX_SYNC_UNCERTAINTY_THRESHOLD_S,
        "uncertainty_threshold_s outside (0, 0.015]",
        thr,
    )
    _guard(
        m.meets_15ms_threshold == (unc <= thr),
        "meets_15ms_threshold inconsistent with sealed threshold",
        unc,
    )


def _validate_clock_sync_model(m: ClockSyncModelV1) -> ClockSyncModelV1:
    """Re-check every invariant of a fitted model before it is sealed."""
    _guard(isinstance(m, ClockSyncModelV1), "bad clock_sync", m)
    _guard(m.adr0041_timing_authority == _AUTH, "bad timing authority", m)
    _guard(isinstance(m.meets_15ms_threshold, bool), "meets flag not bool", m)
    _guard(
        not isinstance(m.anchor_count, (bool, np.bool_))
        and isinstance(m.anchor_count, int),
        "anchor_count not int",
        m.anchor_count,
    )
    _guard(isinstance(m.residuals_s, tuple), "residuals_s not tuple", m)
    if m.sync_label == "unanchored":
        floats = (
            m.offset_at_ref_s,
            m.drift_ppm,
            m.rms_residual_s,
            m.max_abs_residual_s,
        )
        refs = (
            m.ref_rx_host_ns,
            m.ref_sensor_ns,
            m.uncertainty_s,
            m.prompt_jitter_s,
            m.sensor_peak_jitter_s,
            m.drift_growth_s,
            m.end_rx_host_ns,
            m.end_sensor_ns,
            m.uncertainty_threshold_s,
            *floats,
        )
        ok_un = (
            m.anchor_count == 0
            and not m.residuals_s
            and isinstance(m.anchor_pairs_ns, tuple)
            and not m.anchor_pairs_ns
            and all(v is None for v in refs)
        )
        _guard(ok_un and not m.meets_15ms_threshold, "inconsistent unanchored model", m)
        return m
    _guard(
        m.sync_label in ("anchored_1tap_offset_only", "anchored_2tap"),
        "bad sync_label",
        m.sync_label,
    )
    want = 1 if m.sync_label == "anchored_1tap_offset_only" else None
    ok_n = m.anchor_count == want if want else m.anchor_count >= 2
    _guard(ok_n, "anchor_count inconsistent with sync_label", m.anchor_count)
    _guard(len(m.residuals_s) == m.anchor_count, "residual count != anchors", m)
    _pos_int(m.ref_rx_host_ns, "ref_rx_host_ns")
    _pos_int(m.ref_sensor_ns, "ref_sensor_ns")
    _fin_f(m.offset_at_ref_s, "offset_at_ref_s", non_neg=False, json_num=True)
    drift = _fin_f(m.drift_ppm, "drift_ppm", non_neg=False, json_num=True)
    res_vals = [
        _fin_f(r, "residual", non_neg=False, json_num=True) for r in m.residuals_s
    ]
    if m.sync_label == "anchored_1tap_offset_only":
        _guard(
            drift == 0.0 and res_vals == [0.0], "1-tap must have zero drift/residual", m
        )
    else:
        _guard(abs(drift) <= MAX_ABS_DRIFT_PPM, "drift_ppm out of bounds", drift)
    unc = _fin_f(m.uncertainty_s, "uncertainty_s", json_num=True)
    rms = _check_residual_stats(m, res_vals)
    _check_anchor_binding(m, res_vals)
    _check_uncertainty_and_threshold(m, unc, rms)
    return m


def _freeze(v: object) -> object:
    """Deep-copy ``v`` into read-only mappings and tuples so the seal cannot be aliased."""
    if isinstance(v, Mapping):
        return _freeze_mapping(v)
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    return v


def _freeze_mapping(m: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({k: _freeze(x) for k, x in m.items()})


def _norm(v: object) -> object:
    if isinstance(v, float):
        return 0.0 if v == 0.0 else v
    if isinstance(v, Mapping):
        return {k: _norm(x) for k, x in v.items()}
    return [_norm(x) for x in v] if isinstance(v, (list, tuple)) else v


def _digest(
    sid: str,
    c_ns: int,
    cs: ClockSyncModelV1,
    sw: tuple[BundleSwingEntryV1, ...],
    meta: Mapping[str, object],
) -> tuple[dict[str, object], str]:
    pl: dict[str, object] = {
        "schema_id": SCHEMA_ID,
        "session_id": sid,
        "bundle_created_rx_host_ns": c_ns,
        "contains_raw_capture": False,
        "clock_sync": asdict(cs),
        "swings": [asdict(s) for s in sw],
        "metadata": dict(meta),
    }
    raw = json.dumps(_norm(pl), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return pl, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _validate_swings(
    swings: Sequence[BundleSwingEntryV1],
) -> tuple[BundleSwingEntryV1, ...]:
    _guard(
        isinstance(swings, Sequence)
        and not isinstance(swings, (str, bytes, bytearray)),
        "swings must be Sequence",
    )
    seen: set[str] = set()
    for i, sw in enumerate(swings):
        _guard(isinstance(sw, BundleSwingEntryV1), "bad swing entry", sw)
        sw_id = _uuid_str(sw.swing_id, f"sw[{i}].id")
        _guard(sw_id not in seen, "duplicate swing_id", sw_id)
        seen.add(sw_id)
        _pos_int(sw.swing_mark_rx_host_ns, f"sw[{i}].rx")
        if sw.estimated_impact_host_offset_s is not None:
            _fin_f(
                sw.estimated_impact_host_offset_s,
                "offset_s",
                non_neg=False,
                json_num=True,
            )
        rp = sw.artifact_relpath
        ok_p = (
            isinstance(rp, str)
            and bool(_REL_RE.fullmatch(rp))
            and ".." not in rp.split("/")
        )
        _guard(
            ok_p and PurePosixPath(rp).suffix.lower() not in _BAD_EXT, "bad path", rp
        )
        _pos_int(sw.size_bytes, f"sw[{i}].sz")
        s2 = sw.sha256
        _guard(
            isinstance(s2, str) and bool(_HEX64.fullmatch(s2)) and s2 != EMPTY_SHA256,
            "bad sha",
            s2,
        )
    return tuple(swings)


def _validate_swing_timeline(
    swings: Sequence[BundleSwingEntryV1], bundle_created_rx_host_ns: int
) -> None:
    """Require swing marks to be causal (not after the seal) and time-ordered.

    The manifest claims the swings happened inside the session it seals, so a
    mark after ``bundle_created_rx_host_ns`` is an impossible capture, and list
    order is the only ordering the sealed record carries.
    """
    previous = 0
    for i, sw in enumerate(swings):
        mark = _pos_int(sw.swing_mark_rx_host_ns, f"sw[{i}].rx")
        _guard(mark <= bundle_created_rx_host_ns, "swing mark after bundle seal", mark)
        _guard(mark > previous, "swing marks not in increasing time order", mark)
        previous = mark


def build_clock_sync_bundle_manifest(
    *,
    session_id: str,
    bundle_created_rx_host_ns: int,
    clock_sync: ClockSyncModelV1,
    swings: Sequence[BundleSwingEntryV1],
    metadata: Mapping[str, object] | None = None,
) -> HackMotionBundleManifestV1:
    """Validate and seal an ADR-0041 HackMotion capture bundle manifest."""
    sid, c_ns = _uuid_str(session_id, "sid"), _pos_int(bundle_created_rx_host_ns, "ns")
    clock_sync = _validate_clock_sync_model(clock_sync)
    raw_meta = {} if metadata is None else metadata
    _guard(isinstance(raw_meta, Mapping), "metadata must be a Mapping", metadata)
    sanitize_manifest_mapping(raw_meta)
    meta = _freeze_mapping(raw_meta)
    sw_tup = _validate_swings(swings)
    _validate_swing_timeline(sw_tup, c_ns)
    pl, dig = _digest(sid, c_ns, clock_sync, sw_tup, meta)
    _scan(pl, "$", allow_manifest_root=True, depth=-1)
    _guard(bool(_HEX64.fullmatch(dig)), "invalid manifest_sha256", post=True)
    return HackMotionBundleManifestV1(
        SCHEMA_ID, sid, c_ns, False, clock_sync, sw_tup, meta, dig
    )


def verify_bundle_manifest_digest(manifest: HackMotionBundleManifestV1) -> bool:
    """Verify contract invariants and SHA-256 seal of a manifest, failing closed."""
    try:
        _guard(isinstance(manifest, HackMotionBundleManifestV1), "bad manifest")
        _guard(manifest.schema_id == SCHEMA_ID, "bad schema_id")
        _guard(manifest.contains_raw_capture is False, "contains_raw_capture")
        _guard(
            isinstance(manifest.manifest_sha256, str)
            and bool(_HEX64.fullmatch(manifest.manifest_sha256)),
            "bad manifest_sha256",
        )
        sid = _uuid_str(manifest.session_id, "sid")
        c_ns = _pos_int(manifest.bundle_created_rx_host_ns, "ns")
        cs = _validate_clock_sync_model(manifest.clock_sync)
        _guard(isinstance(manifest.metadata, Mapping), "metadata must be a Mapping")
        sanitize_manifest_mapping(manifest.metadata)
        sw_tup = _validate_swings(manifest.swings)
        _validate_swing_timeline(sw_tup, c_ns)
        pl, dig = _digest(sid, c_ns, cs, sw_tup, manifest.metadata)
        _scan(pl, "$", allow_manifest_root=True, depth=-1)
    except (
        ClockSyncContractError,
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
    ):
        return False
    return hmac.compare_digest(dig, manifest.manifest_sha256)
