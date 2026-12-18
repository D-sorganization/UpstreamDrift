"""P0-B 2-tap wrist clock-sync and ADR-0041 bundle manifest contract."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import uuid
from collections.abc import Mapping, Sequence, Set
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Final, Literal

import numpy as np

from src.shared.python.contracts import ContractViolationError, ensure, require

SCHEMA_ID: Final[str] = "hackmotion_clock_sync_manifest/v1"
MAX_SYNC_UNCERTAINTY_THRESHOLD_S: Final[float] = 0.015
EMPTY_SHA256: Final[str] = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)
SyncLabel = Literal["anchored_2tap", "anchored_1tap_offset_only", "unanchored"]
_MAC_RE = re.compile(
    r"(?:[0-9A-Fa-f]{2}[:.-]){5}[0-9A-Fa-f]{2}|(?:[0-9A-Fa-f]{4}\.){2}[0-9A-Fa-f]{4}"
)
_PATH_RE = re.compile(
    r"(?:/Users/|/home/|/tmp/|/var/|/mnt/|/root/|/private/|file://"
    r"|(?:^|[\s=:'\"])~[/\\]|[A-Za-z]:\\|\\\\)"
)
_REL_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_BAD_K_SUB = ("serial", "bdaddr", "macaddr")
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


def _fin_f(val: object, name: str, *, non_neg: bool = True) -> float:
    bad = isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.number)
    )
    if bad:
        raise ClockSyncContractError(f"{name} not numeric", val, ct="pre-condition")
    fv = float(val)  # type: ignore[arg-type]
    _guard(math.isfinite(fv) and (not non_neg or fv >= 0.0), name, val)
    return 0.0 if fv == 0.0 else fv


def _uuid_str(val: object, name: str) -> str:
    if not isinstance(val, str):
        raise ClockSyncContractError(f"{name} must be str", val, ct="pre-condition")
    try:
        parsed = uuid.UUID(val)
    except ValueError as exc:
        raise ClockSyncContractError(f"{name} invalid UUID", val) from exc
    _guard(str(parsed) == val, f"{name} not canonical lowercase UUID", val)
    return val


def _scan(val: object, path: str) -> None:
    if isinstance(val, (bytes, bytearray, memoryview)):
        raise ManifestSanitizationError(f"raw bytes forbidden at {path}")
    if isinstance(val, str):
        if _MAC_RE.search(val) or _PATH_RE.search(val):
            raise ManifestSanitizationError(f"forbidden MAC/path at {path}")
    elif isinstance(val, Mapping):
        for k, v in val.items():
            if not isinstance(k, str):
                raise ManifestSanitizationError(f"non-str key at {path}")
            low = re.sub(r"[^a-z0-9]", "", k.lower())
            bad = any(t in low for t in _BAD_K_SUB)
            if bad or low.startswith("raw") or low.endswith("mac"):
                raise ManifestSanitizationError(f"forbidden key {k!r} at {path}")
            _scan(v, f"{path}.{k}")
    elif isinstance(val, (Sequence, Set)):
        for i, item in enumerate(val):
            _scan(item, f"{path}[{i}]")


def sanitize_manifest_mapping(payload: Mapping[str, object]) -> None:
    """Validate that a manifest mapping has no MACs, serials, bytes, or paths."""
    _guard(isinstance(payload, Mapping), "payload must be Mapping", payload)
    _scan(payload, "$")


@dataclass(frozen=True, slots=True)
class ClockSyncConfigV1:
    """Configuration for HackMotion 2-tap wrist clock-sync fitting."""

    min_anchor_span_ns: int = 5_000_000_000
    max_abs_drift_ppm: float = 500.0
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

    def map_sensor_ns_to_host_offset_s(self, sensor_ns: int) -> float:
        """Map a sensor ns timestamp to its host clock offset in seconds."""
        ns = _pos_int(sensor_ns, "sensor_ns")
        rs, off, dr = self.ref_sensor_ns, self.offset_at_ref_s, self.drift_ppm
        if self.sync_label == "unanchored" or rs is None or off is None or dr is None:
            raise ClockSyncContractError("cannot map unanchored", self.sync_label)
        dt = np.float64((ns - rs) * 1e-9)
        m = float(np.float64(off) + np.float64(dr * 1e-6) * dt)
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


def fit_wrist_tap_clock_sync(
    taps: Sequence[WristTapAnchorV1],
    *,
    session_span_s: float = 0.0,
    config: ClockSyncConfigV1 = ClockSyncConfigV1(),
) -> ClockSyncModelV1:
    """Fit a 0-tap, 1-tap, or >=2-tap wrist clock-sync model."""
    min_sp = _pos_int(config.min_anchor_span_ns, "min_anchor_span_ns")
    max_dr = _fin_f(config.max_abs_drift_ppm, "max_abs_drift_ppm")
    _guard(min_sp >= 1_000_000_000 and 0.0 < max_dr <= 500.0, "bad span/drift")
    pj = _fin_f(config.prompt_jitter_s, "pj")
    sj = _fin_f(config.sensor_peak_jitter_s, "sj")
    ud = _fin_f(config.assumed_unanchored_drift_ppm, "ud")
    mt = _fin_f(config.max_uncertainty_threshold_s, "mt")
    _guard(0.0 < mt <= MAX_SYNC_UNCERTAINTY_THRESHOLD_S, "thresh > 0.015", mt)
    sp = _fin_f(session_span_s, "session_span_s")
    _guard(len({t.tap_index for t in taps}) == len(taps), "duplicate tap_index")
    ends = [t.prompt_kind for t in taps if t.prompt_kind != "mid_tap"]
    _guard(len(set(ends)) == len(ends), "duplicate start/end prompt_kind", ends)
    for i, t in enumerate(taps):
        b = isinstance(t.tap_index, (bool, np.bool_))
        _guard(not b and isinstance(t.tap_index, int) and t.tap_index >= 0, "bad idx")
        _guard(t.prompt_kind in _KINDS, "invalid prompt_kind", t.prompt_kind)
        _pos_int(t.tap_rx_host_ns, f"taps[{i}].rx")
        _pos_int(t.tap_sensor_ns, f"taps[{i}].s")
    mc = ClockSyncModelV1
    if not taps:
        n4 = (None, None, None, None)
        return mc("unanchored", 0, *n4, (), None, None, None, False, _AUTH)  # type: ignore[arg-type]
    if len(taps) == 1:
        t0 = taps[0]
        off = float(np.float64((t0.tap_rx_host_ns - t0.tap_sensor_ns) * 1e-9))
        unc = float(math.hypot(pj, sj, (ud * 1e-6) * sp))
        oz = 0.0 if off == 0.0 else off
        a1 = (t0.tap_rx_host_ns, t0.tap_sensor_ns, oz, 0.0, (0.0,), 0.0, 0.0, unc)
        return mc("anchored_1tap_offset_only", 1, *a1, unc <= mt, _AUTH)  # type: ignore[arg-type]
    for p, c in zip(taps, taps[1:], strict=False):
        _guard(c.tap_rx_host_ns > p.tap_rx_host_ns, "rx_ns not monotonic")
        _guard(c.tap_sensor_ns > p.tap_sensor_ns, "sensor_ns not monotonic")
    _guard(taps[-1].tap_rx_host_ns - taps[0].tap_rx_host_ns >= min_sp, "span < min")
    rrx, rs = taps[0].tap_rx_host_ns, taps[0].tap_sensor_ns
    dx = np.array([(t.tap_sensor_ns - rs) * 1e-9 for t in taps], dtype=np.float64)
    dy = np.array([(t.tap_rx_host_ns - rrx) * 1e-9 for t in taps], dtype=np.float64)
    xm, ym = np.mean(dx), np.mean(dy)
    xc, yc = dx - xm, dy - ym
    beta = np.float64(np.sum(xc * yc) / np.sum(xc * xc))
    dr = float((beta - np.float64(1.0)) * np.float64(1e6))
    _guard(abs(dr) <= max_dr, "drift_ppm > max_abs_drift_ppm", dr)
    ra = dy - (ym + beta * xc)
    res = tuple(0.0 if float(r) == 0.0 else float(r) for r in ra)
    rms, mr = float(np.sqrt(np.mean(ra * ra))), float(np.max(np.abs(ra)))
    off_r = float(np.float64((rrx - rs) * 1e-9) + (ym - beta * xm))
    unc = float(math.hypot(rms, pj, sj))
    oz, dz = 0.0 if off_r == 0.0 else off_r, 0.0 if dr == 0.0 else dr
    a2 = (rrx, rs, oz, dz, res, rms, mr, unc, unc <= mt, _AUTH)
    m2 = mc("anchored_2tap", len(taps), *a2)  # type: ignore[arg-type]
    _guard(abs(math.fsum(res)) <= 1e-11, "OLS residuals not zero-mean", post=True)
    for t, r in zip(taps, res, strict=True):
        rec = t.tap_sensor_ns * 1e-9 + m2.map_sensor_ns_to_host_offset_s(
            t.tap_sensor_ns
        )
        _guard(abs(rec - (t.tap_rx_host_ns * 1e-9 - r)) <= 1e-11, "bad map", post=True)
    return m2


def _check_model(cs: ClockSyncModelV1) -> None:
    """Re-validate fitted-model invariants so forged models are never sealed."""
    _guard(isinstance(cs, ClockSyncModelV1), "bad clock_sync", cs)
    _guard(cs.adr0041_timing_authority == _AUTH, "bad timing authority")
    n, lab, res = cs.anchor_count, cs.sync_label, cs.residuals_s
    nums: tuple[float | None, ...] = (cs.offset_at_ref_s, cs.drift_ppm)
    nums += (cs.rms_residual_s, cs.max_abs_residual_s, cs.uncertainty_s)
    refs = (cs.ref_rx_host_ns, cs.ref_sensor_ns)
    if lab == "unanchored":
        empty = all(v is None for v in (*nums, *refs)) and res == ()
        _guard(n == 0 and empty and cs.meets_15ms_threshold is False, "bad 0-tap")
        return
    want = 1 if lab == "anchored_1tap_offset_only" else 2
    ok_n = isinstance(n, int) and (n == 1 if want == 1 else n >= 2)
    _guard(lab in ("anchored_1tap_offset_only", "anchored_2tap") and ok_n, "label/n")
    _guard(isinstance(res, tuple) and len(res) == n, "residual count", res)
    for i, rv in enumerate(refs):
        _pos_int(rv, f"ref[{i}]")
    _, dr = (_fin_f(v, "model", non_neg=False) for v in nums[:2])
    rms, mx, unc = (_fin_f(v, "model") for v in nums[2:])
    rs = [_fin_f(v, "residual", non_neg=False) for v in res]
    _guard(want == 2 or (dr == 0.0 and rs == [0.0]), "1-tap must be offset-only")
    _guard(math.isclose(mx, max(abs(v) for v in rs), abs_tol=1e-12), "max_abs")
    rms_c = math.sqrt(math.fsum(v * v for v in rs) / n)
    rms_ok = math.isclose(rms, rms_c, abs_tol=1e-12)
    _guard(rms_ok and unc + 1e-12 >= rms, "rms/uncertainty inconsistent", (rms, unc))
    meets = cs.meets_15ms_threshold
    _guard(isinstance(meets, bool), "meets flag must be bool", meets)
    _guard(not meets or unc <= MAX_SYNC_UNCERTAINTY_THRESHOLD_S, "forged meets", unc)


def _freeze(v: object) -> object:
    if isinstance(v, Mapping):
        return MappingProxyType({k: _freeze(x) for k, x in v.items()})
    return tuple(_freeze(x) for x in v) if isinstance(v, (list, tuple)) else v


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
    _check_model(clock_sync)
    _guard(metadata is None or isinstance(metadata, Mapping), "bad metadata")
    sanitize_manifest_mapping(metadata or {})
    meta = MappingProxyType({k: _freeze(v) for k, v in (metadata or {}).items()})
    seen: set[str] = set()
    for i, sw in enumerate(swings):
        sw_id = _uuid_str(sw.swing_id, f"sw[{i}].id")
        _guard(sw_id not in seen, "duplicate swing_id", sw_id)
        seen.add(sw_id)
        _pos_int(sw.swing_mark_rx_host_ns, f"sw[{i}].rx")
        if sw.estimated_impact_host_offset_s is not None:
            _fin_f(sw.estimated_impact_host_offset_s, "offset_s", non_neg=False)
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
    sw_tup = tuple(swings)
    pl, dig = _digest(sid, c_ns, clock_sync, sw_tup, meta)
    sanitize_manifest_mapping(pl)
    _guard(bool(_HEX64.fullmatch(dig)), "invalid manifest_sha256", post=True)
    return HackMotionBundleManifestV1(
        SCHEMA_ID, sid, c_ns, False, clock_sync, sw_tup, meta, dig
    )


def verify_bundle_manifest_digest(manifest: HackMotionBundleManifestV1) -> bool:
    """Verify the SHA-256 seal; tampered or unserializable manifests are False."""
    m = manifest
    try:
        _, dig = _digest(
            m.session_id,
            m.bundle_created_rx_host_ns,
            m.clock_sync,
            m.swings,
            m.metadata,
        )
    except (ValueError, TypeError):
        return False
    sealed = m.manifest_sha256
    return isinstance(sealed, str) and hmac.compare_digest(dig, sealed)
