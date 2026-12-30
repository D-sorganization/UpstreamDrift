"""Canonical preset 07 registry, manifest ID, benchmark & dry-run planner (#18011)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NoReturn, TypeAlias

if TYPE_CHECKING:
    from src.shared.python.showcase.comparison_preset import ComparisonPresetSpec

AnyPresetSpec: TypeAlias = "CanonicalPresetSpec | ComparisonPresetSpec"

logger = logging.getLogger(__name__)

SCHEMA_VERSION: Final[str] = "showcase-preset/1"
COMPARISON_SCHEMA_VERSION: Final[str] = "showcase-comparison-preset/1"
CANONICAL_PRESET_07_ID: Final[str] = "preset_07_tension_compression"
CANONICAL_PRESET_07_OUTPUT: Final[str] = "07_Tension_and_Compression_Shading.mp4"
CANONICAL_PLATE_ID: Final[str] = "parkland_fairway"
MAX_PAYLOAD_DEPTH: Final[int] = 16
RESOLUTION_BOUNDS: Final[tuple[tuple[int, int], tuple[int, int]]] = (
    (320, 7680),
    (240, 4320),
)
FPS_BOUNDS: Final[tuple[float, float]] = (1.0, 240.0)
_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^#[0-9A-Fa-f]{6}$")
_BAD_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"(\x00|\\|^[~/]|^[A-Za-z]:|/Users/|/home/)"
)


class PresetRegistryError(ValueError):
    """Fail-closed validation error carrying a machine-readable error code."""

    def __init__(self, message: str, *, code: str) -> None:
        if type(code) is not str or not code.strip():
            raise ValueError("PresetRegistryError requires a non-empty code")
        super().__init__(message)
        self.code = code


def _fail(msg: str, code: str) -> NoReturn:
    logger.warning("Preset validation failed [%s]: %s", code, msg)
    raise PresetRegistryError(msg, code=code)


def _ok(cond: bool, msg: str, code: str) -> None:
    if not cond:
        _fail(msg, code)


@dataclass(frozen=True, slots=True)
class SignedLoadLegend:
    tension_sign: str
    compression_sign: str
    tension_label: str
    compression_label: str
    tension_color_hex: str
    compression_color_hex: str
    unit_label: str


@dataclass(frozen=True, slots=True)
class CanonicalPresetSpec:
    schema_version: str
    preset_id: str
    preset_index: int
    output_relpath: str
    plate_id: str
    width: int
    height: int
    fps: float
    signed_load_legend: SignedLoadLegend
    manifest_id: str


@dataclass(frozen=True, slots=True)
class BenchmarkRecord:
    preset_id: str
    previous_preset_id: str
    sec_per_frame: float
    previous_sec_per_frame: float
    delta_sec_per_frame: float
    ratio_vs_previous: float


@dataclass(frozen=True, slots=True)
class RegeneratorDryRunPlan:
    preset_id: str
    manifest_id: str
    output_relpath: str
    plate_id: str
    reuses_parkland_fairway_plate: bool
    resolution: tuple[int, int]
    fps: float
    signed_load_legend: SignedLoadLegend
    benchmark: BenchmarkRecord | None


_LEGEND_KEYS: Final[frozenset[str]] = frozenset(
    f.name for f in fields(SignedLoadLegend)
)
_TOP_KEYS: Final[frozenset[str]] = frozenset(
    f.name for f in fields(CanonicalPresetSpec) if f.name != "manifest_id"
)


def _str(val: Any, name: str) -> str:
    _ok(type(val) is str, f"{name} must be str", "INVALID_TYPE")
    return str(val)


def _int(val: Any, name: str) -> int:
    _ok(not isinstance(val, bool) and isinstance(val, int), name, "INVALID_TYPE")
    return int(val)


def _flt(val: Any, name: str, code: str) -> float:
    _ok(
        not isinstance(val, bool) and isinstance(val, (int, float)),
        name,
        "INVALID_TYPE",
    )
    out = float(val) if abs(val) <= sys.float_info.max else math.inf
    _ok(math.isfinite(out), f"{name} non-finite", code)
    return out


def _check_graph(root: Any, max_depth: int = MAX_PAYLOAD_DEPTH) -> None:
    stack: list[tuple[Any, int, frozenset[int]]] = [(root, 0, frozenset())]
    while stack:
        node, depth, active = stack.pop()
        _ok(depth <= max_depth, "Depth exceeded", "CYCLIC_OR_DEEP_PAYLOAD")
        if isinstance(node, (Mapping, list, tuple)):
            nid = id(node)
            _ok(nid not in active, "Cyclic payload", "CYCLIC_OR_DEEP_PAYLOAD")
            nxt = active | {nid}
            if isinstance(node, Mapping):
                for k, v in node.items():
                    _ok(type(k) is str, "Key must be str", "INVALID_TYPE")
                    stack.append((v, depth + 1, nxt))
            else:
                stack.extend((item, depth + 1, nxt) for item in node)


def _validate_path(raw: Any) -> str:
    s = _str(raw, "output_relpath")
    bad = (
        not s
        or s != s.strip()
        or _BAD_PATH_RE.search(s) is not None
        or any(p in {"", ".", ".."} for p in s.split("/"))
    )
    _ok(not bad, f"Bad path: {s!r}", "INVALID_PATH")
    return s


def _validate_legend(raw: Any) -> SignedLoadLegend:
    _ok(isinstance(raw, Mapping), "legend type", "INVALID_TYPE")
    _ok(frozenset(raw.keys()) == _LEGEND_KEYS, "legend keys", "INVALID_LEGEND")
    v = {k: _str(raw[k], k) for k in _LEGEND_KEYS}
    tc, cc = v["tension_color_hex"], v["compression_color_hex"]
    ok = (
        v["tension_sign"] == "+"
        and v["compression_sign"] == "-"
        and bool(v["tension_label"].strip() and v["compression_label"].strip())
        and bool(v["unit_label"].strip())
        and bool(_HEX_RE.fullmatch(tc) and _HEX_RE.fullmatch(cc))
        and tc.upper() != cc.upper()
    )
    _ok(ok, "Invalid signed_load_legend", "INVALID_LEGEND")
    return SignedLoadLegend(**v)


def compute_manifest_id(payload: Mapping[str, Any]) -> str:
    """Return lowercase 64-hex SHA-256 over canonical sorted JSON of ``payload``."""
    _ok(isinstance(payload, Mapping), "payload type", "INVALID_TYPE")
    _check_graph(payload)
    try:
        blob = json.dumps(
            dict(payload), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        _fail(f"Non-JSON payload: {exc}", "INVALID_PAYLOAD")
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def validate_canvas(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the identity, output and canvas fields every preset shares."""
    pid = _str(payload["preset_id"], "preset_id")
    _ok(_ID_RE.fullmatch(pid) is not None, "preset_id", "INVALID_PRESET_ID")
    out = _validate_path(payload["output_relpath"])
    plate = _str(payload["plate_id"], "plate_id")
    _ok(plate == CANONICAL_PLATE_ID, "plate_id", "INVALID_PLATE")
    w, h = _int(payload["width"], "width"), _int(payload["height"], "height")
    (w0, w1), (h0, h1) = RESOLUTION_BOUNDS
    _ok(w0 <= w <= w1 and h0 <= h <= h1, "resolution", "INVALID_RESOLUTION")
    fps = _flt(payload["fps"], "fps", "INVALID_FPS")
    _ok(FPS_BOUNDS[0] <= fps <= FPS_BOUNDS[1], "fps bounds", "INVALID_FPS")
    return {
        "preset_id": pid,
        "output_relpath": out,
        "plate_id": plate,
        "width": w,
        "height": h,
        "fps": fps,
    }


def parse_preset_spec(payload: Mapping[str, Any]) -> CanonicalPresetSpec:
    """Validate preset mapping and bind its deterministic SHA-256 ``manifest_id``."""
    _ok(isinstance(payload, Mapping), "payload type", "INVALID_TYPE")
    _check_graph(payload)
    _ok(frozenset(payload.keys()) == _TOP_KEYS, "schema keys", "INVALID_SCHEMA")
    sv = _str(payload["schema_version"], "schema_version")
    _ok(sv == SCHEMA_VERSION, "schema_version", "INVALID_SCHEMA")
    canvas = validate_canvas(payload)
    idx = _int(payload["preset_index"], "preset_index")
    _ok(idx >= 1, "preset_index", "INVALID_PRESET_INDEX")
    leg = _validate_legend(payload["signed_load_legend"])
    mid = compute_manifest_id(dict(payload) | {"fps": canvas["fps"]})
    return CanonicalPresetSpec(
        schema_version=sv,
        preset_index=idx,
        signed_load_legend=leg,
        manifest_id=mid,
        **canvas,
    )


def resolve_preset_spec(payload: Mapping[str, Any]) -> AnyPresetSpec:
    """Parse ``payload`` with the parser its ``schema_version`` names."""
    _ok(isinstance(payload, Mapping), "payload type", "INVALID_TYPE")
    if payload.get("schema_version") == COMPARISON_SCHEMA_VERSION:
        from src.shared.python.showcase.comparison_preset import parse_comparison_spec

        return parse_comparison_spec(payload)
    return parse_preset_spec(payload)


def resolve_preset_file(path: Path) -> AnyPresetSpec:
    """Load a preset of any registered schema from a UTF-8 JSON file."""
    return resolve_preset_spec(_read_json(path))


def load_preset_file(path: Path) -> CanonicalPresetSpec:
    """Load and validate a UTF-8 JSON preset descriptor from ``path``."""
    return parse_preset_spec(_read_json(path))


def _read_json(path: Path) -> Mapping[str, Any]:
    _ok(isinstance(path, Path), "path type", "INVALID_TYPE")
    _ok(path.is_file(), f"Missing: {path}", "INVALID_PATH")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _fail(f"Bad JSON: {exc}", "INVALID_JSON")
    _ok(isinstance(raw, Mapping), "JSON root must be object", "INVALID_TYPE")
    return raw


def _verify_spec(spec: AnyPresetSpec) -> AnyPresetSpec:
    schema = getattr(spec, "schema_version", None)
    known = schema == COMPARISON_SCHEMA_VERSION or isinstance(spec, CanonicalPresetSpec)
    _ok(known and is_dataclass(spec), "spec type", "INVALID_TYPE")
    body = {k: v for k, v in asdict(spec).items() if k != "manifest_id"}
    rec = resolve_preset_spec(body)
    _ok(type(rec) is type(spec), "spec type", "INVALID_TYPE")
    valid = type(spec.manifest_id) is str and spec.manifest_id == rec.manifest_id
    _ok(valid, "Forged manifest_id", "FORGED_RECORD")
    return rec


class PresetRegistry:
    """Fail-closed in-memory registry enforcing unique preset IDs and outputs."""

    def __init__(self) -> None:
        self._by_id: dict[str, AnyPresetSpec] = {}
        self._outputs: set[str] = set()

    def register(self, spec: AnyPresetSpec) -> AnyPresetSpec:
        """Verify and register ``spec``, rejecting forged or duplicate records."""
        _verify_spec(spec)
        dup = spec.preset_id in self._by_id or spec.output_relpath in self._outputs
        _ok(not dup, f"Duplicate: {spec.preset_id}", "DUPLICATE_PRESET_ID")
        self._by_id[spec.preset_id] = spec
        self._outputs.add(spec.output_relpath)
        return spec

    def get(self, preset_id: str) -> AnyPresetSpec:
        """Return the registered spec for ``preset_id`` or fail closed."""
        pid = _str(preset_id, "preset_id")
        _ok(pid in self._by_id, f"Unknown: {pid!r}", "UNKNOWN_PRESET_ID")
        return self._by_id[pid]

    def list_presets(self) -> tuple[AnyPresetSpec, ...]:
        """Return all registered specs in registration order."""
        return tuple(self._by_id.values())


def record_sec_per_frame_benchmark(
    preset_id: str,
    sec_per_frame: float,
    *,
    previous_preset_id: str,
    previous_sec_per_frame: float,
) -> BenchmarkRecord:
    """Validate timings and compute delta/ratio vs the previous preset."""
    pid, prev = _str(preset_id, "preset_id"), _str(previous_preset_id, "prev_id")
    _ok(bool(pid.strip() and prev.strip() and pid != prev), "IDs", "INVALID_BENCHMARK")
    spf = _flt(sec_per_frame, "sec_per_frame", "INVALID_BENCHMARK")
    pspf = _flt(previous_sec_per_frame, "prev_spf", "INVALID_BENCHMARK")
    _ok(spf > 0.0 and pspf > 0.0, "Timings must be > 0", "INVALID_BENCHMARK")
    d, r = spf - pspf, spf / pspf
    _ok(math.isfinite(d) and math.isfinite(r), "metric", "INVALID_BENCHMARK")
    return BenchmarkRecord(pid, prev, spf, pspf, d, r)


def _verify_bench(b: BenchmarkRecord) -> None:
    _ok(isinstance(b, BenchmarkRecord), "benchmark type", "INVALID_TYPE")
    rec = record_sec_per_frame_benchmark(
        b.preset_id,
        b.sec_per_frame,
        previous_preset_id=b.previous_preset_id,
        previous_sec_per_frame=b.previous_sec_per_frame,
    )
    d = _flt(b.delta_sec_per_frame, "delta", "FORGED_RECORD")
    r = _flt(b.ratio_vs_previous, "ratio", "FORGED_RECORD")
    d_ok = math.isclose(d, rec.delta_sec_per_frame, rel_tol=1e-9, abs_tol=1e-12)
    r_ok = math.isclose(r, rec.ratio_vs_previous, rel_tol=1e-9, abs_tol=1e-12)
    _ok(d_ok and r_ok, "Forged BenchmarkRecord", "FORGED_RECORD")


def build_regenerator_dry_run_plan(
    registry: PresetRegistry,
    preset_id: str,
    *,
    benchmark: BenchmarkRecord | None = None,
) -> RegeneratorDryRunPlan:
    """Build a pure dry-run regenerator plan with zero filesystem or render writes."""
    _ok(isinstance(registry, PresetRegistry), "registry type", "INVALID_TYPE")
    s = _verify_spec(registry.get(preset_id))
    if not isinstance(s, CanonicalPresetSpec):
        _fail("Comparison presets have no load legend", "INVALID_TYPE")
    if benchmark is not None:
        _verify_bench(benchmark)
        _ok(benchmark.preset_id == s.preset_id, "preset mismatch", "INVALID_BENCHMARK")
    reuse = s.plate_id == CANONICAL_PLATE_ID
    return RegeneratorDryRunPlan(
        s.preset_id,
        s.manifest_id,
        s.output_relpath,
        s.plate_id,
        reuse,
        (s.width, s.height),
        s.fps,
        s.signed_load_legend,
        benchmark,
    )
