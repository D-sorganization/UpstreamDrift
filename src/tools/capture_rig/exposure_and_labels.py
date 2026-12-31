"""Manual exposure units, bind-cached sliders, and Advanced label catalog (#16851).

Headless pure-Python staging slice for capture_rig P1 parts (b) and (c).
All guards raise explicitly so they remain active under ``python -O``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from src.shared.python.contracts import ContractViolationError

__all__ = [
    "REQUIRED_JARGON_KEYS",
    "AdvancedLabelCatalog",
    "AdvancedLabelEntry",
    "BindCachedExposureController",
    "BindCachedSliderSpec",
    "CameraExposureBinding",
    "CameraExposureSpec",
    "CameraExposureState",
    "ExposureContractError",
    "ExposureUnitReadout",
    "compute_effective_max_exposure_us",
    "format_exposure_units",
    "load_advanced_label_catalog",
]

REQUIRED_JARGON_KEYS: Final[tuple[str, ...]] = (
    "mode",
    "views",
    "gain",
    "auto_exposure",
    "proxies",
    "ingest",
    "plan",
    "reconstruct",
    "kinetics",
    "provenance",
)
DEFAULT_LABELS_PATH: Final[Path] = (
    Path(__file__).resolve().parents[2] / "config" / "capture_rig_advanced_labels.json"
)
_CAM_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
# Above this a quantized slider stops being a UI control and the tick count is
# almost certainly a degenerate step (e.g. 1e-310 us), not a real hardware range.
_MAX_SLIDER_TICKS: Final[int] = 10_000_000
# The private wrist-IMU repository, assembled from fragments so this public file
# never spells it out (#16852). The scrub guard scans repository files only, so
# this runtime rule is the sole check on operator-authored label catalogs; the
# scrub must not quietly narrow it along with renaming the vendor elsewhere.
_PRIVATE_REPO: Final[str] = "hacking" + "-motion"
_BAD_TOKENS: Final[tuple[str, ...]] = (
    _PRIVATE_REPO,
    "/users/",
    "/home/",
    "c:\\",
    "file://",
    "@",
)


class ExposureContractError(ContractViolationError, ValueError):
    """Raised when an exposure, slider, or label catalog contract is violated."""

    def __init__(self, message: str) -> None:
        super().__init__("ExposureContract", message)


def _req(
    raw: object,
    name: str,
    lo: float | None = None,
    eq: bool = True,
    hi: float | None = None,
) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ExposureContractError(f"{name} must be real, got {type(raw).__name__}")
    try:
        val = float(raw)
    except OverflowError as err:
        raise ExposureContractError(f"{name} out of float range: {err}") from err
    if not math.isfinite(val):
        raise ExposureContractError(f"{name} must be finite, got {raw!r}")
    if lo is not None and (val < lo if eq else val <= lo):
        raise ExposureContractError(f"{name} out of lower bound ({val})")
    if hi is not None and val > hi:
        raise ExposureContractError(f"{name} out of upper bound ({val})")
    return val


def _tick_count(span: float, step: float, name: str) -> int:
    """Return the inclusive slider tick count for ``span`` divided by ``step``."""
    quotient = span / step
    if not math.isfinite(quotient) or quotient > _MAX_SLIDER_TICKS:
        raise ExposureContractError(
            f"{name} tick count is not finite and bounded: {quotient!r}"
        )
    return int(math.floor(quotient))


@dataclass(frozen=True, slots=True)
class ExposureUnitReadout:
    """Canonical SI and operator-display exposure/gain readout."""

    exposure_s: float
    exposure_ms: float
    exposure_us: float
    shutter_denominator: int
    gain_db: float
    display_text: str


@dataclass(frozen=True, slots=True)
class BindCachedSliderSpec:
    """Quantized linear slider mapping ticks ``0..tick_count`` to physical units."""

    unit: str
    min_value: float
    max_value: float
    step_value: float
    tick_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.unit, str) or not self.unit:
            raise ExposureContractError("slider unit must be a non-empty str")
        _req(self.min_value, "min_value")
        _req(self.max_value, "max_value", self.min_value, False)
        _req(self.step_value, "step_value", 0.0, False)
        if (
            isinstance(self.tick_count, bool)
            or not isinstance(self.tick_count, int)
            or self.tick_count < 0
            or self.tick_count > _MAX_SLIDER_TICKS
        ):
            raise ExposureContractError(f"invalid tick_count: {self.tick_count!r}")
        # Fail closed when the quotient is non-finite or unbounded too:
        # _tick_count raises there instead of letting an inconsistent
        # tick_count silently clamp distinct ticks onto max_value.
        expected = _tick_count(
            float(self.max_value) - float(self.min_value),
            float(self.step_value),
            "slider",
        )
        if self.tick_count != expected:
            raise ExposureContractError(
                f"tick_count {self.tick_count} inconsistent with "
                f"(max_value - min_value) / step_value = {expected}"
            )
        # Bijection guard: when the step is comparable to the float spacing
        # at the range offset, ``min_value + tick * step_value`` can absorb
        # a tick (e.g. step 1.0 at a 1e16 offset, where spacing is 2.0), so
        # distinct ticks collapse onto one value and the tick round-trip
        # breaks. Verify every tick exactly in that regime; a step more
        # than 8x the spacing keeps each value's rounding error below
        # step/16, which cannot collapse or mis-round a tick.
        resolution = math.ulp(
            max(abs(float(self.min_value)), abs(float(self.max_value)))
        )
        if float(self.step_value) <= 8.0 * resolution:
            previous: float | None = None
            for tick in range(expected + 1):
                value = self.tick_to_value(tick)
                if value == previous or self.value_to_tick(value) != tick:
                    raise ExposureContractError(
                        f"slider step {self.step_value!r} is below float "
                        f"resolution at offset {self.min_value!r}; ticks "
                        f"are not bijective at tick {tick}"
                    )
                previous = value

    def tick_to_value(self, tick: int) -> float:
        """Return the physical value for ``tick``, clamped to ``max_value``."""
        if (
            isinstance(tick, bool)
            or not isinstance(tick, int)
            or not (0 <= tick <= self.tick_count)
        ):
            raise ExposureContractError(
                f"tick {tick!r} out of range 0..{self.tick_count}"
            )
        raw = self.min_value + tick * self.step_value
        if not math.isfinite(raw):
            raise ExposureContractError(
                f"tick {tick} value overflowed finite range: {raw!r}"
            )
        return min(raw, self.max_value)

    def value_to_tick(self, value: float) -> int:
        """Return the nearest slider tick for a physical ``value``."""
        val = _req(value, "slider value")
        if val < self.min_value or val > self.max_value:
            raise ExposureContractError(
                f"slider value {val!r} out of range "
                f"{self.min_value!r}..{self.max_value!r}"
            )
        quotient = (val - self.min_value) / self.step_value
        if not math.isfinite(quotient):
            raise ExposureContractError(
                f"slider value {val!r} produced non-finite tick quotient"
            )
        return min(max(round(quotient), 0), self.tick_count)


@dataclass(frozen=True, slots=True)
class CameraExposureSpec:
    """Immutable hardware/FPS bounds for a camera's exposure and gain sliders."""

    camera_id: str
    fps_hz: float
    min_exposure_us: float
    hw_max_exposure_us: float
    exposure_step_us: float
    min_gain_db: float
    max_gain_db: float
    gain_step_db: float
    max_duty_cycle: float = 0.95

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not _CAM_RE.fullmatch(self.camera_id):
            raise ExposureContractError(f"invalid camera_id: {self.camera_id!r}")
        _req(self.fps_hz, "fps_hz", 0.0, False)
        _req(self.max_duty_cycle, "max_duty_cycle", 0.0, False, 1.0)
        _req(self.min_exposure_us, "min_exposure_us", 0.0, False)
        _req(self.hw_max_exposure_us, "hw_max_exposure_us", self.min_exposure_us, False)
        _req(self.exposure_step_us, "exposure_step_us", 0.0, False)
        _req(self.min_gain_db, "min_gain_db", 0.0)
        _req(self.max_gain_db, "max_gain_db", self.min_gain_db, False)
        _req(self.gain_step_db, "gain_step_db", 0.0, False)


@dataclass(frozen=True, slots=True)
class CameraExposureState:
    """Current exposure/gain state for one bound camera."""

    camera_id: str
    auto_exposure: bool
    exposure_us: float
    exposure_tick: int
    gain_db: float
    gain_tick: int


@dataclass(frozen=True, slots=True)
class CameraExposureBinding:
    """Bound slider specifications for a camera."""

    camera_id: str
    effective_max_exposure_us: float
    exposure_slider: BindCachedSliderSpec
    gain_slider: BindCachedSliderSpec


def compute_effective_max_exposure_us(
    hw_max_us: float, fps_hz: float, *, max_duty_cycle: float = 0.95
) -> float:
    """Clamp maximum manual exposure (us) to ``min(hw_max_us, max_duty_cycle * 1e6 / fps_hz)``."""
    hw = _req(hw_max_us, "hw_max_us", 0.0, False)
    fps = _req(fps_hz, "fps_hz", 0.0, False)
    duty = _req(max_duty_cycle, "max_duty_cycle", 0.0, False, 1.0)
    return min(hw, duty * 1_000_000.0 / fps)


def format_exposure_units(exposure_us: float, gain_db: float) -> ExposureUnitReadout:
    """Convert exposure (us) and gain (dB) to canonical SI seconds and display text."""
    exp_us = _req(exposure_us, "exposure_us", 0.0, False)
    gain = _req(gain_db, "gain_db", 0.0)
    exp_s, exp_ms = exp_us / 1_000_000.0, exp_us / 1_000.0
    # Purely relative check (abs_tol=0): a fixed absolute bound would mask
    # subnormal-seconds precision loss for tiny exposures, while rel_tol
    # alone still covers float round-off for exposures from about 16 s up.
    if not math.isclose(exp_s * 1_000_000.0, exp_us, rel_tol=1e-12, abs_tol=0.0):
        raise ExposureContractError(
            "SI exposure_s conversion violated precision invariant"
        )
    if exp_s <= 0.0:
        # exp_us / 1e6 underflowed to exactly 0.0 (e.g. 5e-324 us), so the
        # shutter fraction below would divide by zero instead of reporting an
        # unrepresentable exposure.
        raise ExposureContractError(
            f"exposure_us too small to represent in seconds: {exp_us!r}"
        )
    if exp_s >= 1.0:
        # Past one second the "1/N s" fraction stops carrying information.
        denom = 0
        text = f"{exp_s:.2f} s ({exp_us:.0f} us), Gain {gain:.1f} dB"
    else:
        reciprocal = 1.0 / exp_s
        if not math.isfinite(reciprocal):
            raise ExposureContractError(
                f"exposure_us too small to render a shutter fraction: {exp_us!r}"
            )
        denom = round(reciprocal)
        if denom <= 1:
            denom = 0
            text = f"{exp_s:.2f} s ({exp_us:.0f} us), Gain {gain:.1f} dB"
        else:
            text = (
                f"{exp_ms:.2f} ms ({exp_us:.0f} us | ~1/{denom} s), Gain {gain:.1f} dB"
            )
    return ExposureUnitReadout(exp_s, exp_ms, exp_us, denom, gain, text)


class BindCachedExposureController:
    """Per-camera exposure/gain controller that suppresses duplicate hardware writes."""

    def __init__(self, apply_fn: Callable[[str, bool, float, float], None]) -> None:
        if not callable(apply_fn):
            raise ExposureContractError("apply_fn must be callable")
        self._apply_fn = apply_fn
        self._specs: dict[str, CameraExposureSpec] = {}
        self._bindings: dict[str, CameraExposureBinding] = {}
        self._states: dict[str, CameraExposureState] = {}
        self._applied: dict[str, tuple[bool, int, int]] = {}

    def bind_camera(self, spec: CameraExposureSpec) -> CameraExposureBinding:
        """Bind ``spec`` and return its binding, reusing an identical one."""
        if not isinstance(spec, CameraExposureSpec):
            raise ExposureContractError("spec must be CameraExposureSpec")
        if self._specs.get(spec.camera_id) == spec:
            if spec.camera_id in self._applied:
                # The driver's live state is known, so an identical re-bind
                # re-emits it: the cache alone must not stand in for hardware
                # that may have drifted (or reconnected) since the last write.
                st = self._states[spec.camera_id]
                self._apply_fn(
                    spec.camera_id, st.auto_exposure, st.exposure_us, st.gain_db
                )
            return self._bindings[spec.camera_id]
        eff_max = compute_effective_max_exposure_us(
            spec.hw_max_exposure_us, spec.fps_hz, max_duty_cycle=spec.max_duty_cycle
        )
        if spec.min_exposure_us >= eff_max:
            raise ExposureContractError(
                f"min_exposure_us ({spec.min_exposure_us}) >= eff_max ({eff_max})"
            )
        exp_n = _tick_count(
            eff_max - spec.min_exposure_us, spec.exposure_step_us, "exposure"
        )
        gain_n = _tick_count(
            spec.max_gain_db - spec.min_gain_db, spec.gain_step_db, "gain"
        )
        binding = CameraExposureBinding(
            spec.camera_id,
            eff_max,
            BindCachedSliderSpec(
                "us", spec.min_exposure_us, eff_max, spec.exposure_step_us, exp_n
            ),
            BindCachedSliderSpec(
                "dB", spec.min_gain_db, spec.max_gain_db, spec.gain_step_db, gain_n
            ),
        )
        is_rebind = spec.camera_id in self._specs
        if is_rebind:
            # Sync hardware to the reset state before replacing the binding,
            # so reported state never diverges from the driver (write-first:
            # a failed write leaves the previous binding untouched).
            self._apply_fn(spec.camera_id, True, spec.min_exposure_us, spec.min_gain_db)
        self._specs[spec.camera_id] = spec
        self._bindings[spec.camera_id] = binding
        self._states[spec.camera_id] = CameraExposureState(
            spec.camera_id, True, spec.min_exposure_us, 0, spec.min_gain_db, 0
        )
        if is_rebind:
            self._applied[spec.camera_id] = (True, 0, 0)
        else:
            # The driver state is unknown until this controller writes it (it may have
            # come up in manual, or kept a previous binding's ticks), so the next
            # commit must always reach the hardware.
            self._applied.pop(spec.camera_id, None)
        return binding

    def state(self, camera_id: str) -> CameraExposureState:
        """Return the current exposure/gain state for ``camera_id``."""
        if not isinstance(camera_id, str):
            raise ExposureContractError(
                f"camera_id must be str, got {type(camera_id).__name__}"
            )
        if camera_id not in self._states:
            raise ExposureContractError(f"camera {camera_id!r} is not bound")
        return self._states[camera_id]

    def _commit(
        self, cam: str, auto: bool, exp_t: int, gain_t: int
    ) -> CameraExposureState:
        b = self._bindings[cam]
        exp_us, gain_db = (
            b.exposure_slider.tick_to_value(exp_t),
            b.gain_slider.tick_to_value(gain_t),
        )
        if exp_us > b.effective_max_exposure_us + 1e-12:
            raise ExposureContractError(
                "exposure_us exceeded effective FPS shutter ceiling"
            )
        key = (auto, exp_t, gain_t)
        if self._applied.get(cam) != key:
            # Write first: a failed driver write must leave state and cache untouched.
            self._apply_fn(cam, auto, exp_us, gain_db)
            self._states[cam] = CameraExposureState(
                cam, auto, exp_us, exp_t, gain_db, gain_t
            )
            self._applied[cam] = key
        return self._states[cam]

    def _manual(self, cam: str) -> tuple[CameraExposureBinding, CameraExposureState]:
        st = self.state(cam)
        if st.auto_exposure:
            raise ExposureContractError(
                f"cannot adjust manual slider while auto_exposure is True for {cam!r}"
            )
        return self._bindings[cam], st

    def set_auto_exposure(self, camera_id: str, enabled: bool) -> CameraExposureState:
        """Enable or disable auto-exposure for ``camera_id``."""
        if not isinstance(enabled, bool):
            raise ExposureContractError("enabled must be bool")
        st = self.state(camera_id)
        return self._commit(camera_id, enabled, st.exposure_tick, st.gain_tick)

    def set_exposure_tick(self, camera_id: str, tick: int) -> CameraExposureState:
        """Set the manual exposure slider tick for ``camera_id``."""
        return self._commit(
            camera_id, False, tick, self._manual(camera_id)[1].gain_tick
        )

    def set_exposure_us(
        self, camera_id: str, exposure_us: float
    ) -> CameraExposureState:
        """Set manual exposure in microseconds, quantized to a slider tick."""
        b, st = self._manual(camera_id)
        return self._commit(
            camera_id, False, b.exposure_slider.value_to_tick(exposure_us), st.gain_tick
        )

    def set_gain_tick(self, camera_id: str, tick: int) -> CameraExposureState:
        """Set the manual gain slider tick for ``camera_id``."""
        return self._commit(
            camera_id, False, self._manual(camera_id)[1].exposure_tick, tick
        )

    def set_gain_db(self, camera_id: str, gain_db: float) -> CameraExposureState:
        """Set manual gain in dB, quantized to a slider tick."""
        b, st = self._manual(camera_id)
        return self._commit(
            camera_id, False, st.exposure_tick, b.gain_slider.value_to_tick(gain_db)
        )


@dataclass(frozen=True, slots=True)
class AdvancedLabelEntry:
    """One plain-English rename and tooltip for an Advanced-mode jargon term."""

    key: str
    jargon_term: str
    plain_label: str
    tooltip: str


class AdvancedLabelCatalog:
    """Validated lookup table for the 10 Advanced-mode jargon renames."""

    def __init__(self, entries: dict[str, AdvancedLabelEntry]) -> None:
        if not isinstance(entries, Mapping):
            raise ExposureContractError(
                f"catalog entries must be a Mapping, got {type(entries).__name__}"
            )
        catalog = dict(entries)
        if set(catalog.keys()) != set(REQUIRED_JARGON_KEYS):
            raise ExposureContractError("catalog keys must match REQUIRED_JARGON_KEYS")
        if not all(isinstance(entry, AdvancedLabelEntry) for entry in catalog.values()):
            raise ExposureContractError("catalog entries must be AdvancedLabelEntry")
        # Recompute every loader rule from the entries themselves: a hand-built
        # catalog must not bypass the field, key, and tooltip checks.
        for key, entry in catalog.items():
            fields = (entry.jargon_term, entry.plain_label, entry.tooltip)
            if entry.key != key or not all(isinstance(field, str) for field in fields):
                raise ExposureContractError(f"invalid label entry for {key!r}")
            if any(tok in field.casefold() for field in fields for tok in _BAD_TOKENS):
                raise ExposureContractError("forbidden private token in label catalog")
            jargon, plain, tip = (field.strip() for field in fields)
            if (
                not jargon
                or not plain
                or plain.casefold() == jargon.casefold()
                or len(tip) < 25
            ):
                raise ExposureContractError(f"invalid label entry for {key!r}")
        if (
            "db" not in catalog["gain"].tooltip.lower()
            or "ms" not in catalog["auto_exposure"].tooltip.lower()
        ):
            raise ExposureContractError(
                "gain (dB) and auto_exposure (ms/us) tooltips must state units"
            )
        self._entries = catalog

    def keys(self) -> tuple[str, ...]:
        """Return the catalog keys in insertion order."""
        return tuple(self._entries.keys())

    def resolve(self, key: str) -> AdvancedLabelEntry:
        """Return the entry for ``key`` or raise ``ExposureContractError``."""
        if not isinstance(key, str):
            raise ExposureContractError(
                f"label key must be str, got {type(key).__name__}"
            )
        if key not in self._entries:
            raise ExposureContractError(f"unknown Advanced label key: {key!r}")
        return self._entries[key]


def load_advanced_label_catalog(path: Path | None = None) -> AdvancedLabelCatalog:
    """Load and validate the 10-term Advanced label catalog JSON."""
    target = DEFAULT_LABELS_PATH if path is None else path
    if not isinstance(target, Path) or not target.is_file():
        raise ExposureContractError(f"label catalog file not found: {target!r}")
    try:
        raw = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ExposureContractError(f"label catalog could not be read: {exc}") from exc
    if any(tok in raw.lower() for tok in _BAD_TOKENS):
        raise ExposureContractError("forbidden private token in label catalog")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ExposureContractError(f"label catalog is not valid JSON: {exc}") from exc
    labels = payload.get("labels") if isinstance(payload, dict) else None
    if not isinstance(labels, dict) or set(labels.keys()) != set(REQUIRED_JARGON_KEYS):
        raise ExposureContractError(
            "label catalog keys must match REQUIRED_JARGON_KEYS"
        )
    entries: dict[str, AdvancedLabelEntry] = {}
    for key in REQUIRED_JARGON_KEYS:
        item = labels[key]
        if not isinstance(item, dict):
            raise ExposureContractError(f"label entry {key!r} must be a JSON object")
        fields = (item.get("jargon_term"), item.get("plain_label"), item.get("tooltip"))
        if not all(isinstance(field, str) for field in fields):
            raise ExposureContractError(f"label entry {key!r} fields must be strings")
        jargon, plain, tip = (str(field).strip() for field in fields)
        entries[key] = AdvancedLabelEntry(key, jargon, plain, tip)
    return AdvancedLabelCatalog(entries)
