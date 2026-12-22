"""One ``record --wrist-imu`` take: cameras plus the wrist-IMU sidecar (#16853).

The cameras always record. The wrist session is best effort, and its verdict
only ever degrades:

* ``complete``: the sidecar answered from ``/v1/start`` to ``/v1/stop`` and
  every expected wrist supplied records. This says the recording completed;
  timing quality is separate and may still be ``unanchored`` when no prompted
  tap established a clock relationship.
* ``partial_imu``: the sidecar stopped or stopped answering mid-take. The
  verdict is persistent: nothing later in the take can clear it.
* ``cameras_only``: a wrist was missing at launch and the operator chose to
  record cameras only.

UpstreamDrift owns the session and swing UUIDs. The prompted tap windows
before and after the take decide the ADR-0041 timing quality.

Output boundary: operator notices, exception text and the saved manifest name
only the configured wrist roles (``expected_wrists``, a closed export-safe
vocabulary) and counts. The app's raw sensor names and the operator's hardware
labels go to the opt-in local diagnostics file (:class:`LocalDiagnostics`),
never to an exportable string. The saved IMU block is a
:class:`WristImuExportBlock`: a different document from the sidecar's internal
record, with its own schema and an allowlisted field set. The block also binds
what a verdict may claim: timing evidence names the roles the take expects, the
arrival clock never claims an exposure, and a block built directly cannot mark a
take complete without the roles, ids and timing that claim needs.
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any
from uuid import UUID, uuid4

from ..bundle import MANIFEST_FILE
from ..session import SessionManifest
from .client import (
    EVENT_STREAM_LOST,
    SidecarError,
    WristImuClient,
)
from .settings import (
    ALIASES_ENV_VAR,
    EXPORTABLE_ROLES,
    WRIST_ROLES,
    WristImuSettings,
    load_wrist_imu_settings,
    local_diagnostics_path,
    note_local,
    operator_aliases_path,
)
from .sidecar import PortCollisionError, Sidecar
from .summary import CAMERAS_ONLY_QUESTION, StopSummary, missing_sensor_message
from .timing import CLOCK_DOMAIN, TapWindowDetector, TimingQuality, assess_timing

TAP_PROMPT = "Tap the two wrist sensors together now."
# Schema of the scrubbed export block saved in the session manifest. It is not
# the sidecar's wire identity (that stays in the internal record, see
# ``client.SIDECAR_PROTOCOL_SCHEMA``).
WRIST_IMU_EXPORT_SCHEMA = "capture-rig-wrist-imu-block/1"
ISSUE_REF = "#16853"
# Export-safe reason code for a take whose sidecar answered every command but
# never streamed a record for every expected wrist: nothing was lost, yet the
# wrist data is incomplete, so the verdict may not read ``complete``.
WRIST_RECORDS_INCOMPLETE = "wrist_records_incomplete"
# Export-safe reason codes. The human detail behind a code goes to the local
# diagnostics sink only.
REASON_CODES = frozenset(
    {
        "sidecar_start_failed",
        "sidecar_stop_failed",
        "mark_swing_failed",
        EVENT_STREAM_LOST,
        "wrist_missing_at_launch",
        WRIST_RECORDS_INCOMPLETE,
    }
)
_SENSOR_FIELDS = frozenset({"alias", "light"})
_TIMING_FIELDS = frozenset(
    {
        "quality",
        "anchors",
        "offsets_s",
        "drift_s_per_s",
        "offset_uncertainty_s",
        "drift_uncertainty_s_per_s",
        "anchor_span_s",
        "clock_domain",
        "arrival_is_exposure",
        "rejected_taps",
        "malformed_tap_events",
    }
)
_VERDICTS = frozenset({"complete", "partial_imu", "cameras_only"})
_YES = frozenset({"y", "yes"})
_NS_PER_S = 1_000_000_000


class RecordingCancelled(RuntimeError):
    """The operator declined to record without the wrist sensors."""


def _write_line(text: str) -> None:
    sys.stdout.write(f"{text}\n")
    sys.stdout.flush()


@dataclass(frozen=True)
class Console:
    """How the rig talks to the operator."""

    say: Callable[[str], None]
    ask: Callable[[str], str]

    @classmethod
    def terminal(cls) -> Console:
        """Console on the process terminal: stdout lines and ``input``."""
        return cls(say=_write_line, ask=input)


@dataclass(frozen=True)
class LocalDiagnostics:
    """Opt-in local sink for the app's raw names (never exportable).

    Disabled unless the operator points ``LOCAL_DIAGNOSTICS_ENV_VAR`` at a
    file. Lines written there may name the sensors exactly as the app reports
    them, so the file is local by contract and is never a manifest field, a
    notice or an exception message. A sink failure never stops a take and never
    replaces a typed refusal: :func:`note_local` contains it.
    """

    path: Path | None = None

    @classmethod
    def from_environment(cls) -> LocalDiagnostics:
        """The sink configured by the environment (disabled by default)."""
        return cls(local_diagnostics_path())

    def note(self, text: str) -> None:
        """Append one line when enabled; an unwritable sink is ignored."""
        note_local(text, self.path)


def _sink(local: LocalDiagnostics | None) -> LocalDiagnostics:
    return LocalDiagnostics() if local is None else local


@dataclass(frozen=True)
class WristPairing:
    """The app's reported sensor aliases paired with the rig's wrist roles.

    The settings name the two wrists with export-safe roles; the app names its
    sensors on the wire. The wire name is not something this public tree spells
    out, so an operator who sees different names configures an explicit alias
    map (``wrist_aliases``). Nothing is paired by report order: a guess would
    label the wrong wrist and misreport the timing quality.

    The raw fields are excluded from ``repr``: the pairing is logged as a whole
    in some call sites, and only the configured roles may travel.
    """

    labels: tuple[str, ...]
    by_wire: Mapping[str, str] = field(repr=False)
    reported: tuple[str, ...] = field(repr=False)

    @property
    def mapped(self) -> bool:
        """Whether a label was matched through the configured alias map."""
        return any(wire != label for wire, label in self.by_wire.items())


class WristAliasMismatch(RuntimeError):
    """The app's sensor names cannot be paired with ``expected_wrists``.

    Raised before anything is recorded. Its public message contains configured
    roles and counts; sensor names and mapping details remain local-only.
    """


def _sensors(
    health: Mapping[str, Any], local: LocalDiagnostics
) -> list[dict[str, Any]]:
    """The health report's sensors, each with exactly ``alias`` and ``light``.

    An entry with an unexpected field fails closed instead of being passed
    through: the raw entry goes to the local sink, the message stays generic.
    """
    sensors = health.get("sensors")
    if not isinstance(sensors, list):
        raise SidecarError("The wrist app sent an unreadable health report.")
    out: list[dict[str, Any]] = []
    for sensor in sensors:
        if not isinstance(sensor, dict) or set(sensor) != _SENSOR_FIELDS:
            local.note(f"unreadable wrist sensor entry: {sensor!r}")
            raise SidecarError("The wrist app sent an unreadable health report.")
        alias = sensor.get("alias")
        if (
            not isinstance(alias, str)
            or not alias
            or not isinstance(sensor.get("light"), str)
        ):
            local.note(f"unreadable wrist sensor entry: {sensor!r}")
            raise SidecarError("The wrist app sent an unreadable health report.")
        if any(seen["alias"] == alias for seen in out):
            local.note(f"duplicate wrist sensor name reported: {alias!r}")
            raise SidecarError("The wrist app reported the same sensor name twice.")
        out.append(sensor)
    return out


def _mismatch_message(
    reported: tuple[str, ...],
    labels: tuple[str, ...],
    unpaired: list[str],
    extra: list[str],
) -> str:
    return (
        "The wrist app reports sensor names that do not match the rig settings. "
        f"Expected wrists: {', '.join(labels)}. "
        f"Reported sensors: {len(reported)}; paired wrists: "
        f"{len(labels) - len(unpaired)}; unpaired wrists: "
        f"{', '.join(unpaired) or 'none'}; unexpected sensors: {len(extra)}. "
        "Declare the mapping in the settings file under wrist_aliases, or point "
        f"{ALIASES_ENV_VAR} at a JSON object of label to reported name. "
        "The raw sensor names are available only in the local diagnostics. "
        "Nothing was recorded."
    )


def _note_mismatch(
    local: LocalDiagnostics,
    reported: tuple[str, ...],
    labels: tuple[str, ...],
    unpaired: list[str],
    extra: list[str],
) -> None:
    local.note(
        "wrist alias mismatch: "
        f"reported={list(reported)!r} expected={list(labels)!r} "
        f"unpaired={unpaired!r} unexpected={extra!r}"
    )


def _pair_aliases(
    reported: tuple[str, ...],
    settings: WristImuSettings,
    local: LocalDiagnostics,
) -> WristPairing:
    labels = settings.expected_wrists
    mapped = settings.aliases_by_label
    by_wire: dict[str, str] = {}
    for label in labels:
        alias = mapped.get(label)
        if label in reported:
            if alias is not None and alias != label:
                _note_mismatch(local, reported, labels, [label], [])
                raise WristAliasMismatch(
                    f"{_mismatch_message(reported, labels, [label], [])} "
                    f"The settings map {label!r} to a sensor name that the app "
                    f"also reports as {label!r}; remove the conflicting "
                    "wrist_aliases entry."
                )
            by_wire[label] = label
        elif alias is not None and alias in reported and alias not in by_wire:
            by_wire[alias] = label
    unpaired = [label for label in labels if label not in by_wire.values()]
    extra = [wire for wire in reported if wire not in by_wire]
    if unpaired or extra:
        _note_mismatch(local, reported, labels, unpaired, extra)
        raise WristAliasMismatch(_mismatch_message(reported, labels, unpaired, extra))
    pairing = WristPairing(labels, by_wire, reported)
    for wire, label in pairing.by_wire.items():
        if wire != label:
            local.note(f"wrist alias in effect: {wire!r} -> {label!r}")
    return pairing


def pair_wrists(
    health: Mapping[str, Any],
    settings: WristImuSettings,
    *,
    local: LocalDiagnostics | None = None,
) -> WristPairing:
    """Pair every reported sensor alias with a configured wrist label.

    An exact name match wins; otherwise the operator's ``wrist_aliases`` entry
    for that label must name the reported sensor. Anything else is a typed
    :class:`WristAliasMismatch`, never a positional fallback.

    Args:
        health: The sidecar's ``/v1/health`` report.
        settings: The validated wrist-IMU settings.
        local: The opt-in local diagnostics sink for the app's raw names. The
            exception and notice text never carries them.

    Raises:
        SidecarError: The health report is unreadable or names a sensor twice.
        WristAliasMismatch: The reported names cannot be paired without guessing.
    """
    sink = _sink(local)
    return _pair_aliases(
        tuple(s["alias"] for s in _sensors(health, sink)), settings, sink
    )


def alias_notice(pairing: WristPairing) -> str:
    """One plain line naming the role mapping in effect when the names differ."""
    mapped = ", ".join(
        label for wire, label in pairing.by_wire.items() if wire != label
    )
    return (
        "The wrist app reports sensor names that differ from the rig settings; "
        f"recording with the configured wrist_aliases mapping for {mapped}."
    )


def missing_wrists(
    health: Mapping[str, Any],
    settings: WristImuSettings,
    *,
    local: LocalDiagnostics | None = None,
) -> tuple[WristPairing, list[str]]:
    """The pairing, and expected wrists whose health light is not a present light."""
    sink = _sink(local)
    sensors = _sensors(health, sink)
    pairing = _pair_aliases(tuple(s["alias"] for s in sensors), settings, sink)
    present = {
        pairing.by_wire.get(s["alias"], s["alias"])
        for s in sensors
        if s.get("light") in settings.present_lights
    }
    return pairing, [w for w in pairing.labels if w not in present]


def _require_roles(values: Sequence[str], *, allow_empty: bool = False) -> None:
    """Every wrist name in an outward document is an export-safe role."""
    if (not values and not allow_empty) or len(set(values)) != len(values):
        raise ValueError("wrist roles must be non-empty and distinct")
    unknown = sum(1 for value in values if value not in EXPORTABLE_ROLES)
    if unknown:
        plural = "y" if unknown == 1 else "ies"
        raise ValueError(
            f"wrist roles must be export-safe {list(WRIST_ROLES)}; "
            f"refused {unknown} unknown entr{plural}"
        )


_TIMING_QUALITIES = frozenset(quality.value for quality in TimingQuality)
_TIMING_COUNTS = frozenset({"anchors", "rejected_taps", "malformed_tap_events"})
_TIMING_OPTIONAL_NUMBERS = frozenset(
    {"offset_uncertainty_s", "drift_uncertainty_s_per_s", "anchor_span_s"}
)


def _timing_number(name: str, value: object, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"timing: {name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"timing: {name} must be finite")
    if minimum is not None and number < minimum:
        raise ValueError(f"timing: {name} must be >= {minimum}")
    return number


def _timing_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"timing: {name} must be an integer")
    if value < 0:
        raise ValueError(f"timing: {name} must be >= 0")
    return value


def _timing_offset_map(
    name: str, value: object, roles: tuple[str, ...]
) -> Mapping[str, float]:
    """One role → seconds map, frozen, naming exactly the roles of the take.

    A map that skips an expected role is not a smaller measurement: it is a gap
    in the evidence the verdict is built on, and the closed vocabulary alone
    would let a role that was never timed pass.
    """
    if not isinstance(value, Mapping):
        raise TypeError(f"timing: {name} must be a mapping")
    frozen: dict[str, float] = {}
    for role, offset in value.items():
        if not isinstance(role, str) or role not in EXPORTABLE_ROLES:
            raise ValueError(f"timing: {name} must name export-safe wrist roles")
        frozen[role] = _timing_number(name, offset)
    missing = [role for role in roles if role not in frozen]
    extra = [role for role in frozen if role not in roles]
    if missing or extra:
        raise ValueError(
            f"timing: {name} must name exactly the expected wrist roles "
            f"{list(roles)}; missing {missing or ['none']}, "
            f"unexpected {extra or ['none']}"
        )
    return MappingProxyType(frozen)


def _timing_offsets(
    value: object, roles: tuple[str, ...]
) -> tuple[Mapping[str, float], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("timing: offsets_s must be a sequence of mappings")
    return tuple(_timing_offset_map("offsets_s", entry, roles) for entry in value)


def _timing_value(name: str, value: object, roles: tuple[str, ...]) -> object:
    """Validate one timing field by name; never echoes the value."""
    if name == "quality":
        if not isinstance(value, str) or value not in _TIMING_QUALITIES:
            raise ValueError("timing: quality must be a known timing quality")
        return value
    if name in _TIMING_COUNTS:
        return _timing_count(name, value)
    if name == "offsets_s":
        return _timing_offsets(value, roles)
    if name == "drift_s_per_s":
        return None if value is None else _timing_offset_map(name, value, roles)
    if name in _TIMING_OPTIONAL_NUMBERS:
        return None if value is None else _timing_number(name, value, minimum=0.0)
    if name == "clock_domain":
        if value != CLOCK_DOMAIN:
            raise ValueError("timing: clock_domain must be the arrival clock domain")
        return value
    if name == "arrival_is_exposure":
        if not isinstance(value, bool):
            raise TypeError("timing: arrival_is_exposure must be a bool")
        if value:
            raise ValueError(
                "timing: arrival_is_exposure must be False; the rig times wrist "
                "taps on the host monotonic arrival clock, which never measures "
                "an exposure, so an exposure claim is refused here (ADR-0041)"
            )
        return value
    raise ValueError("timing: field is outside the contract")


def _frozen_timing(value: object, roles: tuple[str, ...]) -> Mapping[str, Any]:
    """The timing record with every nested value validated and immutable.

    ``quality`` is required for every verdict, including a degraded one: the
    Stop summary renders ``timing.quality`` whatever the verdict is, so a record
    without it would export a document the rig's own consumer cannot read. Every
    other field stays optional and is checked against the quality it claims.
    """
    if not isinstance(value, Mapping):
        raise TypeError("timing must be a mapping of contract fields")
    unexpected = set(value) - _TIMING_FIELDS
    if unexpected:
        raise ValueError(
            f"timing must carry only {sorted(_TIMING_FIELDS)}; "
            f"refused {len(unexpected)} unexpected field(s)"
        )
    if "quality" not in value:
        raise ValueError("timing must include quality")
    frozen = {name: _timing_value(name, value[name], roles) for name in value}
    _require_timing_consistency(frozen)
    return MappingProxyType(frozen)


def _require_timing_consistency(timing: Mapping[str, Any]) -> None:
    """Ensure quality, anchors and derived values describe the same record."""
    quality = timing["quality"]
    anchors = timing.get("anchors")
    offsets = timing.get("offsets_s")
    drift = timing.get("drift_s_per_s")
    offset_uncertainty = timing.get("offset_uncertainty_s")
    drift_uncertainty = timing.get("drift_uncertainty_s_per_s")
    span = timing.get("anchor_span_s")
    if quality == "unanchored":
        consistent = (
            (anchors is None or anchors == 0)
            and (offsets is None or not offsets)
            and ("drift_s_per_s" not in timing or drift is None)
            and ("offset_uncertainty_s" not in timing or offset_uncertainty is None)
            and ("drift_uncertainty_s_per_s" not in timing or drift_uncertainty is None)
            and ("anchor_span_s" not in timing or span is None)
        )
    elif quality == "anchored_1tap_offset_only":
        consistent = (
            (anchors is None or anchors == 1)
            and offsets is not None
            and len(offsets) == 1
            and ("drift_s_per_s" not in timing or drift is None)
            and offset_uncertainty is not None
            and ("drift_uncertainty_s_per_s" not in timing or drift_uncertainty is None)
            and ("anchor_span_s" not in timing or span is None)
        )
    else:
        consistent = (
            (anchors is None or anchors >= 2)
            and offsets is not None
            and len(offsets) == 2
            and drift is not None
            and ("offset_uncertainty_s" not in timing or offset_uncertainty is not None)
            and (
                "drift_uncertainty_s_per_s" not in timing
                or drift_uncertainty is not None
            )
            and span is not None
            and span > 0
        )
    if not consistent:
        raise ValueError("timing: quality, anchors and measurements are inconsistent")


def _thaw(value: object) -> Any:
    """Plain JSON-ready copy of a frozen timing value."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _uuid_text(value: object, name: str) -> str:
    """A canonical UUID string; the value is never echoed (it can be private)."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a canonical UUID string")
    try:
        parsed = UUID(value)
    except ValueError:
        raise ValueError(f"{name} must be a canonical UUID string") from None
    if str(parsed) != value:
        raise ValueError(f"{name} must be a canonical UUID string")
    return value


def _role_sequence(value: object, name: str, *, allow_empty: bool) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of wrist roles")
    roles = tuple(value)
    _require_roles(roles, allow_empty=allow_empty)
    return roles


def _require_complete_evidence(
    expected: tuple[str, ...],
    present: tuple[str, ...],
    session_id: str | None,
    swing_ids: tuple[str, ...],
    timing: Mapping[str, Any],
) -> None:
    """Bind the ``complete`` flag to the evidence that flag asserts.

    ``ImuRun.block`` always binds all of it, so this only refuses a block built
    directly — which is exactly how an incomplete take gets marked complete: a
    wrist that never streamed, a session that was never started, a swing that
    was never marked, or timing that was never measured. Messages count roles
    and fields; they never name an operator value.
    """
    gap = [role for role in expected if role not in present]
    if gap:
        raise ValueError(
            f"verdict complete requires every expected wrist role; {gap} was "
            "never evidenced"
        )
    if session_id is None:
        raise ValueError("verdict complete requires the rig-owned session id")
    if not swing_ids:
        raise ValueError("verdict complete requires a rig-owned swing id")
    omitted = len(_TIMING_FIELDS - set(timing))
    if omitted:
        raise ValueError(
            f"verdict complete requires the timing record; {omitted} field(s) omitted"
        )


@dataclass(frozen=True)
class WristImuExportBlock:
    """The scrubbed IMU document saved in the session manifest.

    This is not the sidecar's internal record (``client.protocol_document``):
    it has its own schema, and every field is export-safe.

    The constructor both validates and freezes: nested timing values are
    type-checked and copied into immutable mappings and tuples, the wrist and
    reason sequences become tuples, and the session and swing ids must be
    canonical UUID strings. The trusted producer boundary is therefore not the
    only defence: mutating the caller's dict after construction cannot change
    this block, and a string where a number belongs is refused here.

    A timing record must name exactly the roles of the take, must state its
    quality, and must keep that quality consistent with its anchor count and the
    measurements it carries; only the measurements a quality does not imply may
    be omitted. The ``complete`` verdict means recording completed,
    independently of timing quality; it carries every role, the session and
    swing ids and the whole timing record, so a hand-built block cannot assert
    missing recording data or promote the arrival clock to an exposure clock.
    """

    verdict: str
    expected: tuple[str, ...]
    reasons: tuple[str, ...] = ()
    present: tuple[str, ...] = ()
    timing: Mapping[str, Any] = field(default_factory=dict)
    session_id: str | None = None
    swing_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        expected = _role_sequence(self.expected, "expected", allow_empty=False)
        present = _role_sequence(self.present, "present", allow_empty=True)
        if not set(present) <= set(expected):
            raise ValueError("present wrists must be a subset of expected wrists")
        if self.verdict not in _VERDICTS:
            raise ValueError("verdict is outside the wrist-IMU contract")
        if isinstance(self.reasons, (str, bytes)) or not isinstance(
            self.reasons, Sequence
        ):
            raise TypeError("reasons must be a sequence of reason codes")
        reasons = tuple(self.reasons)
        unknown = set(reasons) - REASON_CODES
        if unknown:
            raise ValueError(
                f"reasons must be export-safe codes {sorted(REASON_CODES)}; "
                f"refused {len(unknown)} unknown code(s)"
            )
        if self.verdict == "complete" and reasons:
            raise ValueError("verdict complete cannot carry reason codes")
        if self.verdict == "partial_imu" and not reasons:
            raise ValueError("verdict partial_imu must carry a reason code")
        if self.session_id is not None:
            _uuid_text(self.session_id, "session_id")
        if isinstance(self.swing_ids, (str, bytes)) or not isinstance(
            self.swing_ids, Sequence
        ):
            raise TypeError("swing_ids must be a sequence of canonical UUID strings")
        swing_ids = tuple(_uuid_text(value, "swing_ids") for value in self.swing_ids)
        timing = _frozen_timing(self.timing, expected)
        if self.verdict == "complete":
            _require_complete_evidence(
                expected, present, self.session_id, swing_ids, timing
            )
        object.__setattr__(self, "expected", expected)
        object.__setattr__(self, "present", present)
        object.__setattr__(self, "reasons", reasons)
        object.__setattr__(self, "swing_ids", swing_ids)
        object.__setattr__(self, "timing", timing)

    @property
    def missing(self) -> tuple[str, ...]:
        """Expected roles that were not present (roles are export-safe)."""
        return tuple(role for role in self.expected if role not in self.present)

    def to_dict(self) -> dict[str, Any]:
        """The allowlisted export document (never the internal record).

        Every call returns a fresh plain document; mutating it cannot reach
        back into this block.
        """
        return {
            "schema": WRIST_IMU_EXPORT_SCHEMA,
            "issue_ref": ISSUE_REF,
            "wrists": {
                "expected": list(self.expected),
                "present": sorted(self.present),
                "missing": list(self.missing),
            },
            "verdict": self.verdict,
            "reasons": list(self.reasons),
            "session_id": self.session_id,
            "swing_ids": list(self.swing_ids),
            "timing": _thaw(self.timing),
        }


def _timing_export(
    settings: WristImuSettings,
    anchors: Sequence[Any],
    rejected_taps: int,
    malformed_tap_events: int,
) -> dict[str, Any]:
    timing = assess_timing(anchors, settings.tap).to_dict()
    timing["rejected_taps"] = rejected_taps
    timing["malformed_tap_events"] = malformed_tap_events
    return timing


def cameras_only_block(
    settings: WristImuSettings, missing: list[str]
) -> dict[str, Any]:
    """Manifest block for a take recorded without the wrist sensors."""
    present = tuple(role for role in settings.expected_wrists if role not in missing)
    return WristImuExportBlock(
        verdict="cameras_only",
        expected=settings.expected_wrists,
        present=present,
        reasons=("wrist_missing_at_launch",),
        timing=_timing_export(settings, (), 0, 0),
    ).to_dict()


class ImuRun:
    """One wrist session on a running sidecar (event callbacks are thread-safe)."""

    def __init__(
        self,
        client: WristImuClient,
        settings: WristImuSettings,
        console: Console,
        clock: Callable[[], int] = time.perf_counter_ns,
        pairing: WristPairing | None = None,
        local: LocalDiagnostics | None = None,
    ) -> None:
        self._client = client
        self._settings = settings
        self._console = console
        self._clock = clock
        self._local = _sink(local)
        self._tap = settings.tap
        self._wrists = settings.expected_wrists if pairing is None else pairing.labels
        self._by_wire = {} if pairing is None else dict(pairing.by_wire)
        self._detector = TapWindowDetector(self._wrists, settings.tap)
        self._lock = threading.Lock()
        self._present: set[str] = set()
        self._reasons: list[str] = []
        self._malformed = 0
        self.session_id = uuid4()
        self.swing_ids: list[str] = []
        self._calling("sidecar_start_failed", lambda: client.start(self.session_id))
        self._follower = client.follow(self._on_event, self._degrade, self._local.note)

    @property
    def lost(self) -> bool:
        """Whether anything was lost (the verdict is then ``partial_imu``)."""
        with self._lock:
            return bool(self._reasons)

    def _degrade(self, code: str) -> None:
        """Record one export-safe reason code (detail goes to the local sink)."""
        if code not in REASON_CODES:
            raise ValueError("reason code is outside the wrist-IMU contract")
        with self._lock:
            self._reasons.append(code)

    def _calling(self, code: str, call: Callable[[], None]) -> None:
        try:
            call()
        except SidecarError as exc:
            self._local.note(f"{code}: {exc}")
            self._degrade(code)

    def _label(self, alias: object) -> object:
        """The operator's label for a wire alias (unchanged when unknown)."""
        return self._by_wire.get(alias, alias) if isinstance(alias, str) else alias

    def _on_event(self, event: Mapping[str, Any]) -> None:
        wrists = self._wrists
        if event.get("type") == "tap":
            alias, t_ns = self._label(event.get("alias")), event.get("rx_host_ns")
            if alias in wrists and isinstance(t_ns, int) and not isinstance(t_ns, bool):
                self._detector.offer(str(alias), t_ns)
            else:
                self._malformed += 1
            return
        session = str(self.session_id)
        records = event.get("records")
        for record in records if isinstance(records, list) else ():
            if isinstance(record, dict) and record.get("session_id") == session:
                alias = self._label(record.get("alias"))
                if alias in wrists:
                    with self._lock:
                        self._present.add(str(alias))

    def tap_window(self, sleep: Callable[[float], None] = time.sleep) -> None:
        """Prompt one tap and wait for it, for at most the window."""
        if self.lost:
            return
        window_s = self._tap.window_s
        before = len(self._detector.anchors)
        start = self._clock()
        self._detector.open_window(start)
        self._console.say(f"{TAP_PROMPT} You have {window_s:g} seconds.")
        deadline = start + round(window_s * _NS_PER_S)
        while self._clock() < deadline and not self.lost:
            if len(self._detector.anchors) > before:
                self._console.say("Tap detected.")
                return
            sleep(self._settings.ready_poll_s)
        self._console.say("No tap detected; this take's wrist timing is less certain.")

    def mark_swing(self) -> None:
        """Mark the next take as a new swing with a fresh rig-owned UUID."""
        swing_id = uuid4()
        self.swing_ids.append(str(swing_id))
        self._calling(
            "mark_swing_failed",
            lambda: self._client.mark_swing(self.session_id, swing_id),
        )

    def finish(self) -> None:
        """Stop the wrist session (if the sidecar still answers) and the stream."""
        if not self.lost:
            self._calling(
                "sidecar_stop_failed", lambda: self._client.stop(self.session_id)
            )
        self._follower.stop()

    def block(self) -> dict[str, Any]:
        """The scrubbed export block; ``partial_imu`` once anything was lost.

        A wrist that never streamed a record is lost evidence too, so the
        producer labels the take partial instead of exporting a ``complete``
        verdict the DTO would (rightly) refuse.
        """
        with self._lock:
            reasons = list(self._reasons)
            present = tuple(sorted(self._present))
        expected = self._settings.expected_wrists
        if not reasons and any(role not in present for role in expected):
            reasons.append(WRIST_RECORDS_INCOMPLETE)
        return WristImuExportBlock(
            verdict="partial_imu" if reasons else "complete",
            expected=expected,
            present=present,
            reasons=tuple(reasons),
            timing=_timing_export(
                self._settings,
                self._detector.anchors,
                self._detector.rejected_taps,
                self._malformed,
            ),
            session_id=str(self.session_id),
            swing_ids=tuple(self.swing_ids),
        ).to_dict()


def _record_imu(
    client: WristImuClient,
    settings: WristImuSettings,
    console: Console,
    take: Callable[[], SessionManifest],
    pairing: WristPairing | None = None,
    local: LocalDiagnostics | None = None,
) -> tuple[SessionManifest, dict[str, Any]]:
    run = ImuRun(client, settings, console, pairing=pairing, local=local)
    try:
        run.tap_window()
        run.mark_swing()
        manifest = take()
        run.tap_window()
    finally:
        run.finish()
    return manifest, run.block()


def _missing_at_launch(
    sidecar: Sidecar,
    settings: WristImuSettings,
    console: Console,
    local: LocalDiagnostics,
) -> tuple[WristImuClient | None, list[str], WristPairing | None]:
    try:
        client = sidecar.start()
        pairing, missing = missing_wrists(client.health(), settings, local=local)
        if pairing.mapped:
            console.say(alias_notice(pairing))
        return client, missing, pairing
    except PortCollisionError:
        raise
    except SidecarError as exc:
        local.note(f"wrist sidecar health error: {exc}")
        console.say(str(exc))
        return None, list(settings.expected_wrists), None


def record_with_wrist_imu(
    take: Callable[[], SessionManifest],
    manifest_path: Path,
    settings: WristImuSettings,
    *,
    sidecar: Sidecar,
    console: Console,
    local: LocalDiagnostics | None = None,
) -> SessionManifest:
    """Record one take with the wrist sidecar; save and return its manifest.

    Args:
        take: Records the cameras and returns their manifest.
        manifest_path: Where the combined manifest is saved.
        settings: The validated wrist-IMU settings.
        sidecar: The supervised wrist sidecar.
        console: The operator console.
        local: The opt-in local diagnostics sink; raw app sensor names go only
            there, never into a notice, an exception or the saved manifest.

    Raises:
        PortCollisionError: The sidecar's port is in use (nothing recorded).
        WristAliasMismatch: The app's sensor names cannot be paired with
            ``expected_wrists`` without guessing (nothing recorded).
        RecordingCancelled: A wrist was missing and the operator declined to
            record cameras only (nothing recorded).
    """
    local = _sink(local)
    try:
        client, missing, pairing = _missing_at_launch(sidecar, settings, console, local)
        if missing or client is None:
            sidecar.stop()
            console.say(missing_sensor_message(missing))
            if console.ask(CAMERAS_ONLY_QUESTION).strip().lower() not in _YES:
                raise RecordingCancelled("Recording cancelled; no take was recorded.")
            manifest, block = take(), cameras_only_block(settings, missing)
        else:
            manifest, block = _record_imu(
                client, settings, console, take, pairing, local
            )
    finally:
        sidecar.stop()
    final = manifest.model_copy(update={"imu": block})
    final.save(manifest_path)
    console.say(
        StopSummary.from_session(final, block).render(settings.summary_max_lines)
    )
    return final


def run_cli_take(
    args: argparse.Namespace, take: Callable[[], SessionManifest]
) -> SessionManifest:
    """``record --wrist-imu``: one supervised take for the operator CLI.

    Raises:
        SystemExit: ``--repeat`` is not 1, the port is in use, the app's sensor
            names cannot be paired, or the operator cancelled. The message says
            which, in plain words.
    """
    if args.repeat != 1:
        raise SystemExit("--wrist-imu records one take at a time; drop --repeat.")
    settings = load_wrist_imu_settings(aliases_path=operator_aliases_path())
    try:
        return record_with_wrist_imu(
            take,
            args.out / MANIFEST_FILE,
            settings,
            sidecar=Sidecar(settings),
            console=Console.terminal(),
            local=LocalDiagnostics.from_environment(),
        )
    except (PortCollisionError, RecordingCancelled, WristAliasMismatch) as exc:
        raise SystemExit(str(exc)) from exc
