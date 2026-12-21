"""One ``record --wrist-imu`` take: cameras plus the wrist-IMU sidecar (#16853).

The cameras always record. The wrist session is best effort, and its verdict
only ever degrades:

* ``complete``: the sidecar answered from ``/v1/start`` to ``/v1/stop``.
* ``partial_imu``: the sidecar stopped or stopped answering mid-take. The
  verdict is persistent: nothing later in the take can clear it.
* ``cameras_only``: a wrist was missing at launch and the operator chose to
  record cameras only.

UpstreamDrift owns the session and swing UUIDs. The prompted tap windows
before and after the take decide the ADR-0041 timing quality.

Output boundary: operator notices, exception text and the saved manifest name
only the configured wrist roles (``expected_wrists``) and counts. The app's raw
sensor names go to the opt-in local diagnostics file
(:class:`LocalDiagnostics`), never to an exportable string.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..bundle import MANIFEST_FILE
from ..session import SessionManifest
from .client import SidecarError, WristImuClient
from .settings import (
    ALIASES_ENV_VAR,
    WristImuSettings,
    load_wrist_imu_settings,
    local_diagnostics_path,
    operator_aliases_path,
)
from .sidecar import PortCollisionError, Sidecar
from .summary import CAMERAS_ONLY_QUESTION, StopSummary, missing_sensor_message
from .timing import TapWindowDetector, assess_timing

TAP_PROMPT = "Tap the two wrist sensors together now."
IMU_BLOCK_SCHEMA = "capture-rig-wrist-imu-block/1"
# The sidecar's own wire schema id, carried by its responses and recorded in the
# manifest so a reader knows which API produced the data. It is a protocol
# identifier pinned by the sidecar contract, not a vendor brand reference.
API_SCHEMA = "hm.v1"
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
    notice or an exception message. A sink failure never stops a take.
    """

    path: Path | None = None

    @classmethod
    def from_environment(cls) -> LocalDiagnostics:
        """The sink configured by the environment (disabled by default)."""
        return cls(local_diagnostics_path())

    def note(self, text: str) -> None:
        """Append one line when enabled; an unwritable sink is ignored."""
        if self.path is None:
            return
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(f"{text}\n")
        except OSError:
            return


def _sink(local: LocalDiagnostics | None) -> LocalDiagnostics:
    return LocalDiagnostics() if local is None else local


@dataclass(frozen=True)
class WristPairing:
    """The app's reported sensor aliases paired with the rig's wrist labels.

    The settings name the two wrists with the operator's own labels; the app
    names its sensors on the wire. The wire name is not something this public
    tree spells out, so an operator who sees different names configures an
    explicit alias map (``wrist_aliases``). Nothing is paired by report order:
    a guess would label the wrong wrist and misreport the timing quality.

    The raw fields are excluded from ``repr``: the pairing is logged as a whole
    in some call sites, and only the configured labels may travel.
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

    Raised before anything is recorded, with the names on both sides and the
    two ways to declare the mapping, so the operator fixes the settings rather
    than reading a take that quietly labelled the wrong wrist.
    """


def _sensors(
    health: Mapping[str, Any], local: LocalDiagnostics
) -> list[dict[str, Any]]:
    """The health report's sensors, each with a distinct non-empty string alias."""
    sensors = health.get("sensors")
    if not isinstance(sensors, list):
        raise SidecarError("The wrist app sent an unreadable health report.")
    out: list[dict[str, Any]] = []
    for sensor in sensors:
        alias = sensor.get("alias") if isinstance(sensor, dict) else None
        if not isinstance(alias, str) or not alias:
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


def _base_block(settings: WristImuSettings) -> dict[str, Any]:
    return {
        "schema": IMU_BLOCK_SCHEMA,
        "api_schema": API_SCHEMA,
        "issue_ref": "#16853",
        "wrists": {"expected": list(settings.expected_wrists), "present": []},
    }


def cameras_only_block(
    settings: WristImuSettings, missing: list[str]
) -> dict[str, Any]:
    """Manifest block for a take recorded without the wrist sensors."""
    timing = assess_timing((), settings.tap).to_dict() | {"rejected_taps": 0}
    return _base_block(settings) | {
        "verdict": "cameras_only",
        "reasons": [f"wrist sensor missing at launch: {', '.join(missing)}"],
        "session_id": None,
        "swing_ids": [],
        "timing": timing,
    }


class ImuRun:
    """One wrist session on a running sidecar (event callbacks are thread-safe)."""

    def __init__(
        self,
        client: WristImuClient,
        settings: WristImuSettings,
        console: Console,
        clock: Callable[[], int] = time.perf_counter_ns,
        pairing: WristPairing | None = None,
    ) -> None:
        self._client = client
        self._settings = settings
        self._console = console
        self._clock = clock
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
        self._calling("/v1/start", lambda: client.start(self.session_id))
        self._follower = client.follow(self._on_event, self._degrade)

    @property
    def lost(self) -> bool:
        """Whether anything was lost (the verdict is then ``partial_imu``)."""
        with self._lock:
            return bool(self._reasons)

    def _degrade(self, reason: str) -> None:
        with self._lock:
            self._reasons.append(reason)

    def _calling(self, what: str, call: Callable[[], None]) -> None:
        try:
            call()
        except SidecarError as exc:
            self._degrade(f"{what}: {exc}")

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
            "/v1/mark-swing", lambda: self._client.mark_swing(self.session_id, swing_id)
        )

    def finish(self) -> None:
        """Stop the wrist session (if the sidecar still answers) and the stream."""
        if not self.lost:
            self._calling("/v1/stop", lambda: self._client.stop(self.session_id))
        self._follower.stop()

    def block(self) -> dict[str, Any]:
        """Manifest block; ``partial_imu`` once anything was lost."""
        with self._lock:
            reasons = list(self._reasons)
            present = sorted(self._present)
        timing = assess_timing(self._detector.anchors, self._tap).to_dict()
        timing["rejected_taps"] = self._detector.rejected_taps
        timing["malformed_tap_events"] = self._malformed
        block = _base_block(self._settings) | {
            "verdict": "partial_imu" if reasons else "complete",
            "reasons": reasons,
            "session_id": str(self.session_id),
            "swing_ids": list(self.swing_ids),
            "timing": timing,
        }
        block["wrists"]["present"] = present
        return block


def _record_imu(
    client: WristImuClient,
    settings: WristImuSettings,
    console: Console,
    take: Callable[[], SessionManifest],
    pairing: WristPairing | None = None,
) -> tuple[SessionManifest, dict[str, Any]]:
    run = ImuRun(client, settings, console, pairing=pairing)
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
            manifest, block = _record_imu(client, settings, console, take, pairing)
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
