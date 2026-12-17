"""One ``record --hackmotion`` take: cameras plus the hacking-motion sidecar (#16853).

The cameras always record. The wrist session is best effort, and its verdict
only ever degrades:

* ``complete``: the sidecar answered from ``/v1/start`` to ``/v1/stop``.
* ``partial_imu``: the sidecar stopped or stopped answering mid-take. The
  verdict is persistent: nothing later in the take can clear it.
* ``cameras_only``: a wrist was missing at launch and the operator chose to
  record cameras only.

UpstreamDrift owns the session and swing UUIDs. The prompted tap windows
before and after the take decide the ADR-0041 timing quality.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..bundle import MANIFEST_FILE
from ..session import SessionManifest
from .client import HmClient, SidecarError
from .settings import HackmotionSettings, load_hackmotion_settings
from .sidecar import PortCollisionError, Sidecar
from .summary import CAMERAS_ONLY_QUESTION, StopSummary, missing_sensor_message
from .timing import TapWindowDetector, assess_timing

TAP_PROMPT = "Tap the two wrist sensors together now."
IMU_BLOCK_SCHEMA = "capture-rig-hackmotion-imu/1"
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


def missing_wrists(
    health: Mapping[str, Any], settings: HackmotionSettings
) -> list[str]:
    """Expected wrists whose ``/v1/health`` light is not a present light."""
    sensors = health.get("sensors")
    if not isinstance(sensors, list):
        raise SidecarError("The wrist app sent an unreadable health report.")
    present = {
        s.get("alias")
        for s in sensors
        if isinstance(s, dict) and s.get("light") in settings.present_lights
    }
    return [w for w in settings.expected_wrists if w not in present]


def _base_block(settings: HackmotionSettings) -> dict[str, Any]:
    return {
        "schema": IMU_BLOCK_SCHEMA,
        "api_schema": API_SCHEMA,
        "issue_ref": "#16853",
        "wrists": {"expected": list(settings.expected_wrists), "present": []},
    }


def cameras_only_block(
    settings: HackmotionSettings, missing: list[str]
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
        client: HmClient,
        settings: HackmotionSettings,
        console: Console,
        clock: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        self._client = client
        self._settings = settings
        self._console = console
        self._clock = clock
        self._tap = settings.tap
        self._detector = TapWindowDetector(settings.expected_wrists, settings.tap)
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

    def _on_event(self, event: Mapping[str, Any]) -> None:
        wrists = self._settings.expected_wrists
        if event.get("type") == "tap":
            alias, t_ns = event.get("alias"), event.get("rx_host_ns")
            if alias in wrists and isinstance(t_ns, int) and not isinstance(t_ns, bool):
                self._detector.offer(str(alias), t_ns)
            else:
                self._malformed += 1
            return
        session = str(self.session_id)
        records = event.get("records")
        for record in records if isinstance(records, list) else ():
            if isinstance(record, dict) and record.get("session_id") == session:
                alias = record.get("alias")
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
    client: HmClient,
    settings: HackmotionSettings,
    console: Console,
    take: Callable[[], SessionManifest],
) -> tuple[SessionManifest, dict[str, Any]]:
    run = ImuRun(client, settings, console)
    try:
        run.tap_window()
        run.mark_swing()
        manifest = take()
        run.tap_window()
    finally:
        run.finish()
    return manifest, run.block()


def _missing_at_launch(
    sidecar: Sidecar, settings: HackmotionSettings, console: Console
) -> tuple[HmClient | None, list[str]]:
    try:
        client = sidecar.start()
        return client, missing_wrists(client.health(), settings)
    except PortCollisionError:
        raise
    except SidecarError as exc:
        console.say(str(exc))
        return None, list(settings.expected_wrists)


def record_with_hackmotion(
    take: Callable[[], SessionManifest],
    manifest_path: Path,
    settings: HackmotionSettings,
    *,
    sidecar: Sidecar,
    console: Console,
) -> SessionManifest:
    """Record one take with the wrist sidecar; save and return its manifest.

    Raises:
        PortCollisionError: The sidecar's port is in use (nothing recorded).
        RecordingCancelled: A wrist was missing and the operator declined to
            record cameras only (nothing recorded).
    """
    try:
        client, missing = _missing_at_launch(sidecar, settings, console)
        if missing or client is None:
            sidecar.stop()
            console.say(missing_sensor_message(missing))
            if console.ask(CAMERAS_ONLY_QUESTION).strip().lower() not in _YES:
                raise RecordingCancelled("Recording cancelled; no take was recorded.")
            manifest, block = take(), cameras_only_block(settings, missing)
        else:
            manifest, block = _record_imu(client, settings, console, take)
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
    """``record --hackmotion``: one supervised take for the operator CLI.

    Raises:
        SystemExit: ``--repeat`` is not 1, the port is in use, or the operator
            cancelled. The message says which, in plain words.
    """
    if args.repeat != 1:
        raise SystemExit("--hackmotion records one take at a time; drop --repeat.")
    settings = load_hackmotion_settings()
    try:
        return record_with_hackmotion(
            take,
            args.out / MANIFEST_FILE,
            settings,
            sidecar=Sidecar(settings),
            console=Console.terminal(),
        )
    except (PortCollisionError, RecordingCancelled) as exc:
        raise SystemExit(str(exc)) from exc
