"""End to end against a fake API v1 sidecar: no hardware (#16853)."""

from __future__ import annotations

import json
import os
import signal
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import UUID

import httpx
import pytest

from src.motion_capture.rig.wrist_imu.client import SidecarError
from src.motion_capture.rig.wrist_imu.session_run import (
    TAP_PROMPT,
    Console,
    LocalDiagnostics,
    RecordingCancelled,
    WristAliasMismatch,
    missing_wrists,
    record_with_wrist_imu,
)
from src.motion_capture.rig.wrist_imu.settings import load_wrist_imu_settings
from src.motion_capture.rig.wrist_imu.sidecar import PortCollisionError, Sidecar
from src.motion_capture.rig.wrist_imu.summary import CAMERAS_ONLY_QUESTION
from src.motion_capture.rig.plan import CaptureMode
from src.motion_capture.rig.session import CameraStats, CaptureOutcome, SessionManifest
from src.shared.python.core.process_safety import is_pid_alive

from .conftest import FakeSidecar

pytestmark = pytest.mark.integration  # spawns a fake sidecar on loopback

MODE = CaptureMode(width=640, height=480, fps=60)
DURATION_S = 1.0
CAMERAS = 3
KILL = getattr(signal, "SIGKILL", signal.SIGTERM)


def _manifest() -> SessionManifest:
    cams = tuple(
        CameraStats(
            view=f"v{i}",
            identity=f"id{i}",
            requested_mode=MODE,
            frames=int(DURATION_S * MODE.fps),
            state="ok",
        )
        for i in range(CAMERAS)
    )
    return SessionManifest(
        plan_name="wrist_imu",
        started_utc="2026-12-16T00:00:00+00:00",
        duration_s=DURATION_S,
        cameras=cams,
        outcome=CaptureOutcome.SUPPORTED,
    )


@dataclass
class Operator:
    """Scripted operator: answers prompts and taps when told to."""

    fake: FakeSidecar
    answer: str = "y"
    tap_on_prompt: bool = True
    said: list[str] = field(default_factory=list)
    asked: list[str] = field(default_factory=list)

    def tap(self, skew_ns: int = 0) -> None:
        alias = self.fake.settings.expected_wrists[-1]
        httpx.post(
            f"{self.fake.settings.base_url}/test/tap",
            json={"skew_ns": {alias: skew_ns}},
            timeout=self.fake.settings.http_timeout_s,
        )

    def say(self, text: str) -> None:
        self.said.append(text)
        if self.tap_on_prompt and TAP_PROMPT in text:
            self.tap()

    def ask(self, question: str) -> str:
        self.asked.append(question)
        return self.answer

    def console(self) -> Console:
        return Console(say=self.say, ask=self.ask)


def _run(
    fake: FakeSidecar,
    operator: Operator,
    take: Callable[[], SessionManifest],
    tmp_path: Path,
    *silent: str,
    open_page: Callable[[str], object] = lambda _: None,
) -> SessionManifest:
    sidecar = Sidecar(fake.settings, command=fake.command(*silent), open_page=open_page)
    return record_with_wrist_imu(
        take,
        tmp_path / "session_manifest.json",
        fake.settings,
        sidecar=sidecar,
        console=operator.console(),
    )


def _saved(tmp_path: Path) -> dict[str, object]:
    data: dict[str, object] = json.loads(
        (tmp_path / "session_manifest.json").read_text(encoding="utf-8")
    )
    return data


def test_killed_sidecar_keeps_cameras_and_marks_partial_imu(
    fake: FakeSidecar, tmp_path: Path
) -> None:
    operator = Operator(fake)
    recorded = _manifest()

    def take() -> SessionManifest:
        pid = fake.pid()
        os.kill(pid, KILL)
        deadline = time.monotonic() + fake.settings.startup_timeout_s
        while is_pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(fake.settings.ready_poll_s)
        time.sleep(fake.settings.tap.window_s)  # cameras keep recording meanwhile
        return recorded

    manifest = _run(fake, operator, take, tmp_path)
    assert manifest.cameras == recorded.cameras
    assert manifest.imu["verdict"] == "partial_imu"
    assert manifest.imu["reasons"]
    saved_imu = _saved(tmp_path)["imu"]
    assert isinstance(saved_imu, dict)
    assert saved_imu["verdict"] == "partial_imu"
    summary = operator.said[-1]
    assert f"Cameras {CAMERAS}/{CAMERAS}" in summary
    assert "partial" in summary.lower()


def test_missing_sensor_offers_cameras_only_and_records(
    fake: FakeSidecar, tmp_path: Path
) -> None:
    silent = fake.settings.expected_wrists[-1]
    operator = Operator(fake, answer="y")
    manifest = _run(fake, operator, _manifest, tmp_path, silent)
    assert any(
        silent in s and "record cameras only" in s.lower() for s in operator.said
    )
    assert len(operator.asked) == 1
    assert manifest.imu["verdict"] == "cameras_only"
    assert manifest.imu["session_id"] is None
    assert not is_pid_alive(fake.pid())
    assert "cameras only" in operator.said[-1].lower()


def test_declining_cameras_only_records_nothing(
    fake: FakeSidecar, tmp_path: Path
) -> None:
    taken: list[bool] = []

    def take() -> SessionManifest:
        taken.append(True)
        return _manifest()

    operator = Operator(fake, answer="n")
    with pytest.raises(RecordingCancelled):
        _run(fake, operator, take, tmp_path, fake.settings.expected_wrists[0])
    assert taken == []
    assert not (tmp_path / "session_manifest.json").exists()


def test_healthy_take_shows_the_stop_summary_and_anchors_two_taps(
    fake: FakeSidecar, tmp_path: Path
) -> None:
    operator = Operator(fake)
    waggles: list[str] = []

    def practice_waggle(url: str) -> None:  # before any prompt: must not count
        waggles.append(url)
        operator.tap()

    manifest = _run(fake, operator, _manifest, tmp_path, open_page=practice_waggle)
    n = len(fake.settings.expected_wrists)
    assert waggles == [fake.settings.diagnostics_url]
    timing = manifest.imu["timing"]
    assert timing["quality"] == "anchored_2tap"
    assert timing["rejected_taps"] >= n
    assert manifest.imu["verdict"] == "complete"
    summary = operator.said[-1]
    for line in (
        f"Cameras {CAMERAS}/{CAMERAS}",
        f"Wrists {n}/{n}",
        "Sync quality: anchored_2tap",
        "Frames dropped: 0",
    ):
        assert line in summary
    assert len(summary.splitlines()) <= fake.settings.summary_max_lines


def test_rig_owns_session_and_swing_uuids(fake: FakeSidecar, tmp_path: Path) -> None:
    manifest = _run(fake, Operator(fake, tap_on_prompt=False), _manifest, tmp_path)
    calls = fake.commands()
    assert [c["kind"] for c in calls] == ["start", "mark-swing", "stop"]
    session = {c["session_id"] for c in calls}
    assert session == {manifest.imu["session_id"]}
    assert UUID(manifest.imu["session_id"]).version == 4
    swing = calls[1]["swing_id"]
    assert manifest.imu["swing_ids"] == [swing]
    assert UUID(swing).version == 4
    assert manifest.imu["timing"]["quality"] == "unanchored"


def test_renamed_sidecar_sensors_are_paired_and_notice_names_roles_only(
    fake: FakeSidecar, tmp_path: Path
) -> None:
    wire = ("pod_one", "pod_two")
    settings = replace(
        fake.settings,
        wrist_aliases=tuple(zip(fake.settings.expected_wrists, wire, strict=True)),
    )
    operator = Operator(fake)
    sidecar = Sidecar(
        settings, command=fake.command(aliases=wire), open_page=lambda _: None
    )
    manifest = record_with_wrist_imu(
        _manifest,
        tmp_path / "session_manifest.json",
        settings,
        sidecar=sidecar,
        console=operator.console(),
    )
    notice = next(s for s in operator.said if "wrist_aliases" in s)
    for label in settings.expected_wrists:
        assert label in notice
    for name in wire:
        assert name not in notice
    assert manifest.imu["verdict"] == "complete"
    assert manifest.imu["timing"]["malformed_tap_events"] == 0
    assert manifest.imu["wrists"]["present"] == sorted(settings.expected_wrists)


SENTINEL = "planted-wire-sentinel-9f3c"


def test_planted_wire_name_reaches_no_notice_or_manifest_but_the_local_log(
    fake: FakeSidecar, tmp_path: Path
) -> None:
    """Success path: sweep every publishable string, then prove the local sink."""
    settings = replace(
        fake.settings,
        wrist_aliases=((fake.settings.expected_wrists[0], SENTINEL),),
    )
    operator = Operator(fake)
    local = LocalDiagnostics(tmp_path / "local_diagnostics.log")
    sidecar = Sidecar(
        settings,
        command=fake.command(aliases=(SENTINEL, fake.settings.expected_wrists[1])),
        open_page=lambda _: None,
    )
    manifest = record_with_wrist_imu(
        _manifest,
        tmp_path / "session_manifest.json",
        settings,
        sidecar=sidecar,
        console=operator.console(),
        local=local,
    )
    saved = (tmp_path / "session_manifest.json").read_text(encoding="utf-8")
    outward = "\n".join([saved, json.dumps(manifest.imu), *operator.said])
    assert SENTINEL not in outward
    assert "wrist_aliases" in outward  # the sweep is not vacuous
    assert local.path is not None
    assert SENTINEL in local.path.read_text(encoding="utf-8")


def test_planted_wire_name_reaches_no_exception_text_but_the_local_log(
    fake: FakeSidecar, tmp_path: Path
) -> None:
    """Failure path: the typed error stays generic, the local sink keeps detail."""
    operator = Operator(fake)
    local = LocalDiagnostics(tmp_path / "local_diagnostics.log")
    sidecar = Sidecar(
        fake.settings,
        command=fake.command(aliases=(SENTINEL,)),
        open_page=lambda _: None,
    )
    with pytest.raises(WristAliasMismatch) as raised:
        record_with_wrist_imu(
            _manifest,
            tmp_path / "session_manifest.json",
            fake.settings,
            sidecar=sidecar,
            console=operator.console(),
            local=local,
        )
    message = str(raised.value)
    assert SENTINEL not in message
    assert "Nothing was recorded" in message  # still useful outward text
    assert SENTINEL not in "\n".join(operator.said)
    assert not (tmp_path / "session_manifest.json").exists()
    assert local.path is not None
    assert SENTINEL in local.path.read_text(encoding="utf-8")


def test_reversed_wire_order_with_a_declared_map_still_records_every_tap(
    fake: FakeSidecar, tmp_path: Path
) -> None:
    wire = ("pod_two", "pod_one")
    settings = replace(
        fake.settings,
        wrist_aliases=tuple(
            zip(fake.settings.expected_wrists, ("pod_one", "pod_two"), strict=True)
        ),
    )
    operator = Operator(fake)
    sidecar = Sidecar(
        settings, command=fake.command(aliases=wire), open_page=lambda _: None
    )
    manifest = record_with_wrist_imu(
        _manifest,
        tmp_path / "session_manifest.json",
        settings,
        sidecar=sidecar,
        console=operator.console(),
    )
    assert manifest.imu["verdict"] == "complete"
    assert manifest.imu["timing"]["quality"] == "anchored_2tap"
    assert manifest.imu["wrists"]["present"] == sorted(settings.expected_wrists)
    assert "pod_two" not in json.dumps(manifest.imu)


def test_mapped_aliases_without_a_tap_report_unanchored_timing(
    fake: FakeSidecar, tmp_path: Path
) -> None:
    wire = ("pod_one", "pod_two")
    settings = replace(
        fake.settings,
        wrist_aliases=tuple(zip(fake.settings.expected_wrists, wire, strict=True)),
    )
    sidecar = Sidecar(
        settings, command=fake.command(aliases=wire), open_page=lambda _: None
    )
    manifest = record_with_wrist_imu(
        _manifest,
        tmp_path / "session_manifest.json",
        settings,
        sidecar=sidecar,
        console=Operator(fake, tap_on_prompt=False).console(),
    )
    assert manifest.imu["verdict"] == "complete"
    assert manifest.imu["timing"]["quality"] == "unanchored"


def test_unmapped_sensor_names_stop_the_take_before_recording(
    fake: FakeSidecar, tmp_path: Path
) -> None:
    wire = ("pod_one", "pod_two")
    sidecar = Sidecar(
        fake.settings, command=fake.command(aliases=wire), open_page=lambda _: None
    )
    with pytest.raises(WristAliasMismatch, match="Nothing was recorded"):
        record_with_wrist_imu(
            _manifest,
            tmp_path / "session_manifest.json",
            fake.settings,
            sidecar=sidecar,
            console=Operator(fake).console(),
        )
    assert not (tmp_path / "session_manifest.json").exists()
    assert not is_pid_alive(fake.pid())


def test_renamed_sidecar_sensor_with_a_red_light_still_offers_cameras_only(
    fake: FakeSidecar, tmp_path: Path
) -> None:
    wire = ("pod_one", "pod_two")
    settings = replace(
        fake.settings,
        wrist_aliases=tuple(zip(fake.settings.expected_wrists, wire, strict=True)),
    )
    operator = Operator(fake, answer="y")
    sidecar = Sidecar(
        settings,
        command=fake.command(wire[1], aliases=wire),
        open_page=lambda _: None,
    )
    manifest = record_with_wrist_imu(
        _manifest,
        tmp_path / "session_manifest.json",
        settings,
        sidecar=sidecar,
        console=operator.console(),
    )
    assert operator.asked == [CAMERAS_ONLY_QUESTION]
    assert any(
        settings.expected_wrists[-1] in s and "not detected" in s for s in operator.said
    )
    assert manifest.imu["verdict"] == "cameras_only"


def test_unreadable_sensor_report_fails_loudly() -> None:
    settings = load_wrist_imu_settings()
    with pytest.raises(SidecarError, match="unreadable health report"):
        missing_wrists({"sensors": [{"alias": 3}]}, settings)
    with pytest.raises(SidecarError, match="twice"):
        missing_wrists({"sensors": [{"alias": "a"}, {"alias": "a"}]}, settings)


def test_port_collision_fails_loudly_before_any_take(
    fake: FakeSidecar, tmp_path: Path
) -> None:
    taken: list[bool] = []

    def take() -> SessionManifest:
        taken.append(True)
        return _manifest()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as squatter:
        squatter.bind((fake.settings.host, fake.settings.port))
        squatter.listen()
        with pytest.raises(PortCollisionError, match="already in use"):
            _run(fake, Operator(fake), take, tmp_path)
    assert taken == []
