"""``python -m src.motion_capture.rig record --wrist-imu`` wiring (#16853)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.motion_capture.rig import __main__ as cli
from src.motion_capture.rig.bundle import MANIFEST_FILE
from src.motion_capture.rig.wrist_imu import session_run
from src.motion_capture.rig.wrist_imu.sidecar import PortCollisionError
from src.motion_capture.rig.plan import CameraBinding, CaptureMode, RigPlan
from src.motion_capture.rig.session import SessionManifest

pytestmark = pytest.mark.unit


def _argv(tmp_path: Path, *extra: str) -> list[str]:
    plan = RigPlan(
        name="wrist-imu-cli",
        cameras=(
            CameraBinding(view="face_on", serial="cam-a", mode=CaptureMode(fps=30)),
        ),
    )
    plan_path = tmp_path / "plan.json"
    plan.save(plan_path)
    return [
        "record",
        "--plan",
        str(plan_path),
        "--duration",
        "1",
        "--out",
        str(tmp_path / "session"),
        "--dry-run",
        "--wrist-imu",
        *extra,
    ]


def test_wrist_imu_record_runs_the_take_through_the_supervisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake_record(
        take: Callable[[], SessionManifest], manifest_path: Path, *_: Any, **__: Any
    ) -> SessionManifest:
        manifest = take()
        seen["path"], seen["manifest"] = manifest_path, manifest
        return manifest

    monkeypatch.setattr(session_run, "record_with_wrist_imu", fake_record)
    code = cli.main(_argv(tmp_path))
    assert seen["path"] == tmp_path / "session" / MANIFEST_FILE
    assert code == cli._EXIT_BY_OUTCOME[seen["manifest"].outcome]


def test_port_collision_exits_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def collide(*_: Any, **__: Any) -> SessionManifest:
        raise PortCollisionError("Port 8765 on 127.0.0.1 is already in use")

    monkeypatch.setattr(session_run, "record_with_wrist_imu", collide)
    with pytest.raises(SystemExit, match="already in use"):
        cli.main(_argv(tmp_path))


def test_wrist_imu_records_one_take_at_a_time(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="one take"):
        cli.main(_argv(tmp_path, "--repeat", "2"))


def test_record_without_wrist_imu_never_starts_a_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*_: Any, **__: Any) -> SessionManifest:
        raise AssertionError("the sidecar must not start without --wrist-imu")

    monkeypatch.setattr(session_run, "record_with_wrist_imu", forbidden)
    argv = [a for a in _argv(tmp_path) if a != "--wrist-imu"]
    cli.main(argv)
