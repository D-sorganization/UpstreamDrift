"""``python -m src.motion_capture.rig record --hackmotion`` wiring (#16853)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.motion_capture.rig import __main__ as cli
from src.motion_capture.rig.bundle import MANIFEST_FILE
from src.motion_capture.rig.hackmotion import session_run
from src.motion_capture.rig.hackmotion.sidecar import PortCollisionError
from src.motion_capture.rig.plan import CameraBinding, CaptureMode, RigPlan
from src.motion_capture.rig.session import SessionManifest

pytestmark = pytest.mark.unit


def _argv(tmp_path: Path, *extra: str) -> list[str]:
    plan = RigPlan(
        name="hm-cli",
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
        "--hackmotion",
        *extra,
    ]


def test_hackmotion_record_runs_the_take_through_the_supervisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake_record(
        take: Callable[[], SessionManifest], manifest_path: Path, *_: Any, **__: Any
    ) -> SessionManifest:
        manifest = take()
        seen["path"], seen["manifest"] = manifest_path, manifest
        return manifest

    monkeypatch.setattr(session_run, "record_with_hackmotion", fake_record)
    code = cli.main(_argv(tmp_path))
    assert seen["path"] == tmp_path / "session" / MANIFEST_FILE
    assert code == cli._EXIT_BY_OUTCOME[seen["manifest"].outcome]


def test_port_collision_exits_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def collide(*_: Any, **__: Any) -> SessionManifest:
        raise PortCollisionError("Port 8765 on 127.0.0.1 is already in use")

    monkeypatch.setattr(session_run, "record_with_hackmotion", collide)
    with pytest.raises(SystemExit, match="already in use"):
        cli.main(_argv(tmp_path))


def test_hackmotion_records_one_take_at_a_time(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="one take"):
        cli.main(_argv(tmp_path, "--repeat", "2"))


def test_record_without_hackmotion_never_starts_a_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*_: Any, **__: Any) -> SessionManifest:
        raise AssertionError("the sidecar must not start without --hackmotion")

    monkeypatch.setattr(session_run, "record_with_hackmotion", forbidden)
    argv = [a for a in _argv(tmp_path) if a != "--hackmotion"]
    cli.main(argv)
