"""Shared fixtures: a free loopback port and a fake API v1 sidecar command."""

from __future__ import annotations

import socket
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from src.motion_capture.rig.wrist_imu.settings import (
    WristImuSettings,
    load_wrist_imu_settings,
)

FAKE = Path(__file__).with_name("fake_sidecar.py")
REPO_ROOT = Path(__file__).resolve().parents[4]
FAST_TAP_WINDOW_S = 0.5


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


@dataclass(frozen=True)
class FakeSidecar:
    """Where a fake sidecar listens and what it writes."""

    settings: WristImuSettings
    pidfile: Path
    log: Path

    def command(self, *silent: str, aliases: Sequence[str] | None = None) -> list[str]:
        cmd = [
            sys.executable,
            str(FAKE),
            "--port",
            str(self.settings.port),
            "--pidfile",
            str(self.pidfile),
            "--log",
            str(self.log),
        ]
        for alias in silent:
            cmd += ["--silent", alias]
        for alias in aliases or ():
            cmd += ["--alias", alias]
        return cmd

    def pid(self) -> int:
        return int(self.pidfile.read_text(encoding="utf-8"))

    def commands(self) -> list[dict[str, str]]:
        import json

        if not self.log.exists():
            return []
        lines = self.log.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]


@pytest.fixture
def fake(tmp_path: Path) -> FakeSidecar:
    base = load_wrist_imu_settings()
    settings = replace(
        base, port=free_port(), tap=replace(base.tap, window_s=FAST_TAP_WINDOW_S)
    )
    return FakeSidecar(settings, tmp_path / "fake.pid", tmp_path / "fake.jsonl")
