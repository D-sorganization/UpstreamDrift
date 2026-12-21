"""The --wrist-imu sidecar supervisor: port, token, orphan guard, diagnostics (#16853)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import textwrap
import time

import pytest

from src.motion_capture.rig.wrist_imu.guard import guarded_command
from src.motion_capture.rig.wrist_imu.sidecar import (
    PortCollisionError,
    Sidecar,
    SidecarError,
    new_token,
    sidecar_command,
)
from src.shared.python.core.process_safety import is_pid_alive

from .conftest import REPO_ROOT, FakeSidecar

pytestmark = pytest.mark.integration  # spawns a fake sidecar on loopback


def _wait_until(predicate: object, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():  # type: ignore[operator]
            return True
        time.sleep(0.05)
    return False


def test_port_collision_fails_loudly_without_spawning(fake: FakeSidecar) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as squatter:
        squatter.bind((fake.settings.host, fake.settings.port))
        squatter.listen()
        sidecar = Sidecar(
            fake.settings, command=fake.command(), open_page=lambda _: None
        )
        with pytest.raises(PortCollisionError, match=str(fake.settings.port)) as err:
            sidecar.start()
    assert "already in use" in str(err.value)
    assert "will not move to another port" in str(err.value)
    assert not fake.pidfile.exists()


def test_token_goes_through_stdin_and_the_page_opens_without_it(
    fake: FakeSidecar,
) -> None:
    opened: list[str] = []
    sidecar = Sidecar(fake.settings, command=fake.command(), open_page=opened.append)
    try:
        client = sidecar.start()
        assert client.health()["schema"] == "hm.v1"
        token = sidecar.token
        assert len(token) >= fake.settings.min_token_chars
        assert opened == [fake.settings.diagnostics_url]
        assert token not in opened[0]
        assert all(token not in part for part in sidecar.argv)
    finally:
        sidecar.stop()
    assert _wait_until(
        lambda: not is_pid_alive(fake.pid()), fake.settings.startup_timeout_s
    )


def test_a_sidecar_that_dies_at_start_up_is_reported_plainly(fake: FakeSidecar) -> None:
    command = [sys.executable, "-c", "import sys; sys.exit(3)"]
    sidecar = Sidecar(fake.settings, command=command, open_page=lambda _: None)
    with pytest.raises(SidecarError, match="exited"):
        sidecar.start()


def test_a_crashed_gui_cannot_orphan_the_sidecar(fake: FakeSidecar) -> None:
    gui = textwrap.dedent(
        f"""
            import sys, time
            from dataclasses import replace
            from src.motion_capture.rig.wrist_imu.settings import load_wrist_imu_settings
            from src.motion_capture.rig.wrist_imu.sidecar import Sidecar
            settings = replace(load_wrist_imu_settings(), port={fake.settings.port})
            sidecar = Sidecar(settings, command={fake.command()!r}, open_page=lambda _: None)
            sidecar.start()
            sys.stdout.write("ready\\n"); sys.stdout.flush()
            time.sleep(600)
            """
    )
    proc = subprocess.Popen(  # the "GUI": killed below, so no context manager
        [sys.executable, "-c", gui], cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready"
        sidecar_pid = fake.pid()
        assert is_pid_alive(sidecar_pid)
        proc.kill()  # SIGKILL on POSIX, TerminateProcess on Windows: no cleanup runs
        proc.wait()
        assert _wait_until(
            lambda: not is_pid_alive(sidecar_pid), fake.settings.startup_timeout_s
        ), "the sidecar outlived the GUI that launched it"
    finally:
        proc.kill()
        proc.wait()


def test_default_command_runs_the_wrist_imu_sidecar_module(fake: FakeSidecar) -> None:
    cmd = sidecar_command(fake.settings)
    assert cmd == [sys.executable, "-m", "wrist_imu_sidecar.app"]


def test_windows_uses_a_kill_on_close_job_and_posix_a_watchdog(
    fake: FakeSidecar,
) -> None:
    cmd = ["python", "-m", "wrist_imu_sidecar.app"]
    assert guarded_command(cmd, fake.settings, platform="nt") == cmd
    wrapped = guarded_command(cmd, fake.settings, platform="posix")
    assert wrapped[-len(cmd) :] == cmd
    assert str(os.getpid()) in wrapped
    assert "src.motion_capture.rig.wrist_imu.watchdog" in wrapped


def test_tokens_are_random_and_long_enough(fake: FakeSidecar) -> None:
    a, b = new_token(fake.settings), new_token(fake.settings)
    assert a != b
    assert min(len(a), len(b)) >= fake.settings.min_token_chars
