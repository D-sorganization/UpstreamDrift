"""The app's raw sensor names stay at the output boundary (#16852).

Notices, exception text and the saved manifest carry only the configured wrist
roles and counts; the opt-in local diagnostics file is the only sink for what
the app reports on the wire. Each sentinel test asserts both directions on
purpose: absence alone would also pass if the rig emitted nothing at all.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.motion_capture.rig.wrist_imu.session_run import (
    LocalDiagnostics,
    WristAliasMismatch,
    record_with_wrist_imu,
)
from src.motion_capture.rig.wrist_imu.sidecar import Sidecar

from .conftest import FakeSidecar
from .test_session_run_16853 import Operator, _manifest

pytestmark = pytest.mark.integration  # spawns a fake sidecar on loopback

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
