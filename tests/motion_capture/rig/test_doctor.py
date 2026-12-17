"""Hardware-free fault tests for the capture-rig ``doctor`` preflight (#16847)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest

from src.motion_capture.rig import doctor
from src.motion_capture.rig.doctor import (
    CheckResult,
    PnpDevice,
    Status,
    check_camera_ports,
    check_interpreter,
    check_output_path,
    check_topology,
    check_usb_controllers,
    exit_code,
)
from src.motion_capture.rig.plan import RigPlan
from src.motion_capture.rig.topology import CameraLocation
from src.shared.python.core.contracts import PreconditionError

pytestmark = pytest.mark.unit

FRESCO_HOST = "PCI\\VEN_1B73&DEV_1100&SUBSYS_00000000&REV_10\\4&1"
INTEL_HOST = "PCI\\VEN_8086&DEV_A0ED&SUBSYS_00000000&REV_20\\3&1"
_RESET = re.compile(
    r"(?i)restart-device|disable-pnpdevice|enable-pnpdevice|remove-device|devcon"
)


def _cam(identity: str, host: str, port: int, host_name: str) -> CameraLocation:
    return CameraLocation(
        camera=f"USB\\VID_32E4&PID_5234&MI_00\\{identity}",
        composite=None,
        serial=identity,
        identity=identity,
        root_hub=f"USB\\ROOT_HUB30\\{host[-3:]}",
        root_port=port,
        host=host,
        hub_depth=0,
        chain=[{"name": host_name, "id": host, "loc": ""}],
        index=port,
    )


def _plan(*views: tuple[str, str]) -> RigPlan:
    return RigPlan.model_validate(
        {"name": "bay", "cameras": [{"view": v, "serial": s} for v, s in views]}
    )


def _statuses(results: list[CheckResult]) -> set[Status]:
    return {r.status for r in results}


def test_exit_code_is_worst_status() -> None:
    ok = CheckResult("a", Status.OK, "fine")
    warn = CheckResult("b", Status.WARN, "meh", "do x")
    fail = CheckResult("c", Status.FAIL, "bad", "do y")
    assert exit_code([ok]) == 0
    assert exit_code([ok, warn]) == 1
    assert exit_code([warn, fail, ok]) == 2
    with pytest.raises(ValueError, match="action"):
        CheckResult("x", Status.FAIL, "bad")


def test_status_label_is_the_upper_case_status_name() -> None:
    assert CheckResult("a", Status.OK, "fine").status_label == "OK"
    assert CheckResult("b", Status.WARN, "meh", "do x").status_label == "WARN"
    assert CheckResult("c", Status.FAIL, "bad", "do y").status_label == "FAIL"


def test_camera_on_750ex_port_is_flagged_with_move_action() -> None:
    cams = [
        _cam("FO1", FRESCO_HOST, 1, "Fresco Logic xHCI (USB3) Controller FL1100"),
        _cam("DTL1", INTEL_HOST, 2, "Intel USB 3.20 eXtensible Host Controller"),
    ]
    results = check_camera_ports(cams, {"FO1": "FO", "DTL1": "DTL"})
    flagged = [r for r in results if r.status is not Status.OK]
    assert len(flagged) == 1
    assert "FO" in flagged[0].message and "750ex" in flagged[0].message
    assert flagged[0].action.lower().startswith("move fo")
    assert exit_code(results) == 1


def test_interpreter_faults() -> None:
    venv = r"C:\Repositories\.venv\Scripts\python.exe"
    broken = check_interpreter(venv, "/usr/bin", home_exists=False, missing_modules=())
    assert broken.status is Status.FAIL and "/usr/bin" in broken.message
    no_qt = check_interpreter("python.exe", None, True, ("PyQt6",))
    assert no_qt.status is Status.FAIL and "PyQt6" in no_qt.message
    assert check_interpreter("python.exe", None, True, ()).status is Status.OK
    assert exit_code([broken]) == 2


def test_output_path_faults(tmp_path: Path) -> None:
    root = Path("C:/Users/op/OneDrive")
    synced = check_output_path(root / "captures", onedrive_roots=(root,))
    assert synced.status is Status.FAIL and "OneDrive" in synced.message
    by_name = check_output_path(Path("D:/OneDrive - Org/caps"), onedrive_roots=())
    assert by_name.status is Status.FAIL
    relative = check_output_path(Path("captures"), onedrive_roots=())
    assert relative.status is Status.FAIL and "absolute" in relative.message
    assert check_output_path(tmp_path, onedrive_roots=()).status is Status.OK


def test_fingerprint_mismatch_fails() -> None:
    plan = _plan(("FO", "FO1"), ("DTL", "DTL1"))
    cams = [
        _cam("FO1", INTEL_HOST, 1, "Intel"),
        _cam("STRANGER", INTEL_HOST, 2, "Intel"),
    ]
    results = check_topology(plan, cams)
    fails = [r for r in results if r.status is Status.FAIL]
    assert fails and "DTL" in fails[0].message
    assert exit_code(results) == 2


def test_topology_bus_conflict_fails() -> None:
    plan = _plan(("FO", "FO1"), ("DTL", "DTL1"))
    cams = [_cam("FO1", INTEL_HOST, 1, "Intel"), _cam("DTL1", INTEL_HOST, 1, "Intel")]
    results = check_topology(plan, cams)
    assert Status.FAIL in _statuses(results)
    assert any("separate" in r.action for r in results if r.status is Status.FAIL)
    cams[1] = _cam("DTL1", INTEL_HOST, 2, "Intel")
    assert _statuses(check_topology(plan, cams)) == {Status.OK}


def test_code10_on_fresco_is_reported_detect_only() -> None:
    devices = [
        PnpDevice("Fresco Logic xHCI (USB3) Controller FL1100", FRESCO_HOST, 10),
        PnpDevice("HID Keyboard", "HID\\VID_046D\\1", 0),
    ]
    results = check_usb_controllers(devices)
    fails = [r for r in results if r.status is Status.FAIL]
    assert len(fails) == 1
    assert "Code 10" in fails[0].message
    assert "reset" not in fails[0].action.lower() or "do not" in fails[0].action
    assert check_usb_controllers([]) == [
        CheckResult("usb-controllers", Status.OK, "no USB device reports a problem")
    ]


def test_pnp_probe_never_issues_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    payload = [
        {
            "Name": "Fresco Logic xHCI (USB3) Controller FL1100",
            "PNPDeviceID": FRESCO_HOST,
            "ConfigManagerErrorCode": 10,
        }
    ]

    def fake_run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        calls.append(" ".join(cmd))
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    monkeypatch.setattr(doctor.subprocess, "run", fake_run)
    devices = doctor.query_pnp_problems()
    assert devices == [
        PnpDevice("Fresco Logic xHCI (USB3) Controller FL1100", FRESCO_HOST, 10)
    ]
    assert calls and not any(_RESET.search(c) for c in calls)
    assert not _RESET.search(Path(doctor.__file__).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "row",
    [
        {"Name": "USB Root Hub", "PNPDeviceID": FRESCO_HOST},
        {
            "Name": "USB Root Hub",
            "PNPDeviceID": FRESCO_HOST,
            "ConfigManagerErrorCode": None,
        },
        {
            "Name": "USB Root Hub",
            "PNPDeviceID": FRESCO_HOST,
            "ConfigManagerErrorCode": 0,
        },
        {
            "Name": "USB Root Hub",
            "PNPDeviceID": FRESCO_HOST,
            "ConfigManagerErrorCode": "10",
        },
        {
            "Name": "USB Root Hub",
            "PNPDeviceID": FRESCO_HOST,
            "ConfigManagerErrorCode": True,
        },
        "USB Root Hub",
    ],
)
def test_pnp_probe_fails_closed_on_malformed_rows(
    monkeypatch: pytest.MonkeyPatch, row: object
) -> None:
    """A problem row without a real nonzero code must not read as a healthy device."""

    def fake_run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, json.dumps([row]), "")

    monkeypatch.setattr(doctor.subprocess, "run", fake_run)
    with pytest.raises(PreconditionError, match="PnP row"):
        doctor.query_pnp_problems()


@pytest.mark.parametrize(
    "timeout_s", [True, False, 0, -1.0, float("inf"), float("nan"), "120", None]
)
def test_pnp_probe_rejects_a_bad_timeout_before_running(
    monkeypatch: pytest.MonkeyPatch, timeout_s: object
) -> None:
    """A bool, non-finite, non-positive or non-numeric timeout never reaches PowerShell."""

    def fake_run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        raise AssertionError("the probe must not run with an invalid timeout")

    monkeypatch.setattr(doctor.subprocess, "run", fake_run)
    with pytest.raises(PreconditionError, match="timeout_s"):
        doctor.query_pnp_problems(cast(Any, timeout_s))


@pytest.mark.parametrize("stdout", ["null", "5", '"text"', "true", "3.5"])
def test_pnp_probe_fails_closed_on_non_array_output(
    monkeypatch: pytest.MonkeyPatch, stdout: str
) -> None:
    """PowerShell output that is neither a JSON array nor an object fails closed."""

    def fake_run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout, "")

    monkeypatch.setattr(doctor.subprocess, "run", fake_run)
    with pytest.raises(PreconditionError, match="JSON array or object"):
        doctor.query_pnp_problems()


def test_cli_doctor_json_and_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from src.motion_capture.rig.__main__ import main

    def fake_gather(_args: Any) -> list[CheckResult]:
        return [
            CheckResult("interpreter", Status.OK, "ok"),
            CheckResult("output-path", Status.FAIL, "OneDrive", "pick D:\\captures"),
        ]

    monkeypatch.setattr(doctor, "gather_checks", fake_gather)
    code = main(["doctor", "--out", str(tmp_path), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert code == 2
    assert report["exit_code"] == 2
    assert report["checks"][1]["action"] == "pick D:\\captures"
