"""Hardware-free fault tests for the capture-rig ``doctor`` preflight (#16847)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from src.motion_capture.rig import doctor
from src.motion_capture.rig.doctor import (
    CheckResult,
    PnpDevice,
    Status,
    check_camera_ports,
    check_disk_throughput,
    check_exposure,
    check_fps,
    check_interpreter,
    check_output_path,
    check_topology,
    check_usb_controllers,
    exit_code,
)
from src.motion_capture.rig.plan import CameraControls, RigPlan
from src.motion_capture.rig.topology import CameraLocation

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


def test_non_ok_result_requires_physical_action() -> None:
    with pytest.raises(ValueError, match="action"):
        CheckResult("x", Status.FAIL, "bad")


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


def test_broken_venv_fails() -> None:
    result = check_interpreter(
        executable="C:\\Repositories\\.venv\\Scripts\\python.exe",
        venv_home="/usr/bin",
        home_exists=False,
        missing_modules=(),
    )
    assert result.status is Status.FAIL
    assert "/usr/bin" in result.message
    assert exit_code([result]) == 2


def test_missing_pyqt6_fails() -> None:
    result = check_interpreter("C:\\Python313\\python.exe", None, True, ("PyQt6",))
    assert result.status is Status.FAIL and "PyQt6" in result.message


def test_healthy_interpreter_ok() -> None:
    assert check_interpreter("python.exe", None, True, ()).status is Status.OK


def test_onedrive_output_path_fails() -> None:
    root = Path("C:/Users/op/OneDrive")
    result = check_output_path(root / "captures", onedrive_roots=(root,))
    assert result.status is Status.FAIL and "OneDrive" in result.message
    by_name = check_output_path(Path("D:/OneDrive - Org/caps"), onedrive_roots=())
    assert by_name.status is Status.FAIL


def test_relative_output_path_fails() -> None:
    result = check_output_path(Path("captures"), onedrive_roots=())
    assert result.status is Status.FAIL and "absolute" in result.message


def test_local_absolute_output_path_ok(tmp_path: Path) -> None:
    assert check_output_path(tmp_path, onedrive_roots=()).status is Status.OK


def test_auto_exposure_reenabled_fails() -> None:
    planned = CameraControls(exposure=-8, gain=0, auto_exposure=False)
    readback = CameraControls(exposure=-8, gain=0, auto_exposure=True)
    result = check_exposure("FO", planned, readback)
    assert result.status is Status.FAIL
    assert "auto-exposure" in result.message
    assert exit_code([result]) == 2


def test_exposure_drift_warns_and_match_ok() -> None:
    planned = CameraControls(exposure=-8, gain=0, auto_exposure=False)
    drift = check_exposure("FO", planned, CameraControls(exposure=-6, gain=0))
    assert drift.status is Status.WARN
    assert check_exposure("FO", planned, planned).status is Status.OK
    unmeasured = check_exposure("FO", planned, None)
    assert unmeasured.status is Status.WARN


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


def test_topology_ok() -> None:
    plan = _plan(("FO", "FO1"), ("DTL", "DTL1"))
    cams = [_cam("FO1", INTEL_HOST, 1, "Intel"), _cam("DTL1", INTEL_HOST, 2, "Intel")]
    assert _statuses(check_topology(plan, cams)) == {Status.OK}


def test_fps_below_target_fails() -> None:
    assert check_fps("FO", observed=41.0, target=60).status is Status.FAIL
    assert check_fps("FO", observed=59.5, target=60).status is Status.OK


def test_disk_throughput() -> None:
    assert check_disk_throughput(40.0, required_mbps=100.0).status is Status.FAIL
    assert check_disk_throughput(400.0, required_mbps=100.0).status is Status.OK


def test_measure_write_mbps_cleans_up(tmp_path: Path) -> None:
    mbps = doctor.measure_write_mbps(tmp_path, size_mb=2)
    assert mbps > 0
    assert list(tmp_path.iterdir()) == []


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
