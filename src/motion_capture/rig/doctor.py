"""Headless ``doctor`` preflight for a capture-rig bay session (#16847).

``python -m src.motion_capture.rig doctor [--plan P] --out DIR [--json]`` checks
the interpreter, USB controllers, camera ports, plan topology and the output
disk, and prints one plain-English physical action per problem. Exit codes:
0 every check ok, 1 a warning, 2 a failure (the launcher refuses to start the
GUI on 2).

The ``check_*`` functions are pure: they take measured facts and return
:class:`CheckResult` records. Only :func:`query_pnp_problems`,
:func:`measure_write_mbps` and :func:`gather_checks` touch the host. Device
problems such as Code 10 (``CM_PROB_FAILED_START``) are DETECT-ONLY: the doctor
reads PnP state and never asks Windows to reset a device, because that needs
admin and can drop the eGPU sharing the Sonnet 750ex enclosure.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from src.shared.python.core.contracts import require

from .plan import CameraControls, RigPlan, check_plan
from .topology import VENDOR_ID, CameraLocation

REQUIRED_MODULES = ("PyQt6", "cv2", "numpy", "imageio_ffmpeg")
FRESCO_MARKERS = ("fresco", "750ex", "ven_1b73")
FPS_TOLERANCE = 0.95
DEFAULT_MIN_WRITE_MBPS = 100.0
CODE_FAILED_START = 10

_PS_PNP_PROBLEMS = r"""
$ErrorActionPreference = 'SilentlyContinue'
$bad = @(Get-CimInstance -ClassName Win32_PnPEntity |
  Where-Object { $_.ConfigManagerErrorCode -ne 0 } |
  Select-Object Name, PNPDeviceID, ConfigManagerErrorCode)
ConvertTo-Json -InputObject $bad -Compress
"""


class Status(str, Enum):
    """Outcome of one check, ordered by severity."""

    OK = "ok"
    WARN = "warn"
    FAIL = "fail"


_EXIT_BY_STATUS = {Status.OK: 0, Status.WARN: 1, Status.FAIL: 2}


@dataclass(frozen=True)
class CheckResult:
    """One doctor finding. Invariant: a non-ok result names a physical action."""

    name: str
    status: Status
    message: str
    action: str = ""

    def __post_init__(self) -> None:
        require(bool(self.name), "check name must be non-empty")
        if self.status is not Status.OK:
            require(bool(self.action), "a non-ok check needs an action", self.name)

    def to_dict(self) -> dict[str, str]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass(frozen=True)
class PnpDevice:
    """A Win32_PnPEntity row: friendly name, instance id, problem code."""

    name: str
    instance_id: str
    error_code: int


def exit_code(results: Iterable[CheckResult]) -> int:
    """0 when every check is ok, 1 for the worst being a warning, 2 for a failure."""
    return max((_EXIT_BY_STATUS[r.status] for r in results), default=0)


def _is_fresco(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in FRESCO_MARKERS)


def check_interpreter(
    executable: str,
    venv_home: str | None,
    home_exists: bool,
    missing_modules: Sequence[str],
) -> CheckResult:
    """Fail on a venv whose base interpreter is gone or on a missing dependency."""
    if venv_home is not None and not home_exists:
        return CheckResult(
            "interpreter",
            Status.FAIL,
            f"{executable} is a broken venv: its base Python {venv_home} "
            "does not exist",
            "Start the rig with scripts\\launch_capture_rig.bat, which picks a "
            "working system Python",
        )
    if missing_modules:
        return CheckResult(
            "interpreter",
            Status.FAIL,
            f"{executable} cannot import: {', '.join(missing_modules)}",
            f"Install the missing packages into {executable} or use the launcher",
        )
    return CheckResult("interpreter", Status.OK, f"{executable} imports every dep")


def check_usb_controllers(devices: Sequence[PnpDevice]) -> list[CheckResult]:
    """Report USB-side PnP problems. Detect-only: this never changes a device."""
    results = []
    for dev in devices:
        ident = f"{dev.name} {dev.instance_id}"
        usb_side = (
            _is_fresco(ident) or "USB" in ident.upper() or VENDOR_ID in ident.upper()
        )
        if dev.error_code == 0 or not usb_side:
            continue
        if dev.error_code == CODE_FAILED_START and _is_fresco(ident):
            action = (
                "Power the Sonnet 750ex off and on, then re-run doctor; do not "
                "reset the controller from Windows (it can drop the eGPU)"
            )
        else:
            action = f"Unplug and replug {dev.name}, then re-run doctor"
        results.append(
            CheckResult(
                "usb-controllers",
                Status.FAIL,
                f"{dev.name} reports Code {dev.error_code}",
                action,
            )
        )
    return results or [
        CheckResult("usb-controllers", Status.OK, "no USB device reports a problem")
    ]


def check_camera_ports(
    cams: Sequence[CameraLocation], view_by_identity: Mapping[str, str]
) -> list[CheckResult]:
    """Warn for each camera behind the 750ex / Fresco Logic controller."""
    results = []
    for cam in cams:
        view = view_by_identity.get(cam.identity, cam.identity)
        path = " ".join(f"{h.get('name', '')} {h.get('id', '')}" for h in cam.chain)
        if _is_fresco(f"{path} {cam.host or ''}"):
            results.append(
                CheckResult(
                    f"port:{view}",
                    Status.WARN,
                    f"{view} sits behind the Sonnet 750ex Fresco Logic port, "
                    "which fails to start AR0234 cameras (Code 10)",
                    f"Move {view} to a laptop USB port (not the 750ex)",
                )
            )
        else:
            results.append(CheckResult(f"port:{view}", Status.OK, f"{view} port ok"))
    return results


def check_topology(plan: RigPlan, cams: Sequence[CameraLocation]) -> list[CheckResult]:
    """Fail on missing or mismatched camera fingerprints and bus conflicts."""
    check = check_plan(plan, cams)
    results = [
        CheckResult(
            f"camera:{view}",
            Status.FAIL,
            f"{view} camera with the planned fingerprint was not found "
            f"(unplanned cameras: {list(check.unplanned) or 'none'})",
            f"Plug the labelled {view} camera in; if a different unit is "
            "plugged in, swap it for the labelled one",
        )
        for view in check.missing
    ]
    if check.conflicts:
        views = ", ".join(check.conflicts)
        results.append(
            CheckResult(
                "topology",
                Status.FAIL,
                f"{views} share one USB 2.0 bandwidth domain",
                f"Move {views} to separate root ports (one camera per port)",
            )
        )
    return results or [
        CheckResult("topology", Status.OK, "every planned camera found, no conflict")
    ]


def check_exposure(
    view: str, planned: CameraControls, readback: CameraControls | None
) -> CheckResult:
    """Fail when auto-exposure came back on; warn on drift or no readback."""
    name = f"exposure:{view}"
    if readback is None:
        return CheckResult(
            name,
            Status.WARN,
            f"{view} exposure/gain were not read back",
            f"Open {view} once in the Capture Rig tile so its controls are applied",
        )
    if readback.auto_exposure:
        return CheckResult(
            name,
            Status.FAIL,
            f"{view} auto-exposure re-enabled itself",
            f"Unplug and replug {view}, then re-apply the plan's manual exposure",
        )
    drift = [
        key
        for key in ("exposure", "gain")
        if getattr(planned, key) is not None
        and getattr(readback, key) != getattr(planned, key)
    ]
    if drift:
        return CheckResult(
            name,
            Status.WARN,
            f"{view} {', '.join(drift)} differs from the plan",
            f"Re-apply the plan's exposure and gain to {view}",
        )
    return CheckResult(name, Status.OK, f"{view} exposure and gain match the plan")


def check_fps(view: str, observed: float, target: int) -> CheckResult:
    """Fail when a camera delivers under :data:`FPS_TOLERANCE` of its target."""
    require(target > 0, "target fps must be positive", target)
    if observed < FPS_TOLERANCE * target:
        return CheckResult(
            f"fps:{view}",
            Status.FAIL,
            f"{view} delivers {observed:.1f} fps of {target} planned",
            f"Move {view} to its own USB port and close other camera apps",
        )
    return CheckResult(f"fps:{view}", Status.OK, f"{view} at {observed:.1f} fps")


def check_disk_throughput(mbps: float, required_mbps: float) -> CheckResult:
    """Fail when sustained writes are slower than the rig needs."""
    require(required_mbps > 0, "required_mbps must be positive", required_mbps)
    if mbps < required_mbps:
        return CheckResult(
            "disk",
            Status.FAIL,
            f"output disk writes {mbps:.0f} MB/s, below {required_mbps:.0f} MB/s",
            "Plug in the external SSD and pass its folder as --out",
        )
    return CheckResult("disk", Status.OK, f"output disk writes {mbps:.0f} MB/s")


def check_output_path(path: Path, onedrive_roots: Sequence[Path]) -> CheckResult:
    """Fail on a relative or OneDrive-synced output folder."""
    if not path.is_absolute():
        return CheckResult(
            "output-path",
            Status.FAIL,
            f"{path} is not an absolute path",
            "Pass a full folder such as D:\\captures as --out",
        )
    resolved = path.resolve()
    synced = any(p.lower().startswith("onedrive") for p in resolved.parts) or any(
        resolved.is_relative_to(root.resolve()) for root in onedrive_roots
    )
    if synced:
        return CheckResult(
            "output-path",
            Status.FAIL,
            f"{path} is inside OneDrive, which locks files mid-take",
            "Pass a local folder outside OneDrive, e.g. D:\\captures, as --out",
        )
    return CheckResult("output-path", Status.OK, f"{path} is local and absolute")


# ---------------------------------------------------------------------------
# Host probes (the only host-touching code in this module)
# ---------------------------------------------------------------------------


def query_pnp_problems(timeout_s: float = 120) -> list[PnpDevice]:
    """Read every PnP device with a nonzero problem code. Read-only."""
    require(timeout_s > 0, "timeout_s must be positive", timeout_s)
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", _PS_PNP_PROBLEMS],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    data = json.loads(result.stdout.strip() or "[]")
    rows = [data] if isinstance(data, dict) else data
    return [
        PnpDevice(
            str(r.get("Name") or ""),
            str(r.get("PNPDeviceID") or ""),
            int(r.get("ConfigManagerErrorCode") or 0),
        )
        for r in rows
    ]


def measure_write_mbps(directory: Path, size_mb: int = 256) -> float:
    """Sustained fsync'd write speed into ``directory``; the probe file is removed."""
    require(size_mb > 0, "size_mb must be positive", size_mb)
    chunk = os.urandom(1024 * 1024)
    probe = directory / f".doctor_write_probe_{os.getpid()}"
    start = time.perf_counter()
    try:
        with probe.open("wb") as fh:
            for _ in range(size_mb):
                fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())
        elapsed = max(time.perf_counter() - start, 1e-6)
    finally:
        probe.unlink(missing_ok=True)
    return size_mb / elapsed


def _interpreter_facts() -> CheckResult:
    cfg = Path(sys.prefix) / "pyvenv.cfg"
    home = None
    if sys.prefix != sys.base_prefix and cfg.is_file():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "home":
                home = value.strip()
    missing = tuple(m for m in REQUIRED_MODULES if importlib.util.find_spec(m) is None)
    home_ok = home is None or Path(home).is_dir()
    return check_interpreter(sys.executable, home, home_ok, missing)


def _onedrive_roots() -> tuple[Path, ...]:
    keys = ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")
    return tuple(Path(os.environ[k]) for k in keys if os.environ.get(k))


def gather_checks(args: argparse.Namespace) -> list[CheckResult]:
    """Run every check against this machine for ``args.out`` / ``args.plan``."""
    from .binding import enumerate_cameras

    results = [_interpreter_facts()]
    results.extend(check_usb_controllers(query_pnp_problems()))
    out: Path = args.out
    path_result = check_output_path(out, _onedrive_roots())
    results.append(path_result)
    if path_result.status is Status.OK:
        out.mkdir(parents=True, exist_ok=True)
        results.append(
            check_disk_throughput(measure_write_mbps(out), args.min_write_mbps)
        )
    cams = enumerate_cameras()
    plan = RigPlan.load(args.plan) if args.plan else None
    views = {b.identity: b.view for b in plan.cameras} if plan else {}
    results.extend(check_camera_ports(cams, views))
    if plan is not None:
        results.extend(check_topology(plan, cams))
        # Live readback lands with the launcher; until then it is unverified.
        results.extend(check_exposure(b.view, b.controls, None) for b in plan.cameras)
    return results


def add_doctor_parser(sub: Any) -> None:
    """Declare the ``doctor`` subcommand on the rig CLI."""
    doc = sub.add_parser("doctor", help="preflight a bay session (exit 0/1/2)")
    doc.add_argument("--out", type=Path, required=True, help="capture output folder")
    doc.add_argument("--plan", type=Path, default=None)
    doc.add_argument("--min-write-mbps", type=float, default=DEFAULT_MIN_WRITE_MBPS)
    doc.add_argument("--json", action="store_true", help="machine-readable report")


def render_text(results: Sequence[CheckResult]) -> str:
    """One line per check; non-ok lines carry the action to take."""
    lines = []
    for r in results:
        line = f"[{r.status.value.upper():4}] {r.name}: {r.message}"
        lines.append(f"{line}\n       -> {r.action}" if r.action else line)
    return "\n".join(lines)


def cmd_doctor(args: argparse.Namespace) -> int:
    """Run the preflight and write the report to stdout; return the exit code."""
    results = gather_checks(args)
    code = exit_code(results)
    if args.json:
        report = {"exit_code": code, "checks": [r.to_dict() for r in results]}
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    else:
        sys.stdout.write(render_text(results) + f"\nexit {code}\n")
    return code
