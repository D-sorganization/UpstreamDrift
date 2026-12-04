"""Characterization of the OS-3 calibration driver ``main`` before its budget split (#15029).

OpenSim is replaced by a deterministic fake module and the calibration, model and
TRC I/O by recorders, so the test pins what ``main`` asks of OpenSim, what it hands
the calibration, and every field of ``receipt.json`` and ``calibration.npz``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.tour_capture_contract import TourCapture

pytestmark = pytest.mark.unit

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "docs/development/opensim_tour_matching/os3_calibrate_ik.py"
)
_GOLDEN = Path(__file__).with_name("fixtures") / "os3_calibrate_ik_driver.json"
_NAMES = ("pelvis_tx", "pelvis_ty", "pelvis_tz", "hip_flexion_r")
_ROTATIONAL = (False, False, False, True)
_LABELS = ("WaistLeft", "WaistRight", "WaistLBack", "WaistRBack", "RKNE")


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_os3_driver", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_opensim(log: list[Any], in_degrees: bool) -> ModuleType:
    """A minimal OpenSim stand-in that records every call ``main`` makes."""

    class Coordinate:
        Rotational = "rotational"

        def __init__(self, name: str, rotational: bool) -> None:
            self.name, self.rotational = name, rotational

        def getName(self) -> str:  # noqa: N802 - OpenSim API spelling
            return self.name

        def getMotionType(self) -> str:  # noqa: N802
            return "rotational" if self.rotational else "translational"

        def setValue(self, _state: Any, value: float, _enforce: bool) -> None:  # noqa: N802
            log.append(("set", self.name, value))

    class Coordinates:
        def __init__(self) -> None:
            self.items = [
                Coordinate(n, r) for n, r in zip(_NAMES, _ROTATIONAL, strict=True)
            ]

        def getSize(self) -> int:  # noqa: N802
            return len(self.items)

        def get(self, key: int | str) -> Coordinate:
            if isinstance(key, int):
                return self.items[key]
            return next(c for c in self.items if c.name == key)

    def body(name: str) -> Any:
        offset = float(len(name))
        rot = SimpleNamespace(get=lambda i, j: float(i == j) + 0.01 * i * j)
        transform = SimpleNamespace(
            R=lambda: SimpleNamespace(asMat33=lambda: rot),
            p=lambda: SimpleNamespace(to_numpy=lambda: np.array([offset, 0.5, -0.25])),
        )
        return SimpleNamespace(getTransformInGround=lambda _state: transform)

    class Model:
        def __init__(self, path: str) -> None:
            log.append(("model", Path(path).name))
            self.coords = Coordinates()

        def initSystem(self) -> str:  # noqa: N802
            return "state"

        def getCoordinateSet(self) -> Coordinates:  # noqa: N802
            return self.coords

        def realizePosition(self, _state: Any) -> None:  # noqa: N802
            log.append(("realize",))

        def getBodySet(self) -> Any:  # noqa: N802
            return SimpleNamespace(get=body)

    class InverseKinematicsTool:
        def __init__(self) -> None:
            self.tasks: list[str] = []

        def __getattr__(self, name: str) -> Any:
            def setter(value: Any) -> None:
                shown = Path(value).name if isinstance(value, str) else value
                if not isinstance(value, (str, int, float)):
                    shown = type(value).__name__
                if name == "setResultsDir":
                    shown = "<tmp>"  # a fresh temporary directory each call
                log.append(("ik", name, shown))

            return setter

        def getIKTaskSet(self) -> Any:  # noqa: N802
            return SimpleNamespace(cloneAndAppend=lambda t: self.tasks.append(t.name))

        def run(self) -> None:
            log.append(("ik_run", tuple(self.tasks)))

    class IKMarkerTask:
        def setName(self, name: str) -> None:  # noqa: N802
            self.name = name

        def setWeight(self, weight: float) -> None:  # noqa: N802
            log.append(("weight", self.name, weight))

        def setApply(self, apply: bool) -> None:  # noqa: N802
            log.append(("apply", self.name, apply))

    class TimeSeriesTable:
        rows = 3

        def __init__(self, path: str) -> None:
            log.append(("table", Path(path).name))

        def getTableMetaDataAsString(self, _key: str) -> str:  # noqa: N802
            return "yes" if in_degrees else "no"

        def getColumnLabels(self) -> list[str]:  # noqa: N802
            return ["time", *reversed(_NAMES)]

        def getNumRows(self) -> int:  # noqa: N802
            return self.rows

        def getRowAtIndex(self, r: int) -> list[float]:  # noqa: N802
            return [r * 0.1] + [10.0 * r + c for c in range(len(_NAMES))]

    module = ModuleType("opensim")
    for item in (
        Coordinate,
        Model,
        InverseKinematicsTool,
        IKMarkerTask,
        TimeSeriesTable,
    ):
        setattr(module, item.__name__, item)
    return module


def _capture() -> TourCapture:
    frames = 7
    points = np.arange(frames * len(_LABELS) * 3, dtype=float).reshape(frames, -1, 3)
    return TourCapture(
        np.arange(frames) / 360.0,
        _LABELS,
        points / 100.0,
        np.ones(points.shape[:2], bool),
    )


def _run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, in_degrees: bool
) -> tuple[list[Any], dict[str, Any], Any]:
    log: list[Any] = []
    driver = _load()
    monkeypatch.setitem(sys.modules, "opensim", _fake_opensim(log, in_degrees))

    def fake_variant(osim: Path, offsets: Any, unlock: Any) -> Any:
        log.append(("variant", osim.name, sorted(offsets), tuple(unlock)))
        return {"offsets": dict(offsets)}

    def fake_write_model(tree: Any, path: Path) -> Path:
        path.write_text(json.dumps(sorted(tree["offsets"])))
        log.append(("write_model", path.name))
        return path

    def fake_write_trc(cap: TourCapture, path: Path, *, rate_hz: float) -> Path:
        log.append(("write_trc", path.name, cap.frames, rate_hz))
        return path

    def fake_calibrate(
        capture: TourCapture, bodies: Any, pose_fn: Any, ik_fn: Any, **kw: Any
    ) -> Any:
        poses = pose_fn(np.array([0.1, 0.2, 0.3, 0.4]))
        q = ik_fn({"RKNE": ("tibia_r", (0.0, 0.1, 0.0))}, capture)
        log.append(
            ("calibrate", capture.frames, sorted(bodies.items())[:2], kw["iterations"])
        )
        log.append(("initial_q", np.round(kw["initial_q"], 12).tolist()))
        log.append(
            (
                "poses",
                {k: (v[0].tolist(), v[1].tolist()) for k, v in sorted(poses.items())},
            )
        )
        return SimpleNamespace(
            q=q,
            offsets={"RKNE": ("tibia_r", (0.0, 0.1, 0.0))},
            rms_per_iteration_m=(0.03, 0.02),
            best_iteration=1,
            per_marker_rms_m={"RKNE": 0.02},
        )

    for name, fake in (
        ("tracking_variant", fake_variant),
        ("write_model", fake_write_model),
        ("write_trc", fake_write_trc),
        ("calibrate_marker_offsets", fake_calibrate),
        ("read_trc", lambda _path: _capture()),
        ("locked_coordinates", lambda tree: ("knee_angle_r",)),
    ):
        monkeypatch.setattr(driver, name, fake)
    osim, trc, out = tmp_path / "m.osim", tmp_path / "c.trc", tmp_path / "out"
    osim.write_text("osim")
    trc.write_text("trc")
    argv = ["os3", "--osim", str(osim), "--trc", str(trc), "--output", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--stride", "3", "--iterations", "2"])
    assert driver.main() == 0
    receipt = json.loads((out / "receipt.json").read_text())
    with np.load(out / "calibration.npz") as npz:
        arrays = {k: npz[k].tolist() for k in npz.files}
    return log, receipt, arrays


@pytest.mark.parametrize("in_degrees", [False, True])
def test_main_drives_opensim_and_writes_the_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_degrees: bool
) -> None:
    """Every OpenSim call, calibration input and output field is unchanged."""
    log, receipt, arrays = _run(tmp_path, monkeypatch, in_degrees=in_degrees)
    golden = json.loads(_GOLDEN.read_text(encoding="utf-8"))[str(in_degrees)]
    observed = json.loads(
        json.dumps({"log": log, "receipt": receipt, "arrays": arrays})
    )
    # Output digests depend on the zlib build behind ``savez_compressed``; pin the keys.
    assert set(observed["receipt"].pop("outputs")) == set(
        golden["receipt"].pop("outputs")
    )
    assert observed == golden
