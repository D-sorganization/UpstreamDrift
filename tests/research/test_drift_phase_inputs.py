"""Pinned drift-render inputs generated from synthetic closed-loop motion (#18157)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.research.drift_phase_inputs import INTERFACES, SCHEMA, load_phases
from scripts.research.proximal_distal_energy import two_arm_closed_loop as arm
from scripts.research.proximal_distal_energy.forward_two_arm import (
    ForwardTwoArmConfig,
    constant_control,
    rollout_forward_two_arm,
)
from scripts.research.signed_phase_work import export_phase

pytestmark = [pytest.mark.unit, pytest.mark.scientific]


@pytest.fixture(scope="module")
def motion_bytes() -> bytes:
    params = arm.TwoArmParams.publication_default()
    q = params.consistent_configuration(np.array([0.0, -0.50]), 0.16)
    trace = rollout_forward_two_arm(
        q,
        np.zeros(7),
        constant_control(arm.TwoArmControl(18, 6, -2.5, 16, 5, 1.5)),
        params,
        ForwardTwoArmConfig(duration_s=0.01, step_s=0.0002),
    )
    phases = [
        export_phase(
            trace.time[s], trace.q[s], trace.qdot[s], trace.controls[s], params
        )
        for s in (slice(0, 26), slice(25, None))
    ]
    return json.dumps(
        {
            "schema": "drift-phases-v1",
            "source": "synthetic",
            "impact_s": 0.03,
            "phases": phases,
        },
        allow_nan=False,
    ).encode()


@pytest.fixture
def doc(motion_bytes: bytes) -> dict[str, Any]:
    return json.loads(motion_bytes)


def _pin(tmp_path: Path, raw: bytes) -> tuple[Path, str]:
    path = tmp_path / "phases.json"
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def _load(tmp_path: Path, doc: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    return load_phases(*_pin(tmp_path, json.dumps(doc).encode()))


def test_one_read_of_pinned_solver_export(
    tmp_path: Path, motion_bytes: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert SCHEMA == "drift-phases-v1"
    assert INTERFACES == (
        "right_shoulder",
        "right_elbow",
        "left_shoulder",
        "left_elbow",
        "hands_club",
    )
    path, digest = _pin(tmp_path, motion_bytes)
    original = Path.read_bytes
    reads = []

    def read_once(file: Path) -> bytes:
        reads.append(file)
        return original(file)

    monkeypatch.setattr(Path, "read_bytes", read_once)
    phases = load_phases(path, digest)
    assert reads == [path]
    assert phases == tuple(json.loads(motion_bytes)["phases"])
    assert phases[0]["interfaces"]["hands_club"]["phase_end_drift_control_pct"][0] < 0


def test_pin_is_exact_lowercase_digest_of_raw_bytes(
    tmp_path: Path, motion_bytes: bytes
) -> None:
    path, digest = _pin(tmp_path, motion_bytes)
    for bad in (digest.upper(), digest[:16], digest + " ", ""):
        with pytest.raises(ValueError):
            load_phases(path, bad)
    path.write_bytes(motion_bytes + b"\n")
    with pytest.raises(ValueError):
        load_phases(path, digest)


def test_reject_non_utf8_and_duplicate_nested_keys(
    tmp_path: Path, motion_bytes: bytes
) -> None:
    for forbidden in (
        motion_bytes.decode().encode("utf-16"),
        motion_bytes.replace(b'"model":', b'"model": "spoofed", "model":', 1),
    ):
        with pytest.raises(ValueError):
            load_phases(*_pin(tmp_path, forbidden))


@pytest.mark.parametrize(
    "key,value",
    [
        ("schema", "drift-phases-v2"),
        ("source", "measured"),
        ("impact_s", True),
        ("impact_s", 0.031),
        ("impact_s", float("inf")),
        ("phases", []),
        ("extra", "unpublished"),
    ],
)
def test_reject_wrong_envelope(
    tmp_path: Path, doc: dict[str, Any], key: str, value: Any
) -> None:
    doc[key] = value
    with pytest.raises(ValueError):
        _load(tmp_path, doc)


@pytest.mark.parametrize(
    "key,value",
    [
        ("model", "unverified"),
        ("grip_loop", "separate"),
        ("split", "trajectory"),
        ("direction", "outgoing"),
        ("shaft_spring", "elastic"),
        ("min_net_to_gross", 0.1),
        ("max_segment_error_j", -1),
        ("max_power_error_w", float("nan")),
        ("max_drift_force_error_n", False),
        ("unpublished", "metadata"),
        ("time_s", [0.005]),
    ],
)
def test_reject_wrong_phase(
    tmp_path: Path, doc: dict[str, Any], key: str, value: Any
) -> None:
    doc["phases"][1][key] = value
    with pytest.raises(ValueError):
        _load(tmp_path, doc)


@pytest.mark.parametrize("index", [0, 1])
def test_reject_gap_or_duplicate_time(
    tmp_path: Path, doc: dict[str, Any], index: int
) -> None:
    phase = doc["phases"][1]
    if index == 0:
        phase["time_s"] = [t + 0.001 for t in phase["time_s"]]
        doc["impact_s"] += 0.001
    else:
        phase["time_s"][index] = phase["time_s"][0]
    with pytest.raises(ValueError):
        _load(tmp_path, doc)


@pytest.mark.parametrize("rename", [True, False])
def test_exact_combined_grip_and_nested_keys(
    tmp_path: Path, doc: dict[str, Any], rename: bool
) -> None:
    rows = doc["phases"][0]["interfaces"]
    if rename:
        rows["right_hand"] = rows.pop("hands_club")
    else:
        rows["hands_club"]["control"]["notes"] = "unpublished"
    with pytest.raises(ValueError):
        _load(tmp_path, doc)


@pytest.mark.parametrize(
    "key,value",
    [
        ("work_j", True),
        ("work_j", 0.5),
        ("couple_power_w", float("inf")),
        ("force_power_w", "0"),
        ("force_power_w", [0.0]),
    ],
)
def test_check_all_samples(
    tmp_path: Path, doc: dict[str, Any], key: str, value: Any
) -> None:
    row = doc["phases"][1]["interfaces"]["left_elbow"]
    row["control"][key][10] = value
    with pytest.raises(ValueError):
        _load(tmp_path, doc)


def test_force_and_couple_must_close_separately(
    tmp_path: Path, doc: dict[str, Any]
) -> None:
    row = doc["phases"][1]["interfaces"]["hands_club"]["total"]
    row["force_power_w"][3] += 1
    row["couple_power_w"][3] -= 1
    with pytest.raises(ValueError):
        _load(tmp_path, doc)


@pytest.mark.parametrize("control,shares", [(-2.0, [300.0, -200.0]), (-2.1, None)])
def test_signed_threshold_and_discontinuous_boundary(
    tmp_path: Path, doc: dict[str, Any], control: float, shares: list[float] | None
) -> None:
    phase = doc["phases"][0]
    phase["time_s"] = [-0.995, 0.005]
    for row in phase["interfaces"].values():
        for part, power in (
            ("drift", 3.0),
            ("control", control),
            ("total", 3 + control),
        ):
            row[part] = {
                "force_power_w": [power, power],
                "couple_power_w": [0.0, 0.0],
                "work_j": [0.0, power],
            }
        row["phase_end_drift_control_pct"] = shares
    assert _load(tmp_path, doc)[0] == phase
    row["phase_end_drift_control_pct"] = [300, -200] if shares is None else None
    with pytest.raises(ValueError):
        _load(tmp_path, doc)


def _set_constant_power(row: dict[str, Any], size: int, drift: float) -> None:
    """Fill an interface with opposite constant drift and control force powers."""
    clock = np.arange(size, dtype=float)
    for part, power in (("drift", drift), ("control", -drift), ("total", 0.0)):
        row[part] = {
            "force_power_w": [power] * size,
            "couple_power_w": [0.0] * size,
            "work_j": (power * clock).tolist(),
        }
    row["phase_end_drift_control_pct"] = None


def _forge_work(row: dict[str, Any], parts: tuple[str, ...], error: float) -> None:
    for part in parts:
        row[part]["work_j"][-1] += error


@pytest.mark.parametrize("error", [5e-11, 1e-300])
@pytest.mark.parametrize("parts", [("drift", "total"), ("control", "total")])
def test_zero_power_interface_requires_zero_work(
    tmp_path: Path, doc: dict[str, Any], parts: tuple[str, ...], error: float
) -> None:
    phase = doc["phases"][0]
    row = phase["interfaces"]["left_elbow"]
    _set_constant_power(row, len(phase["time_s"]), 0.0)
    assert _load(tmp_path, doc)[0] == phase
    _forge_work(row, parts, error)
    with pytest.raises(ValueError, match="cumulative work"):
        _load(tmp_path, doc)


@pytest.mark.parametrize("power", [1e-12, 1.0, 1e12])
def test_work_residual_scales_with_gross_power_despite_cancellation(
    tmp_path: Path, doc: dict[str, Any], power: float
) -> None:
    phase = doc["phases"][0]
    phase["time_s"] = [-1.995, -0.995, 0.005]
    for row in phase["interfaces"].values():
        _set_constant_power(row, 3, power)
    gross = 4 * power
    _forge_work(row, ("total",), 1e-10 * gross)
    assert _load(tmp_path, doc)[0] == phase
    _forge_work(row, ("total",), 1e-8 * gross)
    with pytest.raises(ValueError, match="cumulative work"):
        _load(tmp_path, doc)


@pytest.mark.parametrize("key", ["force_power_w", "couple_power_w"])
def test_reject_tiny_power_without_components(
    tmp_path: Path, doc: dict[str, Any], key: str
) -> None:
    phase = doc["phases"][0]
    row = phase["interfaces"]["left_elbow"]
    _set_constant_power(row, len(phase["time_s"]), 0.0)
    row["total"][key][0] = 5e-11
    with pytest.raises(ValueError):
        _load(tmp_path, doc)


def test_drift_couple_must_be_exactly_zero(tmp_path: Path, doc: dict[str, Any]) -> None:
    row = doc["phases"][0]["interfaces"]["left_elbow"]
    row["drift"]["couple_power_w"][3] = 5e-11
    with pytest.raises(ValueError, match="drift couple"):
        _load(tmp_path, doc)


@pytest.mark.parametrize("target", ["boundary", "cutoff"])
@pytest.mark.parametrize("scale", [0.03, 1000.03])
def test_clock_residual_scales_with_time_magnitude(
    tmp_path: Path, doc: dict[str, Any], target: str, scale: float
) -> None:
    offset = scale - doc["impact_s"]
    for phase in doc["phases"]:
        size = len(phase["time_s"])
        phase["time_s"] = [t + offset for t in phase["time_s"]]
        for row in phase["interfaces"].values():
            _set_constant_power(row, size, 0.0)
    doc["impact_s"] += offset

    def shift(error: float) -> None:
        if target == "boundary":
            doc["phases"][0]["time_s"][-1] += error
        else:
            doc["impact_s"] += error

    shift(2e-13 * scale)
    _load(tmp_path, doc)
    shift(2e-11 * scale)
    with pytest.raises(ValueError, match="phase"):
        _load(tmp_path, doc)
