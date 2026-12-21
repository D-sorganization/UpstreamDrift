"""The --wrist-imu settings file is the only source of its numbers (#16853)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.motion_capture.rig.wrist_imu.settings import (
    LOCAL_DIAGNOSTICS_ENV_VAR,
    WRIST_IMU_SETTINGS_PATH,
    WristImuSettingsError,
    load_wrist_imu_settings,
    local_diagnostics_path,
)

pytestmark = pytest.mark.unit


def _raw() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(WRIST_IMU_SETTINGS_PATH.read_text("utf-8"))
    return raw


def _write(tmp_path: Path, raw: object) -> Path:
    path = tmp_path / "wrist_imu.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_defaults_match_the_wrist_imu_sidecar_api_v1_contract() -> None:
    s = load_wrist_imu_settings()
    assert (s.host, s.port) == ("127.0.0.1", 8765)
    assert s.sidecar_module == "wrist_imu_sidecar.app"
    assert s.base_url == "http://127.0.0.1:8765"
    assert s.events_url == "ws://127.0.0.1:8765/v1/events"
    assert len(s.expected_wrists) == len(set(s.expected_wrists)) > 0
    assert s.aliases_by_label == {}


@pytest.mark.parametrize(
    ("path", "value", "error"),
    [
        (("port",), True, TypeError),
        (("port",), 0, ValueError),
        (("port",), 70000, ValueError),
        (("host",), "0.0.0.0", ValueError),
        (("startup_timeout_s",), float("nan"), ValueError),
        (("startup_timeout_s",), "5", TypeError),
        (("token_bytes",), 8, ValueError),
        (("expected_wrists",), [], ValueError),
        (("expected_wrists",), ["wrist_lead", "wrist_lead"], ValueError),
        (("tap", "window_s"), float("inf"), ValueError),
        (("tap", "max_pair_gap_s"), -0.1, ValueError),
        (("tap", "timing_uncertainty_s"), False, TypeError),
        (("summary_max_lines",), 1.5, TypeError),
        (("wrist_aliases",), [], TypeError),
        (("wrist_aliases",), {"wrist_lead": 3}, TypeError),
        (("wrist_aliases",), {"ankle_sensor": "pod_one"}, ValueError),
        (
            ("wrist_aliases",),
            {"wrist_lead": "pod_one", "wrist_trail": "pod_one"},
            ValueError,
        ),
    ],
)
def test_bad_settings_are_rejected(
    tmp_path: Path, path: tuple[str, ...], value: object, error: type[Exception]
) -> None:
    raw = _raw()
    node = raw
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(error, match=path[-1]):
        load_wrist_imu_settings(_write(tmp_path, raw))


@pytest.mark.parametrize("key", ["port", "tap", "expected_wrists", "sidecar_module"])
def test_missing_setting_names_the_file_and_field(tmp_path: Path, key: str) -> None:
    raw = _raw()
    del raw[key]
    with pytest.raises(ValueError, match=f"wrist_imu.json.*{key}"):
        load_wrist_imu_settings(_write(tmp_path, raw))


def test_non_object_settings_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="wrist_imu.json"):
        load_wrist_imu_settings(_write(tmp_path, []))


def test_an_empty_wrist_label_is_rejected(tmp_path: Path) -> None:
    """A blank label names no wrist, so it must not pass the distinct check."""
    raw = _raw()
    raw["expected_wrists"] = ["wrist_lead", ""]
    with pytest.raises(ValueError, match="expected_wrists"):
        load_wrist_imu_settings(_write(tmp_path, raw))


def test_an_invalid_operator_alias_file_is_a_typed_error(tmp_path: Path) -> None:
    """A JSON error in the operator file is a contract failure, not a bare decode."""
    aliases = tmp_path / "aliases.json"
    aliases.write_text("{not json", encoding="utf-8")
    with pytest.raises(WristImuSettingsError, match="aliases.json.*not valid JSON"):
        load_wrist_imu_settings(_write(tmp_path, _raw()), aliases_path=aliases)


def test_the_local_diagnostics_path_is_opt_in_from_the_environment(
    tmp_path: Path,
) -> None:
    target = tmp_path / "local.log"
    assert local_diagnostics_path({LOCAL_DIAGNOSTICS_ENV_VAR: str(target)}) == target
    assert local_diagnostics_path({LOCAL_DIAGNOSTICS_ENV_VAR: "   "}) is None
    assert local_diagnostics_path({}) is None
