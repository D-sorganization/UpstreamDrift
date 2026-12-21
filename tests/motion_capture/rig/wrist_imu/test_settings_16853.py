"""The --wrist-imu settings file is the only source of its numbers (#16853)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.motion_capture.rig.wrist_imu.settings import (
    ALIASES_ENV_VAR,
    WRIST_IMU_SETTINGS_PATH,
    load_wrist_imu_settings,
    operator_aliases_path,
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


def test_operator_alias_file_supplies_the_map_outside_the_public_tree(
    tmp_path: Path,
) -> None:
    """The app's names live in the operator's own file, never in this tree."""
    aliases = tmp_path / "aliases.json"
    aliases.write_text(
        json.dumps({"wrist_lead": "pod_one", "wrist_trail": "pod_two"}),
        encoding="utf-8",
    )
    settings = load_wrist_imu_settings(_write(tmp_path, _raw()), aliases_path=aliases)
    assert settings.aliases_by_label == {
        "wrist_lead": "pod_one",
        "wrist_trail": "pod_two",
    }


def test_operator_alias_file_may_not_contradict_the_settings_file(
    tmp_path: Path,
) -> None:
    raw = _raw()
    raw["wrist_aliases"] = {"wrist_lead": "pod_one"}
    aliases = tmp_path / "aliases.json"
    aliases.write_text(json.dumps({"wrist_lead": "pod_two"}), encoding="utf-8")
    with pytest.raises(ValueError, match="contradicts"):
        load_wrist_imu_settings(_write(tmp_path, raw), aliases_path=aliases)


def test_a_missing_operator_alias_file_names_itself(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="aliases.json"):
        load_wrist_imu_settings(
            _write(tmp_path, _raw()), aliases_path=tmp_path / "aliases.json"
        )


def test_the_operator_alias_path_comes_from_the_environment(tmp_path: Path) -> None:
    target = tmp_path / "aliases.json"
    assert operator_aliases_path({ALIASES_ENV_VAR: str(target)}) == target
    assert operator_aliases_path({ALIASES_ENV_VAR: "   "}) is None
    assert operator_aliases_path({}) is None
