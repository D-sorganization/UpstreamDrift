"""Operator-supplied wrist aliases stay out of the public tree (#16852).

The sidecar reports its own sensor names and the operator declares the map from
those names to this tree's wrist labels. The map lives in the operator's file,
named by the environment, so no transport alias is written here.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.motion_capture.rig.wrist_imu.settings import (
    ALIASES_ENV_VAR,
    LOCAL_DIAGNOSTICS_ENV_VAR,
    WristImuSettingsError,
    load_wrist_imu_settings,
    local_diagnostics_path,
    operator_aliases_path,
)
from tests.motion_capture.rig.wrist_imu.test_settings_16853 import _raw, _write

pytestmark = pytest.mark.unit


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
