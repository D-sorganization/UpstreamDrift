"""Operator-supplied wrist aliases stay out of the public tree (#16852).

The sidecar reports its own sensor names and the operator declares the map from
those names to this tree's wrist roles. The map lives in the operator's file,
named by the environment, so no transport alias is written here. A reader
error is a field code: the local basename and the chained decoder detail stay
in the explicitly local diagnostics, never in the message. The refusal does not
depend on that sink: an unusable diagnostics file still yields the same typed
field code, and the exception object carries no raw detail attribute at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.motion_capture.rig.wrist_imu import settings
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
    with pytest.raises(WristImuSettingsError, match="conflicting_entry"):
        load_wrist_imu_settings(_write(tmp_path, raw), aliases_path=aliases)


def test_a_missing_operator_alias_file_is_a_field_code_not_a_local_name(
    tmp_path: Path,
) -> None:
    aliases = tmp_path / "operator-private-name.json"
    with pytest.raises(WristImuSettingsError) as raised:
        load_wrist_imu_settings(_write(tmp_path, _raw()), aliases_path=aliases)
    message = str(raised.value)
    assert "wrist_alias_file: unreadable" in message
    assert aliases.name not in message
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__ is True


def test_an_invalid_operator_alias_file_is_a_field_code(tmp_path: Path) -> None:
    """A JSON error is a contract failure, not a bare decode with local detail."""
    aliases = tmp_path / "operator-private-name.json"
    aliases.write_text("{not json", encoding="utf-8")
    with pytest.raises(WristImuSettingsError) as raised:
        load_wrist_imu_settings(_write(tmp_path, _raw()), aliases_path=aliases)
    message = str(raised.value)
    assert "wrist_alias_file: invalid_json" in message
    assert aliases.name not in message
    assert raised.value.__cause__ is None


def test_an_unexpected_alias_entry_is_a_field_code(tmp_path: Path) -> None:
    aliases = tmp_path / "aliases.json"
    aliases.write_text(json.dumps({"ankle_sensor": "pod_one"}), encoding="utf-8")
    with pytest.raises(WristImuSettingsError) as raised:
        load_wrist_imu_settings(_write(tmp_path, _raw()), aliases_path=aliases)
    message = str(raised.value)
    assert "wrist_alias_file: invalid_mapping" in message
    assert "ankle_sensor" not in message


def _alias_file_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, diagnostics: bool
) -> WristImuSettingsError:
    if diagnostics:
        monkeypatch.setenv(LOCAL_DIAGNOSTICS_ENV_VAR, str(tmp_path / "local.log"))
    else:
        monkeypatch.delenv(LOCAL_DIAGNOSTICS_ENV_VAR, raising=False)
    aliases = tmp_path / "operator-private-name.json"
    aliases.write_text("{not json", encoding="utf-8")
    with pytest.raises(WristImuSettingsError) as raised:
        load_wrist_imu_settings(_write(tmp_path, _raw()), aliases_path=aliases)
    return raised.value


def test_the_operator_message_is_identical_in_both_diagnostic_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turning on local diagnostics must not change one byte of the message."""
    off = _alias_file_error(tmp_path, monkeypatch, diagnostics=False)
    assert not (tmp_path / "local.log").exists()
    on = _alias_file_error(tmp_path, monkeypatch, diagnostics=True)
    assert str(off) == str(on) == "wrist_alias_file: invalid_json"
    assert repr(off) == repr(on)
    assert off.export_fields() == on.export_fields()
    assert off.__cause__ is None and on.__cause__ is None
    assert off.__suppress_context__ is True and on.__suppress_context__ is True
    assert "JSONDecodeError" not in str(off) and "JSONDecodeError" not in str(on)


def test_local_diagnostics_is_the_only_place_the_detail_and_cause_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The opted-in sink keeps what the message must never grow."""
    _alias_file_error(tmp_path, monkeypatch, diagnostics=True)
    text = (tmp_path / "local.log").read_text(encoding="utf-8")
    assert "JSONDecodeError" in text
    assert "wrist_alias_file: invalid_json" in text


def test_the_local_sink_keeps_the_path_the_message_never_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The unreadable file's own name is local diagnostic text, not a message."""
    monkeypatch.setenv(LOCAL_DIAGNOSTICS_ENV_VAR, str(tmp_path / "local.log"))
    aliases = tmp_path / "operator-private-name.json"
    with pytest.raises(WristImuSettingsError) as raised:
        load_wrist_imu_settings(_write(tmp_path, _raw()), aliases_path=aliases)
    assert str(raised.value) == "wrist_alias_file: unreadable"
    assert aliases.name not in str(raised.value)
    assert aliases.name in (tmp_path / "local.log").read_text(encoding="utf-8")


def test_export_fields_never_carry_the_detail(tmp_path: Path) -> None:
    aliases = tmp_path / "aliases.json"
    aliases.write_text("{not json", encoding="utf-8")
    with pytest.raises(WristImuSettingsError) as raised:
        load_wrist_imu_settings(_write(tmp_path, _raw()), aliases_path=aliases)
    assert raised.value.export_fields() == {
        "field": "wrist_alias_file",
        "code": "invalid_json",
        "detail_location": "local_diagnostics_only",
    }


def test_the_exception_carries_no_public_raw_detail(tmp_path: Path) -> None:
    """Raw settings text on a public attribute is a quiet configuration export.

    Anything that logs or serialises an exception reaches its instance
    attributes, so the refusal carries field codes only; the detail lives in the
    local sink and nowhere else.
    """
    aliases = tmp_path / "operator-private-name.json"
    aliases.write_text("{not json", encoding="utf-8")
    with pytest.raises(WristImuSettingsError) as raised:
        load_wrist_imu_settings(_write(tmp_path, _raw()), aliases_path=aliases)
    error = raised.value
    assert not hasattr(error, "detail")
    public = {name: value for name, value in vars(error).items() if "_" not in name}
    assert public == {"field": "wrist_alias_file", "code": "invalid_json"}
    assert json.dumps(public) == json.dumps(
        {"field": "wrist_alias_file", "code": "invalid_json"}
    )
    assert "JSONDecodeError" not in repr(error)
    assert "char" not in repr(error)


def test_an_unusable_local_sink_still_yields_the_field_code_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken sink may not replace the stable typed refusal.

    The sink is optional evidence: if reaching it fails for any reason, the
    caller still gets ``wrist_alias_file: <code>`` and nothing else.
    """
    monkeypatch.setenv(LOCAL_DIAGNOSTICS_ENV_VAR, str(tmp_path / "local.log"))

    def unusable() -> Path:
        raise ValueError("embedded null byte")

    monkeypatch.setattr(settings, "local_diagnostics_path", unusable)
    aliases = tmp_path / "operator-private-name.json"
    aliases.write_text("{not json", encoding="utf-8")
    with pytest.raises(WristImuSettingsError) as raised:
        load_wrist_imu_settings(_write(tmp_path, _raw()), aliases_path=aliases)
    assert str(raised.value) == "wrist_alias_file: invalid_json"
    assert raised.value.export_fields()["detail_location"] == ("local_diagnostics_only")
    assert not (tmp_path / "local.log").exists()


def test_an_empty_wrist_label_is_rejected(tmp_path: Path) -> None:
    """A blank label names no wrist, so it must not pass the distinct check."""
    raw = _raw()
    raw["expected_wrists"] = ["wrist_lead", ""]
    with pytest.raises(ValueError, match="expected_wrists"):
        load_wrist_imu_settings(_write(tmp_path, raw))


def test_the_operator_alias_path_comes_from_the_environment(tmp_path: Path) -> None:
    target = tmp_path / "aliases.json"
    assert operator_aliases_path({ALIASES_ENV_VAR: str(target)}) == target
    assert operator_aliases_path({ALIASES_ENV_VAR: "   "}) is None
    assert operator_aliases_path({}) is None


def test_the_local_diagnostics_path_is_opt_in_from_the_environment(
    tmp_path: Path,
) -> None:
    target = tmp_path / "local.log"
    assert local_diagnostics_path({LOCAL_DIAGNOSTICS_ENV_VAR: str(target)}) == target
    assert local_diagnostics_path({LOCAL_DIAGNOSTICS_ENV_VAR: "   "}) is None
    assert local_diagnostics_path({}) is None
