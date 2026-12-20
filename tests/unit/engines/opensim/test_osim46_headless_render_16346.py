"""Failing-first tests for the #16346 AC-06 headless render contract.

The OpenSim 4.6 render path may only draw into a virtual X server started by
the xvfb launcher, and a captured frame that is one flat colour is a silent
render failure, not evidence. Both checks raise explicitly, so they hold under
``python -O``.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.engines.physics_engines.opensim.python.osim46_headless_render import (
    HEADLESS_RENDER_CONFIG_PATH,
    HeadlessDisplayReceipt,
    HeadlessFrameReceipt,
    HeadlessRenderSettings,
    OpenSimHeadlessRenderError,
    load_headless_render_settings,
    parse_x_display,
    require_osim46_headless_display,
    verify_headless_frame,
)
from src.engines.physics_engines.opensim.python.osim46_plugin_contract import (
    OpenSim46ContractError,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

SETTINGS = load_headless_render_settings()
FLAG = {SETTINGS.launcher_flag_env: SETTINGS.launcher_flag_value}
REAL = SETTINGS.real_display_numbers[0]
VIRTUAL = max(SETTINGS.real_display_numbers) + 99


def _env(display: str) -> dict[str, str]:
    return {**FLAG, "DISPLAY": display}


def _frame(foreground_px: int) -> np.ndarray:
    """A minimum-size dark frame with ``foreground_px`` bright pixels."""
    frame = np.zeros(
        (SETTINGS.min_frame_height_px, SETTINGS.min_frame_width_px, 3), dtype=np.uint8
    )
    frame.reshape(-1, 3)[1 : 1 + foreground_px] = np.iinfo(np.uint8).max
    return frame


def _min_foreground_px() -> int:
    area = SETTINGS.min_frame_height_px * SETTINGS.min_frame_width_px
    return int(np.ceil(SETTINGS.min_foreground_fraction * area))


def _raw() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(HEADLESS_RENDER_CONFIG_PATH.read_text("utf-8"))
    return raw


def _write(tmp_path: Path, **changes: object) -> Path:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({**_raw(), **changes}), encoding="utf-8")
    return path


# --------------------------------------------------------------------- settings


def test_settings_load_from_the_config_file() -> None:
    assert isinstance(SETTINGS, HeadlessRenderSettings)
    assert SETTINGS.bounds_status == "provisional"
    assert _raw()["issue_ref"] == "#16346"
    assert REAL == 0


def test_settings_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        SETTINGS.min_foreground_fraction = 0.5  # type: ignore[misc]


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": "osim46-headless-render/0"},
        {"bounds_status": "measured"},
        {"launcher_flag_env": ""},
        {"launcher_flag_value": 1},
        {"real_display_numbers": []},
        {"real_display_numbers": [True]},
        {"real_display_numbers": [-1]},
        {"real_display_numbers": [0.0]},
        {"min_frame_width_px": 0},
        {"min_frame_height_px": True},
        {"background_tolerance_levels": -1},
        {"background_tolerance_levels": 255},
        {"min_foreground_fraction": 0.0},
        {"min_foreground_fraction": 1.5},
        {"min_foreground_fraction": float("nan")},
        {"min_foreground_fraction": True},
    ],
)
def test_settings_reject_unusable_values(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    with pytest.raises(OpenSimHeadlessRenderError):
        load_headless_render_settings(_write(tmp_path, **changes))


def test_settings_wrap_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(OpenSimHeadlessRenderError, match="settings"):
        load_headless_render_settings(path)


def test_settings_reject_a_non_object_document(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(OpenSimHeadlessRenderError, match="JSON object"):
        load_headless_render_settings(path)


def test_settings_wrap_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(OpenSimHeadlessRenderError, match="settings"):
        load_headless_render_settings(tmp_path / "absent.json")


def test_settings_reject_a_missing_key(tmp_path: Path) -> None:
    raw = _raw()
    del raw["min_foreground_fraction"]
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(OpenSimHeadlessRenderError, match="min_foreground_fraction"):
        load_headless_render_settings(path)


# ---------------------------------------------------------------------- display


@pytest.mark.parametrize(
    ("display", "host", "number", "screen"),
    [(":99", "", 99, 0), (":7.2", "", 7, 2), ("localhost:10.0", "localhost", 10, 0)],
)
def test_parse_x_display(display: str, host: str, number: int, screen: int) -> None:
    parsed = parse_x_display(display)
    assert (parsed.host, parsed.number, parsed.screen) == (host, number, screen)


@pytest.mark.parametrize(
    "display", ["", "99", ":", ":x", ":1.", ":1.2.3", ": 1", ":99\n", ":99\n\n"]
)
def test_parse_x_display_rejects_malformed_values(display: str) -> None:
    with pytest.raises(OpenSimHeadlessRenderError, match="DISPLAY"):
        parse_x_display(display)


def test_virtual_display_is_admitted() -> None:
    receipt = require_osim46_headless_display(_env(f":{VIRTUAL}.0"), SETTINGS)
    assert receipt.display == f":{VIRTUAL}.0"
    assert receipt.number == VIRTUAL


def test_missing_launcher_flag_is_refused() -> None:
    with pytest.raises(OpenSimHeadlessRenderError, match="xvfb launcher"):
        require_osim46_headless_display({"DISPLAY": f":{VIRTUAL}"}, SETTINGS)


def test_wrong_launcher_flag_value_is_refused() -> None:
    env = {SETTINGS.launcher_flag_env: "yes", "DISPLAY": f":{VIRTUAL}"}
    with pytest.raises(OpenSimHeadlessRenderError, match="xvfb launcher"):
        require_osim46_headless_display(env, SETTINGS)


@pytest.mark.parametrize(
    "display", ["", f":{REAL}", f":{REAL}.0", f":{REAL}.1", f"localhost:{VIRTUAL}"]
)
def test_real_or_forwarded_display_is_refused(display: str) -> None:
    with pytest.raises(OpenSimHeadlessRenderError, match="real display"):
        require_osim46_headless_display(_env(display), SETTINGS)


def test_display_errors_are_runtime_and_contract_errors() -> None:
    with pytest.raises(OpenSimHeadlessRenderError) as excinfo:
        require_osim46_headless_display(_env(f":{REAL}"), SETTINGS)
    assert isinstance(excinfo.value, RuntimeError)
    assert isinstance(excinfo.value, OpenSim46ContractError)


def test_display_defaults_read_the_process_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(SETTINGS.launcher_flag_env, SETTINGS.launcher_flag_value)
    monkeypatch.setenv("DISPLAY", f":{VIRTUAL}")
    assert require_osim46_headless_display().number == VIRTUAL


# ------------------------------------------------------------------------ frame


def test_frame_with_enough_foreground_is_accepted() -> None:
    receipt = verify_headless_frame(_frame(_min_foreground_px()), SETTINGS)
    assert receipt.foreground_fraction >= SETTINGS.min_foreground_fraction
    assert receipt.background_rgb == (0, 0, 0)
    assert receipt.shape == (SETTINGS.min_frame_height_px, SETTINGS.min_frame_width_px)
    assert receipt.bounds_status == "provisional"


@pytest.mark.parametrize("foreground_px", [0, max(_min_foreground_px() - 1, 0)])
def test_blank_or_nearly_blank_frame_is_refused(foreground_px: int) -> None:
    with pytest.raises(OpenSimHeadlessRenderError, match="blank"):
        verify_headless_frame(_frame(foreground_px), SETTINGS)


def test_noise_within_the_background_tolerance_is_still_blank() -> None:
    frame = _frame(0)
    frame[1::2, ::2] = SETTINGS.background_tolerance_levels
    with pytest.raises(OpenSimHeadlessRenderError, match="blank"):
        verify_headless_frame(frame, SETTINGS)


def test_frame_background_is_taken_from_the_corners() -> None:
    frame = _frame(0)
    frame[:] = np.iinfo(np.uint8).max
    frame[1:-1, 1:-1] = 0
    receipt = verify_headless_frame(frame, SETTINGS)
    assert receipt.background_rgb == (255, 255, 255)
    assert receipt.foreground_fraction > SETTINGS.min_foreground_fraction


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((SETTINGS.min_frame_height_px, SETTINGS.min_frame_width_px, 3), bool),
        np.zeros((SETTINGS.min_frame_height_px, SETTINGS.min_frame_width_px, 3)),
        np.zeros((SETTINGS.min_frame_height_px, SETTINGS.min_frame_width_px), np.uint8),
        np.zeros(
            (SETTINGS.min_frame_height_px, SETTINGS.min_frame_width_px, 4), np.uint8
        ),
        np.zeros(
            (SETTINGS.min_frame_height_px - 1, SETTINGS.min_frame_width_px, 3), np.uint8
        ),
        np.zeros(
            (SETTINGS.min_frame_height_px, SETTINGS.min_frame_width_px - 1, 3), np.uint8
        ),
        [[[0, 0, 0]]],
    ],
)
def test_malformed_frame_is_refused(bad: object) -> None:
    with pytest.raises(OpenSimHeadlessRenderError, match="frame"):
        verify_headless_frame(bad, SETTINGS)  # type: ignore[arg-type]


def test_frame_check_does_not_mutate_the_caller_buffer() -> None:
    frame = _frame(_min_foreground_px())
    before = frame.copy()
    verify_headless_frame(frame, SETTINGS)
    np.testing.assert_array_equal(frame, before)


# ------------------------------------------------ review 6419630412 regressions


@pytest.mark.parametrize(
    "bad",
    [10**400, float("inf"), -float("inf"), "0.5", None],
    ids=["huge_int", "inf", "neg_inf", "str", "none"],
)
def test_settings_wrap_overflow_inf_and_non_numbers(
    tmp_path: Path, bad: object
) -> None:
    with pytest.raises(OpenSimHeadlessRenderError, match="min_foreground_fraction"):
        load_headless_render_settings(_write(tmp_path, min_foreground_fraction=bad))


def test_settings_wrap_a_non_path_argument() -> None:
    with pytest.raises(OpenSimHeadlessRenderError, match="settings"):
        load_headless_render_settings(cast(Any, 123))


@pytest.mark.parametrize(
    "changes",
    [
        {"launcher_flag_env": ""},
        {"launcher_flag_value": cast(Any, 1)},
        {"real_display_numbers": ()},
        {"real_display_numbers": (-1,)},
        {"real_display_numbers": cast(Any, [0])},
        {"min_frame_width_px": 0},
        {"min_frame_height_px": cast(Any, True)},
        {"background_tolerance_levels": 999},
        {"background_tolerance_levels": -1},
        {"min_foreground_fraction": float("nan")},
        {"min_foreground_fraction": 0.0},
        {"min_foreground_fraction": 1.5},
        {"min_foreground_fraction": cast(Any, 10**400)},
        {"min_foreground_fraction": cast(Any, True)},
        {"bounds_status": "invalid"},
    ],
)
def test_directly_built_settings_are_validated(changes: dict[str, Any]) -> None:
    with pytest.raises(OpenSimHeadlessRenderError):
        dataclasses.replace(SETTINGS, **changes)


def test_forged_settings_cannot_admit_a_blank_frame() -> None:
    with pytest.raises(OpenSimHeadlessRenderError):
        verify_headless_frame(
            _frame(0),
            HeadlessRenderSettings(
                launcher_flag_env="",
                launcher_flag_value="",
                real_display_numbers=(),
                min_frame_width_px=0,
                min_frame_height_px=0,
                background_tolerance_levels=999,
                min_foreground_fraction=float("nan"),
                bounds_status="invalid",
            ),
        )


def test_non_settings_objects_are_refused() -> None:
    with pytest.raises(OpenSimHeadlessRenderError, match="HeadlessRenderSettings"):
        require_osim46_headless_display(_env(f":{VIRTUAL}"), cast(Any, {}))
    with pytest.raises(OpenSimHeadlessRenderError, match="HeadlessRenderSettings"):
        verify_headless_frame(_frame(_min_foreground_px()), cast(Any, {}))


def _frame_receipt() -> HeadlessFrameReceipt:
    return verify_headless_frame(_frame(_min_foreground_px()), SETTINGS)


@pytest.mark.parametrize(
    "changes",
    [
        {"foreground_fraction": float("nan")},
        {"foreground_fraction": float("inf")},
        {"foreground_fraction": -0.1},
        {"foreground_fraction": SETTINGS.min_foreground_fraction / 2},
        {"min_foreground_fraction": float("nan")},
        {"shape": (0, SETTINGS.min_frame_width_px)},
        {"shape": cast(Any, (SETTINGS.min_frame_height_px,))},
        {"background_rgb": (np.iinfo(np.uint8).max + 1, 0, 0)},
        {"background_rgb": (-1, 0, 0)},
        {"background_rgb": cast(Any, (True, 0, 0))},
        {"bounds_status": "invalid"},
    ],
)
def test_forged_frame_receipts_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(OpenSimHeadlessRenderError):
        dataclasses.replace(_frame_receipt(), **changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"number": -1},
        {"screen": -1},
        {"display": ""},
        {"number": VIRTUAL + 1},
        {"display": f"remote:{VIRTUAL}"},
        {"number": cast(Any, True)},
    ],
)
def test_forged_display_receipts_are_refused(changes: dict[str, Any]) -> None:
    receipt = require_osim46_headless_display(_env(f":{VIRTUAL}"), SETTINGS)
    assert isinstance(receipt, HeadlessDisplayReceipt)
    with pytest.raises(OpenSimHeadlessRenderError):
        dataclasses.replace(receipt, **changes)
