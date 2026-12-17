"""Headless Model Explorer open-swing shaft summary tests (#15684 F4).

Red-first TDD & DbC tests verifying that Model Explorer and ModelCard expose
the open swing's shaft ``model``, ``flex``, and ``stiffness_scale`` without
guessing when fields are absent.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.motion_matching.same_input import InputBundle
from src.tools.model_explorer.shaft_summary import (
    OpenSwingShaftSummary,
    ShaftSummarySettings,
    default_shaft_summary_settings,
    format_shaft_label,
    load_shaft_summary_settings,
    summarize_open_swing_shaft,
)
from src.tools.native_viewer_export import model_card as mc
from src.tools.native_viewer_export.core import ExportSettings, SwingInput

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

UNKNOWN_TEXT = default_shaft_summary_settings().unknown_text


def _make_spec(shaft: dict[str, object] | None) -> dict[str, object]:
    if shaft is None:
        return {"coordinate_order": ["A", "B"]}
    return {
        "coordinate_order": ["A", "B"],
        "club": {"name": "Driver", "shaft": shaft},
    }


def _make_swing(shaft: dict[str, object] | None) -> SwingInput:
    return _swing_of(_make_spec(shaft))


def _swing_of(spec: Mapping[str, object]) -> SwingInput:
    q = np.zeros((11, 2))
    bundle = InputBundle(
        spec_bytes=json.dumps(spec).encode("utf-8"),
        coordinate_order=("A", "B"),
        dt_s=0.01,
        q0=q[0],
        v0=q[0],
        efforts=np.zeros((10, 2)),
        reference_q=q,
        reference_v=q.copy(),
        reference_engine="mujoco",
        provenance={},
    )
    return SwingInput(bundle, bundle.reference_q, "driver", "Driver", "mujoco")


def test_summarize_open_swing_shaft_reads_chain_model_flex_and_stiffness_scale() -> (
    None
):
    """Chain shaft spec reports model, flex, and explicit stiffness_scale."""
    spec = _make_spec(
        {
            "model": "chain",
            "flex": "Stiff",
            "stiffness_scale": 1.15,
            "n_links": 6,
        }
    )
    summary = summarize_open_swing_shaft(spec)
    assert isinstance(summary, OpenSwingShaftSummary)
    assert summary.shaft_model == "chain"
    assert summary.flex == "Stiff"
    assert summary.stiffness_scale == pytest.approx(1.15)
    label = format_shaft_label(summary)
    assert "chain" in label
    assert "Stiff" in label
    assert "1.15" in label


def test_omitted_stiffness_scale_is_unknown_like_the_model_card() -> None:
    """An omitted stiffness_scale is not guessed: unknown, as ModelCard.club says."""
    shaft = {"model": "chain", "flex": "Regular", "n_links": 6}
    summary = summarize_open_swing_shaft(_make_spec(shaft))
    assert summary.shaft_model == "chain"
    assert summary.flex == "Regular"
    assert summary.stiffness_scale is None
    card = mc.model_card_of(_make_swing(shaft), ExportSettings(), None)
    assert card.club.value["stiffness_scale"] == UNKNOWN_TEXT
    assert f"Stiffness: {UNKNOWN_TEXT}" in format_shaft_label(summary)


def test_club_without_shaft_is_rigid_like_the_model_card() -> None:
    """No club.shaft record resolves through shaft_model(spec): rigid, as the card says."""
    spec = {"coordinate_order": ["A", "B"], "club": {"name": "Driver"}}
    summary = summarize_open_swing_shaft(spec)
    card = mc.model_card_of(_swing_of(spec), ExportSettings(), None)
    assert summary.shaft_model == "rigid"
    assert card.club.value["shaft_model"] == summary.shaft_model


@pytest.mark.parametrize(
    ("label_key", "shaft"),
    [
        ("Shaft", {"model": True, "flex": "Stiff"}),
        ("Shaft", {"model": "chian", "flex": "Stiff"}),
        ("Flex", {"model": "chain", "flex": True}),
        ("Flex", {"model": "chain", "flex": "Wobbly"}),
    ],
)
def test_garbage_model_or_flex_is_unknown_not_echoed(
    label_key: str, shaft: dict[str, object]
) -> None:
    """A model outside SHAFT_MODELS or a flex outside the ratings is never shown raw."""
    label = format_shaft_label(summarize_open_swing_shaft(_make_spec(shaft)))
    assert f"{label_key}: {UNKNOWN_TEXT} |" in label


def test_huge_int_stiffness_scale_raises_the_documented_precondition_error() -> None:
    """10**400 overflows float(): it is a contract violation, not an evaluation error."""
    from src.shared.python.contracts import PreconditionEvaluationError

    spec = _make_spec({"model": "chain", "flex": "Stiff", "stiffness_scale": 10**400})
    with pytest.raises(PreconditionError) as caught:
        summarize_open_swing_shaft(spec)
    assert not isinstance(caught.value, PreconditionEvaluationError)


def test_non_mapping_spec_error_names_the_spec() -> None:
    """A spec that is not a mapping is reported as such, not as a bad stiffness_scale."""
    with pytest.raises(PreconditionError, match="spec must be a mapping"):
        summarize_open_swing_shaft(["not", "a", "spec"])  # type: ignore[arg-type]


def test_tiny_valid_stiffness_scale_does_not_print_as_zero() -> None:
    """1e-300 is valid and positive; the label must not round it to 0.00x."""
    spec = _make_spec({"model": "chain", "flex": "Stiff", "stiffness_scale": 1e-300})
    label = format_shaft_label(summarize_open_swing_shaft(spec))
    assert "0.00x" not in label
    assert "1e-300" in label


def test_display_strings_come_from_settings() -> None:
    """The unknown text and the stiffness format are settings, not literals."""
    settings = load_shaft_summary_settings()
    assert settings.unknown_text == UNKNOWN_TEXT
    assert "{" in settings.stiffness_format


def test_summarize_open_swing_shaft_reports_unknown_when_club_missing() -> None:
    """Missing club/shaft record reports explicit unknown rather than guessing."""
    summary = summarize_open_swing_shaft(_make_spec(None))
    assert summary.shaft_model is None
    assert summary.flex is None
    assert summary.stiffness_scale is None
    assert UNKNOWN_TEXT in format_shaft_label(summary)


def test_summarize_open_swing_shaft_rejects_invalid_stiffness_scale() -> None:
    """Non-positive, NaN, or bool stiffness_scale fails closed via DbC."""
    for bad in (0.0, -0.5, float("nan"), float("inf"), True):
        spec = _make_spec({"model": "chain", "flex": "Stiff", "stiffness_scale": bad})
        with pytest.raises(PreconditionError):
            summarize_open_swing_shaft(spec)


def test_model_card_club_field_includes_stiffness_scale() -> None:
    """ModelCard.club carries stiffness_scale alongside flex and shaft_model."""
    swing = _make_swing(
        {
            "model": "chain",
            "flex": "Stiff",
            "flex_cpm": 258.0,
            "n_links": 6,
            "stiffness_scale": 1.2,
            "profile_status": "default_not_measured",
        }
    )
    card = mc.model_card_of(swing, ExportSettings(), None)
    assert card.club.value["stiffness_scale"] == pytest.approx(1.2)


_BAD_SCALES = (True, -1, "abc", math.nan)


@pytest.mark.parametrize("bad", _BAD_SCALES)
def test_model_card_rejects_the_scales_the_summary_rejects(bad: object) -> None:
    """ModelCard.club never echoes a scale the Model Explorer summary refuses."""
    spec = _make_spec({"model": "chain", "flex": "Stiff", "stiffness_scale": bad})
    with pytest.raises(PreconditionError):
        summarize_open_swing_shaft(spec)
    club = mc.model_card_of(_swing_of(spec), ExportSettings(), None).club
    assert club.value == mc.UNKNOWN
    assert club.tag == mc.UNKNOWN
    assert "stiffness_scale" in club.source
    json.dumps(club.value, allow_nan=False)


@pytest.mark.parametrize("fmt", ["{0[0]}", "{0.foo}", "{:d}", "{x}"])
def test_bad_stiffness_format_is_a_value_error(fmt: str) -> None:
    """Every unusable format string surfaces as ValueError, as documented."""
    with pytest.raises(ValueError, match="stiffness_format"):
        ShaftSummarySettings("unknown", fmt)


def test_settings_file_that_is_not_an_object_is_a_value_error(tmp_path: Path) -> None:
    """A JSON list is an invalid settings file: ValueError, not TypeError."""
    path = tmp_path / "settings.json"
    path.write_text("[1]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_shaft_summary_settings(path)


def test_settings_path_may_be_a_str() -> None:
    """A str path reads the same file as the Path."""
    from src.tools.model_explorer.shaft_summary import SETTINGS_PATH

    by_str = load_shaft_summary_settings(str(SETTINGS_PATH))  # type: ignore[arg-type]
    assert by_str == load_shaft_summary_settings(SETTINGS_PATH)


def test_settings_path_of_another_type_is_a_type_error() -> None:
    """A path that is neither str nor os.PathLike is refused by type."""
    with pytest.raises(TypeError, match="path"):
        load_shaft_summary_settings(42)  # type: ignore[arg-type]


def test_custom_unknown_text_applies_to_every_field() -> None:
    """One unknown text for the whole label, the one in the active settings."""
    custom = ShaftSummarySettings("n/a", "{:.3g}x")
    summary = summarize_open_swing_shaft({"club": {"shaft": {"model": "chian"}}})
    label = format_shaft_label(summary, custom)
    assert label == "Shaft: n/a | Flex: n/a | Stiffness: n/a"


@pytest.mark.parametrize(
    ("model", "flex", "scale"),
    [
        ("chain", "Stiff", math.nan),
        ("chain", "Stiff", math.inf),
        ("chain", "Stiff", True),
        ("chain", "Stiff", -1.0),
        (True, None, None),
        ("chian", None, None),
        ("chain", "Wobbly", None),
    ],
)
def test_summary_checks_its_own_fields(
    model: object, flex: object, scale: object
) -> None:
    """A summary built directly holds the same contract as summarize_*."""
    with pytest.raises(PreconditionError):
        OpenSwingShaftSummary(model, flex, scale)  # type: ignore[arg-type]


def test_format_shaft_label_refuses_a_non_summary() -> None:
    """The formatter takes an OpenSwingShaftSummary, nothing else."""
    with pytest.raises(TypeError, match="OpenSwingShaftSummary"):
        format_shaft_label("x")  # type: ignore[arg-type]


def test_explorer_and_card_agree_on_the_card_fixture_flex() -> None:
    """The card fixture's lowercase 'stiff' is the Stiff rating on both surfaces."""
    shaft = {
        "model": "chain",
        "flex": "stiff",
        "flex_cpm": 258.0,
        "n_links": 6,
        "profile_status": "default_not_measured",
    }
    summary = summarize_open_swing_shaft(_make_spec(shaft))
    card = mc.model_card_of(_make_swing(shaft), ExportSettings(), None)
    assert summary.flex == card.club.value["flex"] == "Stiff"
    assert "Flex: Stiff |" in format_shaft_label(summary)


@pytest.mark.parametrize("bad", ["banana", ["S"], True, ""])
def test_explorer_and_card_agree_on_a_garbage_flex(bad: object) -> None:
    """A flex outside the ratings is unknown on both surfaces, never echoed."""
    shaft = {"model": "chain", "flex": bad}
    summary = summarize_open_swing_shaft(_make_spec(shaft))
    card = mc.model_card_of(_make_swing(shaft), ExportSettings(), None)
    assert summary.flex is None
    assert card.club.value == mc.UNKNOWN
    assert card.club.tag == mc.UNKNOWN


@pytest.mark.parametrize("shaft", [[1], "chain"])
def test_model_card_reports_unknown_for_a_non_mapping_shaft(shaft: object) -> None:
    """A shaft record that is not a mapping is unknown, not a raw AttributeError."""
    spec = {
        "coordinate_order": ["A", "B"],
        "club": {"name": "Driver", "shaft": shaft},
    }
    assert summarize_open_swing_shaft(spec).shaft_model is None
    card = mc.model_card_of(_swing_of(spec), ExportSettings(), None)
    assert card.club.value == mc.UNKNOWN
