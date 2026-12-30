"""Failing-first tests for the GUI capability registry (#17988 WP1)."""

from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.unit

from src.shared.python.gui_capabilities.core import (
    GuiCapabilityRegistry,
    GuiSelectionState,
    Preset,
    SwingVariationPreset,
    TracerStyle,
    WalkthroughCard,
    format_tracer_style_label,
    get_default_registry,
    parse_tracer_style,
)


def test_registry_exposes_required_capabilities() -> None:
    registry = get_default_registry()
    assert [s.value for s in registry.tracer_styles] == [
        "broadcast_solid",
        "translucent_ribbon",
        "dashed_telemetry",
        "off",
    ]
    assert registry.tracer_styles[0] is TracerStyle.BROADCAST_SOLID
    assert [p.id for p in registry.showcase_exports] == ["parkland_fairway"]
    assert {p.id for p in registry.shaft_flex_presets} >= {
        "extra_stiff",
        "stiff",
        "regular",
        "senior",
        "ladies",
    }
    assert [p.id for p in registry.ball_position_presets] == ["back", "middle", "front"]
    assert [p.id for p in registry.swing_variation_presets] == [
        "baseline",
        "125mph",
        "longer",
        "shorter",
    ]
    longer = registry.swing_variation_presets[2]
    shorter = registry.swing_variation_presets[3]
    speed = registry.swing_variation_presets[1]
    assert longer.arc_length_scale == pytest.approx(1.12)
    assert shorter.arc_length_scale == pytest.approx(0.88)
    assert speed.target_chs_mph == pytest.approx(125.0)


def test_default_walkthroughs_empty_until_controls_land_and_schema_serializable() -> (
    None
):
    from dataclasses import replace

    registry = get_default_registry()
    assert registry.walkthroughs == ()
    payload = registry.to_dict()
    json.dumps(payload)  # must be JSON-serializable for the web GUI
    assert payload["tracer_styles"][0]["value"] == "broadcast_solid"
    assert payload["walkthroughs"] == []

    card = WalkthroughCard("example", "Example", ("Step 1.", "Step 2."))
    with_cards = replace(registry, walkthroughs=(card,))
    card_payload = with_cards.to_dict()
    assert card_payload["walkthroughs"] == [
        {"id": "example", "title": "Example", "steps": ["Step 1.", "Step 2."]}
    ]
    dup_cards = replace(registry, walkthroughs=(card, card))
    with pytest.raises(ValueError, match="duplicate"):
        dup_cards.validate()


def test_selection_defaults_and_tracer_state() -> None:
    state = GuiSelectionState()
    assert state.tracer_style is TracerStyle.BROADCAST_SOLID
    assert state.shaft_flex_preset == "regular"
    assert state.ball_position_preset == "middle"
    assert state.swing_variation_preset == "baseline"
    updated = state.with_tracer_style(TracerStyle.OFF)
    assert updated.tracer_style is TracerStyle.OFF
    assert state.tracer_style is TracerStyle.BROADCAST_SOLID


def test_selection_rejects_unknown_values() -> None:
    with pytest.raises(ValueError, match="unknown tracer style"):
        GuiSelectionState(tracer_style="neon_glow")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown shaft flex preset"):
        GuiSelectionState(shaft_flex_preset="spaghetti")
    with pytest.raises(ValueError, match="unknown ball position preset"):
        GuiSelectionState(ball_position_preset="left")
    with pytest.raises(ValueError, match="unknown swing variation preset"):
        GuiSelectionState(swing_variation_preset="moonshot")


def test_parse_tracer_style_fail_closed() -> None:
    assert parse_tracer_style("dashed_telemetry") is TracerStyle.DASHED_TELEMETRY
    assert parse_tracer_style(TracerStyle.OFF) is TracerStyle.OFF
    with pytest.raises(ValueError, match="unknown tracer style"):
        parse_tracer_style("")


def test_registry_validation_rejects_duplicate_ids() -> None:
    from dataclasses import replace

    base = get_default_registry()
    broken = replace(base, tracer_styles=(base.tracer_styles[0], base.tracer_styles[0]))
    with pytest.raises(ValueError, match="duplicate"):
        broken.validate()
    assert isinstance(base, GuiCapabilityRegistry)


def test_format_tracer_style_label() -> None:
    assert format_tracer_style_label(TracerStyle.BROADCAST_SOLID) == "Broadcast Solid"
    assert (
        format_tracer_style_label(TracerStyle.TRANSLUCENT_RIBBON)
        == "Translucent Ribbon"
    )
    assert format_tracer_style_label(TracerStyle.DASHED_TELEMETRY) == "Dashed Telemetry"
    assert format_tracer_style_label(TracerStyle.OFF) == "Off"
    with pytest.raises(TypeError, match="TracerStyle"):
        format_tracer_style_label("broadcast_solid")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_scale",
    [True, False, float("nan"), float("inf"), float("-inf"), 0.0, -0.5, "1.0"],
)
def test_swing_variation_preset_rejects_invalid_arc_scale(bad_scale: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        SwingVariationPreset("bad", "Bad", arc_length_scale=bad_scale)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_chs",
    [True, False, float("nan"), float("inf"), float("-inf"), 0.0, -10.0, "125"],
)
def test_swing_variation_preset_rejects_invalid_target_chs(bad_chs: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        SwingVariationPreset("bad", "Bad", target_chs_mph=bad_chs)  # type: ignore[arg-type]


def test_preset_and_walkthrough_reject_empty_or_wrong_types() -> None:
    with pytest.raises((TypeError, ValueError)):
        Preset("", "Label")
    with pytest.raises((TypeError, ValueError)):
        Preset("id", "   ")
    with pytest.raises(TypeError):
        Preset("id", "Label", tooltip=123)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        WalkthroughCard("id", "Title", ())
    with pytest.raises((TypeError, ValueError)):
        WalkthroughCard("id", "Title", ("",))
    with pytest.raises((TypeError, ValueError)):
        parse_tracer_style(True)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        parse_tracer_style(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="tracer style must be"):
        parse_tracer_style(["off"])  # type: ignore[arg-type]


def test_selection_validates_against_custom_registry() -> None:
    from dataclasses import replace

    custom = replace(
        get_default_registry(),
        tracer_styles=(TracerStyle.OFF,),
        shaft_flex_presets=(Preset("tour", "Tour (TX)"),),
    )
    state = GuiSelectionState(
        tracer_style=TracerStyle.OFF,
        shaft_flex_preset="tour",
        registry=custom,
    )
    assert state.tracer_style is TracerStyle.OFF
    assert state.shaft_flex_preset == "tour"

    with pytest.raises(ValueError, match="unknown tracer style"):
        GuiSelectionState(
            tracer_style=TracerStyle.BROADCAST_SOLID,
            shaft_flex_preset="tour",
            registry=custom,
        )
    with pytest.raises(ValueError, match="unknown tracer style"):
        state.with_tracer_style(TracerStyle.BROADCAST_SOLID)
    with pytest.raises(TypeError, match="GuiCapabilityRegistry"):
        GuiSelectionState(registry="not_a_registry")  # type: ignore[arg-type]


def test_selection_rejects_unhashable_and_wrong_types_with_contract_error() -> None:
    with pytest.raises(TypeError, match="shaft flex preset must be a str"):
        GuiSelectionState(shaft_flex_preset=["x"])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ball position preset must be a str"):
        GuiSelectionState(ball_position_preset=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="swing variation preset must be a str"):
        GuiSelectionState(swing_variation_preset={"a": 1})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="showcase export must be a str"):
        GuiSelectionState(showcase_export=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="tracer style must be"):
        GuiSelectionState(tracer_style=["off"])  # type: ignore[arg-type]
