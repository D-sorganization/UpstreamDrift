"""Failing-first tests for the GUI capability registry (#17988 WP1)."""

from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.unit

from src.shared.python.gui_capabilities.core import (
    GuiCapabilityRegistry,
    GuiSelectionState,
    TracerStyle,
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


def test_walkthrough_cards_present_and_serializable() -> None:
    registry = get_default_registry()
    ids = {card.id for card in registry.walkthroughs}
    assert ids == {"quick_start", "tracer_style", "showcase_export", "swing_variations"}
    for card in registry.walkthroughs:
        assert card.title.strip()
        assert len(card.steps) >= 2
    payload = registry.to_dict()
    json.dumps(payload)  # must be JSON-serializable for the web GUI
    assert payload["tracer_styles"][0]["value"] == "broadcast_solid"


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
