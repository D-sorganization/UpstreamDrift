"""Tip-to-tail ZTCF/ZVCF force arrows (#15685, K5).

The drift (ZTCF) arrow starts at the application point, the control (ZVCF)
arrow starts at the drift tip, and the total runs from the point to the
control tip, so the picture shows drift + control = total. A second drawing
order (#13624) puts the control arrow first and the drift arrow at its tip;
both orders end at the same tip.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.force_overlay.glyphs import ForceGlyphStyle
from src.shared.python.force_overlay.tip_to_tail import (
    TipToTailStyle,
    colour_key,
    part_arrows,
    tip_to_tail_arrows,
)

pytestmark = pytest.mark.unit

STYLE = ForceGlyphStyle(force_scale_m_per_n=0.001, max_length_m=5.0)


def test_the_control_arrow_starts_at_the_drift_tip_and_the_total_closes() -> None:
    point = (0.1, 0.2, 1.0)
    drift, control = (300.0, 0.0, 0.0), (0.0, 400.0, 0.0)
    arrows = tip_to_tail_arrows(point, drift, control, STYLE)
    by = {a.label: a for a in arrows}
    style = TipToTailStyle()
    d, c, t = by[style.drift_label], by[style.control_label], by[style.total_label]
    assert d.tail_m == point
    np.testing.assert_allclose(c.tail_m, d.tip_m)
    np.testing.assert_allclose(t.tail_m, point)
    np.testing.assert_allclose(t.tip_m, c.tip_m, atol=1e-12)
    np.testing.assert_allclose(np.subtract(d.tip_m, point), (0.3, 0.0, 0.0))
    assert t.magnitude == pytest.approx(500.0)
    assert t.shaft_radius_m < d.shaft_radius_m


def test_a_tiny_part_is_skipped_but_the_total_is_kept() -> None:
    arrows = tip_to_tail_arrows((0, 0, 0), (1e-6, 0, 0), (200.0, 0, 0), STYLE)
    labels = [a.label for a in arrows]
    style = TipToTailStyle()
    assert style.drift_label not in labels
    assert style.control_label in labels and style.total_label in labels


def test_one_shared_scale_so_lengths_add() -> None:
    clamped = ForceGlyphStyle(force_scale_m_per_n=0.001, max_length_m=0.2)
    with pytest.raises(ValueError, match="max_length_m"):
        tip_to_tail_arrows((0, 0, 0), (300.0, 0, 0), (0, 0, 0), clamped)


def test_inputs_are_checked() -> None:
    with pytest.raises(ValueError, match="finite"):
        tip_to_tail_arrows((0, 0, 0), (np.nan, 0, 0), (0, 0, 0), STYLE)
    with pytest.raises(ValueError, match="length 3"):
        tip_to_tail_arrows((0, 0), (1, 0, 0), (0, 0, 0), STYLE)
    with pytest.raises(ValueError, match="colour"):
        TipToTailStyle(drift_hex="blue")


POINT, DRIFT, CONTROL = (0.1, 0.2, 1.0), (300.0, 0.0, 0.0), (0.0, 400.0, 0.0)


def test_control_first_draws_control_then_drift_and_ends_at_same_tip() -> None:
    look = TipToTailStyle()
    drift_first = tip_to_tail_arrows(POINT, DRIFT, CONTROL, STYLE)
    control_first = tip_to_tail_arrows(
        POINT, DRIFT, CONTROL, STYLE, order="control_first"
    )
    assert [a.label for a in control_first] == [
        look.control_label,
        look.drift_label,
        look.total_label,
    ]
    c, d, t = control_first
    assert c.tail_m == POINT
    np.testing.assert_allclose(d.tail_m, c.tip_m)
    np.testing.assert_allclose(t.tail_m, POINT)
    np.testing.assert_allclose(t.tip_m, d.tip_m, atol=1e-12)
    np.testing.assert_allclose(np.subtract(c.tip_m, POINT), (0.0, 0.4, 0.0))
    np.testing.assert_allclose(np.subtract(d.tip_m, c.tip_m), (0.3, 0.0, 0.0))
    np.testing.assert_allclose(t.tip_m, drift_first[-1].tip_m, atol=1e-12)
    assert t.magnitude == pytest.approx(drift_first[-1].magnitude)


def test_default_order_is_drift_first_and_matches_the_existing_picture() -> None:
    default = tip_to_tail_arrows(POINT, DRIFT, CONTROL, STYLE)
    explicit = tip_to_tail_arrows(POINT, DRIFT, CONTROL, STYLE, order="drift_first")
    assert explicit == default
    assert [a.label for a in default] == [
        TipToTailStyle().drift_label,
        TipToTailStyle().control_label,
        TipToTailStyle().total_label,
    ]
    control_look = TipToTailStyle(order="control_first")
    assert part_arrows(
        POINT, DRIFT, CONTROL, STYLE, "tip_to_tail", colours=control_look
    ) == tip_to_tail_arrows(POINT, DRIFT, CONTROL, STYLE, order="control_first")


def test_unknown_order_is_refused() -> None:
    with pytest.raises(ValueError, match="order"):
        TipToTailStyle(order="both")
    with pytest.raises(ValueError, match="order"):
        tip_to_tail_arrows(POINT, DRIFT, CONTROL, STYLE, order="both")
    with pytest.raises(ValueError, match="order"):
        colour_key("tip_to_tail", order="both")


def test_colour_key_lists_parts_in_the_requested_drawing_order() -> None:
    look = TipToTailStyle()
    default = colour_key("tip_to_tail", look)
    assert [text for text, _ in default] == [
        look.drift_key,
        look.control_key,
        look.total_key,
    ]
    swapped = colour_key("tip_to_tail", look, order="control_first")
    assert swapped == (default[1], default[0], default[2])
    assert colour_key("tip_to_tail", TipToTailStyle(order="control_first")) == swapped
    assert colour_key("tip_to_tail", look, order="drift_first") == default
