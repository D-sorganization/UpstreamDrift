"""Headless Model Explorer open-swing shaft summary tests (#15684 F4).

Red-first TDD & DbC tests verifying that Model Explorer and ModelCard expose
the open swing's shaft ``model``, ``flex``, and ``stiffness_scale`` without
guessing when fields are absent.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.motion_matching.same_input import InputBundle
from src.tools.model_explorer.shaft_summary import (
    DEFAULT_STIFFNESS_SCALE,
    SHAFT_DISPLAY_UNKNOWN,
    OpenSwingShaftSummary,
    format_shaft_label,
    summarize_open_swing_shaft,
)
from src.tools.native_viewer_export import model_card as mc
from src.tools.native_viewer_export.core import ExportSettings, SwingInput

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _make_spec(shaft: dict[str, object] | None) -> dict[str, object]:
    if shaft is None:
        return {"coordinate_order": ["A", "B"]}
    return {
        "coordinate_order": ["A", "B"],
        "club": {"name": "Driver", "shaft": shaft},
    }


def _make_swing(shaft: dict[str, object] | None) -> SwingInput:
    spec = _make_spec(shaft)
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


def test_summarize_open_swing_shaft_defaults_stiffness_scale_when_omitted() -> None:
    """Omitted stiffness_scale defaults to DEFAULT_STIFFNESS_SCALE (1.0) on chain shaft."""
    spec = _make_spec({"model": "chain", "flex": "Regular", "n_links": 6})
    summary = summarize_open_swing_shaft(spec)
    assert summary.shaft_model == "chain"
    assert summary.flex == "Regular"
    assert summary.stiffness_scale == pytest.approx(DEFAULT_STIFFNESS_SCALE)


def test_summarize_open_swing_shaft_reports_unknown_when_club_missing() -> None:
    """Missing club/shaft record reports explicit unknown rather than guessing."""
    summary = summarize_open_swing_shaft(_make_spec(None))
    assert summary.shaft_model == SHAFT_DISPLAY_UNKNOWN
    assert summary.flex == SHAFT_DISPLAY_UNKNOWN
    assert summary.stiffness_scale is None
    assert SHAFT_DISPLAY_UNKNOWN in format_shaft_label(summary)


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
