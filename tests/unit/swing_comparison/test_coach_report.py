"""Contract tests for the offline coaching sheet (swing_comparison).

Previously untested: ``coach_report.comparison_to_html`` validation and
rendering. Validation tests exercise the real entry point with the
documented error classes; the happy path compares a swing to itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.swing_comparison.coach_report import comparison_to_html
from src.shared.python.swing_comparison.metrics import compare
from src.shared.python.swing_comparison.motion import SwingMotion

pytestmark = pytest.mark.unit


def _make_simple_swing(n_frames: int = 100, dt: float = 0.01) -> SwingMotion:
    t = np.arange(n_frames, dtype=np.float64) * dt
    top_f = int(0.55 * n_frames)
    imp_f = int(0.75 * n_frames)
    theta = np.zeros(n_frames, dtype=np.float64)
    tau_bs = np.linspace(0.0, 1.0, top_f, endpoint=False)
    theta[:top_f] = -140.0 * 0.5 * (1.0 - np.cos(np.pi * tau_bs))
    tau_ds = np.linspace(0.0, 1.0, imp_f - top_f, endpoint=False)
    theta[top_f:imp_f] = -140.0 * (1.0 - tau_ds**2)
    tau_ft = np.linspace(0.0, 1.0, n_frames - imp_f)
    theta[imp_f:] = 90.0 * np.sin(0.5 * np.pi * tau_ft)
    th_rad = np.radians(theta)
    club_x = np.sin(th_rad)
    club_y = np.zeros(n_frames)
    club_z = -np.cos(th_rad) + 0.1
    club_head = np.column_stack([club_x, club_y, club_z])
    grip = 0.5 * club_head + np.array([0.0, 0.0, 0.5])
    sh_l = np.column_stack(
        [0.2 * np.cos(th_rad), 0.2 * np.sin(th_rad), np.full(n_frames, 1.4)]
    )
    sh_r = np.column_stack(
        [-0.2 * np.cos(th_rad), -0.2 * np.sin(th_rad), np.full(n_frames, 1.4)]
    )
    w_l = np.column_stack(
        [
            0.15 * np.cos(th_rad * 0.7),
            0.15 * np.sin(th_rad * 0.7),
            np.full(n_frames, 0.9),
        ]
    )
    w_r = np.column_stack(
        [
            -0.15 * np.cos(th_rad * 0.7),
            -0.15 * np.sin(th_rad * 0.7),
            np.full(n_frames, 0.9),
        ]
    )
    elb = 0.5 * (sh_l + grip)
    markers = {
        "WaistLeft": w_l,
        "WaistRight": w_r,
        "LShoulderBack": sh_l,
        "RShoulderBack": sh_r,
        "LShoulderTop": sh_l,
        "LElbowOut": elb,
        "LWristTop": grip,
        "Marker_2:2:1": club_head,
        "Marker_3:3:1": grip,
    }
    return SwingMotion(t=t, markers=markers, club_head=club_head, grip=grip)


@pytest.fixture(scope="module")
def html() -> str:
    motion = _make_simple_swing()
    return comparison_to_html(compare(motion, motion))


def test_html_is_self_contained_sheet(html: str) -> None:
    assert html.startswith("<!doctype html>")
    assert "Tempo and Peak Timing" in html
    assert "B − A" in html  # self-comparison renders differences
    assert "<script" not in html


def test_rejects_non_report() -> None:
    with pytest.raises(TypeError, match="ComparisonReport"):
        comparison_to_html("not a report")  # type: ignore[arg-type]


def test_rejects_unknown_option() -> None:
    motion = _make_simple_swing()
    report = compare(motion, motion)
    with pytest.raises(TypeError, match="Unknown coaching sheet option"):
        comparison_to_html(report, bogus="x")  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "segments",
    [(), ("pelvis", "pelvis"), ("nope",), ["pelvis"]],
)
def test_rejects_bad_segments(segments: object) -> None:
    motion = _make_simple_swing()
    report = compare(motion, motion)
    with pytest.raises(ValueError, match="segments"):
        comparison_to_html(report, segments=segments)  # type: ignore[arg-type]


@pytest.mark.parametrize("option", ["reference", "player"])
def test_rejects_blank_labels(option: str) -> None:
    motion = _make_simple_swing()
    report = compare(motion, motion)
    with pytest.raises(ValueError, match="nonblank"):
        comparison_to_html(report, **{option: "   "})  # type: ignore[arg-type]


def test_rejects_non_text_label() -> None:
    motion = _make_simple_swing()
    report = compare(motion, motion)
    with pytest.raises(TypeError, match="must be text"):
        comparison_to_html(report, reference=42)  # type: ignore[arg-type]


def test_rejects_overlong_note() -> None:
    motion = _make_simple_swing()
    report = compare(motion, motion)
    with pytest.raises(ValueError, match="600"):
        comparison_to_html(report, note="x" * 601)


def test_labels_are_escaped(html: str) -> None:
    motion = _make_simple_swing()
    report = compare(motion, motion)
    out = comparison_to_html(report, reference="<b>Ref</b>")
    assert "&lt;b&gt;Ref&lt;/b&gt;" in out
    assert "<b>Ref</b>" not in out
