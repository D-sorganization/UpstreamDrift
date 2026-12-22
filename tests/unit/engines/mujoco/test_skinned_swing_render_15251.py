"""Full-swing render evidence on the skinned hands (#15251 item 3).

``render_swing_refit.py`` refits the committed v2 driver swing onto the skinned
wrists from address to finish and draws it. These tests hold the committed
report to that swing and to its images, and solve the event frames again so an
edited or stale figure fails. Kinematic evidence only.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.skinned_swing_refit import (
    CLUB_CARRY_TOL_M,
    WRIST_ANCHOR_TOL_M,
    largest_coordinate_step,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]
EVIDENCE = ROOT / "docs/development/full_body_models/evidence/hands_on_club"
SCRIPT = EVIDENCE / "render_swing_refit.py"
REPORT = EVIDENCE / "swing_refit_report.json"
#: Agreement of a fresh solve with the committed one, across platforms.
ANGLE_TOL_DEG = 0.1


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("render_swing_refit", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def golfer(script: ModuleType) -> dict[str, Any]:
    spec, _ = script.load_swing()
    return script.skinned_golfer(spec)


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return json.loads(REPORT.read_text(encoding="utf-8"))


def test_the_largest_step_names_its_coordinate_and_frame() -> None:
    q = np.radians([[0.0, 0.0], [1.0, -2.0], [2.0, 5.0]])
    step = largest_coordinate_step(["a", "b"], q)
    assert (step.coordinate, step.index) == ("b", 1)
    assert step.step_deg == pytest.approx(7.0)


@pytest.mark.parametrize(
    "q", [np.zeros((1, 2)), np.zeros((3, 1)), np.full((2, 2), np.nan)]
)
def test_a_step_needs_two_finite_matching_frames(q: np.ndarray) -> None:
    with pytest.raises(ValueError):
        largest_coordinate_step(["a", "b"], q)


def test_the_report_covers_the_swing_from_address_to_finish(
    script: ModuleType, report: dict[str, Any]
) -> None:
    _, frames = script.load_swing()
    sampled = report["sampled_frames"]
    assert sampled["first"] == 0
    assert sampled["last"] == len(frames) - 1
    assert sampled["stride"] <= 10
    assert sampled["count"] >= len(frames) // 10
    assert list(report["events"]) == ["address", "top", "impact", "finish"]
    assert report["worst_club_carry_m"] <= CLUB_CARRY_TOL_M
    assert report["worst_anchor_error_m"] <= WRIST_ANCHOR_TOL_M


def test_the_report_matches_its_inputs_and_images(
    script: ModuleType, report: dict[str, Any]
) -> None:
    assert report["bundle_sha256"] == script.sha256(script.BUNDLE)
    assert set(report["images_sha256"]) == {"swing_refit.png", "swing_refit.gif"}
    for name, digest in report["images_sha256"].items():
        assert hashlib.sha256((EVIDENCE / name).read_bytes()).hexdigest() == digest


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_the_drawn_model_is_the_current_skinned_golfer(golfer: dict[str, Any]) -> None:
    subject = golfer["subject"]
    assert subject["hand_visual_backend"] == "skinned_human"
    assert subject["body_visual_backend"] == "skinned_cc0"


@pytest.mark.slow
@pytest.mark.timeout(300)
@pytest.mark.parametrize("event", ["address", "top", "impact", "finish"])
def test_each_event_solves_to_the_committed_figures(
    script: ModuleType, golfer: dict[str, Any], report: dict[str, Any], event: str
) -> None:
    spec, frames = script.load_swing()
    committed = report["events"][event]
    solved = script.solve_frame(spec, golfer, frames[committed["frame"]])
    fresh = script.event_record(committed["frame"], solved)
    for key in ("elbow_flexion_deg", "joint_limit_margin_deg", "forearm_to_cuff_deg"):
        assert fresh[key] == pytest.approx(committed[key], abs=ANGLE_TOL_DEG), key
