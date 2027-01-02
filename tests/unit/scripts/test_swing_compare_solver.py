"""Synthetic-data tests for the swing-comparison solver and rebuild command."""

import re
from pathlib import Path

import numpy as np
import pytest

from scripts.swing_compare_solver import checks, rebuild, tracing

pytestmark = pytest.mark.unit

PACKAGE = Path(rebuild.__file__).parent


def _config(tmp_path: Path) -> dict:
    return {
        "out": str(tmp_path / "out"),
        "subject_key": "synthetic",
        "toolkit": [str(tmp_path / "toolkit")],
        "scene_dir": str(tmp_path / "scene"),
        "fit_dir": str(tmp_path / "fits"),
        "reference_npz": str(tmp_path / "reference.npz"),
        "subject_height": 1.7,
        "reference_height": 1.6,
        "labels": ["Subject", "Reference"],
        "limits": ["Synthetic limit"],
    }


def test_plan_runs_stages_in_dependency_order(tmp_path: Path) -> None:
    steps = rebuild.plan(_config(tmp_path))
    names = [s.stage for s in steps]
    assert list(dict.fromkeys(names)) == list(rebuild.STAGES)
    assert names.count("views") == 2
    toolkit = str(tmp_path / "toolkit")
    assert all(toolkit in s.pythonpath for s in steps if s.stage == "dynamics")
    assert all(toolkit not in s.pythonpath for s in steps if s.stage == "payload")


def test_plan_selects_stages(tmp_path: Path) -> None:
    steps = rebuild.plan(_config(tmp_path), ["checks"])
    assert [s.stage for s in steps] == ["checks"]
    assert steps[0].argv[-1].endswith("synthetic_dynamics.npz")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("subject_key", "../x"),
        ("subject_height", 0),
        ("subject_height", True),
        ("subject_height", False),
        ("subject_height", float("nan")),
        ("subject_height", float("inf")),
        ("subject_height", float("-inf")),
        ("subject_height", "1.7"),
        ("subject_height", None),
        ("reference_height", True),
        ("reference_height", float("nan")),
        ("reference_height", float("inf")),
        ("reference_height", "1.6"),
        ("toolkit", "a"),
        ("out", ""),
    ],
)
def test_plan_rejects_bad_config(tmp_path: Path, key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        rebuild.plan(_config(tmp_path) | {key: value})


def test_plan_rejects_unknown_stage(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="stage"):
        rebuild.plan(_config(tmp_path), ["nope"])


def test_closure_entry_reports_percent_of_reference() -> None:
    assert checks.entry(1.0, 4.0, "J")["percent"] == 25.0
    assert checks.entry(1.0, 0.0, "J")["percent"] is None


def test_grip_point_velocity_is_rigid_body_velocity() -> None:
    z = {
        "hands_vel": np.array([[1.0, 0.0, 0.0]]),
        "grip_omega": np.array([[0.0, 0.0, 2.0]]),
        "hands_pos": np.zeros((1, 3)),
    }
    got = tracing.vpt(z, np.array([[1.0, 0.0, 0.0]]))
    np.testing.assert_allclose(got, [[1.0, 2.0, 0.0]])


def test_sources_contain_no_machine_paths() -> None:
    leak = re.compile(r"\b[A-Za-z]:[/\\]|/Users/|/home/")
    for path in PACKAGE.glob("*.py"):
        assert not leak.search(path.read_text(encoding="utf-8")), path.name
