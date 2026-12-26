"""Headless versioned tool-contract tests for tour_matching_viewer (#17252)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    validate_inputs,
)
from src.tools.tour_matching_viewer.core import (
    MultiCandidateReplay,
    load_replay,
)
from src.tools.tour_matching_viewer.tool_contract import (
    SCHEMA_VERSION,
    TourMatchingViewerContractInputs,
    tour_matching_viewer_contract,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _write_replay(path: Path) -> Path:
    target = np.zeros((2, 2, 3), dtype=np.float64)
    np.savez(
        path,
        time_s=np.array([0.0, 0.01]),
        coordinates=np.zeros((2, 3)),
        model_markers_m=target + [0.03, 0.0, 0.04],
        target_markers_m=target,
    )
    return path


def test_tour_matching_viewer_contract_schema_and_headless_import() -> None:
    contract = tour_matching_viewer_contract()
    assert contract.tool_id == "tour_matching_viewer"
    assert contract.schema_version == SCHEMA_VERSION == 1
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; "
        "sys.modules['PyQt6'] = None; "
        "sys.modules['cv2'] = None; "
        "sys.modules['fastapi'] = None; "
        "sys.modules['matplotlib'] = None; "
        "from src.tools.tour_matching_viewer.tool_contract import "
        "tour_matching_viewer_contract; "
        "c = tour_matching_viewer_contract(); "
        "assert c.tool_id == 'tour_matching_viewer'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(_REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_view_options_match_the_desktop_viewer() -> None:
    schema = tour_matching_viewer_contract().model_dump()["input_schema"]
    gui = (_REPO_ROOT / "src/tools/tour_matching_viewer/gui.py").read_text("utf-8")
    for name in ("camera_view", "appearance_preset"):
        options = schema["properties"][name]["enum"]
        assert "(" + ", ".join(options) + ")" in gui, name


def test_a_view_needs_a_replay_the_viewer_can_open(tmp_path: Path) -> None:
    contract = tour_matching_viewer_contract()
    assert contract.input_schema["required"] == ["replay_file"]
    with pytest.raises(InvalidToolInputsError, match="replay_file"):
        validate_inputs(contract, {})
    for name in ("swing.c3d", "swing.npz.txt", "npz"):
        (tmp_path / name).touch()
        with pytest.raises(ValueError, match="Unsupported replay format"):
            load_replay(tmp_path / name)
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, {"replay_file": name})
    for name in ("swing.npz", "swing.mot", "SWING.STO"):
        validate_inputs(contract, {"replay_file": name})


def test_removed_inputs_are_refused_by_the_model_and_the_schema() -> None:
    contract = tour_matching_viewer_contract()
    for removed_name in ("engine_name", "show_residual_vectors"):
        with pytest.raises(ValidationError, match=removed_name):
            TourMatchingViewerContractInputs.model_validate(
                {"replay_file": "swing.npz", removed_name: "default"}
            )
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, {"replay_file": "swing.npz", removed_name: 1})
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)
    assert "engine_name" not in props
    assert "show_residual_vectors" not in props


def test_bounds_and_enums_reject_invalid_inputs() -> None:
    contract = tour_matching_viewer_contract()
    for bad in (
        {"frame_index": -1},
        {"camera_view": "dolly"},
        {"appearance_preset": "wireframe"},
    ):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, {"replay_file": "swing.npz", **bad})


def test_the_chosen_replay_gives_its_own_residual(tmp_path: Path) -> None:
    path = _write_replay(tmp_path / "swing.npz")
    filled = validate_inputs(
        tour_matching_viewer_contract(), {"replay_file": str(path), "frame_index": 1}
    )
    replay = load_replay(str(filled["replay_file"]))
    shown = MultiCandidateReplay(candidates=(("default", replay),))
    rms = shown.get_per_engine_rms(int(str(filled["frame_index"])))
    assert rms["default"] == pytest.approx(0.05)
