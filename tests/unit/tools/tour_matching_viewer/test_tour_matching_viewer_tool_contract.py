"""Headless versioned tool-contract tests for tour_matching_viewer (#17252)."""

from __future__ import annotations

import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    validate_inputs,
)
from src.tools.tour_matching_viewer.core import (
    ENGINE_COLORS,
    MultiCandidateReplay,
    ReplayData,
)
from src.tools.tour_matching_viewer.tool_contract import (
    SCHEMA_VERSION,
    tour_matching_viewer_contract,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _synthetic_replay() -> ReplayData:
    time_s = np.array([0.0, 0.01], dtype=np.float64)
    coords = np.zeros((2, 3), dtype=np.float64)
    model_m = np.array(
        [[[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]], [[0.0, 0.0, 1.0], [0.1, 0.02, 1.0]]],
        dtype=np.float64,
    )
    target_m = np.array(
        [[[0.0, 0.0, 1.0], [0.1, 0.01, 1.0]], [[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]]],
        dtype=np.float64,
    )
    mask = np.ones((2, 2), dtype=np.bool_)
    return ReplayData(
        time_s=time_s,
        coordinates=coords,
        model_markers_m=model_m,
        target_markers_m=target_m,
        valid_mask=mask,
    )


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


def test_select_enums_match_engine_colors_and_viewer_options() -> None:
    contract = tour_matching_viewer_contract()
    props = contract.input_schema["properties"]
    for name, hint in contract.ui_hints.fields.items():
        if hint.control == "select":
            enum_vals = props[name].get("enum")
            assert isinstance(enum_vals, list) and len(enum_vals) > 0, name
    assert props["engine_name"]["enum"] == list(ENGINE_COLORS)


def test_bounds_and_enums_reject_invalid_inputs() -> None:
    contract = tour_matching_viewer_contract()
    for bad in (
        {"frame_index": -1},
        {"engine_name": "unknown_engine"},
        {"camera_view": "dolly"},
        {"appearance_preset": "wireframe"},
    ):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, bad)


def test_defaults_and_all_enums_round_trip_through_multi_candidate_replay() -> None:
    contract = tour_matching_viewer_contract()
    replay = _synthetic_replay()
    props = contract.input_schema["properties"]

    filled_default = validate_inputs(contract, {})
    default_engine = str(filled_default["engine_name"])
    default_rms = MultiCandidateReplay(
        candidates=((default_engine, replay),)
    ).get_per_engine_rms(int(filled_default["frame_index"]))
    assert math.isfinite(default_rms[default_engine])
    assert default_rms[default_engine] >= 0.0

    for engine, cam, preset in itertools.product(
        ENGINE_COLORS,
        props["camera_view"]["enum"],
        props["appearance_preset"]["enum"],
    ):
        filled = validate_inputs(
            contract,
            {
                "engine_name": engine,
                "camera_view": cam,
                "appearance_preset": preset,
                "frame_index": 1,
                "show_residual_vectors": True,
            },
        )
        rms = MultiCandidateReplay(
            candidates=((str(filled["engine_name"]), replay),)
        ).get_per_engine_rms(int(filled["frame_index"]))
        assert engine in rms
        assert math.isfinite(rms[engine]) and rms[engine] >= 0.0
