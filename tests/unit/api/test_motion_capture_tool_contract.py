"""Headless tool contract tests for motion_capture (Epic #17252)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("jsonschema")
pytest.importorskip("fastapi")

from fastapi import HTTPException  # noqa: E402
from jsonschema import Draft202012Validator  # noqa: E402

from src.api.routes import motion_capture  # noqa: E402
from src.api.routes import motion_capture_tool_contract as contract_mod  # noqa: E402
from src.shared.python.tool_contract import (  # noqa: E402
    InvalidToolInputsError,
    validate_inputs,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def test_motion_capture_contract_schema_no_router_and_qt_free() -> None:
    assert not hasattr(contract_mod, "router")
    contract = contract_mod.motion_capture_contract()
    assert contract.tool_id == "motion_capture"
    assert contract.title == "Motion Capture"
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; sys.modules['PyQt6'] = None; sys.modules['cv2'] = None; "
        "from src.api.routes.motion_capture_tool_contract import motion_capture_contract; "
        "assert motion_capture_contract().tool_id == 'motion_capture'"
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


def test_a_c3d_file_is_the_one_input() -> None:
    contract = contract_mod.motion_capture_contract()
    assert contract.ui_hints.fields["source_file"].control == "file"
    for name in ("swing.c3d", "SWING.C3D"):
        assert validate_inputs(contract, {"source_file": name}) == {"source_file": name}
    for refused in (
        {},
        {"source_file": ""},
        {"source_file": "swing.trc"},
        {"source_file": "swing.c3d", "source_type": "mediapipe"},
    ):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, refused)


def test_the_upload_refuses_the_same_file_names() -> None:
    upload = SimpleNamespace(filename="swing.trc")
    with pytest.raises(HTTPException) as refused:
        asyncio.run(motion_capture.upload_c3d(upload))  # type: ignore[arg-type]
    assert refused.value.status_code == 400
