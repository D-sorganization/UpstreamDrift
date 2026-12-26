"""Unit tests for the headless Shadow Tracker tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import get_args

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.shadow_tracker.service import (
    VideoImportOptions,
    WorstFrameMetric,
)
from src.shared.python.shadow_tracker.source_records import RightsStatus
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Shadow Tracker tool contract module."""
    from src.tools.shadow_tracker import tool_contract

    return tool_contract


def test_shadow_tracker_contract_imports_without_pyqt6_or_cv2() -> None:
    """Importing tool_contract and building the contract never imports PyQt6 or cv2."""
    probe = (
        "import sys\n"
        "from pathlib import Path\n"
        "class _Block:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname in ('PyQt6', 'cv2') or fullname.startswith(('PyQt6.', 'cv2.')):\n"
        "            raise ImportError(f'blocked {fullname}')\n"
        "sys.meta_path.insert(0, _Block())\n"
        f"root = Path({str(_REPO_ROOT)!r}).resolve()\n"
        "sys.path.insert(0, str(root))\n"
        "import src.tools.shadow_tracker.tool_contract as mod\n"
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__\n"
        "contract = mod.shadow_tracker_contract()\n"
        "assert contract.tool_id == 'shadow_tracker'\n"
        "blocked = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m in ('PyQt6', 'cv2') or m.startswith(('PyQt6.', 'cv2.'))\n"
        ")\n"
        "assert not blocked, blocked\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_shadow_tracker_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.shadow_tracker_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "shadow_tracker"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("shadow_tracker") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "session_bundle",
        "worst_frame_report",
        "fit_trajectory",
    )
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)
    assert "video_path" not in props
    assert "bundle_path" not in props


def test_shadow_tracker_defaults_round_trip_to_video_import_options() -> None:
    """Validated defaults round-trip cleanly into VideoImportOptions with enum parity."""
    mod = _load_contract_module()
    contract = mod.shadow_tracker_contract()

    resolved = validate_inputs(contract, {})
    assert set(resolved) == set(ordered_fields(contract))

    opts = VideoImportOptions(
        camera_id=str(resolved["camera_id"]),
        subject_id=str(resolved["subject_id"]),
        max_frames=(
            None
            if resolved["max_frames"] is None
            else int(resolved["max_frames"])  # type: ignore[arg-type]
        ),
        rights_status=resolved["rights_status"],  # type: ignore[arg-type]
        rights_note=str(resolved["rights_note"]),
    )
    assert opts.camera_id == "camera-001"
    assert opts.subject_id == "subject-001"
    assert opts.max_frames is None
    assert opts.rights_status == "unknown"
    assert resolved["worst_frame_metric"] == "mask_coverage"

    props = contract.input_schema["properties"]
    assert isinstance(props, dict)
    assert props["rights_status"]["enum"] == list(get_args(RightsStatus))
    assert props["worst_frame_metric"]["enum"] == list(get_args(WorstFrameMetric))


def test_shadow_tracker_rejects_invalid_inputs() -> None:
    """Unknown fields, invalid enums, out-of-range ints, and non-positive/NaN floats fail closed."""
    mod = _load_contract_module()
    contract = mod.shadow_tracker_contract()

    for bad_input, match in (
        ({"surprise_field": True}, "surprise_field"),
        ({"video_path": "/etc/passwd"}, "video_path"),
        ({"bundle_path": "/tmp/foo.bundle"}, "bundle_path"),
        ({"rights_status": "public_domain"}, "rights_status"),
        ({"worst_frame_metric": "iou"}, "worst_frame_metric"),
        ({"max_frames": -1}, "max_frames"),
        ({"worst_frame_top_n": 0}, "worst_frame_top_n"),
        ({"candidate_count": 0}, "candidate_count"),
        ({"budget_seconds": 0.0}, "budget_seconds"),
        ({"budget_seconds": -5.0}, "budget_seconds"),
        ({"budget_seconds": float("nan")}, "budget_seconds"),
        ({"budget_seconds": float("inf")}, "budget_seconds"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, bad_input)
