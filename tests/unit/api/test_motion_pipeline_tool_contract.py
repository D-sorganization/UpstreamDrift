"""Unit tests for the headless motion_pipeline tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from src.shared.python.motion_pipeline.orchestrator import (
    AdapterOverride,
    MotionPipeline,
    PipelineConfig,
)
from src.shared.python.motion_pipeline.sources.registry import registered_adapters
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContractRegistry,
    validate_against_manifest,
    validate_inputs,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _defaults(contract: Any) -> dict[str, Any]:
    return {"source_file": "swing.trc"} | {
        name: prop["default"]
        for name, prop in contract.input_schema["properties"].items()
        if "default" in prop
    }


def test_motion_pipeline_tool_contract_imports_without_qt_or_cv2() -> None:
    expected = (
        REPO_ROOT / "src" / "api" / "routes" / "motion_pipeline_tool_contract.py"
    ).resolve()
    probe = (
        "import sys\n"
        "from pathlib import Path\n"
        f"root = Path({str(REPO_ROOT)!r}).resolve()\n"
        f"expected = Path({str(expected)!r}).resolve()\n"
        "vendor_src = root / 'vendor' / 'ud-tools' / 'src'\n"
        "if vendor_src.is_dir():\n"
        "    sys.path.insert(0, str(vendor_src))\n"
        "sys.path.insert(0, str(root))\n"
        "sys.modules['PyQt6'] = None\n"
        "sys.modules['PyQt6.QtWidgets'] = None\n"
        "sys.modules['cv2'] = None\n"
        "from src.api.routes import motion_pipeline_tool_contract as tc\n"
        "if hasattr(tc, 'router'):\n"
        "    raise SystemExit('unexpected router attribute')\n"
        "actual = Path(tc.__file__).resolve()\n"
        "if actual != expected:\n"
        "    raise SystemExit(f'{actual} != {expected}')\n"
        "c = tc.motion_pipeline_contract()\n"
        "if c.tool_id != 'motion_pipeline':\n"
        "    raise SystemExit(c.tool_id)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_motion_pipeline_contract_matches_manifest_registry_and_schema() -> None:
    from src.api.routes import motion_pipeline_tool_contract as tc

    assert not hasattr(tc, "router")
    contract = tc.motion_pipeline_contract()
    assert contract.tool_id == "motion_pipeline"
    validate_against_manifest(contract)

    registry = ToolContractRegistry()
    registry.register(contract)
    assert registry.get("motion_pipeline").tool_id == "motion_pipeline"

    envelope_schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(contract.model_dump(mode="json"), envelope_schema)

    props = contract.input_schema["properties"]
    assert "matching_model_urdf" not in props
    expected_formats = {"auto", "passthrough"} | {
        cls.format_name.lower() for cls in registered_adapters()
    }
    assert set(props["source_format"]["enum"]) == expected_formats


def test_motion_pipeline_defaults_and_all_enums_round_trip_pipeline_config() -> None:
    from src.api.routes.motion_pipeline_tool_contract import (
        build_pipeline_config,
        motion_pipeline_contract,
    )

    contract = motion_pipeline_contract()
    defaults = _defaults(contract)
    cfg = build_pipeline_config(validate_inputs(contract, defaults))
    assert cfg == PipelineConfig(adapter=AdapterOverride(format="auto"))

    props = contract.input_schema["properties"]
    for key in ("source_format", "ik_backend", "matching_backend"):
        values = props[key]["enum"]
        assert values
        for val in values:
            built = build_pipeline_config(
                validate_inputs(contract, {**defaults, key: val})
            )
            assert isinstance(built, PipelineConfig)


def test_motion_pipeline_contract_needs_a_capture_file() -> None:
    from src.api.routes.motion_pipeline_tool_contract import motion_pipeline_contract

    contract = motion_pipeline_contract()
    assert contract.ui_hints.fields["source_file"].control == "file"
    for values in ({}, {"source_file": " "}):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, values)


def test_motion_pipeline_offers_no_backend_the_orchestrator_refuses() -> None:
    from src.api.routes.motion_pipeline_tool_contract import (
        build_pipeline_config,
        motion_pipeline_contract,
    )

    contract = motion_pipeline_contract()
    nothing: Any = None
    for backend in contract.input_schema["properties"]["ik_backend"]["enum"]:
        config = build_pipeline_config({**_defaults(contract), "ik_backend": backend})
        result = MotionPipeline(config)._run_inverse_kinematics(nothing, nothing)
        assert "retired" not in (result.error or "")
        assert "Unknown" not in (result.error or "")


def test_build_pipeline_config_rejects_unknown_source_format_directly() -> None:
    from src.api.routes.motion_pipeline_tool_contract import build_pipeline_config

    with pytest.raises(ValueError, match="Unknown source_format"):
        build_pipeline_config(
            {"source_file": "swing.trc", "source_format": "bogus_format"}
        )


@pytest.mark.parametrize(
    "override",
    [
        {"source_format": "unknown_format_xyz"},
        {"ik_backend": "bogus_ik"},
        {"matching_backend": "bogus_matcher"},
        {"ik_backend": "opensim"},
        {"matching_backend": "pink"},
        {"matching_backend": "pinocchio"},
        {"source_file": "a" * 513},
        {"source_file": 123},
        {"strict_hooks": "yes"},
        {"strict_hooks": 1},
        {"unknown_extra": 1},
    ],
)
def test_motion_pipeline_contract_fails_closed_on_invalid_inputs(
    override: dict[str, Any],
) -> None:
    from src.api.routes.motion_pipeline_tool_contract import motion_pipeline_contract

    contract = motion_pipeline_contract()
    payload = {**_defaults(contract), **override}
    with pytest.raises((InvalidToolInputsError, ValueError)):
        validate_inputs(contract, payload)
