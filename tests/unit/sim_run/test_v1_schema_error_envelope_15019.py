"""Agent API v1 request validation and error envelope contract (Refs #15019)."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from src.sim_run.v1_envelope import (
    AGENT_API_VERSION,
    ErrorCode,
    McpContractError,
    admit_engine,
    admit_tool,
    build_v1_error_envelope,
    build_v1_success_envelope,
    is_retryable,
    serialize_v1_envelope_json,
    validate_v1_request,
)

pytestmark = pytest.mark.unit


def _request(**params: object) -> dict[str, object]:
    return {
        "api_version": AGENT_API_VERSION,
        "request_id": "req-1",
        "tool_name": "sim_step",
        "params": params,
    }


def test_v1_request_accepts_canonical_payload() -> None:
    req = validate_v1_request(_request(timestep_s=0.01, steps=5, offset_m=-0.0))
    assert req.api_version == "v1"
    assert req.tool_name == "sim_step"
    assert req.params["offset_m"] == 0.0
    assert math.copysign(1.0, req.params["offset_m"]) == 1.0


def test_v1_request_rejects_wrong_version_and_extra_fields() -> None:
    raw = _request()
    raw["api_version"] = "v0"
    with pytest.raises(McpContractError) as exc_ver:
        validate_v1_request(raw)
    assert exc_ver.value.code is ErrorCode.UNSUPPORTED_API_VERSION

    raw = _request()
    raw["unexpected_key"] = 123
    with pytest.raises(McpContractError) as exc_extra:
        validate_v1_request(raw)
    assert exc_extra.value.code is ErrorCode.INVALID_REQUEST
    assert "unexpected_key" in exc_extra.value.field_path


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("request_id", ""),
        ("request_id", "bad id with spaces"),
        ("tool_name", "Sim_Step"),
        ("params", [1, 2]),
    ],
)
def test_v1_request_rejects_malformed_fields(field: str, value: object) -> None:
    raw = _request()
    raw[field] = value
    with pytest.raises(McpContractError) as exc_info:
        validate_v1_request(raw)
    assert exc_info.value.code is ErrorCode.INVALID_REQUEST
    assert exc_info.value.field_path == field


def test_v1_request_rejects_non_mapping_and_missing_keys() -> None:
    with pytest.raises(McpContractError) as exc_type:
        validate_v1_request([])  # type: ignore[arg-type]
    assert exc_type.value.code is ErrorCode.INVALID_REQUEST
    raw = _request()
    del raw["params"]
    with pytest.raises(McpContractError) as exc_missing:
        validate_v1_request(raw)
    assert exc_missing.value.field_path == "params"


@pytest.mark.parametrize(
    "bad_value",
    [True, False, np.bool_(True), float("nan"), float("inf"), float("-inf")],
)
def test_v1_request_rejects_bool_and_nonfinite_before_coercion(
    bad_value: object,
) -> None:
    with pytest.raises(McpContractError) as exc_info:
        validate_v1_request(_request(timestep_s=bad_value, duration_s=0.1))
    assert exc_info.value.code is ErrorCode.NUMERIC_HYGIENE_VIOLATION
    assert exc_info.value.field_path == "params.timestep_s"


def test_v1_request_reports_nested_numeric_path() -> None:
    with pytest.raises(McpContractError) as exc_info:
        validate_v1_request(_request(state={"q_rad": [0.1, float("nan")]}))
    assert exc_info.value.field_path == "params.state.q_rad[1]"


def test_admission_fails_closed_for_unknown_tool_and_engine() -> None:
    assert admit_tool("sim_step", frozenset({"sim_step"})) == "sim_step"
    with pytest.raises(McpContractError) as exc_tool:
        admit_tool("sim_jump", frozenset({"sim_step"}))
    assert exc_tool.value.code is ErrorCode.UNKNOWN_TOOL
    assert exc_tool.value.field_path == "tool_name"

    assert admit_engine("mujoco") == "mujoco"
    with pytest.raises(McpContractError) as exc_engine:
        admit_engine("myosuite")
    assert exc_engine.value.code is ErrorCode.UNSUPPORTED_ENGINE
    assert exc_engine.value.field_path == "params.engine_type"


def test_retry_classification_is_deterministic() -> None:
    non_retryable = {
        ErrorCode.UNSUPPORTED_API_VERSION,
        ErrorCode.INVALID_REQUEST,
        ErrorCode.NUMERIC_HYGIENE_VIOLATION,
        ErrorCode.UNKNOWN_TOOL,
        ErrorCode.UNSUPPORTED_ENGINE,
    }
    for code in ErrorCode:
        assert is_retryable(code) is (code not in non_retryable)


def test_v1_error_envelope_deterministic_json_and_sha256() -> None:
    kwargs = {
        "request_id": "req-err-42",
        "code": ErrorCode.UNSUPPORTED_ENGINE,
        "message": "Engine 'myosuite' is not registered in EngineType.",
        "field_path": "params.engine_type",
    }
    err_a = build_v1_error_envelope(
        **kwargs, details={"requested_engine": "myosuite", "offset_s": -0.0}
    )
    err_b = build_v1_error_envelope(
        **kwargs, details={"offset_s": 0.0, "requested_engine": "myosuite"}
    )
    assert err_a.ok is False
    assert err_a.result is None
    assert err_a.error is not None
    assert err_a.error.code is ErrorCode.UNSUPPORTED_ENGINE
    assert err_a.error.retryable is False

    json_a = serialize_v1_envelope_json(err_a)
    assert json_a == serialize_v1_envelope_json(err_b)
    assert "-0.0" not in json_a

    parsed = json.loads(json_a)
    assert parsed["api_version"] == "v1"
    assert parsed["payload_sha256"] == err_a.payload_sha256
    body = {k: v for k, v in parsed.items() if k != "payload_sha256"}
    expected = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()
    assert parsed["payload_sha256"] == expected


@pytest.mark.parametrize(
    "leaky",
    [
        "Traceback (most recent call last): boom",
        "failed reading C:\\Users\\someone\\secret.json",
        "failed reading /home/someone/secret.json",
        "bad\x00char",
    ],
)
def test_v1_error_envelope_rejects_leaky_metadata(leaky: str) -> None:
    with pytest.raises(McpContractError) as exc_msg:
        build_v1_error_envelope(
            request_id="req-x", code=ErrorCode.EXECUTION_FAILED, message=leaky
        )
    assert exc_msg.value.field_path == "error.message"
    with pytest.raises(McpContractError) as exc_details:
        build_v1_error_envelope(
            request_id="req-x",
            code=ErrorCode.EXECUTION_FAILED,
            message="failed",
            details={"where": leaky},
        )
    assert exc_details.value.field_path == "error.details.where"


def test_v1_success_envelope_canonical_float_and_strict_json() -> None:
    env = build_v1_success_envelope(
        request_id="req-ok-7",
        tool_name="sim_step",
        result={"sim_time_s": 0.05, "residual_m": -0.0, "steps": 5},
    )
    assert env.ok is True
    assert env.error is None
    assert env.result is not None
    assert math.isclose(env.result["sim_time_s"], 0.05, rel_tol=0.0, abs_tol=1e-15)
    raw_json = serialize_v1_envelope_json(env)
    assert "-0.0" not in raw_json
    decoded = json.loads(raw_json)
    assert decoded["ok"] is True
    assert decoded["error"] is None
    assert decoded["result"]["residual_m"] == 0.0
    assert len(decoded["payload_sha256"]) == 64


def test_v1_success_envelope_fails_closed_on_nan_in_result() -> None:
    with pytest.raises(McpContractError) as exc_info:
        build_v1_success_envelope(
            request_id="req-nan-9",
            tool_name="sim_step",
            result={"energy_j": float("nan")},
        )
    assert exc_info.value.code is ErrorCode.NUMERIC_HYGIENE_VIOLATION
    assert exc_info.value.field_path == "result.energy_j"
