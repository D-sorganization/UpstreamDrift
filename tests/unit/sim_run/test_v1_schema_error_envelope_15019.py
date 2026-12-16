"""Agent API v1 request validation and error envelope contract (Refs #15019)."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from src.sim_run import v1_envelope as v1
from src.sim_run.v1_envelope import ErrorCode

pytestmark = pytest.mark.unit
BAD_NUMBERS = [True, False, np.bool_(True), math.nan, math.inf, -math.inf]


_BASE = {"api_version": "v1", "request_id": "r-1", "tool_name": "sim_step"}
TOOLS = frozenset({"sim_step"})
LEAKS = ["Traceback (most recent call last)", r"C:\x", "/home/u", "a\x00b"]


def _request(**params: object) -> dict[str, object]:
    return {**_BASE, "params": params}


def _raises(call: Callable[[], object], code: ErrorCode, path: str) -> None:
    with pytest.raises(v1.McpContractError) as exc_info:
        call()
    assert (exc_info.value.code, exc_info.value.field_path) == (code, path)


def test_v1_request_accepts_canonical_payload() -> None:
    req = v1.validate_v1_request(_request(timestep_s=0.01, steps=5, offset_m=-0.0))
    assert (req.api_version, req.tool_name) == (v1.AGENT_API_VERSION, "sim_step")
    assert math.copysign(1.0, req.params["offset_m"]) == 1.0


@pytest.mark.parametrize(
    ("override", "code", "path"),
    [
        ({"api_version": "v0"}, ErrorCode.UNSUPPORTED_API_VERSION, "api_version"),
        ({"unexpected_key": 1}, ErrorCode.INVALID_REQUEST, "unexpected_key"),
        ({"request_id": ""}, ErrorCode.INVALID_REQUEST, "request_id"),
        ({"request_id": "bad id"}, ErrorCode.INVALID_REQUEST, "request_id"),
        ({"tool_name": "Sim_Step"}, ErrorCode.INVALID_REQUEST, "tool_name"),
        ({"params": [1, 2]}, ErrorCode.INVALID_REQUEST, "params"),
        ({"params": None}, ErrorCode.INVALID_REQUEST, "params"),
    ],
)
def test_v1_request_rejects_malformed_envelope(
    override: dict[str, object], code: ErrorCode, path: str
) -> None:
    raw = {**_request(), **override}
    _raises(lambda: v1.validate_v1_request(raw), code, path)


def test_v1_request_rejects_non_mapping_and_missing_keys() -> None:
    _raises(lambda: v1.validate_v1_request([]), ErrorCode.INVALID_REQUEST, "")  # type: ignore[arg-type]
    raw = {k: val for k, val in _request().items() if k != "params"}
    _raises(lambda: v1.validate_v1_request(raw), ErrorCode.INVALID_REQUEST, "params")


@pytest.mark.parametrize("bad", BAD_NUMBERS)
def test_v1_request_rejects_bool_and_nonfinite_before_coercion(bad: object) -> None:
    raw = _request(timestep_s=bad, state={"q_rad": [0.1, bad]})
    code = ErrorCode.NUMERIC_HYGIENE_VIOLATION
    _raises(lambda: v1.validate_v1_request(raw), code, "params.timestep_s")
    nested = _request(state={"q_rad": [0.1, bad]})
    _raises(lambda: v1.validate_v1_request(nested), code, "params.state.q_rad[1]")


def test_admission_fails_closed_for_unknown_tool_and_engine() -> None:
    assert v1.admit_tool("sim_step", TOOLS) == "sim_step"
    _raises(lambda: v1.admit_tool("x", TOOLS), ErrorCode.UNKNOWN_TOOL, "tool_name")
    assert v1.admit_engine("mujoco") == "mujoco"
    code, path = ErrorCode.UNSUPPORTED_ENGINE, "params.engine_type"
    _raises(lambda: v1.admit_engine("myosuite"), code, path)


def test_retry_classification_is_deterministic() -> None:
    retryable = {"ENGINE_UNAVAILABLE", "EXECUTION_TIMEOUT", "EXECUTION_FAILED"}
    for code in ErrorCode:
        assert v1.is_retryable(code) is (code.value in retryable)


def _error_env(message: str, details: dict[str, object]) -> v1.AgentApiV1Envelope:
    return v1.build_v1_error_envelope(
        request_id="req-err-42",
        code=ErrorCode.UNSUPPORTED_ENGINE,
        message=message,
        details=details,
    )


def test_v1_error_envelope_deterministic_json_and_sha256() -> None:
    env = _error_env("Engine 'myosuite' is not registered.", {"a": "x", "off_s": -0.0})
    twin = _error_env("Engine 'myosuite' is not registered.", {"off_s": 0.0, "a": "x"})
    assert (env.ok, env.result) == (False, None)
    assert env.error is not None and env.error.retryable is False
    text = v1.serialize_v1_envelope_json(env)
    assert text == v1.serialize_v1_envelope_json(twin)
    parsed = json.loads(text)
    assert (parsed["api_version"], parsed["error"]["code"]) == (
        "v1",
        "UNSUPPORTED_ENGINE",
    )
    body = {k: val for k, val in parsed.items() if k != "payload_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert parsed["payload_sha256"] == hashlib.sha256(canonical.encode()).hexdigest()


@pytest.mark.parametrize("leaky", LEAKS)
def test_v1_error_envelope_rejects_leaky_metadata(leaky: str) -> None:
    code = ErrorCode.INVALID_REQUEST
    _raises(lambda: _error_env(leaky, {}), code, "error.message")
    _raises(lambda: _error_env("failed", {"where": leaky}), code, "error.details.where")


def test_v1_success_envelope_canonical_float_and_strict_json() -> None:
    result = {"sim_time_s": 0.05, "residual_m": -0.0, "steps": 5}
    env = v1.build_v1_success_envelope(request_id="k", tool_name="t", result=result)
    assert (env.ok, env.error) == (True, None)
    text = v1.serialize_v1_envelope_json(env)
    assert "-0.0" not in text
    decoded = json.loads(text)
    assert decoded["result"] == {"residual_m": 0.0, "sim_time_s": 0.05, "steps": 5}
    assert decoded["error"] is None and len(decoded["payload_sha256"]) == 64


def test_v1_success_envelope_fails_closed_on_nan_in_result() -> None:
    result = {"energy_j": math.nan}
    build = partial(v1.build_v1_success_envelope, request_id="k", tool_name="t")
    _raises(
        lambda: build(result=result),
        ErrorCode.NUMERIC_HYGIENE_VIOLATION,
        "result.energy_j",
    )
