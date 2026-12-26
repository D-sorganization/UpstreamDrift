"""HTTP tool contract run routes on the shared TaskManager (Issue #17332)."""

from __future__ import annotations

import sys
import threading
import time
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.api.dependencies import get_task_manager  # noqa: E402
from src.api.routes import cross_engine as cross_engine_route  # noqa: E402
from src.api.routes import tool_contract_runs as runs_route  # noqa: E402
from src.api.routes import tool_contracts as contracts_route  # noqa: E402
from src.api.routes.cross_engine_tool_contract import (  # noqa: E402
    perturbation_contract,
)
from src.api.task_manager import TaskManager, TaskStatus  # noqa: E402
from src.shared.python.tool_contract import (  # noqa: E402
    ToolRunner,
    ToolRunnerRegistry,
    input_digest,
    validate_inputs,
)

pytestmark = pytest.mark.unit

_URL = "/api/v1/tool-contracts"
_RUNS_URL = f"{_URL}/perturbation_analysis/runs"
_STUDY_INPUTS: dict[str, Any] = {
    "engines": ["pendulum_stub"],
    "allow_stub_substitution": True,
    "t_end": 0.2,
    "dt": 0.02,
    "noise_amplitude": 0.05,
    "n_trials": 3,
    "seed": 7,
}


def _make_app(tm: TaskManager) -> TestClient:
    app = FastAPI()
    app.dependency_overrides[get_task_manager] = lambda: tm
    app.include_router(contracts_route.router, prefix="/api/v1")
    app.include_router(runs_route.router, prefix="/api/v1")
    app.include_router(cross_engine_route.router, prefix="/api/v1")
    return TestClient(app)


def _poll_until_terminal(
    client: TestClient, url: str, *, timeout_s: float = 10.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(url)
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("completed", "failed", "cancelled"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"Run at {url} did not settle within {timeout_s}s")


def test_perturbation_run_matches_cross_engine_route_for_same_seed() -> None:
    pytest.importorskip("jsonschema")
    tm = TaskManager()
    client = _make_app(tm)

    direct = client.post(
        "/api/v1/analysis/cross-engine",
        json={
            "engines": _STUDY_INPUTS["engines"],
            "allow_stub_substitution": _STUDY_INPUTS["allow_stub_substitution"],
            "config": {
                k: _STUDY_INPUTS[k]
                for k in ("t_end", "dt", "noise_amplitude", "n_trials", "seed")
            },
        },
    )
    assert direct.status_code == 200
    direct_task_id = direct.json()["task_id"]
    direct_status = client.get(f"/api/v1/analysis/cross-engine/status/{direct_task_id}")
    assert direct_status.status_code == 200
    expected_study = direct_status.json()["result"]

    contract = perturbation_contract()
    filled = validate_inputs(contract, _STUDY_INPUTS)
    expected_digest = input_digest(contract, filled)

    submit = client.post(_RUNS_URL, json={"inputs": _STUDY_INPUTS})
    assert submit.status_code == 202
    submitted = submit.json()
    run_id = submitted["run_id"]
    assert submitted["tool_id"] == "perturbation_analysis"
    assert submitted["input_digest"] == expected_digest
    assert submitted["status"] in ("pending", "running", "completed")

    settled = _poll_until_terminal(client, f"{_RUNS_URL}/{run_id}")
    assert settled["status"] == "completed"
    assert settled["progress_percent"] == 100.0
    assert settled["error"] is None
    assert settled["results"] == {
        "run_id": run_id,
        "input_digest": expected_digest,
        "data": {"study": expected_study},
    }
    assert tm.exists(run_id)


def test_unknown_tool_is_404_and_contract_without_runner_is_409() -> None:
    tm = TaskManager()
    client = _make_app(tm)

    unknown = client.post(f"{_URL}/ghost/runs", json={"inputs": {}})
    assert unknown.status_code == 404
    assert tm.active_count() == 0

    no_runner = client.post(
        f"{_URL}/swing_report_package/runs",
        json={"inputs": {"bundle": "a.npz", "out": "b", "checked": ["case_total"]}},
    )
    assert no_runner.status_code == 409
    assert tm.active_count() == 0


def test_invalid_inputs_return_422_and_never_create_a_task() -> None:
    pytest.importorskip("jsonschema")
    tm = TaskManager()
    client = _make_app(tm)

    bad = client.post(_RUNS_URL, json={"inputs": {"ghost": 1}})
    assert bad.status_code == 422
    assert bad.json()["detail"]["code"] == "invalid_tool_inputs"
    assert tm.active_count() == 0

    bad_window = client.post(
        _RUNS_URL, json={"inputs": _STUDY_INPUTS | {"t_end": 0.1, "dt": 0.2}}
    )
    assert bad_window.status_code == 422
    assert tm.active_count() == 0


def test_saturated_task_manager_returns_429() -> None:
    pytest.importorskip("jsonschema")
    tm = TaskManager(max_concurrent=1)
    tm.admit_active("existing-active-job", {"status": TaskStatus.RUNNING.value})
    client = _make_app(tm)

    resp = client.post(_RUNS_URL, json={"inputs": _STUDY_INPUTS})
    assert resp.status_code == 429
    assert tm.in_flight_count() == 1


def test_get_returns_404_for_unknown_or_other_tools_run() -> None:
    pytest.importorskip("jsonschema")
    tm = TaskManager()
    client = _make_app(tm)

    assert client.get(f"{_RUNS_URL}/not-a-uuid").status_code == 404
    assert (
        client.get(f"{_RUNS_URL}/00000000-0000-0000-0000-000000000000").status_code
        == 404
    )

    submit = client.post(_RUNS_URL, json={"inputs": _STUDY_INPUTS})
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]
    _poll_until_terminal(client, f"{_RUNS_URL}/{run_id}")

    other_tool = client.get(f"{_URL}/swing_report_package/runs/{run_id}")
    assert other_tool.status_code == 404


def test_failed_runner_records_failed_status_with_error_and_no_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("jsonschema")
    failing_registry = ToolRunnerRegistry(contracts_route._REGISTRY)
    failing_registry.register(
        "perturbation_analysis",
        lambda: ToolRunner(
            runner_id="failing_test_runner",
            result_kinds=("study",),
            invoke=lambda _inputs, _contract: (_ for _ in ()).throw(
                RuntimeError("boom from runner")
            ),
        ),
    )
    monkeypatch.setattr(runs_route, "_RUNNER_REGISTRY", failing_registry)

    tm = TaskManager()
    client = _make_app(tm)
    submit = client.post(_RUNS_URL, json={"inputs": _STUDY_INPUTS})
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    settled = _poll_until_terminal(client, f"{_RUNS_URL}/{run_id}")
    assert settled["status"] == "failed"
    assert settled["results"] is None
    assert "boom from runner" in settled["error"]


def test_cancel_active_run_and_reject_cancel_on_completed_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("jsonschema")
    gate = threading.Event()
    started = threading.Event()
    slow_registry = ToolRunnerRegistry(contracts_route._REGISTRY)

    def _slow(_inputs: Any, _contract: Any) -> dict[str, Any]:
        started.set()
        gate.wait(timeout=5.0)
        return {"study": {"done": True}}

    slow_registry.register(
        "perturbation_analysis",
        lambda: ToolRunner(
            runner_id="slow_test_runner",
            result_kinds=("study",),
            invoke=_slow,
        ),
    )
    monkeypatch.setattr(runs_route, "_RUNNER_REGISTRY", slow_registry)

    tm = TaskManager()
    client = _make_app(tm)
    submit = client.post(_RUNS_URL, json={"inputs": _STUDY_INPUTS})
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]
    assert started.wait(timeout=5.0)

    in_flight = client.get(f"{_RUNS_URL}/{run_id}").json()
    assert in_flight["results"] is None

    cancelled = client.post(f"{_RUNS_URL}/{run_id}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    assert cancelled.json()["results"] is None

    gate.set()
    time.sleep(0.05)
    after = client.get(f"{_RUNS_URL}/{run_id}").json()
    assert after["status"] == "cancelled"
    assert after["results"] is None

    # Settled run refuses cancellation with 409 via cancel_unsettled_job.
    tm.admit_active(
        "11111111-1111-1111-1111-111111111111",
        {
            "status": TaskStatus.COMPLETED.value,
            "kind": "tool-contract/perturbation_analysis",
            "tool_id": "perturbation_analysis",
            "digest": "abc",
            "progress": 100.0,
            "result": {
                "run_id": "11111111-1111-1111-1111-111111111111",
                "input_digest": "abc",
                "data": {"study": {}},
            },
        },
    )
    conflict = client.post(f"{_RUNS_URL}/11111111-1111-1111-1111-111111111111/cancel")
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "job_not_cancellable"


def test_missing_jsonschema_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    tm = TaskManager()
    client = _make_app(tm)
    monkeypatch.setitem(sys.modules, "jsonschema", None)
    resp = client.post(_RUNS_URL, json={"inputs": _STUDY_INPUTS})
    assert resp.status_code == 503
    assert tm.active_count() == 0
