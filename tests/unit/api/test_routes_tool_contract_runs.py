"""Running a contracted tool over HTTP (Issue #17332 / Epic #17252)."""

from __future__ import annotations

import sys
import uuid
from typing import Any
from unittest.mock import Mock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.dependencies import get_task_manager
from src.api.routes import cross_engine, tool_contract_runs, tool_contracts
from src.api.routes import cross_engine_tool_contract as tool
from src.api.task_manager import TaskManager
from src.shared.python import tool_contract as tc

pytest.importorskip("jsonschema")
pytestmark = pytest.mark.unit

_CONTRACT = tool.perturbation_contract()
_KIND = "tool-contract/perturbation_analysis"
_URL = "/api/v1/tool-contracts"
_RUNS = f"{_URL}/perturbation_analysis/runs"
_SMALL = {"engines": ["pendulum_stub"], "n_trials": 3, "t_end": 0.1, "seed": 7}


@pytest.fixture
def tm() -> TaskManager:
    """Return an empty task manager with room for two active tasks."""
    return TaskManager(max_concurrent=2)


@pytest.fixture
def client(tm: TaskManager) -> TestClient:
    """Return a client whose background tasks end before a POST returns."""
    app = FastAPI()
    for module in (tool_contracts, tool_contract_runs, cross_engine):
        app.include_router(module.router, prefix="/api/v1")
    app.dependency_overrides[get_task_manager] = lambda: tm
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace the perturbation runner with a fake one."""
    runner = Mock(return_value={"study": {}})
    runners = tc.ToolRunnerRegistry(tc.ToolContractRegistry([_CONTRACT]))
    runners.register(_CONTRACT.tool_id, runner)
    monkeypatch.setattr(tool_contracts, "RUNNERS", runners)
    return runner


def _plant(tm: TaskManager, run_id: str = "", kind: str = _KIND) -> str:
    """Admit a pending task that no worker will run, and return its id."""
    run_id = run_id or str(uuid.uuid4())
    task = {"status": "pending", "kind": kind, "progress": 0.0, "digest": "d"}
    tm.admit_active(run_id, task)
    return run_id


def _settled(client: TestClient) -> dict[str, Any]:
    """Submit a small run and return its settled state."""
    run = client.post(_RUNS, json={"inputs": _SMALL}).json()
    return client.get(f"{_RUNS}/{run['run_id']}").json()


def _refusal(response: Any) -> tuple[int, str]:
    return response.status_code, response.json()["detail"]["code"]


@pytest.mark.parametrize("given", [_SMALL, {}], ids=["small", "defaults"])
def test_run_matches_old_route(client: TestClient, tm: TaskManager, given: Any) -> None:
    inputs = tc.validate_inputs(_CONTRACT, given)
    submitted = client.post(_RUNS, json={"inputs": given})
    run_id, digest = submitted.json()["run_id"], tc.input_digest(_CONTRACT, inputs)
    run = {"run_id": run_id, "tool_id": "perturbation_analysis", "status": "pending"}
    run |= {"progress_percent": 0.0, "input_digest": digest}
    run |= {"error": None, "results": None}
    assert (submitted.status_code, submitted.json()) == (202, run)
    url = "/api/v1/analysis/cross-engine"
    old = client.post(url, json=tool.study_request(inputs)).json()
    results = {"study": client.get(f"{url}/status/{old['task_id']}").json()["result"]}
    assert results["study"]["config"].items() <= inputs.items()
    run |= {"status": "completed", "progress_percent": 100.0, "results": results}
    assert client.get(f"{_RUNS}/{run_id}").json() == run
    stored = {"run_id": run_id, "input_digest": digest, "results": results}
    assert (tm[run_id]["kind"], tm[run_id]["result"]) == (_KIND, stored)


@pytest.mark.parametrize("wrong", [{}, {"run_id": "x"}, {"input_digest": "x"}])
def test_misnamed_result_fails(client: TestClient, tm: TaskManager, wrong: Any) -> None:
    run_id = _plant(tm)
    named = {"run_id": run_id, "input_digest": "d"} | wrong
    tm.mark_completed(run_id, named | {"results": {}})
    assert client.get(f"{_RUNS}/{run_id}").status_code == (500 if wrong else 200)


def test_refusals_in_order_leave_no_task(client: TestClient, tm: TaskManager) -> None:
    planted = [_plant(tm), _plant(tm)]  # Full, so 429 must come last.
    good, bad = {"inputs": _SMALL}, {"inputs": {"n_trials": 0, "ghost": 1}}
    unknown = client.post(f"{_URL}/ghost/runs", json=bad)
    assert unknown.status_code == 404
    assert unknown.json() == client.get(f"{_URL}/ghost").json()
    no_runner = client.post(f"{_URL}/swing_report_package/runs", json=bad)
    assert _refusal(no_runner) == (409, "tool_not_runnable")
    invalid = client.post(_RUNS, json=bad)
    assert _refusal(invalid) == (422, "invalid_tool_inputs")
    checked = client.post(f"{_URL}/perturbation_analysis/validate", json=bad)
    assert invalid.json() == checked.json()
    assert _refusal(client.post(_RUNS, json=good)) == (429, "run_capacity_saturated")
    with patch.dict(sys.modules, jsonschema=None):
        assert client.post(_RUNS, json=good).status_code == 503
    assert tm.keys() == planted


_ERRORS = (ValueError, RuntimeError, ImportError, ZeroDivisionError, IndexError)
_OUTCOMES: list[Any] = [(e("swing"), f"{e.__name__}: swing") for e in _ERRORS]
_OUTCOMES += [({"ghost": 1}, "InvalidToolResultError: ")]
# A defect the worker does not expect; the run must still settle.
_OUTCOMES += [(TypeError("swing"), "the worker exited without a result")]


@pytest.mark.parametrize(("outcome", "error"), _OUTCOMES)
def test_run_fails(client: TestClient, runner: Mock, outcome: Any, error: str) -> None:
    runner.side_effect = [outcome]  # Raised if it is an exception.
    run = _settled(client)
    assert (run["status"], run["results"]) == ("failed", None)
    assert run["error"].startswith(error)
    cancelled = client.post(f"{_RUNS}/{run['run_id']}/cancel")
    assert _refusal(cancelled) == (409, "job_not_cancellable")


def test_only_a_run_of_this_tool_is_found(client: TestClient, tm: TaskManager) -> None:
    run_id = _settled(client)["run_id"]
    planted = (_plant(tm, "not-a-uuid"), _plant(tm, kind="bunker-workbench/evaluate"))
    urls = [f"{_RUNS}/{i}" for i in (uuid.uuid4(), *planted)]
    for url in (*urls, f"{_URL}/swing_report_package/runs/{run_id}"):
        for response in (client.get(url), client.post(f"{url}/cancel")):
            assert _refusal(response) == (404, "run_not_found"), url
    assert {tm[i]["status"] for i in planted} == {"pending"}


def test_cancel_twice_and_after_completion(client: TestClient, tm: TaskManager) -> None:
    url = f"{_RUNS}/{_plant(tm)}/cancel"
    first, second = client.post(url), client.post(url)
    assert (first.status_code, first.json()["status"]) == (200, "cancelled")
    assert (second.status_code, second.json()) == (200, first.json())
    url = f"{_RUNS}/{_settled(client)['run_id']}"
    assert _refusal(client.post(f"{url}/cancel")) == (409, "job_not_cancellable")
    assert client.get(url).json()["status"] == "completed"


@pytest.mark.parametrize("started", [False, True])
def test_a_cancelled_run_has_no_result_and_never_starts(
    client: TestClient, tm: TaskManager, runner: Mock, monkeypatch: Any, started: bool
) -> None:
    runner.side_effect = lambda inputs: tm.cancel_task(*tm.keys()) and {"study": {}}
    if not started:
        admit, name = tm.admit_active, "admit_active"
        monkeypatch.setattr(tm, name, lambda *a: admit(*a) or tm.cancel_task(a[0]))
    run = _settled(client)
    assert (run["status"], run["results"]) == ("cancelled", None)
    assert runner.call_count == started
