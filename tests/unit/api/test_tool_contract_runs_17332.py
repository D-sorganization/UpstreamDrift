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
from src.api.routes import cross_engine as ce_route  # noqa: E402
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
_RUNS = f"{_URL}/perturbation_analysis/runs"
_INPUTS: dict[str, Any] = {
    "engines": ["pendulum_stub"],
    "allow_stub_substitution": True,
    "t_end": 0.2,
    "dt": 0.02,
    "noise_amplitude": 0.05,
    "n_trials": 3,
    "seed": 7,
}


def _client(tm: TaskManager) -> TestClient:
    app = FastAPI()
    app.dependency_overrides[get_task_manager] = lambda: tm
    for mod in (contracts_route, runs_route, ce_route):
        app.include_router(mod.router, prefix="/api/v1")
    return TestClient(app)


def _wait_terminal(client: TestClient, url: str) -> dict[str, Any]:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        resp = client.get(url)
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("completed", "failed", "cancelled"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"Run at {url} did not settle within 10s")


def _patch_runner(monkeypatch: pytest.MonkeyPatch, invoke: Any) -> None:
    reg = ToolRunnerRegistry(contracts_route._REGISTRY)
    reg.register(
        "perturbation_analysis", lambda: ToolRunner("test_runner", ("study",), invoke)
    )
    monkeypatch.setattr(runs_route, "_RUNNER_REGISTRY", reg)


def test_perturbation_run_matches_cross_engine_route_for_same_seed() -> None:
    pytest.importorskip("jsonschema")
    tm = TaskManager()
    client = _client(tm)
    direct = client.post(
        "/api/v1/analysis/cross-engine",
        json={
            "engines": _INPUTS["engines"],
            "allow_stub_substitution": _INPUTS["allow_stub_substitution"],
            "config": {
                k: _INPUTS[k]
                for k in ("t_end", "dt", "noise_amplitude", "n_trials", "seed")
            },
        },
    )
    assert direct.status_code == 200
    expected = client.get(
        f"/api/v1/analysis/cross-engine/status/{direct.json()['task_id']}"
    ).json()["result"]
    contract = perturbation_contract()
    digest = input_digest(contract, validate_inputs(contract, _INPUTS))
    sub = client.post(_RUNS, json={"inputs": _INPUTS})
    assert sub.status_code == 202
    s = sub.json()
    assert (s["tool_id"], s["input_digest"]) == ("perturbation_analysis", digest)
    assert s["status"] in ("pending", "running", "completed")
    settled = _wait_terminal(client, f"{_RUNS}/{s['run_id']}")
    assert (settled["status"], settled["progress_percent"], settled["error"]) == (
        "completed",
        100.0,
        None,
    )
    # The tool page looks each declared kind up in ``results`` (ToolPage.tsx).
    assert (settled["run_id"], settled["input_digest"]) == (s["run_id"], digest)
    assert list(settled["results"]) == [kind.kind for kind in contract.results]
    assert settled["results"] == {"study": expected}
    assert tm.exists(s["run_id"])


def test_unknown_tool_404_and_no_runner_409() -> None:
    tm = TaskManager()
    client = _client(tm)
    assert client.post(f"{_URL}/ghost/runs", json={"inputs": {}}).status_code == 404
    no_runner = client.post(
        f"{_URL}/swing_report_package/runs",
        json={"inputs": {"bundle": "a.npz", "out": "b", "checked": ["case_total"]}},
    )
    assert no_runner.status_code == 409 and tm.active_count() == 0


def test_invalid_inputs_422_without_task() -> None:
    pytest.importorskip("jsonschema")
    tm = TaskManager()
    client = _client(tm)
    bad = client.post(_RUNS, json={"inputs": {"ghost": 1}})
    assert (
        bad.status_code == 422 and bad.json()["detail"]["code"] == "invalid_tool_inputs"
    )
    bad_dt = client.post(_RUNS, json={"inputs": _INPUTS | {"t_end": 0.1, "dt": 0.2}})
    assert bad_dt.status_code == 422 and tm.active_count() == 0
    # "" is the validate route's name for the inputs as a whole.
    assert bad_dt.json()["detail"]["errors"] == [
        {"field": "", "message": "dt (0.2) must be strictly less than t_end (0.1)"}
    ]


def test_saturated_task_manager_returns_429() -> None:
    pytest.importorskip("jsonschema")
    tm = TaskManager(max_concurrent=1)
    tm.admit_active("existing-job", {"status": TaskStatus.RUNNING.value})
    assert _client(tm).post(_RUNS, json={"inputs": _INPUTS}).status_code == 429
    assert tm.in_flight_count() == 1


def test_get_404_for_unknown_or_other_tools_run() -> None:
    pytest.importorskip("jsonschema")
    client = _client(TaskManager())
    assert client.get(f"{_RUNS}/not-a-uuid").status_code == 404
    assert (
        client.get(f"{_RUNS}/00000000-0000-0000-0000-000000000000").status_code == 404
    )
    run_id = client.post(_RUNS, json={"inputs": _INPUTS}).json()["run_id"]
    _wait_terminal(client, f"{_RUNS}/{run_id}")
    assert client.get(f"{_URL}/swing_report_package/runs/{run_id}").status_code == 404


def test_failed_runner_sets_failed_with_error_and_no_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("jsonschema")
    _patch_runner(
        monkeypatch,
        lambda _i, _c: (_ for _ in ()).throw(RuntimeError("boom from runner")),
    )
    client = _client(TaskManager())
    run_id = client.post(_RUNS, json={"inputs": _INPUTS}).json()["run_id"]
    settled = _wait_terminal(client, f"{_RUNS}/{run_id}")
    assert settled["status"] == "failed" and settled["results"] is None
    assert "boom from runner" in settled["error"]


def test_cancel_active_and_reject_settled(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("jsonschema")
    gate, started = threading.Event(), threading.Event()

    def wait_for_release(*_: Any) -> dict[str, Any]:
        started.set()
        gate.wait(5.0)
        return {"study": {"done": True}}

    _patch_runner(monkeypatch, wait_for_release)
    tm = TaskManager()
    client = _client(tm)
    run_id = client.post(_RUNS, json={"inputs": _INPUTS}).json()["run_id"]
    assert started.wait(5.0)
    assert client.get(f"{_RUNS}/{run_id}").json()["results"] is None
    cancel = client.post(f"{_RUNS}/{run_id}/cancel")
    assert cancel.status_code == 200 and cancel.json()["status"] == "cancelled"
    gate.set()
    time.sleep(0.05)
    after = client.get(f"{_RUNS}/{run_id}").json()
    assert after["status"] == "cancelled" and after["results"] is None
    settled_id = "11111111-1111-1111-1111-111111111111"
    tm.admit_active(
        settled_id,
        {
            "status": TaskStatus.COMPLETED.value,
            "kind": "tool-contract/perturbation_analysis",
            "digest": "abc",
            "progress": 100.0,
            "result": {
                "run_id": settled_id,
                "input_digest": "abc",
                "data": {"study": {}},
            },
        },
    )
    conflict = client.post(f"{_RUNS}/{settled_id}/cancel")
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "job_not_cancellable"


def test_missing_jsonschema_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    tm = TaskManager()
    monkeypatch.setitem(sys.modules, "jsonschema", None)
    assert _client(tm).post(_RUNS, json={"inputs": _INPUTS}).status_code == 503
    assert tm.active_count() == 0


def test_unservable_study_settles_as_failed_on_shared_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("jsonschema")
    _patch_runner(monkeypatch, lambda *_: {"study": {"metrics": {1: "x"}}})
    client = _client(TaskManager())
    submission = client.post(_RUNS, json={"inputs": _INPUTS})
    assert submission.status_code == 202
    run = submission.json()
    settled = _wait_terminal(client, f"{_RUNS}/{run['run_id']}")
    assert settled["status"] == "failed" and settled["results"] is None
    assert settled["input_digest"] == run["input_digest"]
    assert "study" in settled["error"]
