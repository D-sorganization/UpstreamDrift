"""A3 job ownership, download and progress contracts with synthetic clients."""

from __future__ import annotations

import json
from collections.abc import Iterator
from ipaddress import ip_network
from unittest.mock import Mock, patch

import httpx
import pytest
from src.api.routes.bunker_workbench_jobs import JOB_POOL
from src.api.tailnet_access import build_ingress
from src.api.tailnet_jobs import create_job_backend
from starlette.testclient import TestClient

pytestmark = pytest.mark.unit
ORIGIN = "https://192.0.2.1"
ROOT = "/api/v1/jobs"
REQUEST = {"handedness": "right", "design": {"name": "A", "grind_preset": "sm9_58_m"}}


def _client(whois: Mock) -> TestClient:
    app = build_ingress(
        create_job_backend(whois=whois),
        origin=ORIGIN,
        logins=frozenset({"alice", "bob", "gross"}),
        whois=whois,
    )
    return TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 45210))


def _headers(login: str) -> dict[str, str]:
    return {
        "Tailscale-User-Login": login,
        "X-Forwarded-For": str(ip_network("100.64.0.0/10")[1]),
        "Origin": ORIGIN,
    }


def test_no_identity_from_direct_backend_headers() -> None:
    """Even an allowlisted header cannot substitute for verified state."""
    client = TestClient(create_job_backend(whois=Mock(return_value="alice")))
    response = client.post(ROOT + "/evaluate", json=REQUEST, headers=_headers("alice"))
    assert response.status_code == 403


def test_owner_can_reconnect_and_collect_only_their_result() -> None:
    """A real bounded job must remain invisible to a second confirmed login."""
    whois = Mock(return_value="alice")
    with _client(whois) as client:
        alice = _headers("alice")
        accepted = client.post(ROOT + "/evaluate", headers=alice, json=REQUEST)
        assert accepted.status_code == 202, accepted.text
        job_id = accepted.json()["job_id"]
        path = f"{ROOT}/{job_id}"
        assert JOB_POOL.drain(60)
        whois.return_value = "bob"
        for suffix in ("", "/artifact", "/events"):
            response = client.get(path + suffix, headers=_headers("bob"))
            assert response.status_code == 404
            assert response.headers.get("cache-control") == "no-store"
            assert job_id not in response.text
        assert client.post(path + "/cancel", headers=_headers("bob")).status_code == 404
        whois.return_value = "alice"
        status = client.get(path, headers=alice)
        assert status.json()["status"] == "completed", status.text
        assert "result" not in status.json()
        for _ in range(2):
            stream = client.get(path + "/events", headers=alice)
            assert stream.headers["content-type"].startswith("text/event-stream")
            assert stream.headers["cache-control"] == "no-store"
            assert "completed" in stream.text and "record" not in stream.text
        artifact = client.get(path + "/artifact", headers=alice)
        assert artifact.headers["cache-control"] == "no-store"
        assert "attachment" in artifact.headers["content-disposition"]
        assert artifact.json()["job_id"] == job_id
        assert artifact.json()["input_digest"] == accepted.json()["input_digest"]
        assert artifact.json()["record"]
        with patch("src.api.task_manager.TaskManager.TTL_SECONDS", -1):
            for suffix in ("", "/artifact", "/events"):
                expired = client.get(path + suffix, headers=alice)
                assert expired.status_code == 404


@pytest.mark.parametrize(
    "lost", [None, "bob", OSError(), "groß", httpx.ReadTimeout("unavailable")]
)
def test_stream_stops_on_revocation_and_unfinished_job_has_no_artifact(
    monkeypatch: pytest.MonkeyPatch,
    lost: object,
) -> None:
    """Do not emit another frame once the daemon withdraws the identity."""
    monkeypatch.setattr(
        JOB_POOL, "start", lambda job_id, work: JOB_POOL.release(job_id)
    )
    whois = Mock(return_value="gross")
    with _client(whois) as client:
        headers = _headers("gross")
        job = client.post(ROOT + "/evaluate", headers=headers, json=REQUEST).json()
        path = f"{ROOT}/{job['job_id']}"
        waiting = client.get(path + "/artifact", headers=headers)
        assert waiting.status_code == 404
        assert waiting.headers.get("cache-control") == "no-store"
        whois.side_effect = ["gross", "GROSS", lost, None]
        stream = client.get(path + "/events", headers=headers)
        assert stream.text.count("data:") == 1
        assert "pending" in stream.text
        whois.side_effect = None
        cancel = client.post(path + "/cancel", headers=headers)
        assert cancel.json()["status"] == "cancelled"
        assert client.get(path + "/artifact", headers=headers).status_code == 404


@pytest.mark.parametrize("lost", [None, "bob", httpx.ReadTimeout("unavailable")])
def test_submission_rechecks_login_after_reading_input(lost: object) -> None:
    """The login confirmed at header time may change during a slow upload."""
    whois = Mock(return_value="alice")

    def upload() -> Iterator[bytes]:
        assert whois.called
        yield b" "
        whois.side_effect = [lost]
        yield json.dumps(REQUEST).encode()

    with _client(whois) as client, patch.object(JOB_POOL, "try_reserve") as reserve:
        reserve.return_value = False
        response = client.post(
            ROOT + "/evaluate",
            headers={**_headers("alice"), "Content-Type": "application/json"},
            content=upload(),
        )
        assert response.status_code == 403
        reserve.assert_not_called()


@pytest.mark.parametrize("lost", [None, "bob", httpx.ReadTimeout("unavailable")])
@pytest.mark.parametrize("suffix", ["", "/artifact"])
def test_read_requires_current_login_after_rendering(lost: object, suffix: str) -> None:
    """Withhold prepared progress and downloads if the requester lost access."""
    from starlette.responses import JSONResponse

    whois = Mock(return_value="alice")
    render = JSONResponse.render

    def revoke_on_render(response: JSONResponse, content: object) -> bytes:
        body = render(response, content)
        if content == expected:
            whois.side_effect = [lost]
        return body

    progress = {
        "job_id": "job",
        "input_digest": "private digest",
        "status": "completed",
        "progress_percent": 100,
    }
    result = {"record": "private result"}
    expected = result if suffix else progress
    with (
        _client(whois) as client,
        patch(
            "src.api.tailnet_jobs.jobs.get_job",
            return_value={**progress, "result": result},
        ),
        patch.object(JSONResponse, "render", revoke_on_render),
    ):
        response = client.get(ROOT + "/job" + suffix, headers=_headers("alice"))
        assert response.status_code == 403
        assert "private" not in response.text
        assert "content-disposition" not in response.headers
        assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("lost", [None, "bob", httpx.ReadTimeout("unavailable")])
def test_cancel_requires_current_login_before_mutation(lost: object) -> None:
    """A cancellation dispatched after revocation must leave the job pending."""
    whois = Mock(return_value="alice")
    headers = _headers("alice")
    with (
        _client(whois) as client,
        patch.object(JOB_POOL, "start", lambda job_id, work: JOB_POOL.release(job_id)),
    ):
        job = client.post(ROOT + "/evaluate", headers=headers, json=REQUEST).json()
        path = f"{ROOT}/{job['job_id']}"
        whois.side_effect = ["alice", lost]
        denied = client.post(path + "/cancel", headers=headers)
        whois.side_effect = None
        assert denied.status_code == 403
        assert client.get(path, headers=headers).json()["status"] == "pending"
        assert (
            client.post(path + "/cancel", headers=headers).json()["status"]
            == "cancelled"
        )
