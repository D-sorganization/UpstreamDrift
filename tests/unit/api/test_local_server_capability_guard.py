"""The local desktop API only serves callers that hold the launcher capability.

The launcher UI reads the capability from ``GET /api/launcher/manifest`` and
sends it back in the ``X-Launcher-CSRF-Token`` header. Without an agent token
configured, health probes, tile logos, the manifest and the API docs pages stay
readable without the capability.

Configuring the agent token (``UPSTREAMDRIFT_AGENT_API_TOKEN``) additionally
requires every ``/api/`` caller except the health probes to present it as a
bearer token, so the capability cannot be collected anonymously from the
manifest route; tile logos and API docs then require the bearer token too.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

pytest.importorskip("fastapi")
local_server = pytest.importorskip("src.api.local_server")

from fastapi.testclient import TestClient  # noqa: E402

pytestmark = pytest.mark.unit

HEADER = "X-Launcher-CSRF-Token"
OPT_OUT_ENV = "UPSTREAMDRIFT_LOCAL_API_ALLOW_UNAUTHENTICATED"
AGENT_TOKEN_ENV = "UPSTREAMDRIFT_AGENT_API_TOKEN"
LEGACY_AGENT_TOKEN_ENV = "UD_SIM_AUTH_TOKEN"
FAKE_AGENT_TOKEN = "fake-agent-token-not-a-secret"
REMOTE_BIND_ENV = "UPSTREAMDRIFT_LOCAL_ALLOW_REMOTE_BIND"
AUTH_HEADER = "Authorization"
BASE_URL = "http://127.0.0.1:8000"
GUARDED_PATHS = ("/api/engines", "/api/v1/engines", "/api/launcher/processes")
OPEN_PATHS = ("/api/health", "/api/v1/health", "/api/launcher/manifest")
# Images and downloads. The UI fetches these with the capability header and
# shows them from object URLs, so they are guarded like every other route.
MEDIA_PATHS = (
    "/api/v1/matched-swings/run-1/animation/frames/3",
    "/api/v1/matched-swings/run-1/report",
    "/api/v1/necromatcher/captures/cap-1/frames/0/image",
    "/api/v1/necromatcher/swings/swing-1/export",
    "/api/recordings/rec-1/export",
    "/api/diagnostics/html",
)


def _make_app(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    *,
    agent_token: str | None = None,
    legacy_token: str | None = None,
    opt_out: str | None = None,
) -> object:
    """Build the local app from a hermetic environment.

    Ambient agent-token and opt-out variables are always cleared first, so a
    developer or CI host that exports them cannot change what a test observes.
    """
    monkeypatch.setenv("GOLF_UI_DIST", str(tmp_path / "ui" / "dist"))
    for name in (OPT_OUT_ENV, AGENT_TOKEN_ENV, LEGACY_AGENT_TOKEN_ENV):
        monkeypatch.delenv(name, raising=False)
    if opt_out is not None:
        monkeypatch.setenv(OPT_OUT_ENV, opt_out)
    if agent_token is not None:
        monkeypatch.setenv(AGENT_TOKEN_ENV, agent_token)
    if legacy_token is not None:
        monkeypatch.setenv(LEGACY_AGENT_TOKEN_ENV, legacy_token)
    return local_server.create_local_app()


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Iterator[object]:
    yield _make_app(monkeypatch, tmp_path)


def _token(app: object) -> str:
    return app.state.launcher_csrf_token  # type: ignore[attr-defined]


@pytest.mark.parametrize("path", GUARDED_PATHS)
def test_request_without_capability_is_refused(app: object, path: str) -> None:
    with TestClient(app, base_url=BASE_URL) as client:
        response = client.get(path)
    assert response.status_code == 403
    assert "capability" in response.json()["detail"].lower()


@pytest.mark.parametrize("path", GUARDED_PATHS)
def test_request_with_capability_is_served(app: object, path: str) -> None:
    with TestClient(app, base_url=BASE_URL) as client:
        response = client.get(path, headers={HEADER: _token(app)})
    assert response.status_code != 403


@pytest.mark.parametrize("path", OPEN_PATHS)
def test_bootstrap_routes_stay_open(app: object, path: str) -> None:
    with TestClient(app, base_url=BASE_URL) as client:
        assert client.get(path).status_code == 200


@pytest.mark.parametrize("path", ["/api/docs", "/api/launcher/logos/missing.png"])
def test_header_less_browser_routes_stay_open(app: object, path: str) -> None:
    """Page navigations and ``<img>`` requests cannot carry a custom header."""
    with TestClient(app, base_url=BASE_URL) as client:
        assert client.get(path).status_code != 403


def test_capability_reaches_a_route_with_a_known_answer(app: object) -> None:
    with TestClient(app, base_url=BASE_URL) as client:
        response = client.get("/api/launcher/processes", headers={HEADER: _token(app)})
    assert response.status_code == 200


@pytest.mark.parametrize("path", MEDIA_PATHS)
def test_media_and_download_routes_need_the_capability(app: object, path: str) -> None:
    with TestClient(app, base_url=BASE_URL) as client:
        assert client.get(path).status_code == 403
        assert client.get(path, headers={HEADER: _token(app)}).status_code != 403


def test_wrong_capability_is_refused(app: object) -> None:
    with TestClient(app, base_url=BASE_URL) as client:
        response = client.get("/api/engines", headers={HEADER: "not-the-token"})
    assert response.status_code == 403


def test_blank_expected_capability_fails_closed(app: object) -> None:
    app.state.launcher_csrf_token = ""  # type: ignore[attr-defined]
    with TestClient(app, base_url=BASE_URL) as client:
        response = client.get("/api/engines", headers={HEADER: ""})
    assert response.status_code == 403


@pytest.mark.parametrize("header_name", ["origin", "referer"])
def test_capability_with_foreign_origin_is_refused(
    app: object, header_name: str
) -> None:
    headers = {HEADER: _token(app), header_name: "https://example.invalid/page"}
    with TestClient(app, base_url=BASE_URL) as client:
        response = client.get("/api/engines", headers=headers)
    assert response.status_code == 403


def test_capability_with_loopback_origin_is_served(app: object) -> None:
    headers = {HEADER: _token(app), "origin": "http://127.0.0.1:8000"}
    with TestClient(app, base_url=BASE_URL) as client:
        response = client.get("/api/engines", headers=headers)
    assert response.status_code != 403


def test_refusal_is_readable_by_an_allowed_browser_origin(app: object) -> None:
    """The guard sits inside CORS, so the UI sees the 403 rather than a
    blocked response."""
    with TestClient(app, base_url=BASE_URL) as client:
        response = client.get(
            "/api/engines", headers={"origin": "http://localhost:5173"}
        )
    assert response.status_code == 403
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


class TestOptOut:
    @pytest.fixture
    def opted_out_app(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path,
        caplog: pytest.LogCaptureFixture,
    ) -> Iterator[object]:
        with caplog.at_level(logging.WARNING):
            yield _make_app(monkeypatch, tmp_path, opt_out="1")

    def test_loopback_caller_is_served_without_capability(
        self, opted_out_app: object
    ) -> None:
        with TestClient(opted_out_app, base_url=BASE_URL) as client:
            assert client.get("/api/engines").status_code != 403

    def test_opt_out_is_announced_at_startup(
        self, opted_out_app: object, caplog: pytest.LogCaptureFixture
    ) -> None:
        messages = [
            record.getMessage()
            for record in caplog.get_records("setup")
            if record.levelno >= logging.WARNING
        ]
        assert any(OPT_OUT_ENV in message for message in messages)

    def test_non_loopback_caller_is_still_refused(self, opted_out_app: object) -> None:
        with TestClient(
            opted_out_app, base_url=BASE_URL, client=("203.0.113.5", 50000)
        ) as client:
            assert client.get("/api/engines").status_code == 403

    @pytest.mark.parametrize("value", ["", "0", "false", "no"])
    def test_other_values_do_not_opt_out(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path, value: str
    ) -> None:
        app = _make_app(monkeypatch, tmp_path, opt_out=value)
        with TestClient(app, base_url=BASE_URL) as client:
            assert client.get("/api/engines").status_code == 403


class TestAgentToken:
    """An configured agent token authenticates the local API surface."""

    @pytest.fixture
    def token_app(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> Iterator[object]:
        yield _make_app(monkeypatch, tmp_path, agent_token=FAKE_AGENT_TOKEN)

    @pytest.mark.parametrize(
        "path", ["/api/launcher/manifest", "/api/engines", "/api/v1/engines"]
    )
    def test_request_without_bearer_is_rejected(
        self, token_app: object, path: str
    ) -> None:
        """The manifest is included: it hands out the launcher capability."""
        with TestClient(token_app, base_url=BASE_URL) as client:
            response = client.get(path)
        assert response.status_code == 401
        assert "token" in response.json()["detail"].lower()
        assert response.headers["www-authenticate"] == "Bearer"

    @pytest.mark.parametrize(
        "credential",
        [
            "Bearer",
            "Bearer  ",
            f"Bearer {FAKE_AGENT_TOKEN}suffix",
            "Basic wrong",
            "Bearer not-the-token",
        ],
    )
    def test_wrong_bearer_is_rejected(self, token_app: object, credential: str) -> None:
        with TestClient(token_app, base_url=BASE_URL) as client:
            response = client.get(
                "/api/launcher/manifest", headers={AUTH_HEADER: credential}
            )
        assert response.status_code == 401

    def test_correct_bearer_reaches_the_bootstrap_route(
        self, token_app: object
    ) -> None:
        with TestClient(token_app, base_url=BASE_URL) as client:
            response = client.get(
                "/api/launcher/manifest",
                headers={AUTH_HEADER: f"Bearer {FAKE_AGENT_TOKEN}"},
            )
        assert response.status_code == 200

    def test_scheme_name_is_case_insensitive(self, token_app: object) -> None:
        """RFC 7235 makes the scheme name case-insensitive; clients send both."""
        with TestClient(token_app, base_url=BASE_URL) as client:
            response = client.get(
                "/api/launcher/manifest",
                headers={AUTH_HEADER: f"bearer {FAKE_AGENT_TOKEN}"},
            )
        assert response.status_code == 200

    def test_correct_bearer_and_capability_reach_a_guarded_route(
        self, token_app: object
    ) -> None:
        headers = {
            AUTH_HEADER: f"Bearer {FAKE_AGENT_TOKEN}",
            HEADER: _token(token_app),
        }
        with TestClient(token_app, base_url=BASE_URL) as client:
            assert (
                client.get("/api/launcher/processes", headers=headers).status_code
                == 200
            )

    def test_health_probes_stay_open(self, token_app: object) -> None:
        with TestClient(token_app, base_url=BASE_URL) as client:
            for path in ("/api/health", "/api/v1/health"):
                assert client.get(path).status_code == 200, path

    def test_refusal_never_echoes_the_token(self, token_app: object) -> None:
        with TestClient(token_app, base_url=BASE_URL) as client:
            response = client.get("/api/engines", headers={AUTH_HEADER: "Bearer wrong"})
        assert FAKE_AGENT_TOKEN not in response.text

    def test_opt_out_does_not_bypass_the_agent_token(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        """The debugging opt-out is documented for the capability, not identity."""
        app = _make_app(
            monkeypatch, tmp_path, agent_token=FAKE_AGENT_TOKEN, opt_out="1"
        )
        with TestClient(app, base_url=BASE_URL) as client:
            assert client.get("/api/launcher/manifest").status_code == 401

    def test_valid_bearer_from_a_foreign_origin_is_refused(
        self, token_app: object
    ) -> None:
        headers = {
            AUTH_HEADER: f"Bearer {FAKE_AGENT_TOKEN}",
            HEADER: _token(token_app),
            "origin": "https://example.invalid/page",
        }
        with TestClient(token_app, base_url=BASE_URL) as client:
            response = client.get("/api/engines", headers=headers)
        assert response.status_code == 403
        assert "origin" in response.json()["detail"].lower()

    def test_valid_bearer_from_a_foreign_host_is_refused(
        self, token_app: object
    ) -> None:
        headers = {
            AUTH_HEADER: f"Bearer {FAKE_AGENT_TOKEN}",
            HEADER: _token(token_app),
            "host": "example.invalid",
        }
        with TestClient(token_app, base_url=BASE_URL) as client:
            assert client.get("/api/engines", headers=headers).status_code == 400

    @pytest.mark.parametrize("credential", ["Bearer", "Bearer  "])
    def test_blank_credential_never_matches_a_blank_token(
        self, credential: str
    ) -> None:
        scope = {"type": "http", "headers": [(b"authorization", credential.encode())]}
        assert not local_server.local_capability.presents_agent_token(scope, "")


class TestUiCannotAuthenticate:
    """The bundled UI sends no bearer token, so it is replaced by a page."""

    @pytest.fixture
    def ui_dist(self, tmp_path) -> None:
        dist = tmp_path / "ui" / "dist"
        dist.mkdir(parents=True)
        (dist / "index.html").write_text("<p>bundled ui</p>", encoding="utf-8")

    @pytest.mark.usefixtures("ui_dist")
    def test_token_mode_explains_that_the_ui_cannot_authenticate(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            app = _make_app(monkeypatch, tmp_path, agent_token=FAKE_AGENT_TOKEN)
        with TestClient(app, base_url=BASE_URL) as client:
            page = client.get("/")
            proxied = client.get(
                "/", headers={AUTH_HEADER: f"Bearer {FAKE_AGENT_TOKEN}"}
            )
        assert page.status_code == 401
        assert "Web UI Cannot Authenticate" in page.text
        assert AGENT_TOKEN_ENV in page.text
        assert FAKE_AGENT_TOKEN not in page.text
        assert "bundled ui" in proxied.text
        assert any("UI cannot authenticate" in r.getMessage() for r in caplog.records)

    @pytest.mark.usefixtures("ui_dist")
    def test_ui_is_served_without_a_token(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        with TestClient(_make_app(monkeypatch, tmp_path), base_url=BASE_URL) as client:
            response = client.get("/")
        assert response.status_code == 200
        assert "bundled ui" in response.text


class TestLegacyTokenAlias:
    """``UD_SIM_AUTH_TOKEN`` alone still authenticates (back-compat pin)."""

    def test_legacy_alias_authenticates(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        app = _make_app(monkeypatch, tmp_path, legacy_token=FAKE_AGENT_TOKEN)
        with TestClient(app, base_url=BASE_URL) as client:
            assert client.get("/api/launcher/manifest").status_code == 401
            response = client.get(
                "/api/launcher/manifest",
                headers={AUTH_HEADER: f"Bearer {FAKE_AGENT_TOKEN}"},
            )
        assert response.status_code == 200

    def test_canonical_name_wins_over_the_alias(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        app = _make_app(
            monkeypatch,
            tmp_path,
            agent_token=FAKE_AGENT_TOKEN,
            legacy_token="older-alias-value",
        )
        with TestClient(app, base_url=BASE_URL) as client:
            stale = client.get(
                "/api/launcher/manifest",
                headers={AUTH_HEADER: "Bearer older-alias-value"},
            )
            current = client.get(
                "/api/launcher/manifest",
                headers={AUTH_HEADER: f"Bearer {FAKE_AGENT_TOKEN}"},
            )
        assert stale.status_code == 401
        assert current.status_code == 200


class TestBindPolicy:
    """The local listener binds loopback unless an operator opts out loudly."""

    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "LOCALHOST"])
    def test_loopback_bind_needs_no_opt_in(self, host: str) -> None:
        assert (
            local_server.resolve_local_bind_host(
                host, opt_in=False, token_configured=False
            )
            == host.strip().lower()
        )

    @pytest.mark.parametrize("host", [None, "", "   "])
    def test_unset_bind_falls_back_to_loopback(self, host: str | None) -> None:
        """An unusable configured host must not widen the bind."""
        assert (
            local_server.resolve_local_bind_host(
                host, opt_in=False, token_configured=False
            )
            == "127.0.0.1"
        )

    def test_non_loopback_bind_without_opt_in_is_refused(self) -> None:
        with pytest.raises(RuntimeError) as excinfo:
            local_server.resolve_local_bind_host(
                "0.0.0.0", opt_in=False, token_configured=True
            )
        assert REMOTE_BIND_ENV in str(excinfo.value)

    def test_non_loopback_bind_without_token_fails_closed(self) -> None:
        """Opting in to a reachable bind still needs an authenticated surface."""
        with pytest.raises(RuntimeError):
            local_server.resolve_local_bind_host(
                "0.0.0.0", opt_in=True, token_configured=False
            )

    def test_non_loopback_bind_with_opt_in_and_token_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            resolved = local_server.resolve_local_bind_host(
                "0.0.0.0", opt_in=True, token_configured=True
            )
        assert resolved == "0.0.0.0"
        assert any(REMOTE_BIND_ENV in record.getMessage() for record in caplog.records)

    def test_non_string_host_is_refused(self) -> None:
        with pytest.raises(TypeError):
            local_server.resolve_local_bind_host(
                1234,
                opt_in=True,
                token_configured=True,  # type: ignore[arg-type]
            )


def _drive_main(
    monkeypatch: pytest.MonkeyPatch,
    *,
    api_host: str | None = None,
    opt_in: str | None = None,
    agent_token: str | None = None,
) -> dict[str, list]:
    """Run-proof ``local_server.main()``'s bind wiring with the side effects stubbed."""
    for name in (
        "GOLF_API_HOST",
        "GOLF_PORT",
        REMOTE_BIND_ENV,
        AGENT_TOKEN_ENV,
        LEGACY_AGENT_TOKEN_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    if api_host is not None:
        monkeypatch.setenv("GOLF_API_HOST", api_host)
    if opt_in is not None:
        monkeypatch.setenv(REMOTE_BIND_ENV, opt_in)
    if agent_token is not None:
        monkeypatch.setenv(AGENT_TOKEN_ENV, agent_token)

    calls: dict[str, list] = {"built": [], "uvicorn": [], "info": []}

    def fake_create_app() -> object:
        calls["built"].append(True)
        return object()

    def fake_run(app: object, *, host: str, port: int, log_level: str) -> None:
        calls["uvicorn"].append((app, host, port, log_level))

    def fake_info(host: str, port: int, **kwargs: object) -> None:
        calls["info"].append((host, port, kwargs))

    import uvicorn

    monkeypatch.setattr(local_server, "create_local_app", fake_create_app)
    monkeypatch.setattr(local_server, "_schedule_browser_open", lambda *a, **k: None)
    monkeypatch.setattr(local_server, "print_matrix_status", lambda *a, **k: None)
    monkeypatch.setattr(local_server, "print_server_info", fake_info)
    monkeypatch.setattr(local_server, "print_logo_animated", lambda *a, **k: None)
    monkeypatch.setattr(uvicorn, "run", fake_run)
    return calls


class TestMainBindWiring:
    """``main()`` must actually consult the bind policy, not hardcode loopback."""

    def test_unapproved_remote_bind_raises_before_the_app_is_built(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _drive_main(monkeypatch, api_host="0.0.0.0")
        with pytest.raises(RuntimeError, match=REMOTE_BIND_ENV):
            local_server.main()
        assert calls["built"] == []
        assert calls["uvicorn"] == []

    def test_default_start_binds_loopback_without_requiring_a_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _drive_main(monkeypatch)
        local_server.main()
        assert calls["uvicorn"][0][1] == "127.0.0.1"
        assert calls["info"][0] == (
            "127.0.0.1",
            8000,
            {"agent_token_required": False},
        )

    def test_remote_bind_with_opt_in_and_token_is_served(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _drive_main(
            monkeypatch,
            api_host="0.0.0.0",
            opt_in="1",
            agent_token=FAKE_AGENT_TOKEN,
        )
        local_server.main()
        assert calls["uvicorn"][0][1] == "0.0.0.0"
        assert calls["info"][0] == (
            "0.0.0.0",
            8000,
            {"agent_token_required": True},
        )

    def test_remote_bind_without_token_raises_before_the_app_is_built(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _drive_main(monkeypatch, api_host="0.0.0.0", opt_in="1")
        with pytest.raises(RuntimeError):
            local_server.main()
        assert calls["built"] == []
