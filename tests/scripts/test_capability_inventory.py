"""Non-gating four-surface runtime capability inventory (issue #18334, epic #18332)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.capability_registry.inventory import (
    INTROSPECTED,
    SURFACES,
    UNVERIFIABLE,
    SurfaceInventory,
    api_entries_from_app,
    build_report,
    entries_from_openapi_schema,
    launcher_entries_from_manifest,
    main,
    mcp_entries_from_server,
    probe_api,
    probe_mcp,
    probe_pyqt,
    probe_react,
    react_entries_from_routes,
)
from scripts.capability_registry.validator import AREAS

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "api-parity-matrix-artifact.yml"
REGISTRY_REL = Path("docs/tracking/capabilities")
STRICT_FLAG = "--fail-on-missing-surface"

# Distributions the default probes import while introspecting the FastAPI app
# (src/api/server.py) and the ud-sim-mcp server (src/sim_run/mcp.py). Measured
# by running both probes in a clean venv holding only the workflow's declared
# pins; dropping any one of them turns that surface into "unverifiable-in-CI".
PROBE_DISTRIBUTIONS = (
    "alembic",
    "bcrypt",
    "defusedxml",
    "email-validator",
    "fastapi",
    "h5py",
    "jsonschema",
    "matplotlib",
    "numpy",
    "opencv-python-headless",
    "pandas",
    "platformdirs",
    "pydantic",
    "pydantic-settings",
    "PyJWT",
    "python-multipart",
    "pyyaml",
    "scipy",
    "simpleeval",
    "slowapi",
    "SQLAlchemy",
    "starlette",
    "structlog",
    "uvicorn",
)


def _normalise_distribution(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _pinned_distributions(run_script: str) -> dict[str, str]:
    """Return ``{normalised name: version}`` for every ``name==version`` pin."""
    return {
        _normalise_distribution(name): version
        for name, version in re.findall(
            r"""["']?([A-Za-z0-9][A-Za-z0-9_.-]*)(?:\[[^\]]+\])?==([0-9][^\s"']*)""",
            run_script,
        )
    }


def _inventory_step() -> dict[str, Any]:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["publish"]["steps"]
    return next(
        step
        for step in steps
        if "scripts.capability_registry.inventory" in str(step.get("run", ""))
    )


def _cli_args(out_dir: Path, root: Path) -> list[str]:
    return [
        "--out-dir",
        str(out_dir),
        "--repo-root",
        str(root),
        "--commit-sha",
        "e" * 40,
        "--run-date",
        "2027-01-01",
    ]


def _four_surface_probes() -> dict[str, Callable[[], SurfaceInventory]]:
    return _probes(
        api=["GET /api/v1/x"],
        mcp=["submit_run"],
        pyqt=["model_explorer"],
        react=["/settings"],
    )


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_registry(
    root: Path,
    *,
    capabilities: dict[str, list[dict[str, Any]]] | None = None,
    internal: dict[str, list[dict[str, Any]]] | None = None,
) -> None:
    capabilities = capabilities or {}
    internal = internal or {}
    for area in AREAS:
        document = {
            "capabilities": capabilities.get(area, []),
            "internal": internal.get(area, []),
        }
        _write(root / REGISTRY_REL / f"{area}.yaml", yaml.safe_dump(document))


def _capability(area: str, cap_id: str, **surfaces: list[str]) -> dict[str, Any]:
    return {
        "id": cap_id,
        "outcome": "Compare two swings",
        "area": area,
        "owner": "unassigned",
        "tier": "unset",
        "milestone": "unset",
        "surfaces": {"api": [], "mcp": [], "pyqt": [], "react": [], **surfaces},
        "tests": [],
        "science_refs": [],
        "waivers": [],
        "issues": [],
    }


def _surface_probe(surface: str, items: list[str]) -> Callable[[], SurfaceInventory]:
    def probe() -> SurfaceInventory:
        return SurfaceInventory(surface, tuple(sorted(items)), INTROSPECTED)

    return probe


def _probes(**entries: list[str]) -> dict[str, Callable[[], SurfaceInventory]]:
    return {
        surface: _surface_probe(surface, entries.get(surface, []))
        for surface in SURFACES
    }


def test_report_lists_every_entry_and_excludes_mapped_and_internal(
    tmp_path: Path,
) -> None:
    _write_registry(
        tmp_path,
        capabilities={
            "capture": [
                _capability(
                    "capture",
                    "CAP-capture-001",
                    api=["GET /api/v1/swings/compare"],
                    react=["/capture/compare"],
                )
            ]
        },
        internal={
            "capture": [
                {
                    "surface": "api",
                    "entry": "GET /api/v1/health",
                    "reason": "Operational health probe",
                }
            ]
        },
    )
    probes = _probes(
        api=["GET /api/v1/swings/compare", "GET /api/v1/health", "POST /api/v1/new"],
        mcp=["compare_swings", "unmapped_tool"],
        pyqt=["model_explorer", "mujoco_unified"],
        react=["/capture/compare", "/settings"],
    )
    report = build_report(
        tmp_path, commit_sha="a" * 40, run_date="2026-12-31", probes=probes
    )
    payload = report.to_json_dict()

    assert payload["commit_sha"] == "a" * 40
    assert payload["run_date"] == "2026-12-31"
    assert list(payload["surfaces"]) == list(SURFACES)
    for surface in SURFACES:
        assert payload["surfaces"][surface]["status"] == INTROSPECTED
        assert payload["surfaces"][surface]["entries"] == list(
            probes[surface]().entries
        )
    assert payload["unmapped"]["api"] == ["POST /api/v1/new"]
    assert payload["unmapped"]["mcp"] == ["compare_swings", "unmapped_tool"]
    assert payload["unmapped"]["pyqt"] == ["model_explorer", "mujoco_unified"]
    assert payload["unmapped"]["react"] == ["/settings"]
    assert payload["surfaces"]["api"]["counts"] == {
        "discovered": 3,
        "mapped": 1,
        "internal": 1,
        "unmapped": 1,
    }
    markdown = report.render_markdown()
    for text in ("POST /api/v1/new", "compare_swings", "model_explorer", "/settings"):
        assert text in markdown
    assert "a" * 40 in markdown
    assert "2026-12-31" in markdown


def test_entries_from_openapi_schema_lists_method_and_path_only() -> None:
    schema = {
        "paths": {
            "/api/v1/b": {"get": {}, "post": {}},
            "/api/v1/a": {"parameters": [], "get": {}},
        }
    }
    assert entries_from_openapi_schema(schema) == (
        "GET /api/v1/a",
        "GET /api/v1/b",
        "POST /api/v1/b",
    )


def test_unmounted_router_is_not_reported_as_wired() -> None:
    pytest.importorskip("fastapi")
    from fastapi import APIRouter, FastAPI

    mounted = APIRouter()

    @mounted.get("/api/v1/wired")
    def wired() -> dict[str, bool]:
        return {"ok": True}

    unmounted = APIRouter()

    @unmounted.post("/api/v1/unmounted")
    def not_wired() -> dict[str, bool]:
        return {"ok": False}

    app = FastAPI()
    app.include_router(mounted)

    entries = api_entries_from_app(app)
    assert entries == ("GET /api/v1/wired",)
    assert "POST /api/v1/unmounted" not in entries
    assert entries_from_openapi_schema(app.openapi()) == entries


def test_unintrospectable_surface_is_unverifiable_never_present(
    tmp_path: Path,
) -> None:
    _write_registry(tmp_path)

    def broken() -> SurfaceInventory:
        raise ImportError("No module named 'uvicorn'")

    probes = _probes(
        api=["GET /api/v1/x"],
        mcp=["submit_run"],
        pyqt=["model_explorer"],
        react=["/settings"],
    )
    probes["api"] = broken
    report = build_report(
        tmp_path, commit_sha="b" * 40, run_date="2026-12-31", probes=probes
    )
    payload = report.to_json_dict()
    api = payload["surfaces"]["api"]

    assert api["status"] == UNVERIFIABLE
    assert api["entries"] == []
    assert "ImportError" in api["reason"]
    assert payload["surfaces"]["mcp"]["status"] == INTROSPECTED
    markdown = report.render_markdown()
    assert "unverifiable-in-CI" in markdown
    assert "ImportError" in markdown
    assert "GET /api/v1/x" not in markdown


def test_probe_reports_unverifiable_when_introspection_fails() -> None:
    def broken_schema() -> dict[str, Any]:
        raise ModuleNotFoundError("No module named 'uvicorn'")

    def broken_server() -> Any:
        raise ModuleNotFoundError("No module named 'pydantic'")

    api_result = probe_api(schema_loader=broken_schema)
    assert api_result == SurfaceInventory(
        "api", (), UNVERIFIABLE, "ModuleNotFoundError: No module named 'uvicorn'"
    )
    mcp_result = probe_mcp(server_factory=broken_server)
    assert mcp_result.status == UNVERIFIABLE
    assert mcp_result.entries == ()
    assert "No module named 'pydantic'" in (mcp_result.reason or "")


class _StubMcpServer:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.requests: list[dict[str, Any]] = []

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(request)
        return self.response


def test_mcp_entries_come_from_the_runtime_tools_list() -> None:
    server = _StubMcpServer(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"tools": [{"name": "submit_run"}, {"name": "describe_engines"}]},
        }
    )
    assert mcp_entries_from_server(server) == ("describe_engines", "submit_run")
    assert server.requests == [{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}]

    failed = probe_mcp(
        server_factory=lambda: _StubMcpServer(
            {"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "boom"}}
        )
    )
    assert failed.status == UNVERIFIABLE
    assert failed.entries == ()


def test_launcher_manifest_probe_lists_tile_ids_and_reports_missing(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "src" / "config" / "launcher_manifest.json"
    _write(
        manifest,
        json.dumps(
            {
                "version": "1.0.0",
                "tiles": [{"id": "mujoco_unified"}, {"id": "model_explorer"}],
            }
        ),
    )
    assert launcher_entries_from_manifest(manifest) == (
        "model_explorer",
        "mujoco_unified",
    )
    assert probe_pyqt(tmp_path) == SurfaceInventory(
        "pyqt", ("model_explorer", "mujoco_unified"), INTROSPECTED, None
    )
    missing = probe_pyqt(tmp_path / "empty")
    assert missing.status == UNVERIFIABLE
    assert missing.entries == ()
    assert "launcher manifest" in (missing.reason or "")


def test_react_routes_probe_parses_known_app_routes_and_reports_missing(
    tmp_path: Path,
) -> None:
    routes = tmp_path / "ui" / "src" / "routes.ts"
    _write(
        routes,
        "export const KNOWN_APP_ROUTES = [\n  '/',\n  '/settings',\n  '/tools/model-explorer',\n] as const;\n",
    )
    assert react_entries_from_routes(routes) == (
        "/",
        "/settings",
        "/tools/model-explorer",
    )
    assert probe_react(tmp_path) == SurfaceInventory(
        "react", ("/", "/settings", "/tools/model-explorer"), INTROSPECTED, None
    )
    missing = probe_react(tmp_path / "empty")
    assert missing.status == UNVERIFIABLE
    assert missing.entries == ()
    assert "routes.ts" in (missing.reason or "")
    _write(routes, "export const OTHER_ROUTES = ['/settings'] as const;\n")
    assert probe_react(tmp_path).status == UNVERIFIABLE


def test_repository_launcher_and_react_surfaces_introspect() -> None:
    launcher = probe_pyqt(REPO_ROOT)
    assert launcher.status == INTROSPECTED, launcher.reason
    assert "model_explorer" in launcher.entries
    react = probe_react(REPO_ROOT)
    assert react.status == INTROSPECTED, react.reason
    assert "/tools/model-explorer" in react.entries


def test_repository_mcp_surface_introspects_the_tool_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pydantic")
    monkeypatch.chdir(tmp_path)
    result = probe_mcp()
    assert result.status == INTROSPECTED, result.reason
    assert "submit_run" in result.entries
    assert not (tmp_path / "sim_results").exists()


def test_default_api_probe_introspects_the_mounted_openapi_schema() -> None:
    result = probe_api()
    assert result.surface == "api"
    assert result.status == INTROSPECTED, result.reason
    assert "GET /api/capabilities" in result.entries


def test_cli_writes_json_and_markdown_and_exits_zero_with_unmapped_entries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_registry(tmp_path)
    out_dir = tmp_path / "out"
    probes = _probes(
        api=["GET /api/v1/health"],
        mcp=["submit_run"],
        pyqt=["model_explorer"],
        react=["/settings"],
    )

    assert (
        main(
            [
                "--out-dir",
                str(out_dir),
                "--repo-root",
                str(tmp_path),
                "--commit-sha",
                "c" * 40,
                "--run-date",
                "2026-12-31",
            ],
            probes=probes,
        )
        == 0
    )

    payload = json.loads(
        (out_dir / "capability_inventory.json").read_text(encoding="utf-8")
    )
    assert payload["commit_sha"] == "c" * 40
    assert payload["run_date"] == "2026-12-31"
    assert payload["surfaces"]["pyqt"]["entries"] == ["model_explorer"]
    assert payload["unmapped"]["api"] == ["GET /api/v1/health"]
    markdown = (out_dir / "capability_inventory.md").read_text(encoding="utf-8")
    assert "c" * 40 in markdown
    assert "2026-12-31" in markdown
    assert "GET /api/v1/health" in markdown
    assert "capability inventory:" in capsys.readouterr().out


def test_cli_exits_zero_when_a_surface_is_unverifiable(tmp_path: Path) -> None:
    _write_registry(tmp_path)
    out_dir = tmp_path / "out"
    probes = _probes()
    probes["api"] = lambda: SurfaceInventory(
        "api", (), UNVERIFIABLE, "ModuleNotFoundError: missing runtime"
    )

    code = main(
        [
            "--out-dir",
            str(out_dir),
            "--repo-root",
            str(tmp_path),
            "--commit-sha",
            "d" * 40,
            "--run-date",
            "2026-12-31",
        ],
        probes=probes,
    )

    assert code == 0
    payload = json.loads(
        (out_dir / "capability_inventory.json").read_text(encoding="utf-8")
    )
    assert payload["surfaces"]["api"]["status"] == UNVERIFIABLE
    assert payload["surfaces"]["api"]["entries"] == []


def test_cli_strict_flag_exits_zero_when_every_surface_is_evidenced(
    tmp_path: Path,
) -> None:
    _write_registry(tmp_path)
    out_dir = tmp_path / "out"

    code = main(
        [*_cli_args(out_dir, tmp_path), STRICT_FLAG], probes=_four_surface_probes()
    )

    assert code == 0
    payload = json.loads(
        (out_dir / "capability_inventory.json").read_text(encoding="utf-8")
    )
    for surface in SURFACES:
        assert payload["surfaces"][surface]["status"] == INTROSPECTED
        assert payload["surfaces"][surface]["entries"]


def test_cli_strict_flag_fails_visibly_when_a_surface_is_unverifiable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_registry(tmp_path)
    out_dir = tmp_path / "out"
    probes = _four_surface_probes()
    probes["api"] = lambda: SurfaceInventory(
        "api", (), UNVERIFIABLE, "ModuleNotFoundError: no module named 'uvicorn'"
    )

    code = main([*_cli_args(out_dir, tmp_path), STRICT_FLAG], probes=probes)

    assert code != 0
    payload = json.loads(
        (out_dir / "capability_inventory.json").read_text(encoding="utf-8")
    )
    assert payload["surfaces"]["api"]["status"] == UNVERIFIABLE
    assert payload["surfaces"]["api"]["entries"] == []
    markdown = (out_dir / "capability_inventory.md").read_text(encoding="utf-8")
    assert "unverifiable-in-CI" in markdown
    captured = capsys.readouterr()
    assert "api" in captured.err
    assert "unverifiable-in-CI" in captured.err
    assert "no module named 'uvicorn'" in captured.err


def test_cli_strict_flag_fails_when_an_introspected_surface_has_no_entries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_registry(tmp_path)
    out_dir = tmp_path / "out"
    probes = _four_surface_probes()
    probes["mcp"] = _surface_probe("mcp", [])

    code = main([*_cli_args(out_dir, tmp_path), STRICT_FLAG], probes=probes)

    assert code != 0
    payload = json.loads(
        (out_dir / "capability_inventory.json").read_text(encoding="utf-8")
    )
    assert payload["surfaces"]["mcp"]["status"] == INTROSPECTED
    assert payload["surfaces"]["mcp"]["counts"]["discovered"] == 0
    captured = capsys.readouterr()
    assert "mcp" in captured.err
    assert "zero entries" in captured.err


def test_api_parity_workflow_publishes_the_non_gating_inventory() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["publish"]["steps"]
    inventory_step = _inventory_step()
    assert inventory_step.get("continue-on-error") is True
    assert "--out-dir" in inventory_step["run"]
    assert "--commit-sha" in inventory_step["run"]
    assert "--run-date" in inventory_step["run"]
    upload = next(
        step
        for step in steps
        if str(step.get("uses", "")).startswith("actions/upload-artifact")
    )
    paths = upload["with"]["path"]
    for name in (
        "api_parity_matrix.json",
        "capability_inventory.json",
        "capability_inventory.md",
    ):
        assert name in paths
    install = next(step for step in steps if "pip install" in str(step.get("run", "")))
    assert "pydantic==" in install["run"]
    assert "jsonschema==" in install["run"]
    assert "pyyaml==" in install["run"]


def test_workflow_install_declares_every_distribution_the_probes_import() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["publish"]["steps"]
    install = next(step for step in steps if "pip install" in str(step.get("run", "")))
    pinned = _pinned_distributions(install["run"])
    missing = sorted(
        name
        for name in PROBE_DISTRIBUTIONS
        if _normalise_distribution(name) not in pinned
    )
    assert not missing, (
        "workflow venv cannot introspect the API/MCP surfaces; missing pins: "
        + ", ".join(missing)
    )
    fastapi_version = tuple(
        int(part) for part in pinned[_normalise_distribution("fastapi")].split(".")[:3]
    )
    assert fastapi_version >= (0, 136, 0)


def test_inventory_report_step_fails_visibly_but_stays_non_gating() -> None:
    step = _inventory_step()
    run = step["run"]

    # Non-gating: the job keeps going and the artifact still uploads.
    assert step.get("continue-on-error") is True
    # A missing surface is a visible failure of this step: strict flag invoked,
    # summary still published, and the script exits with the inventory's status.
    assert STRICT_FLAG in run
    assert "GITHUB_STEP_SUMMARY" in run
    assert 'exit "$status"' in run
    assert run.index("scripts.capability_registry.inventory") < run.index(
        "capability_inventory.md"
    )
    assert run.index("capability_inventory.md") < run.rindex("exit")
    assert "|| status=$?" in run
