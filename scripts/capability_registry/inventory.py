"""Non-gating four-surface runtime capability inventory (issue #18334, epic #18332).

Reports every entry point discovered by runtime introspection on the four
product surfaces, plus the entries the capability registry has not mapped:

- ``api``: ``METHOD /path`` operations mounted on the FastAPI app's OpenAPI.
- ``mcp``: tool names returned by the ``ud-sim-mcp`` server's ``tools/list``.
- ``pyqt``: tile ids declared in ``src/config/launcher_manifest.json``.
- ``react``: router paths declared in ``ui/src/routes.ts``.

The report is non-gating for unmapped entries: they never fail the run. A
surface that cannot be introspected in this environment is reported as
``unverifiable-in-CI`` with zero entries, never as present. Because that status
once hid a broken probe in CI (#18332), ``--fail-on-missing-surface`` makes the
command exit non-zero after still writing both reports when any surface is
``unverifiable-in-CI`` or introspects to zero entries; the publishing workflow
passes it so a missing surface is a visible failure of its report step while
the workflow itself stays non-gating. Every output carries the commit SHA and
run date.

Usage::

    python3 -m scripts.capability_registry.inventory --out-dir DIR
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

import yaml

from scripts.capability_registry.validator import (
    AREA_FILE_SUFFIX,
    AREAS,
    REGISTRY_RELATIVE_DIR,
    SURFACES,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
INTROSPECTED = "introspected"
UNVERIFIABLE = "unverifiable-in-CI"
LAUNCHER_MANIFEST_RELATIVE_PATH = Path("src/config/launcher_manifest.json")
REACT_ROUTES_RELATIVE_PATH = Path("ui/src/routes.ts")
JSON_FILENAME = "capability_inventory.json"
MARKDOWN_FILENAME = "capability_inventory.md"

_HTTP_METHODS = frozenset(
    {"get", "put", "post", "delete", "options", "head", "patch", "trace"}
)
_REACT_ROUTES_RE = re.compile(r"KNOWN_APP_ROUTES\s*=\s*\[(?P<body>.*?)\]", re.DOTALL)
_STRING_LITERAL_RE = re.compile(r"""['"]([^'"]+)['"]""")


class SurfaceUnavailable(RuntimeError):
    """A surface could not be introspected in this environment."""


@dataclass(frozen=True)
class SurfaceInventory:
    """Discovered entries of one surface, or why the surface is unverifiable."""

    surface: str
    entries: tuple[str, ...]
    status: str
    reason: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        """Return the JSON-ready surface record (status, reason and entries)."""
        return {
            "status": self.status,
            "reason": self.reason,
            "entries": list(self.entries),
        }


@dataclass(frozen=True)
class InventoryReport:
    """Report state: surface inventories plus registry mappings keyed by entry."""

    commit_sha: str
    run_date: str
    surfaces: tuple[SurfaceInventory, ...]
    mapped: Mapping[str, Mapping[str, str]]
    internal: Mapping[str, frozenset[str]]

    def surface(self, name: str) -> SurfaceInventory:
        """Return the inventory for ``name``; raise ``KeyError`` when absent."""
        for inventory in self.surfaces:
            if inventory.surface == name:
                return inventory
        raise KeyError(name)

    def unmapped(self, surface: str) -> tuple[str, ...]:
        """Return discovered entries not mapped to an outcome and not internal."""
        inventory = self.surface(surface)
        mapped = self.mapped.get(surface, {})
        internal = self.internal.get(surface, frozenset())
        return tuple(
            entry
            for entry in inventory.entries
            if entry not in mapped and entry not in internal
        )

    def unavailable(self) -> tuple[SurfaceInventory, ...]:
        """Return the surfaces that could not be introspected."""
        return tuple(item for item in self.surfaces if item.status != INTROSPECTED)

    def missing_surfaces(self) -> tuple[str, ...]:
        """Return one description per surface without introspection evidence.

        A surface is missing when it is ``unverifiable-in-CI`` or when it was
        introspected but reported zero entries: neither is evidence the surface
        is present.
        """
        missing = [
            f"{item.surface}: {item.status} ({item.reason or 'no reason recorded'})"
            for item in self.unavailable()
        ]
        missing.extend(
            f"{item.surface}: introspected but reported zero entries"
            for item in self.surfaces
            if item.status == INTROSPECTED and not item.entries
        )
        return tuple(missing)

    def counts(self, surface: str) -> dict[str, int]:
        """Return discovered, mapped, internal and unmapped entry counts."""
        inventory = self.surface(surface)
        discovered = set(inventory.entries)
        mapped = set(self.mapped.get(surface, {}))
        internal = set(self.internal.get(surface, frozenset()))
        return {
            "discovered": len(discovered),
            "mapped": len(discovered & mapped),
            "internal": len(discovered & internal),
            "unmapped": len(self.unmapped(surface)),
        }

    def to_json_dict(self) -> dict[str, Any]:
        """Return the complete JSON-ready report, including every entry."""
        surfaces: dict[str, Any] = {}
        unmapped: dict[str, list[str]] = {}
        for inventory in self.surfaces:
            record = inventory.to_json_dict()
            record["counts"] = self.counts(inventory.surface)
            surfaces[inventory.surface] = record
            unmapped[inventory.surface] = list(self.unmapped(inventory.surface))
        return {
            "schema_version": 1,
            "commit_sha": self.commit_sha,
            "run_date": self.run_date,
            "surfaces": surfaces,
            "unmapped": unmapped,
        }

    def render_markdown(self) -> str:
        """Return the human summary; full entry lists live in the JSON report."""
        lines = [
            "# Capability Registry Runtime Inventory",
            "",
            "<!-- Generated: python3 -m scripts.capability_registry.inventory -->",
            "",
            f"- Commit: `{self.commit_sha}`",
            f"- Run date: `{self.run_date}`",
            "- Report-only and non-gating. Surfaces that cannot be introspected are "
            f"reported as `{UNVERIFIABLE}`, never as present.",
            f"- The complete discovered entry list is in `{JSON_FILENAME}`.",
            "",
            "## Surfaces",
            "",
            "| Surface | Status | Discovered | Mapped | Internal | Unmapped |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for inventory in self.surfaces:
            counts = self.counts(inventory.surface)
            if inventory.status == INTROSPECTED:
                cells = [
                    str(counts[key])
                    for key in ("discovered", "mapped", "internal", "unmapped")
                ]
            else:
                cells = ["n/a", "n/a", "n/a", "n/a"]
            row = " | ".join([inventory.surface, inventory.status, *cells])
            lines.append(f"| {row} |")
        unavailable = self.unavailable()
        if unavailable:
            lines.extend(["", f"## {UNVERIFIABLE} Surfaces", ""])
            for item in unavailable:
                lines.append(
                    f"- `{item.surface}`: {item.reason or 'no reason recorded'}"
                )
        lines.extend(["", "## Unmapped Entries", ""])
        for inventory in self.surfaces:
            lines.extend([f"### {inventory.surface}", ""])
            if inventory.status != INTROSPECTED:
                lines.extend(
                    [f"Not introspected (`{UNVERIFIABLE}`); no entries claimed.", ""]
                )
                continue
            entries = self.unmapped(inventory.surface)
            if not entries:
                lines.extend(["None.", ""])
                continue
            lines.extend(f"- `{entry}`" for entry in entries)
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


def _sorted_unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(set(values)))


def entries_from_openapi_schema(schema: Mapping[str, Any]) -> tuple[str, ...]:
    """Return sorted ``"METHOD /path"`` entries from an OpenAPI schema."""
    paths = schema.get("paths", {}) if isinstance(schema, Mapping) else {}
    if not isinstance(paths, Mapping):
        raise SurfaceUnavailable("OpenAPI schema has no paths mapping")
    entries: list[str] = []
    for path, operations in paths.items():
        if not isinstance(operations, Mapping):
            continue
        for method in operations:
            if isinstance(method, str) and method.lower() in _HTTP_METHODS:
                entries.append(f"{method.upper()} {path}")
    return _sorted_unique(entries)


def api_entries_from_app(app: Any) -> tuple[str, ...]:
    """Return mounted OpenAPI entries from a FastAPI app; unmounted routers
    never appear because only the app's own schema is read."""
    try:
        schema = app.openapi()
    except Exception as exc:  # noqa: BLE001 - any schema failure is reported as unverifiable-in-CI
        raise SurfaceUnavailable(
            f"OpenAPI schema unavailable: {type(exc).__name__}: {exc}"
        ) from exc
    return entries_from_openapi_schema(schema)


def mcp_entries_from_server(server: Any) -> tuple[str, ...]:
    """Return tool names from the MCP server's runtime ``tools/list`` response."""
    response = server.handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    )
    if not isinstance(response, Mapping) or "error" in response:
        raise SurfaceUnavailable(f"MCP tools/list failed: {response!r}")
    result = response.get("result")
    tools = result.get("tools") if isinstance(result, Mapping) else None
    if not isinstance(tools, list):
        raise SurfaceUnavailable("MCP tools/list returned no tool list")
    names = [
        str(tool["name"])
        for tool in tools
        if isinstance(tool, Mapping) and isinstance(tool.get("name"), str)
    ]
    return _sorted_unique(names)


def launcher_entries_from_manifest(path: Path) -> tuple[str, ...]:
    """Return tile ids from the launcher manifest JSON file."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SurfaceUnavailable(
            f"launcher manifest unreadable: {type(exc).__name__}: {exc}"
        ) from exc
    tiles = payload.get("tiles") if isinstance(payload, Mapping) else None
    if not isinstance(tiles, list):
        raise SurfaceUnavailable("launcher manifest has no tiles list")
    ids = [
        str(tile["id"])
        for tile in tiles
        if isinstance(tile, Mapping) and isinstance(tile.get("id"), str)
    ]
    return _sorted_unique(ids)


def react_entries_from_routes(path: Path) -> tuple[str, ...]:
    """Return router paths from the ``KNOWN_APP_ROUTES`` table in ``routes.ts``."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SurfaceUnavailable(
            f"React routes table unreadable: {type(exc).__name__}: {exc}"
        ) from exc
    match = _REACT_ROUTES_RE.search(text)
    if match is None:
        raise SurfaceUnavailable("KNOWN_APP_ROUTES table not found in routes.ts")
    routes = _STRING_LITERAL_RE.findall(match.group("body"))
    if not routes:
        raise SurfaceUnavailable("KNOWN_APP_ROUTES declares no routes")
    return _sorted_unique(routes)


def _probe(surface: str, read: Callable[[], Iterable[str]]) -> SurfaceInventory:
    """Run one surface reader; any failure becomes ``unverifiable-in-CI``."""
    try:
        entries = _sorted_unique(read())
    except Exception as exc:  # noqa: BLE001 - any probe failure is reported as unverifiable-in-CI
        return SurfaceInventory(
            surface, (), UNVERIFIABLE, f"{type(exc).__name__}: {exc}"
        )
    return SurfaceInventory(surface, entries, INTROSPECTED, None)


def _default_openapi_schema() -> Mapping[str, Any]:
    from scripts.generate_ui_api_types import load_openapi_schema

    return load_openapi_schema()


def _read_default_mcp_tools() -> tuple[str, ...]:
    """Read the tool list from a server rooted in a throwaway results dir.

    ``SimulationMcpServer`` creates its results root on construction; pointing
    it at a temporary directory keeps the repository checkout clean.
    """
    from src.sim_run.mcp import SimulationMcpServer

    with tempfile.TemporaryDirectory(prefix="ud-mcp-inventory-") as results_dir:
        server = SimulationMcpServer(results_root=Path(results_dir))
        return mcp_entries_from_server(server)


def probe_api(
    schema_loader: Callable[[], Mapping[str, Any]] | None = None,
) -> SurfaceInventory:
    """Introspect the mounted FastAPI OpenAPI schema."""
    loader = schema_loader or _default_openapi_schema
    return _probe("api", lambda: entries_from_openapi_schema(loader()))


def probe_mcp(server_factory: Callable[[], Any] | None = None) -> SurfaceInventory:
    """Introspect the ``ud-sim-mcp`` runtime tool list."""
    if server_factory is None:
        return _probe("mcp", _read_default_mcp_tools)
    return _probe("mcp", lambda: mcp_entries_from_server(server_factory()))


def probe_pyqt(repo_root: Path, manifest_path: Path | None = None) -> SurfaceInventory:
    """Introspect launcher manifest tile ids."""
    path = (
        manifest_path
        if manifest_path is not None
        else Path(repo_root) / LAUNCHER_MANIFEST_RELATIVE_PATH
    )

    def read() -> Iterable[str]:
        if not path.is_file():
            raise SurfaceUnavailable(
                "launcher manifest not found: "
                f"{LAUNCHER_MANIFEST_RELATIVE_PATH.as_posix()}"
            )
        return launcher_entries_from_manifest(path)

    return _probe("pyqt", read)


def probe_react(repo_root: Path, routes_path: Path | None = None) -> SurfaceInventory:
    """Introspect the React router path table."""
    path = (
        routes_path
        if routes_path is not None
        else Path(repo_root) / REACT_ROUTES_RELATIVE_PATH
    )

    def read() -> Iterable[str]:
        if not path.is_file():
            raise SurfaceUnavailable(
                f"React routes table not found: {REACT_ROUTES_RELATIVE_PATH.as_posix()}"
            )
        return react_entries_from_routes(path)

    return _probe("react", read)


def load_registry_mapping(
    repo_root: Path,
) -> tuple[dict[str, dict[str, str]], dict[str, frozenset[str]]]:
    """Return ``(mapped, internal)`` entries declared by the capability registry.

    Postcondition: ``mapped[surface][entry]`` is the declaring capability id and
    ``internal[surface]`` holds the entries marked internal with a reason.
    """
    mapped: dict[str, dict[str, str]] = {surface: {} for surface in SURFACES}
    internal: dict[str, set[str]] = {surface: set() for surface in SURFACES}
    registry_dir = Path(repo_root) / REGISTRY_RELATIVE_DIR
    for area in AREAS:
        path = registry_dir / f"{area}{AREA_FILE_SUFFIX}"
        if not path.is_file():
            continue
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, Mapping):
            continue
        for row in document.get("capabilities") or []:
            if not isinstance(row, Mapping):
                continue
            cap_id = str(row.get("id", ""))
            surfaces = row.get("surfaces")
            if not isinstance(surfaces, Mapping):
                continue
            for surface, entries in surfaces.items():
                if surface in mapped and isinstance(entries, list):
                    for entry in entries:
                        if isinstance(entry, str):
                            mapped[surface].setdefault(entry, cap_id)
        for item in document.get("internal") or []:
            if not isinstance(item, Mapping):
                continue
            surface, entry = item.get("surface"), item.get("entry")
            if (
                isinstance(surface, str)
                and surface in internal
                and isinstance(entry, str)
            ):
                internal[surface].add(entry)
    return mapped, {
        surface: frozenset(entries) for surface, entries in internal.items()
    }


def build_report(
    repo_root: Path,
    *,
    commit_sha: str,
    run_date: str,
    probes: Mapping[str, Callable[[], SurfaceInventory]] | None = None,
) -> InventoryReport:
    """Run the four surface probes and diff them against the registry mapping."""
    root = Path(repo_root)
    selected: Mapping[str, Callable[[], SurfaceInventory]] = (
        probes
        if probes is not None
        else {
            "api": probe_api,
            "mcp": probe_mcp,
            "pyqt": lambda: probe_pyqt(root),
            "react": lambda: probe_react(root),
        }
    )
    inventories: list[SurfaceInventory] = []
    for surface in SURFACES:
        probe = selected.get(surface)
        if probe is None:
            inventories.append(
                SurfaceInventory(surface, (), UNVERIFIABLE, "no probe registered")
            )
            continue
        try:
            inventory = probe()
        except Exception as exc:  # noqa: BLE001 - a crashed probe is reported as unverifiable-in-CI
            inventory = SurfaceInventory(
                surface, (), UNVERIFIABLE, f"{type(exc).__name__}: {exc}"
            )
        if inventory.surface != surface:
            raise ValueError(
                f"probe for {surface!r} returned entries for {inventory.surface!r}"
            )
        inventories.append(inventory)
    mapped, internal = load_registry_mapping(root)
    return InventoryReport(
        commit_sha=commit_sha,
        run_date=run_date,
        surfaces=tuple(inventories),
        mapped=mapped,
        internal=internal,
    )


def _git_head(repo_root: Path) -> str:
    """Return the checked-out commit SHA, or ``"unknown"`` when unavailable."""
    result = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    sha = result.stdout.strip()
    return sha if result.returncode == 0 and sha else "unknown"


def _utc_today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def main(
    argv: list[str] | None = None,
    *,
    probes: Mapping[str, Callable[[], SurfaceInventory]] | None = None,
) -> int:
    """Write the JSON and Markdown reports to ``--out-dir``.

    Returns 0 after writing both reports, or 1 when ``--fail-on-missing-surface``
    is set and any surface is missing evidence. Both reports are written before
    the status is decided, so the artifact and job summary still publish the
    reason a surface failed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--commit-sha", default=None)
    parser.add_argument("--run-date", default=None)
    parser.add_argument(
        "--fail-on-missing-surface",
        action="store_true",
        help=(
            "Exit 1, after writing both reports, when any surface is "
            "unverifiable-in-CI or introspects to zero entries."
        ),
    )
    args = parser.parse_args(argv)
    commit_sha = (
        args.commit_sha or os.environ.get("GITHUB_SHA") or _git_head(args.repo_root)
    )
    run_date = args.run_date or _utc_today()
    report = build_report(
        args.repo_root,
        commit_sha=commit_sha,
        run_date=run_date,
        probes=probes,
    )
    payload = json.dumps(report.to_json_dict(), indent=2, ensure_ascii=False) + "\n"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / JSON_FILENAME).write_text(payload, encoding="utf-8", newline="\n")
    (args.out_dir / MARKDOWN_FILENAME).write_text(
        report.render_markdown(), encoding="utf-8", newline="\n"
    )
    unmapped_total = sum(len(report.unmapped(item.surface)) for item in report.surfaces)
    unavailable = [item.surface for item in report.unavailable()]
    print(
        f"capability inventory: unmapped={unmapped_total}; "
        f"unverifiable={unavailable or 'none'}"
    )
    if args.fail_on_missing_surface:
        missing = report.missing_surfaces()
        if missing:
            print(
                "capability inventory: missing surface evidence: " + "; ".join(missing),
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
