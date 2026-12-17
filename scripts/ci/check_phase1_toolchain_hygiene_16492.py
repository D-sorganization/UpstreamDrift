#!/usr/bin/env python3
"""Phase 1 toolchain, quarantine and shadow-waiver hygiene gate (#16492).

Three read-only gates, each returning a sorted tuple of :class:`HygieneViolation`:

* :func:`validate_toolchain_config` — mypy ``python_version`` matches the
  ``requires-python`` floor, ``warn_unused_ignores`` is on, no blanket
  ``ignore_errors`` on core packages, numpy carries both ``>=`` and ``<``
  bounds, and pytest runs with ``xfail_strict`` plus strict markers/config.
* :func:`scan_core_quarantined_tests` — no quarantine markers in core test
  trees; every xfail names an issue (``#N``) and an ``expires: YYYY-MM-DD``
  tag inside the closed 0..90-day window.
* :func:`validate_shadow_waivers` — every ``scripts/config/shadow_modules.yaml``
  entry is owned, its ``sunset_date`` sits in the same 0..90-day window
  (ADR-ruled entries are permanent), and the ledger stays under the ratchet.

CLI exit codes: 0 all gates pass, 1 policy violations, 2 bad arguments or
missing/corrupt inputs. Contracts use ``require``/``ensure`` so they survive
``python -O``. Nothing is ever written to disk.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import re
import sys
import tomllib
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.shared.python.contracts import (  # noqa: E402
    ContractViolationError,
    PostconditionError,
    PreconditionError,
)


def require(condition: bool, message: str, value: Any = None) -> None:
    """Precondition that stays enforced under ``python -O`` (AC-5).

    The shared ``contracts.require`` defaults to OFF when ``__debug__`` is
    false; a CI gate must fail closed regardless, so raise the shared
    exception type unconditionally.
    """
    if not condition:
        raise PreconditionError(message, value)


def ensure(condition: bool, message: str, value: Any = None) -> None:
    """Postcondition counterpart of :func:`require`, also ``-O`` safe."""
    if not condition:
        raise PostconditionError(message, value)


MAX_TTL_DAYS = 90
MAX_SHADOW_WAIVERS = 15
CORE_TEST_SUBDIRS = ("tests/unit", "tests/shared")
SHADOW_LEDGER = Path("scripts") / "config" / "shadow_modules.yaml"

_OWNER_RE = re.compile(r"^@[A-Za-z0-9][A-Za-z0-9_-]{0,38}(/[A-Za-z0-9][\w.-]*)?$")
_PLACEHOLDER_OWNERS = frozenset({"", "tbd", "todo", "unowned", "none"})
_ISSUE_RE = re.compile(r"#\d+")
_EXPIRES_RE = re.compile(r"expires:\s*(\d{4}-\d{2}-\d{2})")
_PY_FLOOR_RE = re.compile(r">=\s*(\d+)\.(\d+)")
_NUMPY_RE = re.compile(r"^numpy(?![\w-])\s*(?:\[[^\]]*\])?\s*(.*)$", re.IGNORECASE)
_CORE_MYPY_PREFIXES = ("src.shared.python", "src.engines", "src.api")
_QUARANTINE_NAMES = frozenset({"pytest.mark.quarantine", "pytest.mark.quarantined"})
_XFAIL_NAMES = frozenset({"pytest.mark.xfail", "mark.xfail", "pytest.xfail"})


class HygieneInputError(ValueError):
    """An input file exists but is not structurally usable (exit code 2)."""


@dataclass(frozen=True, slots=True)
class HygieneViolation:
    """One policy finding: stable ``code``, ``location`` and human ``message``."""

    code: str
    location: str
    message: str


@dataclass(frozen=True, slots=True)
class Phase1HygieneReport:
    """Aggregate verdict; ``passed`` iff there are zero violations."""

    as_of_date: str
    passed: bool
    violation_count: int
    violations: tuple[HygieneViolation, ...]

    def to_json(self) -> str:
        """Serialise deterministically (sorted keys, violations pre-sorted)."""
        payload = asdict(self)
        payload["violations"] = [asdict(v) for v in self.violations]
        return json.dumps(payload, indent=2, sort_keys=True)


def _finalise(found: list[HygieneViolation]) -> tuple[HygieneViolation, ...]:
    """Sort findings by (code, location, message) and check the postcondition."""
    result = tuple(sorted(found, key=lambda v: (v.code, v.location, v.message)))
    ensure(
        all(isinstance(v, HygieneViolation) and v.code and v.message for v in result),
        "validators must return a tuple of non-empty HygieneViolation",
    )
    return result


def _require_ttl_args(as_of_date: Any, max_ttl_days: Any) -> None:
    require(
        isinstance(as_of_date, dt.date) and not isinstance(as_of_date, dt.datetime),
        "as_of_date must be a calendar date",
        as_of_date,
    )
    require(
        isinstance(max_ttl_days, int)
        and not isinstance(max_ttl_days, bool)
        and 1 <= max_ttl_days <= MAX_TTL_DAYS,
        f"max_ttl_days must be in [1, {MAX_TTL_DAYS}]",
        max_ttl_days,
    )


def _check_ttl_window(
    raw_date: Any,
    as_of_date: dt.date,
    max_ttl_days: int,
    *,
    prefix: str,
    location: str,
) -> list[HygieneViolation]:
    """Shared closed 0..max_ttl_days window (INV-TTL-01) for xfails and waivers."""
    try:
        expires = dt.date.fromisoformat(str(raw_date))
    except ValueError:
        msg = f"expiry {raw_date!r} is not an ISO-8601 date"
        return [HygieneViolation(f"{prefix}_EXPIRY_INVALID", location, msg)]
    days = (expires - as_of_date).days
    if days < 0:
        msg = f"expired {expires.isoformat()} ({-days} day(s) ago)"
        return [HygieneViolation(f"{prefix}_EXPIRED", location, msg)]
    if days > max_ttl_days:
        msg = f"expiry {expires.isoformat()} is {days} days out (max {max_ttl_days})"
        return [HygieneViolation(f"{prefix}_TTL_EXCEEDED", location, msg)]
    return []


# ── AC-1: toolchain alignment ──────────────────────────────────────────────


def _mypy_violations(
    project: dict[str, Any], mypy: dict[str, Any]
) -> Iterator[HygieneViolation]:
    floor = _PY_FLOOR_RE.search(str(project.get("requires-python", "")))
    expected = f"{floor.group(1)}.{floor.group(2)}" if floor else None
    if expected is None or str(mypy.get("python_version")) != expected:
        msg = f"tool.mypy.python_version={mypy.get('python_version')!r}, expected {expected!r}"
        yield HygieneViolation("MYPY_PYTHON_VERSION_MISMATCH", "tool.mypy", msg)
    if mypy.get("warn_unused_ignores") is not True:
        msg = "tool.mypy.warn_unused_ignores must be true"
        yield HygieneViolation("MYPY_WARN_UNUSED_IGNORES_DISABLED", "tool.mypy", msg)
    if mypy.get("ignore_errors") is True:
        msg = "global ignore_errors=true silences every core package"
        yield HygieneViolation("MYPY_CORE_IGNORE_ERRORS_FORBIDDEN", "tool.mypy", msg)
    for index, override in enumerate(mypy.get("overrides", [])):
        modules = override.get("module", [])
        modules = [modules] if isinstance(modules, str) else list(modules)
        core = [m for m in modules if str(m).startswith(_CORE_MYPY_PREFIXES)]
        if core and override.get("ignore_errors") is True:
            msg = f"ignore_errors=true on core modules {core}"
            loc = f"tool.mypy.overrides[{index}]"
            yield HygieneViolation("MYPY_CORE_IGNORE_ERRORS_FORBIDDEN", loc, msg)


def _numpy_is_bounded(dependencies: list[Any]) -> bool:
    for dep in dependencies:
        match = _NUMPY_RE.match(str(dep).split(";", 1)[0].strip())
        if match:
            spec = match.group(1)
            return ">=" in spec and "<" in spec.replace("<=", "") and "*" not in spec
    return False


def _pytest_violations(ini: dict[str, Any]) -> Iterator[HygieneViolation]:
    loc = "tool.pytest.ini_options"
    if ini.get("xfail_strict") is not True:
        yield HygieneViolation(
            "PYTEST_XFAIL_STRICT_DISABLED", loc, "xfail_strict must be true"
        )
    addopts = ini.get("addopts", [])
    flags = set(addopts.split() if isinstance(addopts, str) else map(str, addopts))
    markers = "--strict-markers" in flags or ini.get("strict_markers") is True
    config = "--strict-config" in flags or ini.get("strict_config") is True
    if not (markers and config):
        msg = "pytest must run with --strict-markers and --strict-config"
        yield HygieneViolation("PYTEST_STRICT_FLAGS_MISSING", loc, msg)


def validate_toolchain_config(pyproject_path: Path) -> tuple[HygieneViolation, ...]:
    """Check mypy, numpy and pytest alignment in ``pyproject.toml`` (AC-1).

    Raises:
        ContractViolationError: ``pyproject_path`` is not an existing file.
        tomllib.TOMLDecodeError: the file is not valid TOML.
    """
    require(
        isinstance(pyproject_path, Path) and pyproject_path.is_file(),
        "pyproject_path must reference an existing file",
        pyproject_path,
    )
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project", {})
    tool = data.get("tool", {})
    found = list(_mypy_violations(project, tool.get("mypy", {})))
    if not _numpy_is_bounded(project.get("dependencies", [])):
        msg = "numpy must be pinned with both a >= lower and a < upper bound"
        found.append(
            HygieneViolation("NUMPY_UNBOUNDED_SPEC", "project.dependencies", msg)
        )
    found.extend(_pytest_violations(tool.get("pytest", {}).get("ini_options", {})))
    return _finalise(found)


# ── AC-2: quarantined / unbounded xfail tests ──────────────────────────────


def _dotted(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _xfail_reason(call: ast.Call | None, imperative: bool) -> str:
    if call is None:
        return ""
    candidates = [kw.value for kw in call.keywords if kw.arg == "reason"]
    if imperative and call.args:
        candidates.append(call.args[0])
    for value in candidates:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return value.value
    return ""


def _inspect_test_file_ast(
    path: Path, display: str, as_of_date: dt.date, max_ttl_days: int
) -> list[HygieneViolation]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    call_funcs = {id(n.func): n for n in ast.walk(tree) if isinstance(n, ast.Call)}
    found: list[HygieneViolation] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        name, loc = _dotted(node), f"{display}:{node.lineno}"
        if name in _QUARANTINE_NAMES:
            msg = f"{name} is forbidden in core test trees"
            found.append(HygieneViolation("CORE_QUARANTINE_FORBIDDEN", loc, msg))
        elif name in _XFAIL_NAMES:
            reason = _xfail_reason(call_funcs.get(id(node)), name == "pytest.xfail")
            expiry = _EXPIRES_RE.search(reason)
            if not (expiry and _ISSUE_RE.search(reason)):
                msg = f"xfail reason {reason!r} needs '#<issue>' and 'expires: YYYY-MM-DD'"
                found.append(
                    HygieneViolation("XFAIL_MISSING_EXPIRY_OR_ISSUE", loc, msg)
                )
                continue
            found.extend(
                _check_ttl_window(
                    expiry.group(1),
                    as_of_date,
                    max_ttl_days,
                    prefix="XFAIL",
                    location=loc,
                )
            )
    return found


def scan_core_quarantined_tests(
    core_test_roots: tuple[Path, ...],
    *,
    as_of_date: dt.date,
    max_ttl_days: int = MAX_TTL_DAYS,
) -> tuple[HygieneViolation, ...]:
    """AST-scan ``test_*.py`` under the core roots for quarantine/xfail debt (AC-2)."""
    require(
        isinstance(core_test_roots, tuple)
        and len(core_test_roots) >= 1
        and all(isinstance(r, Path) and r.is_dir() for r in core_test_roots),
        "core_test_roots must be a non-empty tuple of existing directories",
        core_test_roots,
    )
    _require_ttl_args(as_of_date, max_ttl_days)
    found: list[HygieneViolation] = []
    for root in core_test_roots:
        for path in sorted(root.rglob("test_*.py")):
            display = path.relative_to(root.parent).as_posix()
            found.extend(
                _inspect_test_file_ast(path, display, as_of_date, max_ttl_days)
            )
    return _finalise(found)


# ── AC-3: shadow-waiver ledger ─────────────────────────────────────────────


def _owner_is_valid(owner: Any) -> bool:
    if not isinstance(owner, str):
        return False
    bare = owner.strip().lstrip("@").lower()
    return bare not in _PLACEHOLDER_OWNERS and bool(_OWNER_RE.match(owner.strip()))


def _load_shadows(waivers_path: Path) -> dict[str, Any]:
    data = yaml.safe_load(waivers_path.read_text(encoding="utf-8")) or {}
    shadows = data.get("shadows") if isinstance(data, dict) else None
    if not isinstance(shadows, dict) or not all(
        isinstance(v, dict) for v in shadows.values()
    ):
        raise HygieneInputError(f"{waivers_path}: 'shadows' must map names to entries")
    return shadows


def validate_shadow_waivers(
    waivers_path: Path,
    *,
    as_of_date: dt.date,
    max_waivers: int = MAX_SHADOW_WAIVERS,
    max_ttl_days: int = MAX_TTL_DAYS,
) -> tuple[HygieneViolation, ...]:
    """Check owner, sunset window and count ratchet of the shadow ledger (AC-3).

    Entries carrying an ``adr_ruling`` are permanent architectural splits and are
    exempt from the sunset window, but still need an owner and count toward the
    ratchet. ADR path validity stays with ``test_no_shadow_of_tools_shared``.
    """
    require(
        isinstance(waivers_path, Path) and waivers_path.is_file(),
        "waivers_path must reference an existing shadow_modules.yaml",
        waivers_path,
    )
    require(
        isinstance(max_waivers, int)
        and not isinstance(max_waivers, bool)
        and max_waivers >= 1,
        "max_waivers must be >= 1",
        max_waivers,
    )
    _require_ttl_args(as_of_date, max_ttl_days)
    shadows = _load_shadows(waivers_path)
    found: list[HygieneViolation] = []
    for name, entry in shadows.items():
        loc = f"shadows.{name}"
        if not _owner_is_valid(entry.get("owner")):
            msg = f"owner {entry.get('owner')!r} is missing, a placeholder or malformed"
            found.append(HygieneViolation("WAIVER_UNOWNED", loc, msg))
        if not entry.get("adr_ruling"):
            found.extend(
                _check_ttl_window(
                    entry.get("sunset_date"),
                    as_of_date,
                    max_ttl_days,
                    prefix="WAIVER",
                    location=loc,
                )
            )
    if len(shadows) > max_waivers:
        msg = f"{len(shadows)} waivers exceed the ratchet ceiling of {max_waivers}"
        found.append(
            HygieneViolation("WAIVER_COUNT_RATCHET_EXCEEDED", str(SHADOW_LEDGER), msg)
        )
    return _finalise(found)


# ── AC-4: aggregate + CLI ──────────────────────────────────────────────────


def run_phase1_hygiene_check(
    repo_root: Path,
    *,
    as_of_date: dt.date,
    max_waivers: int = MAX_SHADOW_WAIVERS,
) -> Phase1HygieneReport:
    """Run all three gates against ``repo_root`` and return a frozen report."""
    require(
        isinstance(repo_root, Path) and repo_root.is_dir(),
        "repo_root must be an existing directory",
        repo_root,
    )
    roots = tuple(
        repo_root / sub for sub in CORE_TEST_SUBDIRS if (repo_root / sub).is_dir()
    )
    violations = _finalise(
        [
            *validate_toolchain_config(repo_root / "pyproject.toml"),
            *scan_core_quarantined_tests(roots, as_of_date=as_of_date),
            *validate_shadow_waivers(
                repo_root / SHADOW_LEDGER,
                as_of_date=as_of_date,
                max_waivers=max_waivers,
            ),
        ]
    )
    report = Phase1HygieneReport(
        as_of_date.isoformat(), not violations, len(violations), violations
    )
    ensure(
        report.passed == (report.violation_count == 0),
        "passed must equal zero violations",
    )
    ensure(
        report.violation_count == len(report.violations), "violation_count must match"
    )
    return report


def _iso_date(raw: str) -> dt.date:
    try:
        return dt.date.fromisoformat(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not an ISO-8601 date: {raw!r}") from exc


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns 0 pass, 1 violations, 2 bad args or inputs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--as-of-date", type=_iso_date, default=dt.datetime.now(dt.UTC).date()
    )
    parser.add_argument("--max-waivers", type=int, default=MAX_SHADOW_WAIVERS)
    parser.add_argument("--json", action="store_true", help="emit a JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    try:
        report = run_phase1_hygiene_check(
            args.repo_root, as_of_date=args.as_of_date, max_waivers=args.max_waivers
        )
    except (
        ContractViolationError,
        HygieneInputError,
        OSError,
        SyntaxError,
        UnicodeDecodeError,
        tomllib.TOMLDecodeError,
        yaml.YAMLError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(report.to_json())
    else:
        for v in report.violations:
            print(f"{v.code}\t{v.location}\t{v.message}")
        print(f"{report.violation_count} violation(s); passed={report.passed}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
