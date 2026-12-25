#!/usr/bin/env python3
"""Validate the #15794 B1 parity matrix, tolerances, and approval changelog.

The generated MS-71 ledger ``src/config/engine_capability_matrix.json`` stays
the qualification profile. This gate reads the hand-authored schema v2 files:

- ``src/config/engine_capability_matrix.v2.json``
- ``src/config/parity_tolerances.yaml``
- ``src/config/parity_capability_changelog.yaml``

Precondition: each document is a mapping with ``schema_version`` ``2.0.0``.
With ``--baseline-ref`` the matrix and tolerances are additionally read at that
git ref; a ref that cannot be read is a ``baseline`` finding, never a skip.
Postcondition: the return value is a list of ``code:detail`` strings, empty
when the package meets the epic gate.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "src" / "config"
MATRIX_PATH = CONFIG_DIR / "engine_capability_matrix.v2.json"
TOLERANCES_PATH = CONFIG_DIR / "parity_tolerances.yaml"
CHANGELOG_PATH = CONFIG_DIR / "parity_capability_changelog.yaml"

SCHEMA_VERSION = "2.0.0"
PARITY_ENGINES = frozenset(
    {"drake", "mujoco", "myosuite", "opensim", "pinocchio", "simscape"}
)
STATUS_RANK = {"verified": 2, "claimed": 1, "unsupported": 0}


def _finding(code: str, detail: str) -> str:
    """Return a "code:detail" gate finding, rejecting blank parts."""
    if not code.strip() or not detail.strip():
        raise ValueError("findings need a code and a detail")
    return f"{code}:{detail}"


def _as_mapping(value: Any, label: str) -> tuple[Mapping[str, Any] | None, list[str]]:
    """Coerce a value to a mapping or return a schema finding."""
    if isinstance(value, dict):
        return value, []
    return None, [_finding("schema_version", f"{label} must be a mapping")]


def _require_schema(document: Mapping[str, Any], label: str) -> list[str]:
    """Return a finding unless the document declares schema 2.0.0."""
    if document.get("schema_version") != SCHEMA_VERSION:
        return [_finding("schema_version", f"{label} schema_version must be 2.0.0")]
    return []


def _load_yaml(path: Path) -> tuple[Any, list[str]]:
    """Load YAML from a path, returning an unreadable finding on failure."""
    try:
        return _parse_yaml_text(path.read_text(encoding="utf-8"), path.name)
    except OSError as exc:
        return None, [_finding("unreadable", f"{path.name}: {exc}")]


def _load_json(path: Path) -> tuple[Any, list[str]]:
    """Load JSON from a path, returning an unreadable finding on failure."""
    try:
        return _parse_json_text(path.read_text(encoding="utf-8"), path.name)
    except OSError as exc:
        return None, [_finding("unreadable", f"{path.name}: {exc}")]


def _parse_yaml_text(text: str, label: str) -> tuple[Any, list[str]]:
    """Parse YAML text, returning an unreadable finding on failure."""
    try:
        return yaml.safe_load(text), []
    except yaml.YAMLError as exc:
        return None, [_finding("unreadable", f"{label}: {exc}")]


def _parse_json_text(text: str, label: str) -> tuple[Any, list[str]]:
    """Parse JSON text, returning an unreadable finding on failure."""
    try:
        return json.loads(text), []
    except json.JSONDecodeError as exc:
        return None, [_finding("unreadable", f"{label}: {exc}")]


def _baseline_documents(
    ref: str, matrix_path: Path, tolerances_path: Path
) -> tuple[Any, Any, list[str]]:
    """Return the matrix and tolerances committed at ``ref``.

    Postcondition: either both documents are returned with no findings, or
    both are ``None`` and at least one ``baseline`` finding explains why the
    comparison could not run. A missing ref never silently skips the check.
    """
    documents: list[Any] = []
    findings: list[str] = []
    for path, parse in (
        (matrix_path, _parse_json_text),
        (tolerances_path, _parse_yaml_text),
    ):
        try:
            relative = path.resolve().relative_to(REPO_ROOT.resolve())
        except ValueError:
            findings.append(
                _finding("baseline", f"{ref}: {path.name} is outside the repository")
            )
            continue
        try:
            completed = subprocess.run(
                ["git", "show", f"{ref}:{relative.as_posix()}"],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            findings.append(_finding("baseline", f"{ref}:{path.name}: {exc}"))
            continue
        document, parse_findings = parse(completed.stdout, f"{ref}:{path.name}")
        findings.extend(parse_findings)
        documents.append(document)
    if findings:
        return None, None, findings
    return documents[0], documents[1], []


def _approved(entries: Any, **need: object) -> bool:
    """Return True when a changelog entry approves the requested keys."""
    if not isinstance(entries, list):
        return False
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("codeowners_approval") is not True:
            continue
        if all(entry.get(key) == value for key, value in need.items()):
            return True
    return False


def _tolerance_ids(tolerances: Mapping[str, Any]) -> set[str]:
    """Return the regime ids declared by the tolerances document."""
    regimes = tolerances.get("regimes")
    if not isinstance(regimes, dict):
        return set()
    return {str(key) for key in regimes}


def _bounds(tolerances: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Return regime bound maxima parsed from the tolerances document."""
    regimes = tolerances.get("regimes")
    parsed: dict[str, dict[str, float]] = {}
    if not isinstance(regimes, dict):
        return parsed
    for regime, body in regimes.items():
        if not isinstance(body, dict) or not isinstance(body.get("bounds"), dict):
            continue
        maxima: dict[str, float] = {}
        for name, spec in body["bounds"].items():
            if isinstance(spec, dict) and isinstance(spec.get("max"), (int, float)):
                maxima[str(name)] = float(spec["max"])
        parsed[str(regime)] = maxima
    return parsed


def _check_tolerances(tolerances: Mapping[str, Any]) -> list[str]:
    """Validate the tolerances schema, regimes, and numeric bounds."""
    findings = _require_schema(tolerances, "tolerances")
    regimes = tolerances.get("regimes")
    if not isinstance(regimes, dict) or not regimes:
        findings.append(_finding("tolerances", "regimes must be a non-empty mapping"))
        return findings
    for regime, body in regimes.items():
        if not isinstance(body, dict) or not isinstance(body.get("bounds"), dict):
            findings.append(_finding("tolerances", f"{regime} needs a bounds mapping"))
            continue
        if not body["bounds"]:
            findings.append(
                _finding("tolerances", f"{regime} needs at least one bound")
            )
        for name, spec in body["bounds"].items():
            if not isinstance(spec, dict) or isinstance(spec.get("max"), bool):
                findings.append(_finding("tolerances", f"{regime}.{name} needs max"))
                continue
            if not isinstance(spec.get("max"), (int, float)):
                findings.append(
                    _finding("tolerances", f"{regime}.{name} max must be numeric")
                )
    return findings


def _check_engines(matrix: Mapping[str, Any]) -> list[str]:
    """Validate that the engines list is the six parity engines."""
    engines = matrix.get("engines")
    if not isinstance(engines, list) or any(
        not isinstance(item, str) for item in engines
    ):
        return [_finding("engines", "engines must list the six parity engines")]
    if len(engines) != len(set(engines)):
        return [_finding("duplicate_engine", "engines must be unique")]
    if set(engines) != PARITY_ENGINES:
        return [_finding("engines", "engines must be exactly the six parity engines")]
    return []


def _check_cell(
    capability: str,
    engine: str,
    cell: Any,
    *,
    known_tolerances: set[str],
    capability_tolerance: str,
    release_cycle: int,
    claim_expiry_cycles: int,
) -> list[str]:
    """Validate one capability/engine cell and return its findings."""
    detail = f"{capability}.{engine}"
    if not isinstance(cell, dict):
        return [_finding("cell", f"{detail} must be a mapping")]
    status = cell.get("status")
    if status not in STATUS_RANK:
        return [
            _finding(
                "status", f"{detail} status must be verified, claimed, or unsupported"
            )
        ]
    findings: list[str] = []
    if status == "verified":
        fixture = cell.get("fixture_id")
        tolerance_id = cell.get("tolerance_id")
        if not isinstance(fixture, str) or not fixture.strip():
            findings.append(_finding("verified_missing_fixture", detail))
        if tolerance_id != capability_tolerance or tolerance_id not in known_tolerances:
            findings.append(_finding("unknown_tolerance", detail))
        return findings
    if status == "unsupported":
        issue = cell.get("issue")
        if isinstance(issue, bool) or not isinstance(issue, int) or issue <= 0:
            findings.append(_finding("unsupported_missing_issue", detail))
        return findings
    claimed_cycle = cell.get("claimed_cycle")
    if isinstance(claimed_cycle, bool) or not isinstance(claimed_cycle, int):
        findings.append(_finding("claimed_cycle", detail))
        return findings
    fixture = cell.get("fixture_id")
    has_fixture = isinstance(fixture, str) and bool(fixture.strip())
    if not has_fixture and release_cycle - claimed_cycle >= claim_expiry_cycles:
        findings.append(_finding("claim_expired", detail))
    return findings


def _check_capabilities(
    matrix: Mapping[str, Any], tolerances: Mapping[str, Any]
) -> list[str]:
    """Validate every capability cell against the tolerance ids."""
    findings: list[str] = []
    release_cycle = matrix.get("release_cycle")
    expiry = matrix.get("claim_expiry_cycles")
    if isinstance(release_cycle, bool) or not isinstance(release_cycle, int):
        return [_finding("release_cycle", "release_cycle must be an integer")]
    if isinstance(expiry, bool) or not isinstance(expiry, int) or expiry <= 0:
        return [
            _finding(
                "claim_expiry_cycles", "claim_expiry_cycles must be a positive integer"
            )
        ]
    capabilities = matrix.get("capabilities")
    if not isinstance(capabilities, dict) or not capabilities:
        return [_finding("capabilities", "capabilities must be a non-empty mapping")]
    known = _tolerance_ids(tolerances)
    for name, body in capabilities.items():
        if not isinstance(body, dict):
            findings.append(_finding("capabilities", f"{name} must be a mapping"))
            continue
        tolerance_id = body.get("tolerance_id")
        if not isinstance(tolerance_id, str) or tolerance_id not in known:
            findings.append(_finding("unknown_tolerance", str(name)))
            tolerance_id = ""
        cells = body.get("cells")
        if not isinstance(cells, dict):
            findings.append(_finding("missing_engine", str(name)))
            continue
        for engine in sorted(PARITY_ENGINES):
            if engine not in cells:
                findings.append(_finding("missing_engine", f"{name}.{engine}"))
                continue
            findings.extend(
                _check_cell(
                    str(name),
                    engine,
                    cells[engine],
                    known_tolerances=known,
                    capability_tolerance=tolerance_id,
                    release_cycle=release_cycle,
                    claim_expiry_cycles=expiry,
                )
            )
        for engine in cells:
            if engine not in PARITY_ENGINES:
                findings.append(_finding("unknown_engine", f"{name}.{engine}"))
    return findings


def _check_drift(
    matrix: Mapping[str, Any],
    tolerances: Mapping[str, Any],
    changelog: Mapping[str, Any],
    baseline_matrix: Mapping[str, Any],
    baseline_tolerances: Mapping[str, Any],
) -> list[str]:
    """Flag status downgrades and tolerance loosening vs the baseline."""
    entries = changelog.get("entries")
    findings: list[str] = []
    current_caps = matrix.get("capabilities")
    previous_caps = baseline_matrix.get("capabilities")
    if isinstance(current_caps, dict) and isinstance(previous_caps, dict):
        for name, previous_body in previous_caps.items():
            current_body = current_caps.get(name)
            if not isinstance(previous_body, dict) or not isinstance(
                current_body, dict
            ):
                continue
            previous_cells = previous_body.get("cells")
            current_cells = current_body.get("cells")
            if not isinstance(previous_cells, dict) or not isinstance(
                current_cells, dict
            ):
                continue
            for engine, previous_cell in previous_cells.items():
                current_cell = current_cells.get(engine)
                if not isinstance(previous_cell, dict) or not isinstance(
                    current_cell, dict
                ):
                    continue
                previous_status = previous_cell.get("status")
                current_status = current_cell.get("status")
                if (
                    previous_status not in STATUS_RANK
                    or current_status not in STATUS_RANK
                ):
                    continue
                if STATUS_RANK[current_status] >= STATUS_RANK[previous_status]:
                    continue
                if _approved(
                    entries,
                    kind="status_downgrade",
                    capability=name,
                    engine=engine,
                ):
                    continue
                findings.append(_finding("status_downgraded", f"{name}.{engine}"))
    current_bounds = _bounds(tolerances)
    previous_bounds = _bounds(baseline_tolerances)
    for regime, old_bounds in previous_bounds.items():
        new_bounds = current_bounds.get(regime, {})
        for bound, old_max in old_bounds.items():
            new_max = new_bounds.get(bound)
            if new_max is not None and new_max <= old_max:
                continue
            if _approved(
                entries,
                kind="tolerance_loosening",
                regime=regime,
                bound=bound,
            ):
                continue
            findings.append(_finding("tolerance_loosened", f"{regime}.{bound}"))
    return findings


def validate_matrix(
    matrix: Any,
    tolerances: Any,
    changelog: Any,
    *,
    baseline_matrix: Any = None,
    baseline_tolerances: Any = None,
) -> list[str]:
    """Return gate findings. Empty means the package may ship."""
    findings: list[str] = []
    matrix_map, matrix_errors = _as_mapping(matrix, "matrix")
    tolerances_map, tolerance_errors = _as_mapping(tolerances, "tolerances")
    changelog_map, changelog_errors = _as_mapping(changelog, "changelog")
    findings.extend(matrix_errors + tolerance_errors + changelog_errors)
    if matrix_map is None or tolerances_map is None or changelog_map is None:
        return findings
    findings.extend(_require_schema(matrix_map, "matrix"))
    findings.extend(_require_schema(changelog_map, "changelog"))
    findings.extend(_check_tolerances(tolerances_map))
    findings.extend(_check_engines(matrix_map))
    findings.extend(_check_capabilities(matrix_map, tolerances_map))
    if baseline_matrix is not None or baseline_tolerances is not None:
        base_matrix, base_matrix_errors = _as_mapping(
            baseline_matrix, "baseline matrix"
        )
        base_tolerances, base_tolerance_errors = _as_mapping(
            baseline_tolerances, "baseline tolerances"
        )
        findings.extend(base_matrix_errors + base_tolerance_errors)
        if base_matrix is not None and base_tolerances is not None:
            findings.extend(
                _check_drift(
                    matrix_map,
                    tolerances_map,
                    changelog_map,
                    base_matrix,
                    base_tolerances,
                )
            )
    if any(not isinstance(item, str) or not item.strip() for item in findings):
        raise RuntimeError("validator findings must be non-empty strings")
    return findings


def validate_paths(
    matrix_path: Path = MATRIX_PATH,
    tolerances_path: Path = TOLERANCES_PATH,
    changelog_path: Path = CHANGELOG_PATH,
    *,
    baseline_ref: str | None = None,
) -> list[str]:
    """Load the three committed documents and validate them.

    With ``baseline_ref`` the matrix and tolerances are also read at that git
    ref, so a loosened ceiling is reported as ``tolerance_loosened`` unless the
    changelog approves it (#17397 FC-032).
    """
    matrix, matrix_errors = _load_json(matrix_path)
    tolerances, tolerance_errors = _load_yaml(tolerances_path)
    changelog, changelog_errors = _load_yaml(changelog_path)
    findings = matrix_errors + tolerance_errors + changelog_errors
    if findings:
        return findings
    if baseline_ref is None:
        return validate_matrix(matrix, tolerances, changelog)
    baseline_matrix, baseline_tolerances, baseline_findings = _baseline_documents(
        baseline_ref, matrix_path, tolerances_path
    )
    if baseline_findings:
        return baseline_findings
    return validate_matrix(
        matrix,
        tolerances,
        changelog,
        baseline_matrix=baseline_matrix,
        baseline_tolerances=baseline_tolerances,
    )


def main(argv: list[str] | None = None) -> int:
    """Exit 0 when the parity package passes, else 1."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    parser.add_argument("--tolerances", type=Path, default=TOLERANCES_PATH)
    parser.add_argument("--changelog", type=Path, default=CHANGELOG_PATH)
    parser.add_argument(
        "--baseline-ref",
        default=None,
        help=(
            "git ref to compare ceilings and statuses against, e.g. origin/main. "
            "Required on pull requests; an unreadable ref fails the gate."
        ),
    )
    args = parser.parse_args(argv)
    findings = validate_paths(
        args.matrix,
        args.tolerances,
        args.changelog,
        baseline_ref=args.baseline_ref,
    )
    for finding in findings:
        print(finding, file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
