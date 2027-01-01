#!/usr/bin/env python3
"""Refuse CI jobs that build the project before fetching the pinned Tools.

``build_hooks.py`` refuses a CI or release build unless the pinned
``vendor/ud-tools`` package roots are present, and ``actions/checkout`` skips
submodules. A job that runs ``pip install -e .`` (or ``python -m build``)
without first materialising Tools therefore fails at install time, but only
when that job next runs. The weekly Heavy Integration Tests lane failed nine
scheduled runs that way (#16701).

A job is covered when, before the install step, it uses
``./.github/actions/fetch-pinned-tools``, runs ``git submodule update`` on
``vendor/ud-tools``, or checks the repository out with submodules. Step order
is what counts; ``if:`` conditions are not evaluated, so a fetch step must not
be conditioned more narrowly than the install it protects.

Known gaps live in ``scripts/config/pinned_tools_install_gaps.json``, each
tied to an open issue. The check fails on any uncovered job missing from that
ledger and on any ledger entry whose gap no longer exists, so the ledger can
only shrink.

Exit codes: 0 when the workflows match the ledger, 1 otherwise.

Usage::

    python3 -m scripts.ci.check_pinned_tools_install
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
KNOWN_GAPS_PATH = REPO_ROOT / "scripts" / "config" / "pinned_tools_install_gaps.json"

EXIT_OK = 0
EXIT_VIOLATIONS = 1

FETCH_ACTION = "./.github/actions/fetch-pinned-tools"
TOOLS_PATH = "vendor/ud-tools"
_CHECKOUT_ACTION = "actions/checkout@"
_SUBMODULE_CHECKOUT_VALUES = frozenset({"true", "recursive"})
_SUBMODULE_UPDATE = re.compile(
    rf"\bgit\b[^\n]*\bsubmodule\s+update\b[^\n]*{re.escape(TOOLS_PATH)}"
)
_PROJECT_TARGET = re.compile(r"^\.(\[[^\]]*\])?$")
_PIP_BUILD_VERBS = frozenset({"install", "wheel"})
_COMMAND_SEPARATORS = re.compile(r"&&|\|\||[;|]")


@dataclass(frozen=True, order=True)
class InstallSite:
    """One workflow step that builds the project without the pinned Tools."""

    workflow: str
    job: str
    step: str


def _tokens(segment: str) -> list[str]:
    try:
        return shlex.split(segment, comments=True)
    except ValueError:
        return segment.split()


def _builds_project(tokens: Sequence[str]) -> bool:
    """Return whether one shell command installs or builds the project root."""
    for index, token in enumerate(tokens):
        if token == "-m" and tokens[index + 1 : index + 2] == ["build"]:
            return True
        if Path(token).name in {"pip", "pip3"} or (
            token == "-m" and tokens[index + 1 : index + 2] == ["pip"]
        ):
            verb_at = index + (2 if token == "-m" else 1)
            verb = tokens[verb_at] if verb_at < len(tokens) else ""
            if verb in _PIP_BUILD_VERBS:
                return any(_PROJECT_TARGET.match(arg) for arg in tokens[verb_at + 1 :])
    return False


def runs_project_build(script: str) -> bool:
    """Return whether a ``run:`` script installs or builds the project root."""
    if not isinstance(script, str):
        raise TypeError(f"run script must be a string, got {type(script).__name__}")
    joined = script.replace("\\\n", " ")
    for line in joined.splitlines():
        for segment in _COMMAND_SEPARATORS.split(line):
            if _builds_project(_tokens(segment)):
                return True
    return False


def materialises_tools(step: Mapping[str, Any]) -> bool:
    """Return whether a step leaves the pinned Tools at ``vendor/ud-tools``."""
    uses = str(step.get("uses", ""))
    if uses == FETCH_ACTION:
        return True
    if _SUBMODULE_UPDATE.search(str(step.get("run", ""))):
        return True
    options = step.get("with") or {}
    return (
        uses.startswith(_CHECKOUT_ACTION)
        and isinstance(options, Mapping)
        and not options.get("path")
        and str(options.get("submodules", "false")).lower()
        in _SUBMODULE_CHECKOUT_VALUES
    )


def uncovered_installs(name: str, document: Mapping[str, Any]) -> list[InstallSite]:
    """Return the project builds in one workflow that precede any Tools fetch."""
    jobs = document.get("jobs") or {}
    if not isinstance(jobs, Mapping):
        raise ValueError(f"{name}: 'jobs' must be a mapping")
    sites: list[InstallSite] = []
    for job_id, job in jobs.items():
        covered = False
        steps = (job or {}).get("steps") or [] if isinstance(job, Mapping) else []
        for position, step in enumerate(steps, start=1):
            if not isinstance(step, Mapping):
                continue
            covered = covered or materialises_tools(step)
            run = step.get("run")
            if not covered and isinstance(run, str) and runs_project_build(run):
                label = str(step.get("name") or f"step {position}")
                sites.append(InstallSite(name, str(job_id), label))
    return sites


def find_uncovered_installs(workflows_dir: Path) -> list[InstallSite]:
    """Scan every workflow file and return its uncovered project builds."""
    if not workflows_dir.is_dir():
        raise ValueError(f"workflow directory not found: {workflows_dir}")
    sites: list[InstallSite] = []
    for path in sorted([*workflows_dir.glob("*.yml"), *workflows_dir.glob("*.yaml")]):
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(document, Mapping):
            raise ValueError(f"{path.name}: workflow must be a mapping")
        sites.extend(uncovered_installs(path.name, document))
    return sorted(sites)


def _require_text(entry: Mapping[str, Any], key: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"known-gap entry needs a non-empty '{key}': {entry}")
    return value


def load_known_gaps(path: Path) -> list[tuple[str, str]]:
    """Load the ``(workflow, job)`` pairs the ledger excuses, validating each."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("known_gaps") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError(f"{path.name}: known-gap ledger needs a 'known_gaps' list")
    gaps: list[tuple[str, str]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError(f"known-gap entry must be an object: {entry!r}")
        issue = entry.get("issue")
        if isinstance(issue, bool) or not isinstance(issue, int) or issue <= 0:
            raise ValueError(f"known-gap entry needs a positive issue number: {entry}")
        _require_text(entry, "reason")
        key = (_require_text(entry, "workflow"), _require_text(entry, "job"))
        if key in gaps:
            raise ValueError(f"duplicate known-gap entry for {key[0]}:{key[1]}")
        gaps.append(key)
    return gaps


def main(argv: Sequence[str] | None = None) -> int:
    """Compare the workflows with the known-gap ledger and report differences."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workflows", type=Path, default=WORKFLOWS_DIR)
    parser.add_argument("--known-gaps", type=Path, default=KNOWN_GAPS_PATH)
    args = parser.parse_args(argv)

    sites = find_uncovered_installs(args.workflows)
    ledger = set(load_known_gaps(args.known_gaps))
    found = {(site.workflow, site.job) for site in sites}
    new = [site for site in sites if (site.workflow, site.job) not in ledger]
    stale = sorted(ledger - found)
    for site in new:
        print(
            f"{site.workflow}: job '{site.job}' step '{site.step}' builds the "
            f"project before fetching the pinned Tools; add "
            f"`uses: {FETCH_ACTION}` before it (#16701)"
        )
    for workflow, job in stale:
        print(f"{workflow}: job '{job}' is covered now; drop its known-gap entry")
    if new or stale:
        return EXIT_VIOLATIONS
    print(f"pinned Tools install guard: OK ({len(ledger)} ledgered gap(s))")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
