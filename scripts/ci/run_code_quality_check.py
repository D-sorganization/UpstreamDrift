#!/usr/bin/env python3
"""Run the code-quality checker and return its status unchanged (#15765).

Review events (pull_request, merge_group, main-advance push) keep the direct
checker status. Non-review events (schedule, workflow_dispatch) audit the whole
tree; that audit compares parsed findings against an accountable checked-in
baseline and fails on any new finding, any stale entry, and any malformed
baseline — the checker's status is interpreted, never masked (#17077). The
pattern mirrors ``scripts/ci/run_full_mypy_baseline.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

FindingKey = tuple[str, str]

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKER = REPO_ROOT / "src/tools/code_quality_check.py"
DEFAULT_BASELINE = REPO_ROOT / "scripts" / "config" / "code_quality_baseline.json"
BASELINE_SCHEMA_VERSION = 1
ZERO_SHA = "0" * 40
GIT_TIMEOUT_SECONDS = 120
CHECKER_TIMEOUT_SECONDS = 1200
DISPLAY_LIMIT = 25


def diff_base_for_event(
    event_name: str,
    *,
    base_ref: str,
    before_sha: str,
    merge_group_base_sha: str,
) -> str | None:
    """Return a review diff base, or None when the caller audits the tree.

    Preconditions: ``event_name`` is a non-empty string.
    Postcondition: None selects a full audit; a string is a git revision.
    """
    if not isinstance(event_name, str) or not event_name.strip():
        raise ValueError("event_name must be a non-empty string")
    if event_name == "pull_request":
        if not isinstance(base_ref, str) or not base_ref.strip():
            raise ValueError("pull_request requires base_ref")
        return f"origin/{base_ref.strip()}"
    if event_name == "push":
        if isinstance(before_sha, str) and before_sha.strip() not in {"", ZERO_SHA}:
            return before_sha.strip()
        return None
    if event_name == "merge_group":
        if (
            not isinstance(merge_group_base_sha, str)
            or not merge_group_base_sha.strip()
        ):
            raise ValueError("merge_group requires merge_group_base_sha")
        return merge_group_base_sha.strip()
    return None


def is_product_python(path: str) -> bool:
    """Return whether ``path`` is product Python rather than the test corpus.

    The tests embed the banned strings they assert on. A review diff that
    touches those files must not treat the corpus as product code.

    Preconditions: ``path`` is a string.
    """
    if not isinstance(path, str):
        raise TypeError("changed path must be a string")
    normalized = path.replace("\\", "/")
    if not normalized.endswith(".py"):
        return False
    return "tests" not in PurePosixPath(normalized).parts


def python_paths(changed_paths: list[str]) -> list[str]:
    """Return product Python paths from ``changed_paths``.

    Preconditions: ``changed_paths`` is a list of strings.
    """
    if not isinstance(changed_paths, list):
        raise TypeError("changed_paths must be a list")
    selected: list[str] = []
    for path in changed_paths:
        if is_product_python(path):
            selected.append(path)
    return selected


_QUOTED_IDENT = re.compile(r"'[^']*'")
_FILE_HEADER = re.compile(r"^\S.*\.py:$")
_FINDING = re.compile(r"^  Line \d+: (.+)$")
_LINELESS_FINDING = re.compile(r"^  (\S.*)$")


def finding_template(message: str) -> str:
    """Collapse per-identifier message detail into a rename-stable template.

    Preconditions: ``message`` is a string. Two findings whose messages differ
    only in quoted identifiers (renamed functions) share one identity, so a
    rename does not double-report as new-plus-stale debt.
    """
    return _QUOTED_IDENT.sub("<id>", message).strip()


def parse_findings(output: str) -> Counter[FindingKey]:
    """Return ``(slash-path, message-template) -> count`` from checker stderr.

    Preconditions: ``output`` is the checker's captured combined stderr in its
    documented report shape (file header ending in ``.py:``; findings indented
    two spaces). Out-of-scope files and decoration lines are not counted.
    """
    findings: Counter[FindingKey] = Counter()
    current: str | None = None
    for line in output.splitlines():
        if _FILE_HEADER.match(line):
            candidate = normalize_path(line.rstrip(":"))
            current = candidate if in_audit_scope(candidate) else None
            continue
        if current is None:
            continue
        match = _FINDING.match(line) or _LINELESS_FINDING.match(line)
        if match and not line.startswith("    "):
            findings[(current, finding_template(match.group(1)))] += 1
    return findings


def normalize_path(path: str) -> str:
    """Return a checker path with forward slashes and no surrounding space."""
    return path.strip().replace("\\", "/")


_TOTAL_LINE = re.compile(r"^Total issues: (\d+)$", re.MULTILINE)


def _reported_issue_count(output: str) -> int:
    """Return the checker's own reported total, or 0 when it never got there."""
    match = _TOTAL_LINE.search(output)
    return int(match.group(1)) if match else 0


def in_audit_scope(path: str) -> bool:
    """Return whether ``path`` participates in the scheduled tree audit.

    The test corpus embeds the banned strings it asserts on (see
    ``is_product_python``) and the ``vendor/`` Tools tree is byte-locked to
    its canonical repo (see the checker's child-copy exemption); neither is
    UpstreamDrift product debt.
    """
    parts = PurePosixPath(normalize_path(path)).parts
    if not parts or parts[0].lower().endswith(":"):
        return False
    return "tests" not in parts and "vendor" not in parts


def _entry_text(key: FindingKey, count: int) -> str:
    """Render one baseline entry as ``path|message|count``."""
    path_value, message = key
    if "|" in message:
        raise ValueError(f"message containing | cannot be baselined: {message!r}")
    return f"{path_value}|{message}|{count}"


def _parse_entry(raw: object) -> tuple[FindingKey, int]:
    """Parse one ``path|message|count`` baseline entry.

    Raises:
        ValueError: if the entry is malformed (fail closed).
    """
    if not isinstance(raw, str) or raw.count("|") != 2:
        raise ValueError("baseline finding must be a path|message|count string")
    path_value, message, count_text = raw.split("|")
    if not path_value.strip():
        raise ValueError("baseline finding path must be non-empty")
    if not message.strip():
        raise ValueError("baseline finding message must be non-empty")
    try:
        count = int(count_text)
    except ValueError:
        raise ValueError(f"baseline count {count_text!r} is not an integer") from None
    if count <= 0:
        raise ValueError("baseline finding count must be a positive integer")
    key = (normalize_path(path_value), message.strip())
    if not in_audit_scope(key[0]):
        raise ValueError(f"baseline path {key[0]!r} is outside the audit scope")
    return key, count


def load_baseline(path: Path) -> Counter[FindingKey]:
    """Load the checked-in quality-debt baseline as a finding counter.

    Raises:
        ValueError: if the document is not the expected shape (fail closed).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("baseline must be a JSON object")
    if data.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {BASELINE_SCHEMA_VERSION}")
    raw = data.get("findings")
    if not isinstance(raw, list):
        raise ValueError("baseline findings must be a list")
    loaded: Counter[FindingKey] = Counter()
    for entry in raw:
        key, count = _parse_entry(entry)
        loaded[key] += count
    return loaded


def write_baseline(path: Path, findings: Counter[FindingKey], command: str) -> None:
    """Write a sorted baseline snapshot with one entry per line.

    Entries are pipe-delimited strings, not objects: prettier reformats every
    JSON object onto multiple lines, which would quadruple this generated
    ledger and fight the writer on each regeneration (#17077).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "command": command,
        "findings": [
            _entry_text(key, count) for key, count in sorted(findings.items())
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def compare_to_baseline(
    current: Counter[FindingKey], baseline: Counter[FindingKey]
) -> tuple[Counter[FindingKey], Counter[FindingKey]]:
    """Return ``(new_findings, stale_baseline_findings)`` by exact count.

    An identity counted more often than baselined is new debt; one counted
    less often is stale debt that must be burned into a regenerated baseline,
    mirroring the mypy baseline's no-drift rule (#16743 precedent, #17077).
    """
    new: Counter[FindingKey] = Counter()
    stale: Counter[FindingKey] = Counter()
    for key in set(current) | set(baseline):
        delta = current.get(key, 0) - baseline.get(key, 0)
        if delta > 0:
            new[key] = delta
        elif delta < 0:
            stale[key] = -delta
    return new, stale


def run_checker_captured(checker: Path | None = None) -> tuple[int, str]:
    """Run the whole-tree checker and return its status plus captured output."""
    completed = subprocess.run(
        [sys.executable, str(checker or CHECKER)],
        cwd=REPO_ROOT,
        env=os.environ | {"PYTHONPATH": str(REPO_ROOT)},
        timeout=CHECKER_TIMEOUT_SECONDS,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return int(completed.returncode), completed.stderr + completed.stdout


def run_tree_audit(
    baseline_path: Path,
    *,
    update_baseline: bool,
    checker: Path | None = None,
) -> int:
    """Gate the scheduled tree audit on the checked-in baseline (#17077).

    Postconditions: 0 only for a clean checker status or a baseline-exact
    finding set; every other state (new debt, stale debt, unexplained
    failure, malformed or missing baseline) returns 1 — fail closed.
    """
    return_code, output = run_checker_captured(checker)
    findings = parse_findings(output)
    if update_baseline:
        write_baseline(baseline_path, findings, command="tree audit")
        print(f"wrote {sum(findings.values())} quality findings to {baseline_path}")
        return 0
    if return_code == 0 and not findings:
        print("code-quality tree audit clean")
        return 0
    if return_code != 0 and not findings and not _reported_issue_count(output):
        sys.stderr.write(
            f"code-quality checker exited {return_code} with no parseable findings\n"
        )
        return 1
    try:
        baseline = load_baseline(baseline_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"code-quality baseline failed: {exc}\n")
        return 1
    new, stale = compare_to_baseline(findings, baseline)
    if new or stale:
        sys.stderr.write("code-quality tree audit baseline mismatch:\n")
        _write_findings_section("new findings", new)
        _write_findings_section("stale baseline findings", stale)
        sys.stderr.write(
            "regenerate deliberately with --update-baseline; growth is debt\n"
        )
        return 1
    print(f"code-quality matched baseline ({sum(findings.values())} findings)")
    return 0


def _write_findings_section(title: str, findings: Counter[FindingKey]) -> None:
    """Print at most DISPLAY_LIMIT lines of one mismatch section."""
    if not findings:
        return
    sys.stderr.write(f"  {title} ({sum(findings.values())}):\n")
    for (path, message), count in sorted(findings.items())[:DISPLAY_LIMIT]:
        sys.stderr.write(f"    {path}: {message} (+{count})\n")
    if len(findings) > DISPLAY_LIMIT:
        sys.stderr.write(f"    ... {len(findings) - DISPLAY_LIMIT} more\n")


def changed_python_files(base: str) -> list[str]:
    """Return added or modified Python paths between ``base`` and HEAD.

    The diff is anchored at the merge base (three-dot), not at the base
    tip: a branch behind ``main`` otherwise lists every file ``main``
    touched since divergence as a PR change and the checker audits
    untouched files (#16806). When no merge base exists (a shallow fetch
    severed the history) git fails and the caller fails closed.

    Preconditions: ``base`` is a non-empty git revision with a merge base
    against HEAD.
    """
    if not isinstance(base, str) or not base.strip():
        raise ValueError("base must be a non-empty git revision")
    completed = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            "--diff-filter=ACMRT",
            f"{base.strip()}...HEAD",
            "--",
            "*.py",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_SECONDS,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "git diff failed")
    return [line for line in completed.stdout.splitlines() if is_product_python(line)]


def run_checker(paths: list[str] | None, checker: Path | None = None) -> int:
    """Return the checker process status.

    Preconditions: ``paths`` is None or a list; ``checker`` is a Path or None.
    Postcondition: an empty path list returns 0 and does not launch a process.
    """
    if paths is not None and not isinstance(paths, list):
        raise TypeError("paths must be a list or None")
    if checker is not None and not isinstance(checker, Path):
        raise TypeError("checker must be a Path")
    if paths is not None and not paths:
        return 0
    command = [sys.executable, str(checker or CHECKER)]
    if paths is not None:
        command.extend(paths)
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=os.environ | {"PYTHONPATH": str(REPO_ROOT)},
        timeout=CHECKER_TIMEOUT_SECONDS,
        check=False,
    )
    return int(completed.returncode)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse runner arguments, defaulting review metadata from the environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", default=os.environ.get("EVENT_NAME", ""))
    parser.add_argument("--base-ref", default=os.environ.get("BASE_REF", ""))
    parser.add_argument("--before-sha", default=os.environ.get("BEFORE_SHA", ""))
    parser.add_argument(
        "--merge-group-base-sha",
        default=os.environ.get("MERGE_GROUP_BASE_SHA", ""),
    )
    parser.add_argument("--changed-file", action="append", default=None)
    parser.add_argument("--checker", type=Path)
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Rewrite the baseline from the current tree audit and exit 0.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Check changed Python files, or ratchet the whole tree outside review events."""
    args = _parse_args(argv)
    if args.changed_file is not None:
        return run_checker(python_paths(args.changed_file), checker=args.checker)
    base = diff_base_for_event(
        args.event or "workflow_dispatch",
        base_ref=args.base_ref,
        before_sha=args.before_sha,
        merge_group_base_sha=args.merge_group_base_sha,
    )
    if base is None:
        return run_tree_audit(
            Path(args.baseline),
            update_baseline=args.update_baseline,
            checker=args.checker,
        )
    return run_checker(changed_python_files(base), checker=args.checker)


if __name__ == "__main__":
    raise SystemExit(main())
