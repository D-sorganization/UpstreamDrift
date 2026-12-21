#!/usr/bin/env python3
"""Report one typed policy result for a vendored PR-body lint module.

Contract (#16960, RM #2427, #16925)
-----------------------------------
Input: one validator module name from :data:`KNOWN_VALIDATORS`, the trusted base
checkout as the working directory, and the pull-request payload at
``$GITHUB_EVENT_PATH`` -- never a logged step ``env:`` binding, because the
runner prints every step's resolved ``env:`` block verbatim in its preamble.

Output: exactly one terminal record::

    validator=<module> state=<available|unavailable> outcome=<token>
    verdict=<pass|report|fail|unverified> detail_ref=<module>.detail.log

plus a separate report-only policy warning, one job-summary line and the
``validator_state``/``validator_outcome``/``validator_verdict`` step outputs.
The record carries bounded, payload-free tokens only. The module's raw
stdout/stderr, diagnostics and exception text are redacted and kept in a
runner-local detail file (``$RUNNER_TEMP/pr-body-lint``), bounded to
:data:`DETAIL_LIMIT_BYTES` per module; the ``if: always()`` cleanup step removes
that directory at the end of the job, so an operator sees the record and the
summary, and the payload lives only for the lifetime of the job.

A verdict is a recognised terminal line (``PASS:``/``REPORT:``/``FAIL:``) with a
defined exit semantic. Nonblank output with no recognised verdict is
``unknown_verdict``, never a pass.

Exit semantics:

* ``0`` -- a recognised verdict (``PASS``/``REPORT``), or an expected skip
  (``absent_from_base``) that is reported as unavailable/unverified.
* ``1`` -- the module's own ``FAIL`` verdict or non-zero exit, preserved.
* ``3`` -- probe fault: import defect, unresolved/missing dependency, no or
  unknown verdict, unusable event payload, unknown validator.
* ``4`` -- ``SystemExit`` with a non-integer payload (e.g. a string).
* ``5`` -- runtime defect: the module loaded, then raised.
* ``6`` -- the module exceeded :data:`PROBE_TIMEOUT_SECONDS`.

The module runs in a child process (:func:`_child`), so ``os._exit``, a signal
or a hang cannot take the reporter down with it, and the child's diagnostics
are captured from process start rather than after a redirection is installed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

KNOWN_VALIDATORS: Final = (
    "shared_scripts.pr_closing_ref",
    "shared_scripts.pr_closes_check",
)
TERMINAL_VERDICT: Final = re.compile(r"^(?P<label>PASS|REPORT|FAIL): (?P<reason>\S.*)$")
VERDICT_LABELS: Final = {"PASS": "pass", "REPORT": "report", "FAIL": "fail"}
POLICY_WARNING: Final = (
    "::warning::policy=report_only: this check is advisory and does not gate "
    "this pull request"
)
DETAIL_LIMIT_BYTES: Final = 64 * 1024
PROBE_TIMEOUT_SECONDS: Final = 120

EXIT_VERDICT: Final = 0
EXIT_PROBE_FAULT: Final = 3
EXIT_SYSTEM_EXIT_PAYLOAD: Final = 4
EXIT_RUNTIME_DEFECT: Final = 5
EXIT_TIMEOUT: Final = 6

FAULT_OUTCOMES: Final = frozenset(
    {
        "unresolved_module",
        "missing_dependency",
        "import_defect",
        "runtime_defect",
        "module_nonzero_exit",
        "module_system_exit",
    }
)

OUTCOME_SENTENCES: Final = {
    "absent_from_base": (
        "is not on the base commit: the vendored lint is not on this base revision yet"
    ),
    "unresolved_module": (
        "cannot be found as an installed module on this runner: the file is "
        "present, but the interpreter's module path does not resolve it"
    ),
    "missing_dependency": (
        "a dependency it imports is missing from this runner: an environment "
        "gap to provision, not a defect in the lint module"
    ),
    "import_defect": (
        "raised on import: a defect in that module's own code, not a base file "
        "that is missing"
    ),
    "runtime_defect": (
        "raised while running: a defect in that module's own code after it loaded"
    ),
    "no_verdict_data": (
        "finished without producing any verdict output: a silent run is not a pass"
    ),
    "unknown_verdict": (
        "printed text no verdict can be read from: an unrecognised run is not a pass"
    ),
    "ambiguous_verdict": "printed more than one terminal verdict: refusing to pick one",
    "verdict_exit_mismatch": "printed a verdict its exit status contradicts",
    "module_nonzero_exit": (
        "ended before a verdict with its own non-zero exit status: that status "
        "is not a pass"
    ),
    "module_system_exit": (
        "raised SystemExit with a non-integer payload: the payload is kept "
        "locally, never logged"
    ),
    "event_missing": (
        "the event payload path is not set on this runner, so no PR data can be read"
    ),
    "event_unreadable": "the event payload could not be read from its path",
    "event_invalid": "the event payload is not a usable pull_request event",
    "unknown_validator": "is not one of the vendored validators this probe knows",
    "module_timeout": "exceeded the probe time limit and was stopped",
    "fault_record_invalid": "the child left an unreadable fault record",
}

_ABS_POSIX_PATH: Final = re.compile(
    r"(?<![\w:/])/(?:[A-Za-z0-9_.@+-]+/)+[A-Za-z0-9_.@+-]+"
)
_ABS_WINDOWS_PATH: Final = re.compile(r"(?<![\w])[A-Za-z]:\\(?:[^\\\s:]+\\)+[^\\\s:]+")


class EventError(Exception):
    """A pull-request payload that cannot be used, with its typed outcome."""

    def __init__(self, outcome: str, detail: str) -> None:
        super().__init__(detail)
        self.outcome = outcome
        self.detail = detail


@dataclass(frozen=True)
class ProbeResult:
    """One terminal result: the record fields and the step exit status."""

    module: str
    state: str
    outcome: str
    verdict: str
    exit_code: int
    detail: str


# --- Redaction and bounded detail -------------------------------------------


def _redaction_roots() -> list[tuple[str, str]]:
    """Runner-local roots to replace, longest first, with stable tokens."""
    candidates = [
        (os.environ.get("RUNNER_TEMP"), "<runner_temp>"),
        (os.environ.get("GITHUB_WORKSPACE"), "<workspace>"),
        (os.environ.get("HOME"), "<home>"),
        (os.getcwd(), "<cwd>"),
    ]
    roots: list[tuple[str, str]] = []
    for value, token in candidates:
        if not value:
            continue
        for variant in {value, os.path.realpath(value)}:
            roots.append((variant, token))
            roots.append((variant.replace("\\", "/"), token))
            roots.append((variant.replace("/", "\\"), token))
    return sorted(roots, key=lambda item: len(item[0]), reverse=True)


def _redact(text: str) -> str:
    """Strip runner-local roots and absolute paths, keeping only basenames."""
    for root, token in _redaction_roots():
        if len(root) > 1:
            text = text.replace(root, token)
    text = _ABS_POSIX_PATH.sub(
        lambda match: "<path>/" + match.group(0).rsplit("/", 1)[1], text
    )
    return _ABS_WINDOWS_PATH.sub(
        lambda match: "<path>\\" + match.group(0).rsplit("\\", 1)[1], text
    )


def _write_detail(path: Path, text: str) -> None:
    """Keep the payload local and bounded; never let a chatty module fill a disk."""
    data = text.encode("utf-8")
    if len(data) > DETAIL_LIMIT_BYTES:
        kept = data[:DETAIL_LIMIT_BYTES].decode("utf-8", "ignore")
        text = f"{kept}\n<detail truncated at {DETAIL_LIMIT_BYTES} bytes>\n"
    path.write_text(text, encoding="utf-8")


# --- The event-bound pull-request payload -----------------------------------


def _read_event() -> dict[str, object]:
    """Read the pull-request payload, or raise a typed :class:`EventError`.

    A failed read is an error with a code, never an empty payload: an empty
    event can silently satisfy a check that the real payload would fail.
    """
    raw_path = os.environ.get("GITHUB_EVENT_PATH", "")
    if not raw_path:
        raise EventError("event_missing", "GITHUB_EVENT_PATH is not set")
    path = Path(raw_path)
    if not path.is_file():
        raise EventError("event_missing", "the event payload path is not a file")
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EventError("event_unreadable", f"{type(exc).__name__}: {exc}") from exc
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise EventError("event_invalid", f"{type(exc).__name__}: {exc}") from exc
    if not isinstance(payload, dict):
        raise EventError("event_invalid", "the event payload is not a JSON object")
    pull = payload.get("pull_request")
    if not isinstance(pull, dict):
        raise EventError(
            "event_invalid", "the event payload carries no pull_request object"
        )
    return pull


def _pr_environment(pull: dict[str, object]) -> dict[str, str]:
    """The PR fields the vendored modules read, injected at runtime only."""
    labels_raw = pull.get("labels")
    labels = [
        label.get("name")
        for label in (labels_raw if isinstance(labels_raw, list) else [])
        if isinstance(label, dict)
    ]
    user = pull.get("user")
    author = user.get("login") if isinstance(user, dict) else None
    return {
        "PR_TITLE": str(pull.get("title") or ""),
        "PR_BODY_JSON": json.dumps(pull.get("body") or ""),
        "PR_LABELS_JSON": json.dumps(labels),
        "PR_AUTHOR": str(author or ""),
    }


# --- The child: run the module and type every way it can end ----------------


def _missing_outcome(exc: BaseException, module: str) -> str | None:
    """Unresolved target vs missing dependency, or ``None`` for anything else."""
    missing = getattr(exc, "name", None)
    if isinstance(exc, ModuleNotFoundError) and isinstance(missing, str):
        if missing == module or module.startswith(f"{missing}."):
            return "unresolved_module"
        return "missing_dependency"
    return None


def _write_fault(path: Path, outcome: str, *, exit_code: int | None = None) -> None:
    """Bounded fault tokens only: no exception text, no payload."""
    path.write_text(
        json.dumps({"outcome": outcome, "exit_code": exit_code}), encoding="utf-8"
    )


def _child(argv: list[str]) -> int:
    """Run one validator in this process and leave a typed fault record."""
    if len(argv) != 2:
        return 2
    module, fault_path = argv[0], Path(argv[1])
    try:
        spec = importlib.util.find_spec(module)
    except Exception as exc:  # noqa: BLE001 - the parent types whatever was raised
        outcome = _missing_outcome(exc, module) or "import_defect"
        _write_fault(fault_path, outcome)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_PROBE_FAULT
    if spec is None:
        _write_fault(fault_path, "unresolved_module")
        print(f"no module spec for {module}", file=sys.stderr)
        return EXIT_PROBE_FAULT
    try:
        runpy.run_module(module, run_name="__main__")
    except SystemExit as exc:
        code = exc.code
        if code in (None, 0, "0"):
            return EXIT_VERDICT
        if type(code) is int:
            _write_fault(fault_path, "module_nonzero_exit", exit_code=code)
            return code
        _write_fault(fault_path, "module_system_exit")
        print(f"SystemExit: {code}", file=sys.stderr)
        return EXIT_SYSTEM_EXIT_PAYLOAD
    except SyntaxError as exc:
        _write_fault(fault_path, "import_defect")
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_PROBE_FAULT
    except Exception as exc:  # noqa: BLE001 - the fault record types it for the parent
        outcome = _missing_outcome(exc, module) or "runtime_defect"
        _write_fault(fault_path, outcome)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        if outcome == "runtime_defect":
            return EXIT_RUNTIME_DEFECT
        return EXIT_PROBE_FAULT
    return EXIT_VERDICT


# --- The parent: classify the child and report one record -------------------


def _detail_dir() -> Path:
    root = (
        os.environ.get("RUNNER_TEMP")
        or os.environ.get("TMPDIR")
        or tempfile.gettempdir()
    )
    return Path(root) / "pr-body-lint"


def _run_child(
    module: str, fault_path: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "-m",
        "scripts.ci.pr_body_lint_status",
        "--child",
        module,
        str(fault_path),
    ]
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=PROBE_TIMEOUT_SECONDS,
        check=False,
        env=env,
    )


def _read_fault(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"outcome": "fault_record_invalid"}
    if not isinstance(payload, dict):
        return {"outcome": "fault_record_invalid"}
    return payload


def _terminals(stdout: str) -> list[re.Match[str]]:
    matches = (
        TERMINAL_VERDICT.match(line.rstrip("\r")) for line in stdout.splitlines()
    )
    return [match for match in matches if match is not None]


def _verdict_result(module: str, stdout: str, captured: str) -> ProbeResult:
    terminal = _terminals(stdout)
    if not terminal:
        outcome = "no_verdict_data" if not stdout.strip() else "unknown_verdict"
        return ProbeResult(
            module, "unavailable", outcome, "unverified", EXIT_PROBE_FAULT, captured
        )
    if len(terminal) > 1:
        return ProbeResult(
            module,
            "unavailable",
            "ambiguous_verdict",
            "unverified",
            EXIT_PROBE_FAULT,
            captured,
        )
    label = terminal[0]["label"]
    if label == "FAIL":
        return ProbeResult(
            module,
            "unavailable",
            "verdict_exit_mismatch",
            "unverified",
            EXIT_PROBE_FAULT,
            captured,
        )
    return ProbeResult(
        module, "available", "ran", VERDICT_LABELS[label], EXIT_VERDICT, captured
    )


def _classify(
    module: str, completed: subprocess.CompletedProcess[str], fault_path: Path
) -> ProbeResult:
    stdout = completed.stdout or ""
    captured = stdout + (completed.stderr or "")
    returncode = completed.returncode
    exit_code = returncode if returncode > 0 else 128 + abs(returncode)
    fault = _read_fault(fault_path)
    if fault is not None:
        outcome = str(fault.get("outcome") or "")
        if outcome not in FAULT_OUTCOMES:
            return ProbeResult(
                module,
                "unavailable",
                "fault_record_invalid",
                "unverified",
                EXIT_PROBE_FAULT,
                captured,
            )
        recorded = fault.get("exit_code")
        if isinstance(recorded, int) and not isinstance(recorded, bool) and recorded:
            exit_code = recorded
        if outcome == "module_system_exit":
            exit_code = EXIT_SYSTEM_EXIT_PAYLOAD
        elif outcome == "runtime_defect":
            exit_code = EXIT_RUNTIME_DEFECT
        elif outcome == "module_nonzero_exit":
            terminal = _terminals(stdout)
            if len(terminal) == 1 and terminal[0]["label"] == "FAIL":
                return ProbeResult(
                    module, "available", "ran", "fail", exit_code, captured
                )
        return ProbeResult(
            module, "unavailable", outcome, "unverified", exit_code, captured
        )
    if returncode == 0:
        return _verdict_result(module, stdout, captured)
    return ProbeResult(
        module, "unavailable", "module_nonzero_exit", "unverified", exit_code, captured
    )


def _append(env_name: str, text: str) -> None:
    target = os.environ.get(env_name)
    if not target:
        return
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(text)


def _report(result: ProbeResult, detail_path: Path) -> int:
    _write_detail(detail_path, _redact(result.detail))
    record = (
        f"validator={result.module} state={result.state} outcome={result.outcome} "
        f"verdict={result.verdict} detail_ref={detail_path.name}"
    )
    print(f"::notice::pr-body-lint {record}")
    _append("GITHUB_STEP_SUMMARY", record + "\n")
    sentence = OUTCOME_SENTENCES.get(result.outcome)
    if result.state == "unavailable" and sentence:
        warning = (
            f"::warning::{result.module}: {sentence} "
            f"(outcome={result.outcome}); report-only, so this skip is not a pass"
        )
        print(warning)
        _append("GITHUB_STEP_SUMMARY", warning + "\n")
    print(POLICY_WARNING)
    _append("GITHUB_STEP_SUMMARY", POLICY_WARNING + "\n")
    _append(
        "GITHUB_OUTPUT",
        f"validator_state={result.state}\n"
        f"validator_outcome={result.outcome}\n"
        f"validator_verdict={result.verdict}\n",
    )
    return result.exit_code


def _parent(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: pr_body_lint_status <validator-module>", file=sys.stderr)
        return 2
    module = argv[0]
    detail_dir = _detail_dir()
    detail_dir.mkdir(parents=True, exist_ok=True)
    detail_path = detail_dir / f"{module}.detail.log"
    fault_path = detail_dir / f"{module}.fault.json"
    for stale in (detail_path, fault_path):
        stale.unlink(missing_ok=True)
    if module not in KNOWN_VALIDATORS:
        return _report(
            ProbeResult(
                module,
                "unavailable",
                "unknown_validator",
                "unverified",
                EXIT_PROBE_FAULT,
                f"{module} is not a known validator",
            ),
            detail_path,
        )
    try:
        pull = _read_event()
    except EventError as exc:
        return _report(
            ProbeResult(
                module,
                "unavailable",
                exc.outcome,
                "unverified",
                EXIT_PROBE_FAULT,
                exc.detail,
            ),
            detail_path,
        )
    source = Path(module.replace(".", "/"))
    if (
        not source.with_suffix(".py").is_file()
        and not (source / "__init__.py").is_file()
    ):
        return _report(
            ProbeResult(
                module,
                "unavailable",
                "absent_from_base",
                "unverified",
                EXIT_VERDICT,
                f"base commit has neither {source}.py nor {source}/__init__.py",
            ),
            detail_path,
        )
    env = dict(os.environ)
    env.update(_pr_environment(pull))
    try:
        completed = _run_child(module, fault_path, env)
    except subprocess.TimeoutExpired:
        return _report(
            ProbeResult(
                module,
                "unavailable",
                "module_timeout",
                "unverified",
                EXIT_TIMEOUT,
                f"the module exceeded {PROBE_TIMEOUT_SECONDS} seconds",
            ),
            detail_path,
        )
    return _report(_classify(module, completed, fault_path), detail_path)


def main(argv: list[str] | None = None) -> int:
    """Parent by default; ``--child`` selects the in-process module runner."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--child"]:
        return _child(args[1:])
    return _parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
