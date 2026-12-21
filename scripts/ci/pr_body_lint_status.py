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
One record is emitted for every invocation, including a fault inside this
layer itself (``probe_defect``): an operator or a log export never sees an
untyped traceback, and no failure here is ever read as the other validator's
result.

The record carries bounded, payload-free tokens only. The module's raw
stdout/stderr, diagnostics and exception text are redacted and kept in a
runner-local detail file (``$RUNNER_TEMP/pr-body-lint``), bounded to
:data:`DETAIL_LIMIT_BYTES` per module; the ``if: always()`` cleanup step removes
that directory at the end of the job, so an operator sees the record and the
summary, and the payload lives only for the lifetime of the job. What the
reporter even *retains* of the child is bounded at the source
(:data:`CAPTURE_LIMIT_BYTES` per stream, head and tail, never a middle), so a
chatty module cannot grow the reporter's own memory without a limit.

A verdict is a recognised terminal line (``PASS:``/``REPORT:``/``FAIL:``) on the
module's stdout with a defined exit semantic. Text on stderr is diagnostics, not
a verdict. Merged output that is merely nonblank but carries no recognised
verdict is ``unknown_verdict``, never a pass and never an available state.
A module that prints its own retry marker (:data:`RETRY_MARKER`) did not measure
anything -- an interrupted GitHub lookup is not a negative verdict -- so that
run is re-typed: ``no_gh_cli`` at exit ``0`` when the validator's external
command is not on the runner at all (an expected capability skip, #17009),
otherwise ``lookup_unavailable`` at exit ``3`` -- never an ``available``
``verdict=report`` that an operator could read as "the target issue is closed".
The re-typing happens only after the module ran, so a verdict it can reach from
the pull-request body alone is still measured on a runner without the command.
The event payload is read as a typed envelope: the fields the validators consume
(:data:`EVENT_FIELDS`) must be present and of the expected type, so an empty or
wrongly-typed envelope is ``event_invalid`` rather than a silently defaulted
payload that a check could pass.

Exit semantics:

* ``0`` -- a recognised verdict (``PASS``/``REPORT``), or an expected skip
  (``absent_from_base``, ``no_gh_cli``) that is reported as
  unavailable/unverified.
* ``1`` -- the module's own ``FAIL`` verdict or non-zero exit, preserved.
* ``3`` -- probe fault: import defect, unresolved/missing dependency, no or
  unknown verdict, unusable event payload, unknown validator, a validator whose
  GitHub lookup was interrupted (``lookup_unavailable``), a fault inside
  this reporter (``probe_defect``).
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
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

KNOWN_VALIDATORS: Final = (
    "shared_scripts.pr_closing_ref",
    "shared_scripts.pr_closes_check",
)
#: External commands each validator shells out to. A capability the layer
#: itself needs (the interpreter) is checked by the caller before this layer can
#: run at all; a capability only a validator needs is typed from that module's
#: own retry marker, after it ran -- never checked before, so a verdict the
#: pull-request body alone can produce is still measured (#17009 review B1).
#: A missing command is an expected skip at exit ``0`` (like a missing
#: interpreter, #17009): nothing was measured, and the advisory job must not go
#: red on a runner that simply lacks the tool. A command that exists but cannot
#: reach GitHub stays ``lookup_unavailable`` at exit ``3``.
MODULE_COMMANDS: Final = {
    "shared_scripts.pr_closing_ref": ("gh",),
}
TERMINAL_VERDICT: Final = re.compile(r"^(?P<label>PASS|REPORT|FAIL): (?P<reason>\S.*)$")
VERDICT_LABELS: Final = {"PASS": "pass", "REPORT": "report", "FAIL": "fail"}
#: The vendored closing-reference module answers an interrupted GitHub lookup
#: with ``REPORT: ... retry validation.`` and exit ``0`` -- the same record
#: shape as a real negative. A run that never reached GitHub measured nothing,
#: so it gets its own outcome instead of sharing ``verdict=report`` with "the
#: target issue is closed" (#16960 review, hosted runner).
RETRY_MARKER: Final = "retry validation"
POLICY_WARNING: Final = (
    "::warning::policy=report_only: this check is advisory and does not gate "
    "this pull request"
)
DETAIL_LIMIT_BYTES: Final = 64 * 1024
PROBE_TIMEOUT_SECONDS: Final = 120
#: What the reporter keeps of one child stream. Read at the source, not trimmed
#: at write time: an unbounded ``capture_output`` lets a chatty module grow the
#: reporter's own memory, which is the same defect one layer down (#16960).
CAPTURE_LIMIT_BYTES: Final = 128 * 1024
CAPTURE_READ_BYTES: Final = 8 * 1024
_PUMP_JOIN_SECONDS: Final = 5
#: The fault record is a tiny JSON object written by our own child. Reading all
#: of it would hand a compromised child an unbounded read (#16960).
FAULT_RECORD_LIMIT_BYTES: Final = 4 * 1024
#: Fields the vendored validators consume. An envelope that does not carry them
#: is not a pull-request event, so it is an error with a code -- never an empty
#: payload that a check could silently satisfy.
EVENT_FIELDS: Final = ("title", "body", "labels", "user")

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
    "lookup_unavailable": (
        "could not reach GitHub to resolve its closing reference: the lookup was "
        "interrupted, so this run measured nothing either way"
    ),
    "no_gh_cli": (
        "requires the gh CLI, but it is not installed on this runner: the GitHub "
        "lookup cannot be attempted, so this run measured nothing"
    ),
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
    "event_unreadable": (
        "the event payload exists but could not be read from its path: no PR field was "
        "read, so this run is not a verdict"
    ),
    "event_invalid": "the event payload is not a usable pull_request event",
    "unknown_validator": "is not one of the vendored validators this probe knows",
    "module_timeout": "exceeded the probe time limit and was stopped",
    "fault_record_invalid": "the child left an unreadable fault record",
    "probe_defect": (
        "the status layer itself faulted while reporting, so this run carries no "
        "verdict for the module"
    ),
}

_ABS_POSIX_PATH: Final = re.compile(
    r"(?<![\w:/])/(?:[A-Za-z0-9_.@+-]+/)+[A-Za-z0-9_.@+-]+"
)
_ABS_WINDOWS_PATH: Final = re.compile(r"(?<![\w])[A-Za-z]:\\(?:[^\\\s:]+\\)+[^\\\s:]+")
_UNSAFE_TOKEN: Final = re.compile(r"[^A-Za-z0-9_.-]")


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


@dataclass(frozen=True)
class PullRequest:
    """The pull-request fields the validators consume, after shape checking.

    Built only from a payload that carried every field of :data:`EVENT_FIELDS`
    with a usable type, so a validator can never be handed a defaulted envelope.
    """

    title: str
    body: str
    labels: tuple[str, ...]
    author: str


@dataclass(frozen=True)
class ChildRun:
    """One bounded child invocation: its status and what the capture kept.

    ``dropped`` is how many bytes the capture bound never retained, so the local
    detail says what is missing instead of looking like a complete log.
    """

    returncode: int
    stdout: str
    stderr: str
    dropped: int

    @property
    def captured(self) -> str:
        """Merged stdout and stderr, prefixed by a note when bytes were dropped."""
        merged = self.stdout + self.stderr
        if not self.dropped:
            return merged
        return (
            f"<capture bound: {CAPTURE_LIMIT_BYTES} bytes retained per stream, "
            f"{self.dropped} bytes dropped>\n{merged}"
        )


# --- Redaction and bounded detail -------------------------------------------


def _redaction_roots() -> list[tuple[str, str]]:
    """Runner-local roots to replace, longest first, with stable tokens.

    The event path is included because an OS-level read failure names it: the
    file is the payload's own location, so leaking it leaks the run (#16960).
    """
    candidates = [
        (os.environ.get("RUNNER_TEMP"), "<runner_temp>"),
        (os.environ.get("GITHUB_WORKSPACE"), "<workspace>"),
        (os.environ.get("GITHUB_EVENT_PATH"), "<event>"),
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


def _write_detail(path: Path, text: str) -> bool:
    """Keep the payload local and bounded; never let a chatty module fill a disk.

    Returns whether the detail actually landed. A diagnostics sink is optional:
    its failure is reported as a note and must not displace the typed record,
    and ``Path.write_text`` raises ``ValueError`` as well as ``OSError`` (an
    embedded NUL in a caller-supplied path), so both families are handled.
    """
    data = text.encode("utf-8")
    if len(data) > DETAIL_LIMIT_BYTES:
        kept = data[:DETAIL_LIMIT_BYTES].decode("utf-8", "ignore")
        text = f"{kept}\n<detail truncated at {DETAIL_LIMIT_BYTES} bytes>\n"
    try:
        path.write_text(text, encoding="utf-8")
    except (OSError, ValueError):
        return False
    return True


# --- The event-bound pull-request payload -----------------------------------


def _read_event() -> PullRequest:
    """Read the pull-request payload, or raise a typed :class:`EventError`.

    A failed read is an error with a code, never an empty payload: an empty
    event can silently satisfy a check that the real payload would fail. The
    envelope is therefore checked field by field against :data:`EVENT_FIELDS`
    before anything is handed to a validator, and no field is defaulted: a
    present-but-unusable value is reported as unusable, not replaced.
    """
    raw_path = os.environ.get("GITHUB_EVENT_PATH", "")
    if not raw_path:
        raise EventError("event_missing", "GITHUB_EVENT_PATH is not set")
    path = Path(raw_path)
    if not path.is_file():
        raise EventError("event_missing", "the event payload path is not a file")
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        # ValueError covers the undecodable payload; it is still "could not read".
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
    for field in EVENT_FIELDS:
        if field not in pull:
            raise EventError("event_invalid", f"the pull_request omits {field}")
    title = pull["title"]
    if not isinstance(title, str):
        raise EventError("event_invalid", "the pull_request title is not a string")
    body = pull["body"]
    if body is not None and not isinstance(body, str):
        raise EventError("event_invalid", "the pull_request body is not a string")
    labels_raw = pull["labels"]
    if not isinstance(labels_raw, list):
        raise EventError("event_invalid", "the pull_request labels are not a list")
    names: list[str] = []
    for label in labels_raw:
        if not isinstance(label, dict) or not isinstance(label.get("name"), str):
            raise EventError(
                "event_invalid", "a pull_request label is not a named object"
            )
        names.append(label["name"])
    user = pull["user"]
    if not isinstance(user, dict) or not isinstance(user.get("login"), str):
        raise EventError("event_invalid", "the pull_request author is not a login")
    return PullRequest(
        title=title,
        body=body if body is not None else "",
        labels=tuple(names),
        author=user["login"],
    )


def _pr_environment(pr: PullRequest) -> dict[str, str]:
    """The PR fields the vendored modules read, injected at runtime only.

    :func:`_read_event` proved the envelope's shape, so nothing here invents a
    value for a field the event did not carry.
    """
    return {
        "PR_TITLE": pr.title,
        "PR_BODY_JSON": json.dumps(pr.body),
        "PR_LABELS_JSON": json.dumps(list(pr.labels)),
        "PR_AUTHOR": pr.author,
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


def _run_child(module: str, fault_path: Path, env: dict[str, str]) -> ChildRun:
    """Run one validator child and keep only a bounded excerpt of its output.

    The pipes are drained to EOF even past the limit, so a chatty module can
    never block on a full pipe; what is *retained* is the head plus the tail
    (:data:`CAPTURE_LIMIT_BYTES` per stream), because a terminal verdict is the
    last thing a module prints. The join between them carries a marker with no
    newline of its own, so re-joining head to tail can never manufacture a
    ``PASS:`` line at a boundary the module did not print.
    """
    command = [
        sys.executable,
        "-m",
        "scripts.ci.pr_body_lint_status",
        "--child",
        module,
        str(fault_path),
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    streams = {"stdout": _BoundedStream(), "stderr": _BoundedStream()}
    pumps = [
        threading.Thread(
            target=_pump, args=(getattr(process, name), streams[name]), daemon=True
        )
        for name in ("stdout", "stderr")
    ]
    for pump in pumps:
        pump.start()
    try:
        returncode = process.wait(timeout=PROBE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        for pump in pumps:
            pump.join(timeout=_PUMP_JOIN_SECONDS)
        raise
    for pump in pumps:
        pump.join(timeout=_PUMP_JOIN_SECONDS)
    stdout, stdout_dropped = streams["stdout"].excerpt()
    stderr, stderr_dropped = streams["stderr"].excerpt()
    return ChildRun(returncode, stdout, stderr, stdout_dropped + stderr_dropped)


def _capture_note(dropped: int) -> str:
    """Name the bound inside the kept text, so a truncation is never silence."""
    if not dropped:
        return ""
    return f"<capture dropped {dropped} bytes of this stream>"


def _pump(stream: Any, sink: _BoundedStream) -> None:
    """Drain one pipe to EOF, keeping only what the sink accepts."""
    while True:
        block = stream.read(CAPTURE_READ_BYTES)
        if not block:
            return
        sink.feed(block)


class _BoundedStream:
    """Thread-safe head-plus-tail keeper for one child pipe.

    The join marker carries no newline of its own: a truncated stream is allowed
    to lose a verdict, never to invent one. Prefixing the tail to the marker
    means a tail fragment that happens to start mid-word (``S: ok``) or at a
    line start cannot read as a fresh ``PASS:`` line the module did not print.
    """

    def __init__(self, limit: int = CAPTURE_LIMIT_BYTES) -> None:
        self._half = max(1, limit // 2)
        self._head = bytearray()
        self._tail = bytearray()
        self.dropped = 0
        self._lock = threading.Lock()

    def feed(self, block: bytes) -> None:
        """Retain the head of the stream, then the newest tail within the bound."""
        with self._lock:
            room = self._half - len(self._head)
            if room > 0:
                self._head += block[:room]
                block = block[room:]
                if not block:
                    return
            self._tail += block
            overflow = len(self._tail) - self._half
            if overflow > 0:
                del self._tail[:overflow]
                self.dropped += overflow

    def excerpt(self) -> tuple[str, int]:
        """Return the bounded excerpt and the byte count that never reached it."""
        with self._lock:
            head = bytes(self._head).decode("utf-8", "replace")
            tail = bytes(self._tail).decode("utf-8", "replace")
            return head + _capture_note(self.dropped) + tail, self.dropped


def _read_fault(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        with path.open("rb") as handle:
            raw = handle.read(FAULT_RECORD_LIMIT_BYTES)
    except (OSError, ValueError):
        return {"outcome": "fault_record_invalid"}
    try:
        payload = json.loads(raw.decode("utf-8", "strict"))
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


def _missing_commands(module: str) -> list[str]:
    """External commands this validator needs that the runner does not have."""
    return [
        command
        for command in MODULE_COMMANDS.get(module, ())
        if shutil.which(command) is None
    ]


def _verdict_result(module: str, stdout: str, captured: str) -> ProbeResult:
    """Type one clean child exit against the verdict contract.

    Only the module's stdout carries a verdict; stderr is diagnostics. A merged
    stream that is merely nonblank but holds no recognised terminal line is
    ``unknown_verdict``, never ``available`` and never verdict-bearing.
    """
    terminal = _terminals(stdout)
    if not terminal:
        outcome = "no_verdict_data" if not captured.strip() else "unknown_verdict"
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
    if label == "REPORT" and RETRY_MARKER in terminal[0]["reason"]:
        # The module could not reach GitHub, so its REPORT is the absence of a
        # measurement, not a negative about the body. Reporting it as `ran`
        # would make `verdict=report` mean two different things and would let
        # `verdict=pass` look unreachable when the lookup is merely unauthenticated.
        missing = _missing_commands(module)
        if missing:
            # The CLI the lookup needs is not on this runner at all: an expected
            # capability skip at exit 0 (like a missing interpreter, #17009),
            # not a fault. Re-typed only here, after the child ran, so a verdict
            # the body alone can produce is still measured.
            return ProbeResult(
                module,
                "unavailable",
                "no_gh_cli",
                "unverified",
                EXIT_VERDICT,
                f"{', '.join(missing)} is not on this runner's PATH",
            )
        return ProbeResult(
            module,
            "unavailable",
            "lookup_unavailable",
            "unverified",
            EXIT_PROBE_FAULT,
            captured,
        )
    return ProbeResult(
        module, "available", "ran", VERDICT_LABELS[label], EXIT_VERDICT, captured
    )


def _classify(module: str, completed: ChildRun, fault_path: Path) -> ProbeResult:
    stdout = completed.stdout
    captured = completed.captured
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


def _append(env_name: str, text: str) -> bool:
    """Append to an optional Actions sink. A broken sink never displaces the record."""
    target = os.environ.get(env_name)
    if not target:
        return True
    try:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(text)
    except (OSError, ValueError):
        return False
    return True


def _discard(path: Path) -> None:
    """Remove one stale diagnostics file, if a removal is possible at all.

    A leftover directory sitting on the detail path must not abort a run that
    could otherwise report a verdict: the sink is optional, the record is not.
    """
    try:
        path.unlink(missing_ok=True)
    except (OSError, ValueError):
        return


def _report(result: ProbeResult, detail_path: Path) -> int:
    """Emit the one terminal record. The record is mandatory, the sinks are not."""
    kept = _write_detail(detail_path, _redact(result.detail))
    record = (
        f"validator={result.module} state={result.state} outcome={result.outcome} "
        f"verdict={result.verdict} detail_ref={detail_path.name}"
    )
    print(f"::notice::pr-body-lint {record}")
    if not kept:
        # Say so plainly instead of letting the operator read a missing file as
        # a missing run: the verdict above stands on its own.
        note = (
            f"::warning::pr-body-lint detail={detail_path.name} could not be kept "
            f"locally on this runner; the terminal record above stands"
        )
        print(note)
        _append("GITHUB_STEP_SUMMARY", note + "\n")
    _append("GITHUB_STEP_SUMMARY", record + "\n")
    sentence = OUTCOME_SENTENCES.get(result.outcome)
    if result.state == "unavailable" and sentence:
        # Exit semantics decide the wording: exit 0 is an expected skip, any
        # non-zero status is a fault. Calling a red probe a "skip" described it
        # as something it is not (#17009).
        consequence = (
            "report-only, so this skip is not a pass"
            if result.exit_code == EXIT_VERDICT
            else "report-only, so this fault is not a pass"
        )
        warning = (
            f"::warning::{result.module}: {sentence} "
            f"(outcome={result.outcome}); {consequence}"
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


def _token(value: str) -> str:
    """Bound one record field to a safe token; argv is not a trusted writer."""
    return _UNSAFE_TOKEN.sub("_", value)[:80] or "unspecified"


def _guarded_parent(argv: list[str]) -> int:
    """Never let a fault inside this layer become a traceback or a lost record.

    An unhandled raise here would print runner-absolute paths into the operator's
    log and leave the job with no terminal record at all -- the same defect class
    this layer exists to remove (#16960). The record carries a stable code only;
    the exception text goes to the bounded local detail file, redacted.
    """
    module = _token(argv[0]) if len(argv) == 1 else "unspecified"
    try:
        return _parent(argv)
    except Exception as exc:  # noqa: BLE001 - the record must survive any fault here
        return _report(
            ProbeResult(
                module,
                "unavailable",
                "probe_defect",
                "unverified",
                EXIT_PROBE_FAULT,
                f"{type(exc).__name__}: {exc}",
            ),
            _detail_dir() / f"{module}.detail.log",
        )


def _parent(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: pr_body_lint_status <validator-module>", file=sys.stderr)
        return 2
    module = _token(argv[0])
    detail_dir = _detail_dir()
    detail_dir.mkdir(parents=True, exist_ok=True)
    detail_path = detail_dir / f"{module}.detail.log"
    fault_path = detail_dir / f"{module}.fault.json"
    for stale in (detail_path, fault_path):
        _discard(stale)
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
    return _guarded_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
