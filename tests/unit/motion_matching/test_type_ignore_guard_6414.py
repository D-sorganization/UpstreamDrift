"""Guard against blanket/unused ``type: ignore`` comments (#16977, #17210).

Allowlist entries are keyed on ``(file, code, anchor)`` where ``anchor`` is
``<enclosing-def>::<normalised pre-comment line text>`` -- never a line
number, so inserting/deleting unrelated lines above a pinned ignore cannot
turn this guard red, and bumping a line number cannot silently re-pin a
different ignore. Resolution is a bijection: every entry resolves to
exactly one ignore and every ignore in a target file is claimed by exactly
one entry.

Spec: band2-upstreamdrift-20261224-6689 (UD#17210 type-ignore allowlist
keying); fixture rows T-F1..T-G4 / W1..W3 of that spec are pinned below.
Model: muse/muse-ember-1.1
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
AUDIT = "tests/unit/motion_matching/test_lineage_parity_admission_audit_16886.py"
CONTRACTS = (
    "tests/unit/motion_matching/test_lineage_parity_admission_gate_contracts_14756.py"
)
GATE = "tests/unit/motion_matching/test_lineage_parity_admission_gate_14756.py"
TARGETS = [AUDIT, CONTRACTS, GATE]

_CODE_RE = re.compile(r"[a-z][a-z0-9-]*")
_IGNORE_RE = re.compile(r"#\s*type:\s*ignore(?:\[([^\]]*)\])?")


def _dbc_str(field: str, value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, str):
        raise TypeError(f"{field} must be str, got {type(value).__name__}")
    return value


def _dbc_rel_py(field: str, value: object) -> str:
    path = _dbc_str(field, value)
    if (
        not path.endswith(".py")
        or path.startswith("/")
        or "\\" in path
        or ":" in path
        or ".." in path.split("/")
    ):
        raise ValueError(f"{field} must be a repo-relative .py path: {path!r}")
    return path


@dataclass(frozen=True)
class AllowlistEntry:
    """One pinned ignore, keyed on code + stable context anchor."""

    file: str
    code: str
    anchor_text: str

    def __post_init__(self) -> None:
        _dbc_rel_py("file", self.file)
        code = _dbc_str("code", self.code)
        anchor = _dbc_str("anchor_text", self.anchor_text)
        if _CODE_RE.fullmatch(code) is None:
            raise ValueError(f"code must be a mypy error code: {code!r}")
        if not anchor.strip() or "\n" in anchor or "\r" in anchor:
            raise ValueError("anchor_text must be non-empty single-line text")


def _anchor_for(pre_comment: str, enclosing_def: str) -> str:
    return f"{enclosing_def}::{' '.join(pre_comment.split())}"


@dataclass(frozen=True)
class _Occurrence:
    line: int
    code: str | None  # None == blanket ignore
    anchor_text: str


class _ScanProblem(Exception):
    """A target file that cannot be scanned (typed failure, never a skip)."""


def _enclosing_def(tree: ast.Module, lineno: int) -> str:
    spans = [
        ((node.end_lineno or node.lineno) - node.lineno, node.name)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.lineno <= lineno <= (node.end_lineno or node.lineno)
    ]
    return min(spans)[1] if spans else "<module>"


def _scan_file(path: Path) -> list[_Occurrence]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise _ScanProblem(f"decode error: {exc}") from exc
    try:
        tree = ast.parse(text, filename=str(path))
    except (SyntaxError, RecursionError, MemoryError, ValueError) as exc:
        raise _ScanProblem(f"parse error: {exc}") from exc
    occurrences: list[_Occurrence] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for match in _IGNORE_RE.finditer(line):
            codes = tuple(
                c.strip() for c in (match.group(1) or "").split(",") if c.strip()
            )
            anchor = _anchor_for(line[: match.start()], _enclosing_def(tree, lineno))
            # One occurrence per code, so every code must be claimed on its own.
            occurrences.extend(
                _Occurrence(lineno, code, anchor) for code in codes or (None,)
            )
    return occurrences


def validate_targets(
    root: Path, entries: list[AllowlistEntry], targets: list[str] | None = None
) -> list[str]:
    """Return guard problems for ``entries`` under ``root`` ([] == green).

    Precondition: entries obey AllowlistEntry DBC. Postcondition: resolution
    is a bijection between entries and ignores in each entry's file and in
    each of ``targets`` (a target with no entries must hold no ignores).
    """
    if isinstance(root, bool) or not isinstance(root, Path):
        raise TypeError(f"root must be Path, got {type(root).__name__}")
    if isinstance(entries, bool) or not isinstance(entries, (list, tuple)):
        raise TypeError(
            f"entries must be list[AllowlistEntry], got {type(entries).__name__}"
        )
    if targets is not None:
        if isinstance(targets, bool) or not isinstance(targets, (list, tuple)):
            raise TypeError(
                f"targets must be list[str] or None, got {type(targets).__name__}"
            )
        for rel in targets:
            _dbc_rel_py("target", rel)
    problems: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    by_file: dict[str, list[AllowlistEntry]] = {}
    for entry in entries:
        if not isinstance(entry, AllowlistEntry):
            raise TypeError(f"entry must be AllowlistEntry, got {type(entry).__name__}")
        key = (entry.file, entry.code, entry.anchor_text)
        if key in seen:
            problems.append(f"{entry.file}: duplicate allowlist entry {key}")
        seen.add(key)
        by_file.setdefault(entry.file, []).append(entry)
    for rel in targets or []:
        by_file.setdefault(rel, [])
    for rel, file_entries in by_file.items():
        path = root / rel
        if not path.is_file():
            if not file_entries:
                problems.append(f"{rel}: missing target file")
            problems.extend(
                f"{rel}: missing file; entry code={e.code} "
                f"anchor={e.anchor_text!r} resolves to 0 ignores"
                for e in file_entries
            )
            continue
        try:
            occurrences = _scan_file(path)
        except _ScanProblem as exc:
            problems.append(f"{rel}: {_extract_kind(str(exc))} ({exc})")
            continue
        claimed: dict[int, AllowlistEntry] = {}
        for entry in file_entries:
            matches = [
                i
                for i, occ in enumerate(occurrences)
                if occ.code == entry.code and occ.anchor_text == entry.anchor_text
            ]
            if len(matches) == 0:
                problems.append(
                    f"{rel}: entry code={entry.code} "
                    f"anchor={entry.anchor_text!r} resolves to 0 ignores"
                )
            elif len(matches) > 1:
                problems.append(
                    f"{rel}: entry code={entry.code} "
                    f"anchor={entry.anchor_text!r} is ambiguous: "
                    f"{len(matches)} ignores match"
                )
            else:
                claimed[matches[0]] = entry
        for i, occ in enumerate(occurrences):
            if i not in claimed:
                problems.append(
                    f"{rel}:{occ.line}: unclaimed type: ignore "
                    f"codes={occ.code or '(blanket)'} "
                    f"anchor={occ.anchor_text!r}"
                )
    return problems


def _extract_kind(message: str) -> str:
    if message.startswith("decode"):
        return "decode error"
    return "parse error"


# The six legitimately used ignores (suppress real errors against the typed
# gate signatures; only look unused under --follow-imports=skip).
USED_IGNORES = [
    AllowlistEntry(
        AUDIT, "arg-type", "test_rejects_duck_typed_lineage_and_unbound_torque::fake,"
    ),
    AllowlistEntry(
        AUDIT,
        "arg-type",
        "test_verify_receipt_rejects_forged_over_ceiling_admitted::"
        'SimpleNamespace(receipt_sha256="a" * 64)',
    ),
    AllowlistEntry(
        CONTRACTS,
        "arg-type",
        "test_evaluate_rejects_wrong_argument_types::"
        "g.evaluate_lineage_parity_admission(None, sub, _tau(), H_TIP, 3)",
    ),
    AllowlistEntry(
        CONTRACTS,
        "arg-type",
        "test_evaluate_rejects_wrong_argument_types::"
        "g.evaluate_lineage_parity_admission(sub, None, _tau(), H_TIP, 3)",
    ),
    AllowlistEntry(
        CONTRACTS,
        "arg-type",
        "test_evaluate_rejects_wrong_argument_types::"
        'g.evaluate_lineage_parity_admission(sub, _sub("drake"), None, H_TIP, 3)',
    ),
    AllowlistEntry(
        CONTRACTS,
        "index",
        "test_canonical_ceilings_cannot_be_widened_by_a_caller::"
        'g.CANONICAL_CEILINGS["max_q_pairwise_rms_rad"] = 1e9',
    ),
]


def _mypy_available() -> bool:
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--version"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    return result.returncode == 0


def _run_mypy(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mypy", *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )


def _require_targets() -> None:
    """Skip only before #17172 lands; a partial absence is a failure."""
    missing = [rel for rel in TARGETS if not (REPO_ROOT / rel).is_file()]
    if len(missing) == len(TARGETS):
        pytest.skip("lineage modules land with #17172; guard activates there")
    assert not missing, f"missing guard target(s): {missing}"


def test_no_blanket_ignores_remain() -> None:
    _require_targets()
    for rel in TARGETS:
        path = REPO_ROOT / rel
        text = path.read_text(encoding="utf-8-sig")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if line.strip().endswith("# type: ignore"):
                raise AssertionError(f"Blanket type: ignore at {rel}:{lineno}")


def test_six_pinned_ignores_resolve_bijectively() -> None:
    _require_targets()
    problems = validate_targets(REPO_ROOT, list(USED_IGNORES), TARGETS)
    assert problems == [], "\n".join(problems)


def test_no_unused_ignores_in_lineage_parity_tests() -> None:
    if not _mypy_available():
        pytest.skip("mypy is not installed in this environment")
    _require_targets()
    result = _run_mypy(
        "--warn-unused-ignores", "--follow-imports=skip", "--no-error-summary", *TARGETS
    )
    if result.returncode not in (0, 1):
        raise AssertionError(
            f"mypy exited with code {result.returncode}:\n"
            f"{result.stdout}\n{result.stderr}"
        )
    pinned = {(e.file, e.code, e.anchor_text) for e in USED_IGNORES}
    unexpected = []
    for line in result.stdout.splitlines():
        if "Unused" not in line or "type: ignore" not in line:
            continue
        rel, _, lineno_s = line.split(":", 2)[0], None, line.split(":")[1]
        rel = rel.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
        full = next(t for t in TARGETS if Path(t).name == rel)
        found = [o for o in _scan_file(REPO_ROOT / full) if o.line == int(lineno_s)]
        if not found or not all((full, o.code, o.anchor_text) in pinned for o in found):
            unexpected.append(line)
    assert not unexpected, "\n".join(unexpected)


def test_mypy_crash_fails_the_unused_ignore_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mypy crash (exit code outside 0/1) must fail the guard, not pass vacuously."""
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_require_targets", lambda: None)
    monkeypatch.setattr(module, "_mypy_available", lambda: True)
    monkeypatch.setattr(
        module,
        "_run_mypy",
        lambda *args: subprocess.CompletedProcess(
            args, 2, stdout="", stderr="mypy: error: invalid config"
        ),
    )
    with pytest.raises(AssertionError, match="exited with code 2"):
        test_no_unused_ignores_in_lineage_parity_tests()


def test_reintroduced_unused_ignore_is_caught(tmp_path: Path) -> None:
    if not _mypy_available():
        pytest.skip("mypy is not installed in this environment")
    probe = tmp_path / "probe_ignore.py"
    probe.write_text("x: int = 1  # type: ignore[assignment]\n", encoding="utf-8")
    result = _run_mypy("--warn-unused-ignores", "--no-error-summary", str(probe))
    assert result.returncode != 0
    assert "Unused" in result.stdout


def test_admission_still_passes_after_ignore_removal() -> None:
    _require_targets()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *TARGETS,
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]


# --- Fixture tests over temp trees (spec section 4/6/8 rows) ----------------

_FIXTURE = """\
def test_one() -> None:
    call(None, sub)  # type: ignore[arg-type]


def test_two() -> None:
    call(  # type: ignore[arg-type]
        sub,
    )
    obj["k"] = 1e9  # type: ignore[index]
"""
_ENTRY_A = AllowlistEntry("mod_a.py", "arg-type", "test_one::call(None, sub)")
_ENTRY_B = AllowlistEntry("mod_a.py", "arg-type", "test_two::call(")
_ENTRY_C = AllowlistEntry("mod_a.py", "index", 'test_two::obj["k"] = 1e9')
_ENTRIES = [_ENTRY_A, _ENTRY_B, _ENTRY_C]


def _tree(tmp_path: Path, content: str = _FIXTURE, name: str = "mod_a.py") -> Path:
    (tmp_path / name).write_text(content, encoding="utf-8")
    return tmp_path


def test_insertion_above_entry_stays_green(tmp_path: Path) -> None:  # T-F1
    _tree(tmp_path, "# new import\n# unrelated\n\n" + _FIXTURE)
    assert validate_targets(tmp_path, list(_ENTRIES)) == []


def test_deletion_above_entry_stays_green(tmp_path: Path) -> None:  # T-F2
    _tree(tmp_path, "# unrelated block\n# second line\n\n" + _FIXTURE)
    lines = (tmp_path / "mod_a.py").read_text(encoding="utf-8").splitlines()
    del lines[0:3]
    (tmp_path / "mod_a.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert validate_targets(tmp_path, list(_ENTRIES)) == []


def test_reordering_tests_stays_green(tmp_path: Path) -> None:  # T-F4
    blocks = _FIXTURE.strip().split("\n\n")
    _tree(tmp_path, "\n\n\n".join(reversed(blocks)) + "\n")
    assert validate_targets(tmp_path, list(_ENTRIES)) == []


def test_rewrap_surrounding_call_stays_green(tmp_path: Path) -> None:  # T-F5
    # Anchor is the ignore line's own normalised text + enclosing def, so
    # rewrapping other lines of the enclosing call keeps the guard green.
    content = _FIXTURE.replace(
        "    call(  # type: ignore[arg-type]\n        sub,\n    )",
        "    call(sub,\n         )  # placeholder\n"
        "    call(  # type: ignore[arg-type]\n        sub)",
    )
    _tree(tmp_path, content)
    assert validate_targets(tmp_path, list(_ENTRIES)) == []


def test_new_same_code_ignore_reported(tmp_path: Path) -> None:  # T-F6/G4
    _tree(tmp_path, _FIXTURE + "\ncall(other)  # type: ignore[arg-type]\n")
    problems = validate_targets(tmp_path, list(_ENTRIES))
    assert any("unclaimed" in p and "mod_a.py" in p for p in problems), problems
    assert not any("0 ignores" in p for p in problems), problems


@pytest.mark.parametrize("codes", ["arg-type, assignment", "assignment,arg-type"])
def test_piggybacked_code_on_pinned_ignore_reds(tmp_path: Path, codes: str) -> None:
    _tree(
        tmp_path,
        _FIXTURE.replace(
            "call(None, sub)  # type: ignore[arg-type]",
            f"call(None, sub)  # type: ignore[{codes}]",
        ),
    )
    problems = validate_targets(tmp_path, list(_ENTRIES))
    assert len(problems) == 1, problems
    assert "unclaimed" in problems[0] and "codes=assignment" in problems[0]


def test_every_code_of_a_multi_code_ignore_can_be_pinned(tmp_path: Path) -> None:
    _tree(tmp_path, "x = f()  # type: ignore[arg-type, index]\n")
    entries = [
        AllowlistEntry("mod_a.py", code, "<module>::x = f()")
        for code in ("arg-type", "index")
    ]
    assert validate_targets(tmp_path, entries) == []


def test_target_without_entries_is_scanned(tmp_path: Path) -> None:
    _tree(tmp_path)
    (tmp_path / "gate.py").write_text(
        "x = 1  # type: ignore[arg-type]\n", encoding="utf-8"
    )
    targets = ["mod_a.py", "gate.py"]
    problems = validate_targets(tmp_path, list(_ENTRIES), targets)
    assert any("unclaimed" in p and "gate.py" in p for p in problems), problems
    (tmp_path / "gate.py").unlink()
    problems = validate_targets(tmp_path, list(_ENTRIES), targets)
    assert problems == ["gate.py: missing target file"]


@pytest.mark.parametrize("present", [1, 2])
def test_partial_target_absence_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, present: int
) -> None:
    for rel in TARGETS[:present]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    with pytest.raises(AssertionError, match="missing guard target"):
        _require_targets()


def test_file_rename_reds_naming_entries(tmp_path: Path) -> None:  # T-F3
    _tree(tmp_path, name="mod_renamed.py")
    problems = validate_targets(tmp_path, list(_ENTRIES))
    assert problems and all("mod_a.py" in p for p in problems), problems


def test_deleted_pinned_ignore_reds(tmp_path: Path) -> None:  # T-G1
    _tree(tmp_path, _FIXTURE.replace('    obj["k"] = 1e9  # type: ignore[index]\n', ""))
    problems = validate_targets(tmp_path, list(_ENTRIES))
    assert any("0 ignores" in p and "index" in p for p in problems), problems


def test_duplicated_anchor_reds(tmp_path: Path) -> None:  # T-G2/W1
    dup = "    call(None, sub)  # type: ignore[arg-type]\n"
    _tree(
        tmp_path,
        _FIXTURE.replace(
            "def test_one() -> None:\n", "def test_one() -> None:\n" + dup
        ),
    )
    problems = validate_targets(tmp_path, list(_ENTRIES))
    assert any("ambiguous" in p for p in problems), problems


def test_code_change_at_pinned_site_reds(tmp_path: Path) -> None:  # T-G3/W3
    _tree(
        tmp_path,
        _FIXTURE.replace(
            'obj["k"] = 1e9  # type: ignore[index]',
            'obj["k"] = 1e9  # type: ignore[assignment]',
        ),
    )
    problems = validate_targets(tmp_path, list(_ENTRIES))
    assert any("0 ignores" in p and "index" in p for p in problems), problems


def test_moved_to_other_function_reds(tmp_path: Path) -> None:  # accept./W2
    moved = _FIXTURE.replace(
        "    call(None, sub)  # type: ignore[arg-type]\n", "    pass\n"
    )
    moved = moved.replace(
        '    obj["k"] = 1e9  # type: ignore[index]\n',
        '    obj["k"] = 1e9  # type: ignore[index]\n'
        "    call(None, sub)  # type: ignore[arg-type]\n",
    )
    _tree(tmp_path, moved)
    problems = validate_targets(tmp_path, list(_ENTRIES))
    assert any("0 ignores" in p for p in problems), problems


def test_forged_entry_code_is_recomputed(tmp_path: Path) -> None:
    # A forged record claiming a different code must not validate: the
    # verifier recomputes (code, anchor) from the file, never trusts it.
    _tree(tmp_path)
    forged = AllowlistEntry("mod_a.py", "assignment", _ENTRY_C.anchor_text)
    problems = validate_targets(tmp_path, [forged])
    assert any("0 ignores" in p for p in problems), problems


def test_syntax_error_is_typed_failure(tmp_path: Path) -> None:
    _tree(tmp_path, "def broken(:\n    call(None)  # type: ignore[arg-type]\n")
    problems = validate_targets(tmp_path, list(_ENTRIES))
    assert any("mod_a.py" in p and "parse" in p for p in problems), problems


def test_non_utf8_and_bom_handling(tmp_path: Path) -> None:
    (tmp_path / "mod_a.py").write_bytes(b"\xff\xfe\x00bad")
    problems = validate_targets(tmp_path, list(_ENTRIES))
    assert any("decode" in p for p in problems), problems
    (tmp_path / "mod_a.py").write_bytes(b"\xef\xbb\xbf" + _FIXTURE.encode("utf-8"))
    assert validate_targets(tmp_path, list(_ENTRIES)) == []


def test_empty_file_with_entry_reds(tmp_path: Path) -> None:
    _tree(tmp_path, "")
    problems = validate_targets(tmp_path, [_ENTRY_A])
    assert any("0 ignores" in p for p in problems), problems


@pytest.mark.parametrize(
    "targets",
    [
        True,
        "gate.py",
        b"gate.py",
        1.5,
        float("nan"),
        float("inf"),
        3,
        [True],
        [1.5],
        [float("nan")],
        [""],
        ["gate.txt"],
        ["../gate.py"],
        ["/gate.py"],
        ["..\\gate.py"],
    ],
)
def test_validate_targets_rejects_bad_targets_argument(
    tmp_path: Path, targets: object
) -> None:
    _tree(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        validate_targets(tmp_path, list(_ENTRIES), targets)  # type: ignore[arg-type]


@pytest.mark.parametrize("entries", [True, "mod_a.py", 1.5, float("inf"), None])
def test_validate_targets_rejects_bad_entries_argument(
    tmp_path: Path, entries: object
) -> None:
    _tree(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        validate_targets(tmp_path, entries)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"file": True, "code": "arg-type", "anchor_text": "x::y"},
        {"file": "m.py", "code": 1.5, "anchor_text": "x::y"},
        {"file": "m.py", "code": "arg-type", "anchor_text": float("nan")},
        {"file": "m.py", "code": "arg-type", "anchor_text": float("inf")},
        {"file": "m.py", "code": "", "anchor_text": "x::y"},
        {"file": "m.py", "code": "ARG TYPE", "anchor_text": "x::y"},
        {"file": "m.py", "code": "arg-type", "anchor_text": "  "},
        {"file": "../m.py", "code": "arg-type", "anchor_text": "x::y"},
        {"file": "..\\m.py", "code": "arg-type", "anchor_text": "x::y"},
        {"file": "a\\..\\m.py", "code": "arg-type", "anchor_text": "x::y"},
        {"file": "C:/m.py", "code": "arg-type", "anchor_text": "x::y"},
        {"file": "m.txt", "code": "arg-type", "anchor_text": "x::y"},
    ],
)
def test_entry_dbc_rejects_bad_fields(kwargs: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        AllowlistEntry(**kwargs)
