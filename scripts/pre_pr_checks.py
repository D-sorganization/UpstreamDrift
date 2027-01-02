"""One pre-PR command running the repository's CI checks before opening a PR.

Runs over explicit files or files changed vs ``origin/main``. Each check reuses
the CI gate it predicts: ``docstrings`` (``scripts/ci/run_code_quality_check.py``),
``typing`` (mypy on changed ``src/`` files, plus ``--strict`` on ``src/api``;
``--no-mypy`` skips it),
``divergence-record`` (committed inventory plus fragments), ``file-size``,
``architecture-budget``, ``suite-markers`` and ``attribute-chain`` (``src/``
only, ``check_lod.py`` rules; chains present at the merge base are not
reported). Exit 0 = pass, 1 = a check failed, 2 = invalid invocation or unknown
change scope. Issue 18429.

Usage: ``python -m scripts.pre_pr_checks [files...] [--max-lines N] [--no-mypy]``
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from scripts.ci import check_architecture_budget as arch_budget
from scripts.ci import check_file_size_budget as size_budget

PRE_PR_CHECK_IDS: tuple[str, ...] = (
    "docstrings",
    "typing",
    "divergence-record",
    "file-size",
    "attribute-chain",
    "architecture-budget",
    "suite-markers",
)
BASE_BRANCH = "main"
BASE_REF = f"origin/{BASE_BRANCH}"
QUALITY_RUNNER = "scripts/ci/run_code_quality_check.py"
MARKER_RATCHET = "scripts/ci/check_suite_marker_ratchet.py"
SHARED_PYTHON_ROOT = Path("src/shared/python")
DEFAULT_DIVERGENCE_RECORD = Path("docs/shared_tools/divergence_inventory.v2.jsonl")
TypingRunner = Callable[[list[str], Path], tuple[bool, str]]


def _require(condition: bool, message: str) -> None:
    """Enforce a Design-by-Contract precondition."""
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one pre-PR check over the supplied files."""

    id: str
    ok: bool
    message: str
    files: tuple[str, ...] = ()


@dataclass(frozen=True)
class PrePrReport:
    """Aggregate outcome of :func:`run_pre_pr_checks`."""

    results: tuple[CheckResult, ...]
    files: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """Return True when every check passed."""
        return all(result.ok for result in self.results)

    @property
    def exit_code(self) -> int:
        """Return 0 on success and 1 when any check failed."""
        return 0 if self.ok else 1

    def by_id(self, check_id: str) -> CheckResult | None:
        """Return the result for ``check_id`` or None when absent."""
        return next((r for r in self.results if r.id == check_id), None)


def _result(
    check_id: str, problems: list[str], ok_message: str, files: Sequence[Path]
) -> CheckResult:
    """Build a result from collected problems (empty means pass)."""
    if problems:
        return CheckResult(check_id, False, "\n".join(problems), tuple(map(str, files)))
    return CheckResult(check_id, True, ok_message)


def _display(path: Path, root: Path) -> str:
    """Return ``path`` relative to ``root`` when possible, else absolute."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return path.as_posix()


def _parse_source(source: str, name: str) -> ast.Module | None:
    """Parse ``source`` or return None when it is syntactically invalid."""
    try:
        return ast.parse(source, filename=name)
    except (SyntaxError, ValueError):
        return None


def _parse(path: Path) -> ast.Module | None:
    """Parse ``path`` or return None when unreadable or syntactically invalid."""
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return _parse_source(source, str(path))


def _is_dunder(name: str) -> bool:
    """Return True for ``__name__`` style dunder members."""
    return name.startswith("__") and name.endswith("__") and len(name) > 4


def _git(root: Path, *args: str) -> str:
    """Return git stdout; raise ``ValueError`` when git cannot answer."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"git {args[0]} could not run: {exc}") from exc
    if proc.returncode != 0:
        raise ValueError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _merge_base(root: Path) -> str:
    """Return the merge base of ``origin/main`` and ``HEAD``."""
    return _git(root, "merge-base", BASE_REF, "HEAD").strip()


@dataclass(frozen=True)
class _Base:
    """Read access to the merge-base revision; empty when it is unavailable."""

    root: Path
    commit: str | None
    renames: dict[str, str]

    @classmethod
    def load(cls, root: Path) -> _Base:
        """Resolve the merge base; without one every finding counts as new."""
        try:
            commit = _merge_base(root)
            fields = _git(
                root,
                "diff",
                "-M",
                "--relative",
                "--name-status",
                "--diff-filter=R",
                "-z",
                commit,
            ).split("\0")
        except ValueError:
            return cls(root, None, {})
        return cls(root, commit, dict(zip(fields[2::3], fields[1::3], strict=False)))

    def source(self, path: Path) -> str | None:
        """Return the base content of ``path`` or None when it did not exist."""
        if self.commit is None:
            return None
        name = _display(path, self.root)
        name = self.renames.get(name, name)
        try:
            return _git(self.root, "show", f"{self.commit}:./{name}")
        except ValueError:
            return None


Finding = tuple[int, str]
Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
Finder = Callable[[ast.Module], Iterator[Finding]]


def _new_findings(path: Path, root: Path, base: _Base, finder: Finder) -> list[str]:
    """Report findings in ``path`` that exceed those at the base revision."""
    label = _display(path, root)
    tree = _parse(path)
    if tree is None:
        return [f"{label}: cannot be read or parsed"]
    old_source = base.source(path)
    old_tree = None if old_source is None else _parse_source(old_source, label)
    allowed = Counter(m for _, m in finder(old_tree)) if old_tree else Counter()
    problems: list[str] = []
    for line, message in sorted(finder(tree)):
        if allowed[message] > 0:
            allowed[message] -= 1
            continue
        problems.append(f"{label}:{line}: {message}")
    return problems


def _run_script(command: list[str], cwd: Path) -> tuple[bool, str]:
    """Run a CI script and return ``(passed, combined output)``."""
    try:
        proc = subprocess.run(
            [sys.executable, *command],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=1200,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"{command[0]} could not run: {exc}"
    output = "\n".join(p.strip() for p in (proc.stdout, proc.stderr) if p.strip())
    return proc.returncode == 0, output or f"{command[0]} exited {proc.returncode}"


def check_docstrings(
    files: Sequence[Path], root: Path, base: _Base, *, branch_scope: bool = False
) -> CheckResult:
    """Run the CI code-quality runner (public docstrings and placeholders).

    With ``branch_scope`` the committed diff is checked by CI's own pull-request
    invocation; uncommitted, untracked and explicit files go in by name.
    """
    runner = _find_script(root, QUALITY_RUNNER)
    problems: list[str] = []
    extras = list(files)
    if branch_scope and base.commit and runner.is_relative_to(root):
        ran_ok, output = _run_script(
            [str(runner), "--event", "pull_request", "--base-ref", BASE_BRANCH], root
        )
        if not ran_ok:
            problems.append(output)
        committed = _git(
            root, "diff", "--name-only", "--relative", "-z", f"{base.commit}..HEAD"
        ).split("\0")
        extras = [p for p in files if _display(p, root) not in committed]
    if extras:
        flags = [part for path in extras for part in ("--changed-file", str(path))]
        ran_ok, output = _run_script([str(runner), *flags], root)
        if not ran_ok:
            problems.append(output)
    return _result(
        "docstrings",
        problems,
        f"code-quality check passed ({len(files)} file(s))",
        files,
    )


def _run_mypy(cmd: list[str], root: Path) -> tuple[bool, str]:
    """Run one mypy command and return ``(passed, output)``; fail when absent."""
    if (root / "pyproject.toml").is_file():
        cmd = [*cmd, "--config-file", "pyproject.toml"]
    try:
        proc = subprocess.run(
            cmd,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=600,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"mypy could not run: {exc}"
    combined = "\n".join(p for p in (proc.stdout, proc.stderr) if p and p.strip())
    if proc.returncode != 0 and "No module named mypy" in combined:
        return False, "mypy is not installed; install it or pass --no-mypy"
    return proc.returncode == 0, combined.strip() or f"mypy exited {proc.returncode}"


def _default_typing_runner(files: list[str], root: Path) -> tuple[bool, str]:
    """Run CI's mypy passes over ``files``: baseline, then strict ``src/api``."""
    if not files:
        return True, "mypy: no Python files"
    wrapper = root / "scripts" / "ci" / "run_mypy.py"
    entry = [str(wrapper)] if wrapper.is_file() else ["-m", "mypy"]
    passes = [[sys.executable, *entry, *files]]
    if api := [name for name in files if name.startswith("src/api/")]:
        strict = ["--strict", "--follow-imports=silent"]
        passes.append([sys.executable, "-m", "mypy", *api, *strict])
    outcomes = [_run_mypy(cmd, root) for cmd in passes]
    messages = dict.fromkeys(message for _, message in outcomes)
    return all(ok for ok, _ in outcomes), "\n".join(messages)


def check_typing(
    files: Sequence[Path], root: Path, runner: TypingRunner | None = None
) -> CheckResult:
    """Run mypy on changed ``src/`` files; unparsable files always fail."""
    problems = [
        f"{_display(p, root)}: cannot be read or parsed"
        for p in files
        if _parse(p) is None
    ]
    sources = [n for p in files if (n := _display(p, root)).startswith("src/")]
    ran_ok, message = True, "mypy: no changed src/ files"
    if sources:
        ran_ok, message = (runner or _default_typing_runner)(sources, root)
    if not ran_ok:
        problems.append(message)
    return _result("typing", problems, message, files)


def check_file_size(
    files: Sequence[Path], root: Path, max_lines: int | None = None
) -> CheckResult:
    """Apply the CI file-size budget (``check_file_size_budget.py``) to ``files``."""
    _require(max_lines is None or max_lines > 0, "max_lines must be positive")
    config_path = _find_script(root, str(size_budget.DEFAULT_CONFIG_PATH))
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return CheckResult("file-size", False, f"cannot read {config_path}: {exc}")
    budget = max_lines or int(config.get("max_lines", 1200))
    reference = size_budget.resolve_reference_date(repo_root=root, base_ref=BASE_REF)
    exempt, _invalid = size_budget._collect_active_exceptions(
        config, reference_date=reference
    )
    problems: list[str] = []
    for path in files:
        label = _display(path, root)
        if label.startswith("tests/") or label in exempt:
            continue
        try:
            count = size_budget._line_count(path)
        except (OSError, UnicodeDecodeError) as exc:
            problems.append(f"{label}: cannot count lines: {exc}")
            continue
        if count > budget:
            problems.append(f"{label}: {count} lines exceeds budget {budget}")
    return _result("file-size", problems, f"all files within {budget} lines", files)


def _find_script(root: Path, relative: str) -> Path:
    """Locate a repository script under ``root`` or beside this file."""
    candidate = root / relative
    if not candidate.is_file():
        candidate = Path(__file__).resolve().parents[1] / relative
    return candidate


def _load_module(name: str, path: Path) -> ModuleType:
    """Load a repository script module by file path."""
    spec = importlib.util.spec_from_file_location(name, path)
    _require(spec is not None and spec.loader is not None, f"cannot load {path}")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _in_lod_scope(name: str) -> bool:
    """Return True for paths the CI Law-of-Demeter scan of ``src`` covers."""
    parts = Path(name).parts
    return parts[:1] == ("src",) and not {"tests", "examples"} & set(parts)


def check_architecture_budget(files: Sequence[Path], root: Path) -> CheckResult:
    """Apply ``check_architecture_budget.py`` limits and baseline to ``files``."""
    config_path = _find_script(root, str(arch_budget.DEFAULT_CONFIG_PATH))
    baseline_path = _find_script(root, str(arch_budget.DEFAULT_BASELINE_PATH))
    try:
        problems = arch_budget.collect_violations(
            repo_root=root,
            paths=list(files),
            config=arch_budget._load_config(root, config_path),
            baseline=arch_budget._load_baseline(root, baseline_path),
            reference_date=arch_budget.resolve_reference_date(
                repo_root=root, base_ref=BASE_REF
            ),
        )
    except (OSError, SyntaxError, ValueError) as exc:
        problems = [f"architecture budget failed: {exc}"]
    return _result(
        "architecture-budget", problems, "within architecture budgets", files
    )


def check_suite_markers(files: Sequence[Path], root: Path) -> CheckResult:
    """Run the whole-tree suite-marker ratchet, as CI does."""
    script = root / MARKER_RATCHET
    if not script.is_file():
        tests = [p for p in files if _display(p, root).startswith("tests/")]
        return _result(
            "suite-markers",
            [f"missing suite-marker ratchet at {script}"] if tests else [],
            "no suite-marker ratchet and no changed tests",
            tests,
        )
    ran_ok, output = _run_script([str(script)], root)
    return _result(
        "suite-markers",
        [] if ran_ok else [output],
        "suite-marker ratchet passed",
        files,
    )


def check_attribute_chain(
    files: Sequence[Path], root: Path, base: _Base
) -> CheckResult:
    """Fail on new attribute chains deeper than 2 (check_lod rules)."""
    lod_path = _find_script(root, "scripts/ci/check_lod.py")
    if not lod_path.is_file():
        return CheckResult(
            "attribute-chain", False, f"missing LOD checker at {lod_path}"
        )
    lod = _load_module("_pre_pr_check_lod", lod_path)

    def chains(tree: ast.Module) -> Iterator[Finding]:
        """Yield deep chains using the CI checker's visitor."""
        lod._annotate_parents(tree)
        visitor = lod.LODVisitor()
        visitor.visit(tree)
        for line, chain in visitor.violations:
            yield line, f"attribute chain >2 deep: {chain}"

    sources = [p for p in files if _in_lod_scope(_display(p, root))]
    problems = [
        message
        for path in sources
        for message in _new_findings(path, root, base, chains)
    ]
    return _result(
        "attribute-chain",
        problems,
        f"no new deep attribute chains in {len(sources)} src file(s)",
        files,
    )


def check_divergence_record(
    files: Sequence[Path], root: Path, record_path: Path | None = None
) -> CheckResult:
    """Fail when a changed or deleted shared file disagrees with the record."""
    shared_root = (root / SHARED_PYTHON_ROOT).resolve()
    changed = {}
    for path in files:
        try:
            changed[path.resolve().relative_to(shared_root).as_posix()] = path
        except (OSError, ValueError):
            continue
    if not changed:
        return CheckResult(
            "divergence-record", True, "no src/shared/python files in change set"
        )
    record = record_path or (root / DEFAULT_DIVERGENCE_RECORD)
    script = _find_script(root, "scripts/shared_tools/divergence_inventory.py")
    if not script.is_file():
        return CheckResult(
            "divergence-record", False, f"missing divergence inventory tool at {script}"
        )
    if not record.is_file():
        return CheckResult(
            "divergence-record", False, f"missing divergence record: {record}"
        )
    mod = _load_module("_pre_pr_divergence_inventory", script)
    try:
        _header, committed_records = mod.load_merged(
            record, record.parent / mod.DEFAULT_FRAGMENTS_DIR.name
        )
        current = mod.build_inventory(root, with_authorship=False)  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001 - tool failure is a check failure
        return CheckResult(
            "divergence-record", False, f"divergence inventory failed: {exc}"
        )
    committed = {str(r["path"]): r for r in committed_records}
    current_by_path = {r["path"]: r for r in current.stable_core()}
    problems: list[str] = []
    for rel_path in sorted(changed):
        expected, actual = committed.get(rel_path), current_by_path.get(rel_path)
        if expected is None and actual is None:
            continue
        if expected is None:
            problems.append(f"{rel_path}: no entry in divergence record {record}")
        elif actual is None:
            problems.append(f"{rel_path}: missing from recomputed inventory")
        else:
            problems += [
                f"{rel_path}: divergence record {f}={expected.get(f)!r} != recomputed {actual.get(f)!r}"
                for f in ("classification", "package", "spelling_only")
                if expected.get(f) != actual.get(f)
            ]
    return _result(
        "divergence-record",
        problems,
        f"divergence record matches for {len(changed)} shared file(s)",
        files,
    )


def _select(
    files: Sequence[Path], root: Path, base: _Base
) -> tuple[list[Path], list[Path]]:
    """Split inputs into existing Python files and every changed or deleted path."""
    present: list[Path] = []
    changed: list[Path] = []
    for item in files:
        path = (item if item.is_absolute() else root / item).resolve()
        if path.is_file():
            if path.suffix == ".py":
                present.append(path)
        else:
            _require(
                not path.exists() and base.source(path) is not None,
                f"not a file, and not a deletion since {BASE_REF}: {item}",
            )
        changed.append(path)
    return present, changed


def run_pre_pr_checks(
    files: Sequence[Path],
    root: Path | None = None,
    *,
    max_lines: int | None = None,
    typing_runner: TypingRunner | None = None,
    divergence_record: Path | None = None,
    branch_scope: bool = False,
) -> PrePrReport:
    """Run every pre-PR check over ``files`` and aggregate the results."""
    top = (root or Path.cwd()).resolve()
    _require(top.is_dir(), f"root does not exist or is not a directory: {top}")
    _require(max_lines is None or max_lines > 0, "max_lines must be positive")
    base = _Base.load(top)
    present, changed = _select(files, top, base)
    results = (
        check_docstrings(present, top, base, branch_scope=branch_scope),
        check_typing(present, top, runner=typing_runner),
        check_divergence_record(changed, top, record_path=divergence_record),
        check_file_size(present, top, max_lines=max_lines),
        check_attribute_chain(present, top, base),
        check_architecture_budget(present, top),
        check_suite_markers(present, top),
    )
    return PrePrReport(results=results, files=tuple(_display(p, top) for p in present))


def _git_changed_files(root: Path) -> list[Path]:
    """Return paths changed or deleted since the merge base, plus untracked ones.

    Raises ``ValueError`` when git cannot determine the change set.
    """
    commit = _merge_base(root)
    names: set[str] = set()
    for args in (
        ("diff", "--name-only", "--no-renames", "--relative", "-z", commit),
        ("ls-files", "--others", "--exclude-standard", "-z"),
    ):
        names.update(name for name in _git(root, *args).split("\0") if name)
    # Directories here are submodule gitlinks, not source files.
    return [root / name for name in sorted(names) if not (root / name).is_dir()]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pre-PR checks; return 0 on pass, 1 on any failure, 2 on bad input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Python files to check (default: changed files vs origin/main).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root.",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=None,
        help="Override the line budget from file_size_budget.json.",
    )
    parser.add_argument(
        "--no-mypy",
        action="store_true",
        help="Skip the mypy subprocess.",
    )
    parser.add_argument(
        "--divergence-record",
        type=Path,
        default=None,
        help="Path to divergence inventory JSONL.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir() or (args.max_lines is not None and args.max_lines <= 0):
        parser.error("--root must be an existing directory and --max-lines positive")
    runner: TypingRunner | None = None
    if args.no_mypy:

        def runner(picked: list[str], picked_root: Path) -> tuple[bool, str]:  # noqa: F811
            """Skip the mypy subprocess."""
            del picked, picked_root
            return True, "mypy skipped (--no-mypy)"

    try:
        report = run_pre_pr_checks(
            list(args.files) or _git_changed_files(root),
            root=root,
            max_lines=args.max_lines,
            typing_runner=runner,
            divergence_record=args.divergence_record,
            branch_scope=not args.files,
        )
    except ValueError as exc:
        print(f"pre_pr_checks: {exc}", file=sys.stderr)
        return 2
    for result in report.results:
        print(f"{'PASS' if result.ok else 'FAIL'} {result.id}: {result.message}")
    print(
        f"pre_pr_checks: {'ok' if report.ok else 'FAILED'} ({len(report.files)} file(s) checked)"
    )
    return report.exit_code


if __name__ == "__main__":
    sys.exit(main())
