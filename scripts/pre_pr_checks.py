"""One pre-PR command running the repository checks patch lanes must pass.

Runs over explicit files or files changed vs ``origin/main``: ``docstrings``
(module/class/function), ``typing`` (annotations + mypy via
``scripts/ci/run_mypy.py``; ``--no-mypy`` skips the subprocess),
``divergence-record`` (changed ``src/shared/python`` files vs the committed
``docs/shared_tools/divergence_inventory.v2.jsonl``), ``file-size`` (line
budget, default 1500) and ``attribute-chain`` (Law of Demeter depth > 2,
``scripts/ci/check_lod.py`` rules). Exit 0 = pass, 1 = a check failed,
2 = invalid invocation. Issue 18429.

Usage: ``python -m scripts.pre_pr_checks [files...] [--max-lines N] [--no-mypy]``
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

PRE_PR_CHECK_IDS: tuple[str, ...] = (
    "docstrings",
    "typing",
    "divergence-record",
    "file-size",
    "attribute-chain",
)
DEFAULT_MAX_LINES = 1500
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


def _parse(path: Path) -> ast.Module | None:
    """Parse ``path`` or return None when unreadable or syntactically invalid."""
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return None


def _is_dunder(name: str) -> bool:
    """Return True for ``__name__`` style dunder members."""
    return name.startswith("__") and name.endswith("__") and len(name) > 4


def check_docstrings(files: Sequence[Path], root: Path) -> CheckResult:
    """Fail when a file lacks a module, class or function docstring."""
    problems: list[str] = []
    for path in files:
        tree = _parse(path)
        if tree is None:
            continue
        label = _display(path, root)
        if ast.get_docstring(tree) is None:
            problems.append(f"{label}: missing module docstring")
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and not _is_dunder(node.name)
                and ast.get_docstring(node) is None
            ):
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                problems.append(
                    f"{label}:{node.lineno}: missing {kind} docstring for {node.name!r}"
                )
    return _result(
        "docstrings", problems, f"docstrings present in {len(files)} file(s)", files
    )


def _annotation_problems(path: Path, tree: ast.Module, root: Path) -> list[str]:
    """Collect missing parameter/return annotations in one parsed file."""
    problems: list[str] = []
    label = _display(path, root)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or _is_dunder(
            node.name
        ):
            continue
        args = node.args
        params = [
            p
            for p in [*args.posonlyargs, *args.args, *args.kwonlyargs]
            if p.arg not in {"self", "cls"}
        ]
        params += [p for p in (args.vararg, args.kwarg) if p is not None]
        problems += [
            f"{label}:{node.lineno}: parameter {p.arg!r} of {node.name!r} is not annotated"
            for p in params
            if p.annotation is None
        ]
        if node.returns is None:
            problems.append(
                f"{label}:{node.lineno}: return of {node.name!r} is not annotated"
            )
    return problems


def _default_typing_runner(files: list[str], root: Path) -> tuple[bool, str]:
    """Run mypy over ``files`` via the repository wrapper; skip when absent."""
    if not files:
        return True, "mypy: no Python files"
    wrapper = root / "scripts" / "ci" / "run_mypy.py"
    cmd = (
        [sys.executable, str(wrapper), *files]
        if wrapper.is_file()
        else [sys.executable, "-m", "mypy", *files]
    )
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
        return True, "mypy not installed; annotation check only"
    return proc.returncode == 0, combined.strip() or f"mypy exited {proc.returncode}"


def check_typing(
    files: Sequence[Path], root: Path, runner: TypingRunner | None = None
) -> CheckResult:
    """Fail on missing annotations or a failing typing runner."""
    problems: list[str] = []
    for path in files:
        tree = _parse(path)
        if tree is not None:
            problems += _annotation_problems(path, tree, root)
    rel_files = [_display(p, root) for p in files]
    runner_ok, runner_message = (runner or _default_typing_runner)(rel_files, root)
    if not runner_ok:
        problems.append(runner_message)
    return _result(
        "typing", problems, runner_message or "annotations present; mypy clean", files
    )


def check_file_size(
    files: Sequence[Path], root: Path, max_lines: int = DEFAULT_MAX_LINES
) -> CheckResult:
    """Fail when a file exceeds the line budget."""
    _require(max_lines > 0, "max_lines must be positive")
    problems: list[str] = []
    for path in files:
        try:
            count = sum(1 for _ in path.open(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
        if count > max_lines:
            problems.append(
                f"{_display(path, root)}: {count} lines exceeds budget {max_lines}"
            )
    return _result("file-size", problems, f"all files within {max_lines} lines", files)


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


def check_attribute_chain(files: Sequence[Path], root: Path) -> CheckResult:
    """Fail on Law-of-Demeter attribute chains deeper than 2 (check_lod rules)."""
    lod_path = _find_script(root, "scripts/ci/check_lod.py")
    if not lod_path.is_file():
        return CheckResult(
            "attribute-chain", False, f"missing LOD checker at {lod_path}"
        )
    lod = _load_module("_pre_pr_check_lod", lod_path)
    problems = [
        f"{_display(p, root)}:{line}: attribute chain >2 deep: {chain}"
        for p in files
        for line, chain in lod.check_file(p)
    ]  # type: ignore[attr-defined]
    return _result(
        "attribute-chain",
        problems,
        f"no deep attribute chains in {len(files)} file(s)",
        files,
    )


def check_divergence_record(
    files: Sequence[Path], root: Path, record_path: Path | None = None
) -> CheckResult:
    """Fail when a changed shared file disagrees with the divergence record."""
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
        _header, committed_records = mod.load_committed(record)  # type: ignore[attr-defined]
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


def run_pre_pr_checks(
    files: Sequence[Path],
    root: Path | None = None,
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    typing_runner: TypingRunner | None = None,
    divergence_record: Path | None = None,
) -> PrePrReport:
    """Run every pre-PR check over ``files`` and aggregate the results."""
    base = (root or Path.cwd()).resolve()
    _require(base.is_dir(), f"root does not exist or is not a directory: {base}")
    _require(max_lines > 0, "max_lines must be positive")
    resolved = [
        p.resolve()
        for f in files
        if (p := f if f.is_absolute() else base / f).is_file() and p.suffix == ".py"
    ]
    # SyntaxError in any file must not hide other checks; _parse returns None there.
    results = (
        check_docstrings(resolved, base),
        check_typing(resolved, base, runner=typing_runner),
        check_divergence_record(resolved, base, record_path=divergence_record),
        check_file_size(resolved, base, max_lines=max_lines),
        check_attribute_chain(resolved, base),
    )
    return PrePrReport(
        results=results, files=tuple(_display(p, base) for p in resolved)
    )


def _git_changed_files(root: Path) -> list[Path]:
    """Return Python files changed vs ``origin/main``, working tree and untracked."""
    names: set[str] = set()
    for args in (
        ["diff", "--name-only", "origin/main...HEAD"],
        ["diff", "--name-only", "HEAD"],
        ["ls-files", "--others", "--exclude-standard"],
    ):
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
        except (OSError, subprocess.TimeoutExpired):
            continue
        if proc.returncode == 0:
            names.update(
                line.strip() for line in proc.stdout.splitlines() if line.strip()
            )
    return [root / n for n in sorted(names) if n.endswith(".py")]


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
        default=DEFAULT_MAX_LINES,
        help=f"Per-file line budget (default: {DEFAULT_MAX_LINES}).",
    )
    parser.add_argument(
        "--no-mypy",
        action="store_true",
        help="Skip mypy subprocess; keep annotation check.",
    )
    parser.add_argument(
        "--divergence-record",
        type=Path,
        default=None,
        help="Path to divergence inventory JSONL.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir() or args.max_lines <= 0:
        parser.error("--root must be an existing directory and --max-lines positive")
    runner: TypingRunner | None = None
    if args.no_mypy:

        def runner(picked: list[str], picked_root: Path) -> tuple[bool, str]:  # noqa: F811
            """Skip the mypy subprocess while keeping the annotation check."""
            del picked, picked_root
            return True, "mypy skipped (--no-mypy)"

    try:
        report = run_pre_pr_checks(
            list(args.files) or _git_changed_files(root),
            root=root,
            max_lines=args.max_lines,
            typing_runner=runner,
            divergence_record=args.divergence_record,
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
