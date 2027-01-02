"""Tests for the one-command pre-PR repository checks (issue 18429)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import venv
from pathlib import Path

import pytest

from scripts.pre_pr_checks import (
    PRE_PR_CHECK_IDS,
    CheckResult,
    PrePrReport,
    check_file_size,
    check_typing,
    main,
    run_pre_pr_checks,
)
from scripts.shared_tools.divergence_inventory import fragment_filename

pytestmark = pytest.mark.unit


def _write(path: Path, text: str) -> Path:
    """Write ``text`` to ``path``, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _good_runner(files: list[str], root: Path) -> tuple[bool, str]:
    """Fake typing runner that always passes."""
    del files, root
    return True, "mypy clean"


def _bad_runner(files: list[str], root: Path) -> tuple[bool, str]:
    """Fake typing runner that always fails."""
    del files, root
    return False, "bad.py:1: error: Incompatible types (synthetic)"


def test_clean_fixture_passes_all_checks(tmp_path: Path) -> None:
    """A documented, annotated, shallow synthetic file passes every check."""
    good = _write(
        tmp_path / "good.py",
        '"""Synthetic clean module."""\n\n\ndef add(a: int, b: int) -> int:\n'
        '    """Add two synthetic integers."""\n    return a + b\n',
    )

    report = run_pre_pr_checks([good], root=tmp_path, typing_runner=_good_runner)

    assert {result.id for result in report.results} == set(PRE_PR_CHECK_IDS)
    assert report.exit_code == 0
    assert report.ok


def test_missing_docstring_fails(tmp_path: Path) -> None:
    """A fixture without module/function docstrings fails the docstring check."""
    bad = _write(tmp_path / "bad.py", "def undocumented() -> None:\n    pass\n")

    report = run_pre_pr_checks([bad], root=tmp_path, typing_runner=_good_runner)

    assert report.exit_code == 1
    docstring = report.by_id("docstrings")
    assert docstring is not None and not docstring.ok
    assert "bad.py" in docstring.message


def test_typing_failure_fails(tmp_path: Path) -> None:
    """A fixture rejected by the typing runner fails the typing check."""
    good = _write(
        tmp_path / "src/typed.py",
        '"""Synthetic typed module."""\n\n\ndef f(x: int) -> int:\n'
        '    """Identity (synthetic)."""\n    return x\n',
    )

    report = run_pre_pr_checks([good], root=tmp_path, typing_runner=_bad_runner)

    assert report.exit_code == 1
    typing = report.by_id("typing")
    assert typing is not None and not typing.ok
    assert "synthetic" in typing.message


def test_annotations_are_not_required_beyond_mypy(tmp_path: Path) -> None:
    """CI has no annotation rule, so an unannotated function passes typing."""
    plain = _write(
        tmp_path / "src/untyped.py",
        '"""Synthetic untyped module."""\n\n\ndef f(x):\n'
        '    """Identity (synthetic)."""\n    return x\n',
    )

    assert "typing" not in _failed(_run([plain], tmp_path))


def test_oversized_file_fails_size_check(tmp_path: Path) -> None:
    """A fixture over the line budget fails the size check."""
    body = '"""Synthetic oversized module."""\n' + "# synthetic filler\n" * 10
    bad = _write(tmp_path / "big.py", body)

    report = run_pre_pr_checks(
        [bad], root=tmp_path, typing_runner=_good_runner, max_lines=5
    )

    assert report.exit_code == 1
    size = report.by_id("file-size")
    assert size is not None and not size.ok
    assert "big.py" in size.message


def test_deep_attribute_chain_fails_lod_check(tmp_path: Path) -> None:
    """A fixture with a >2-deep attribute chain fails the attribute-chain check."""
    bad = _write(
        tmp_path / "src/chain.py",
        '"""Synthetic chain module."""\n\n\ndef probe(root: object) -> object:\n'
        '    """Return a deep synthetic chain."""\n    return root.alpha.beta.gamma\n',
    )

    report = run_pre_pr_checks([bad], root=tmp_path, typing_runner=_good_runner)

    assert report.exit_code == 1
    lod = report.by_id("attribute-chain")
    assert lod is not None and not lod.ok
    assert "root.alpha.beta.gamma" in lod.message


def _make_divergence_trees(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Build synthetic UD/Tools trees and a committed divergence record."""
    ud_root = tmp_path / "src" / "shared" / "python"
    tools_root = tmp_path / "vendor" / "ud-tools" / "src" / "shared" / "python"
    _write(ud_root / "pkg" / "mod.py", '"""Synthetic shared module."""\nVALUE = 1\n')
    _write(
        tools_root / "pkg" / "mod.py",
        '"""Synthetic shared module."""\nVALUE = 2\n',
    )
    record = tmp_path / "docs" / "shared_tools" / "divergence_inventory.v2.jsonl"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "tools_pin": None,
                "ud_root": "src/shared/python",
                "tools_root": "vendor/ud-tools/src/shared/python",
                "vendor_shim_roots": {},
            }
        )
        + "\n"
        + json.dumps(
            {
                "path": "pkg/mod.py",
                "classification": "identical",
                "package": "pkg",
                "spelling_only": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return ud_root / "pkg" / "mod.py", record, tmp_path


def test_stale_divergence_record_fails(tmp_path: Path) -> None:
    """A shared file whose record disagrees with reality fails divergence-record."""
    shared, record, root = _make_divergence_trees(tmp_path)

    report = run_pre_pr_checks(
        [shared], root=root, typing_runner=_good_runner, divergence_record=record
    )

    assert report.exit_code == 1
    divergence = report.by_id("divergence-record")
    assert divergence is not None and not divergence.ok
    assert "pkg/mod.py" in divergence.message


def test_missing_divergence_record_fails(tmp_path: Path) -> None:
    """A shared file with no committed record entry fails divergence-record."""
    shared, record, root = _make_divergence_trees(tmp_path)
    lines = record.read_text(encoding="utf-8").splitlines()
    record.write_text(lines[0] + "\n", encoding="utf-8")

    report = run_pre_pr_checks(
        [shared], root=root, typing_runner=_good_runner, divergence_record=record
    )

    assert report.exit_code == 1
    divergence = report.by_id("divergence-record")
    assert divergence is not None and not divergence.ok


def test_main_returns_one_on_fixture_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI entrypoint returns 1 (not 0) when a fixture violates a check."""
    bad = _write(tmp_path / "bad.py", "def undocumented() -> None:\n    pass\n")

    def fake_runner(files: list[str], root: Path) -> tuple[bool, str]:
        """Fake typing runner that always passes."""
        del files, root
        return True, "mypy clean"

    monkeypatch.setattr("scripts.pre_pr_checks._default_typing_runner", fake_runner)
    assert main([str(bad), "--root", str(tmp_path)]) == 1


def test_main_returns_zero_on_clean_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI entrypoint returns 0 when the fixture is clean."""
    good = _write(
        tmp_path / "good.py",
        '"""Synthetic clean module."""\n\n\ndef f(x: int) -> int:\n'
        '    """Identity (synthetic)."""\n    return x\n',
    )

    def fake_runner(files: list[str], root: Path) -> tuple[bool, str]:
        """Fake typing runner that always passes."""
        del files, root
        return True, "mypy clean"

    monkeypatch.setattr("scripts.pre_pr_checks._default_typing_runner", fake_runner)
    assert main([str(good), "--root", str(tmp_path)]) == 0


_CLEAN = '"""Synthetic module."""\n'
_LEGACY_CHAIN = (
    '"""Synthetic legacy module."""\n\n\ndef legacy(root: object) -> object:\n'
    '    """Doc."""\n    return root.alpha.beta.gamma\n'
)
_LEGACY = (
    "def legacy(root):\n    return root.alpha.beta.gamma\n"  # four violation kinds
)
_UNANNOTATED = _CLEAN + '\n\ndef f(x):\n    """Identity."""\n    return x\n'


def _git(root: Path, *args: str) -> None:
    """Run git in a synthetic repository, isolated from host hooks and signing."""
    config = (
        "user.name=Synthetic",
        "user.email=synthetic@example.invalid",
        "commit.gpgsign=false",
        f"core.hooksPath={os.devnull}",
    )
    flags = [part for item in config for part in ("-c", item)]
    subprocess.run(
        ["git", "-C", str(root), *flags, *args], check=True, capture_output=True
    )


def _commit_all(root: Path, *, publish: bool = True) -> None:
    """Commit everything; ``publish`` marks the commit as ``origin/main``."""
    if not (root / ".git").exists():
        _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--allow-empty", "-m", "synthetic")
    if publish:
        _git(root, "update-ref", "refs/remotes/origin/main", "HEAD")


def _run(files: list[Path], root: Path, record: Path | None = None) -> PrePrReport:
    """Run the checks with a passing fake typing runner."""
    return run_pre_pr_checks(
        files, root=root, typing_runner=_good_runner, divergence_record=record
    )


def _failed(report: PrePrReport) -> set[str]:
    """Return the ids of the failed checks."""
    return {result.id for result in report.results if not result.ok}


def _fragment(root: Path, path: str, **change: object) -> None:
    """Write one divergence-inventory fragment overlay."""
    body = {"schema_version": 2, "path": path, **change}
    _write(
        root / "docs/shared_tools/divergence_inventory.d" / fragment_filename(path),
        json.dumps(body) + "\n",
    )


def _entry(path: str, classification: str) -> dict[str, object]:
    """Build one synthetic inventory record."""
    return {
        "path": path,
        "classification": classification,
        "package": "pkg",
        "spelling_only": False,
    }


def test_divergence_fragment_overlay_is_honoured(tmp_path: Path) -> None:
    """A valid fragment overrides the stale base entry, as the CI check does."""
    shared, record, root = _make_divergence_trees(tmp_path)
    _fragment(root, "pkg/mod.py", record=_entry("pkg/mod.py", "diverged"))

    report = _run([shared], root, record)

    assert "divergence-record" not in _failed(report)


def test_divergence_fragment_may_add_a_new_path(tmp_path: Path) -> None:
    """A path recorded only by a fragment is accepted."""
    _shared, record, root = _make_divergence_trees(tmp_path)
    added = _write(root / "src/shared/python/pkg/new.py", _CLEAN)
    _fragment(root, "pkg/new.py", record=_entry("pkg/new.py", "ud-only"))

    report = _run([added], root, record)

    assert "divergence-record" not in _failed(report)


def test_deleted_shared_file_with_tombstone_passes(tmp_path: Path) -> None:
    """A deletion recorded by a tombstone fragment is accepted."""
    shared, _record, root = _make_divergence_trees(tmp_path)
    (root / "vendor/ud-tools/src/shared/python/pkg/mod.py").unlink()
    _commit_all(root)
    shared.unlink()
    _fragment(root, "pkg/mod.py", removed=True)

    assert main(["--root", str(root), "--no-mypy"]) == 0


def test_deleted_shared_file_with_stale_record_fails(tmp_path: Path) -> None:
    """Deleting a shared file without updating its record must not pass."""
    shared, _record, root = _make_divergence_trees(tmp_path)
    (root / "vendor/ud-tools/src/shared/python/pkg/mod.py").unlink()
    _commit_all(root)
    shared.unlink()

    assert main(["--root", str(root), "--no-mypy"]) == 1
    assert main([str(shared), "--root", str(root), "--no-mypy"]) == 1


def test_nonexistent_explicit_file_is_invalid(tmp_path: Path) -> None:
    """A mistyped path is an invalid invocation, not an empty success."""
    assert main(["does_not_exist.py", "--root", str(tmp_path)]) == 2


def test_missing_base_ref_is_not_an_empty_success(tmp_path: Path) -> None:
    """Without ``origin/main`` the scope is unknown, so the run fails."""
    _write(tmp_path / "bad.py", "def f(x):\n    return x\n")
    _commit_all(tmp_path, publish=False)

    assert main(["--root", str(tmp_path), "--no-mypy"]) == 2


def test_not_a_git_repository_is_not_an_empty_success(tmp_path: Path) -> None:
    """Change discovery outside git fails."""
    assert main(["--root", str(tmp_path), "--no-mypy"]) == 2


def test_known_empty_change_set_passes(tmp_path: Path) -> None:
    """A successfully determined empty diff is a pass."""
    _write(tmp_path / "ok.py", _CLEAN)
    _commit_all(tmp_path)

    assert main(["--root", str(tmp_path), "--no-mypy"]) == 0


def test_committed_branch_change_is_discovered(tmp_path: Path) -> None:
    """A violation committed after ``origin/main`` is checked."""
    _commit_all(tmp_path)
    _write(tmp_path / "bad.py", _LEGACY)
    _commit_all(tmp_path, publish=False)

    assert main(["--root", str(tmp_path), "--no-mypy"]) == 1


def test_syntax_error_fails_every_source_check(tmp_path: Path) -> None:
    """An unparsable file fails instead of being skipped."""
    bad = _write(tmp_path / "src/broken.py", _CLEAN + "def f(:\n")

    report = _run([bad], tmp_path)

    assert {"docstrings", "typing", "attribute-chain"} <= _failed(report)


def test_missing_mypy_fails_the_real_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interpreter without mypy fails the gate unless ``--no-mypy`` is given."""
    env_dir = tmp_path / "venv"
    venv.create(env_dir, with_pip=False)
    bindir, exe = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    bad = _write(
        tmp_path / "src/typed.py",
        _CLEAN + '\n\ndef f() -> int:\n    """Wrong type."""\n    return "x"\n',
    )

    # Only the typing check runs on the bare interpreter: the CI scripts behind
    # the other checks need the repository's own dependencies.
    with monkeypatch.context() as patch:
        patch.setattr(sys, "executable", str(env_dir / bindir / exe))
        typing = check_typing([bad], tmp_path)

    assert not typing.ok
    assert "mypy is not installed" in typing.message
    assert main([str(bad), "--root", str(tmp_path), "--no-mypy"]) == 0


def test_api_files_get_the_ci_strict_mypy_pass(tmp_path: Path) -> None:
    """An unannotated ``src/api`` function passes baseline mypy but not strict."""
    probe = _write(tmp_path / "src/api/probe.py", _UNANNOTATED)

    typing = check_typing([probe], tmp_path)

    assert not typing.ok
    assert "no-untyped-def" in typing.message


def test_strict_mypy_pass_is_limited_to_src_api(tmp_path: Path) -> None:
    """Outside ``src/api`` only the baseline mypy rules apply, as in CI."""
    probe = _write(tmp_path / "src/other/probe.py", _UNANNOTATED)

    assert check_typing([probe], tmp_path).ok


def test_default_size_budget_is_the_ci_budget(tmp_path: Path) -> None:
    """A 1201-line file fails, as in ``check_file_size_budget.py``."""
    at_limit = _write(tmp_path / "ok.py", _CLEAN + "# filler\n" * 1199)
    over = _write(tmp_path / "big.py", _CLEAN + "# filler\n" * 1200)

    assert "file-size" not in _failed(_run([at_limit], tmp_path))
    assert "file-size" in _failed(_run([over], tmp_path))


def test_size_budget_honours_configured_exceptions(tmp_path: Path) -> None:
    """Listed, unexpired exceptions and ``tests/`` files are exempt, as in CI."""
    config = {
        "max_lines": 3,
        "exceptions": [{"path": "big.py", "owner": "@x", "reason": "Issue #1"}],
    }
    _write(tmp_path / "scripts/config/file_size_budget.json", json.dumps(config))
    body = _CLEAN + "# filler\n" * 5
    listed = _write(tmp_path / "big.py", body)
    in_tests = _write(tmp_path / "tests/test_big.py", body)
    unlisted = _write(tmp_path / "other.py", body)

    assert "file-size" not in _failed(_run([listed, in_tests], tmp_path))
    assert "file-size" in _failed(_run([unlisted], tmp_path))


def _size_report(tmp_path: Path, **config: object) -> CheckResult:
    """Run the size gate over one small file with a synthetic budget config."""
    _write(
        tmp_path / "scripts/config/file_size_budget.json",
        json.dumps({"max_lines": 1200, **config}),
    )
    return check_file_size([_write(tmp_path / "good.py", _CLEAN)], tmp_path)


def _exception(**change: str) -> dict[str, str]:
    """A valid synthetic size exception, with ``change`` applied."""
    entry = {"path": "old.py", "owner": "@synthetic", "reason": "Issue #1"}
    return {**entry, "expires_on": "9999-12-31", **change}


def test_valid_size_exceptions_up_to_the_cap_pass(tmp_path: Path) -> None:
    """Control: owned, unexpired entries at ``max_exceptions`` are accepted."""
    entries = [_exception(path=f"old{i}.py") for i in range(2)]

    assert _size_report(tmp_path, max_exceptions=2, exceptions=entries).ok


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ({"expires_on": "2000-01-01"}, "Expired exception: old.py"),
        ({"expires_on": "not-a-date"}, "Invalid expires_on date"),
        ({"owner": ""}, "Invalid exception entry"),
        ({"reason": "legacy"}, "missing linked issue"),
    ],
)
def test_bad_size_exception_fails(
    tmp_path: Path, change: dict[str, str], diagnostic: str
) -> None:
    """Expired or malformed entries fail, as in ``check_file_size_budget.py``."""
    result = _size_report(tmp_path, exceptions=[_exception(**change)])

    assert not result.ok
    assert diagnostic in result.message


@pytest.mark.parametrize(("cap", "count"), [({"max_exceptions": 2}, 3), ({}, 9)])
def test_too_many_size_exceptions_fail(
    tmp_path: Path, cap: dict[str, int], count: int
) -> None:
    """The configured cap, or CI's default of 8, is enforced."""
    entries = [_exception(path=f"old{i}.py") for i in range(count)]

    result = _size_report(tmp_path, exceptions=entries, **cap)

    assert not result.ok
    assert f"Too many exceptions: {count}" in result.message


def test_untouched_legacy_chains_are_grandfathered(tmp_path: Path) -> None:
    """Only attribute chains absent from the base revision fail."""
    legacy = _write(tmp_path / "src/legacy.py", _LEGACY_CHAIN)
    _commit_all(tmp_path)
    _write(legacy, "# shifted\n" + _LEGACY_CHAIN)

    assert _run([legacy], tmp_path).ok


def test_new_chains_in_legacy_file_fail(tmp_path: Path) -> None:
    """Added chains fail, and only they are reported."""
    legacy = _write(tmp_path / "src/legacy.py", _LEGACY_CHAIN)
    _commit_all(tmp_path)
    added = '\n\ndef added(node: object) -> object:\n    """Doc."""\n    return node.a.b.c\n'
    _write(legacy, _LEGACY_CHAIN + added)

    report = _run([legacy], tmp_path)

    assert _failed(report) == {"attribute-chain"}
    chain = report.by_id("attribute-chain")
    assert chain is not None and "root.alpha" not in chain.message


def test_renamed_legacy_file_stays_grandfathered(tmp_path: Path) -> None:
    """Moving a legacy file does not turn its old violations into new ones."""
    legacy = _write(tmp_path / "src/legacy.py", _LEGACY_CHAIN)
    _commit_all(tmp_path)
    _git(tmp_path, "mv", "src/legacy.py", "src/moved.py")

    assert _run([tmp_path / "src/moved.py"], tmp_path).ok


def test_docstrings_follow_the_ci_rule(tmp_path: Path) -> None:
    """Module, class, private and nested docstrings are not required by CI."""
    source = (
        "class Thing:\n    def _private(self) -> None:\n        return None\n\n\n"
        'def outer() -> None:\n    """Doc."""\n\n'
        "    def inner() -> None:\n        return None\n"
    )
    module = _write(tmp_path / "src/quiet.py", source)

    assert "docstrings" not in _failed(_run([module], tmp_path))


def test_mypy_runs_on_changed_src_files_only(tmp_path: Path) -> None:
    """The typing runner receives ``src/`` files, as the CI mypy step does."""
    seen: list[str] = []

    def spy(files: list[str], root: Path) -> tuple[bool, str]:
        """Record the files handed to mypy."""
        del root
        seen.extend(files)
        return True, "mypy clean"

    files = [
        _write(tmp_path / name, _CLEAN)
        for name in ("src/a.py", "scripts/b.py", "tests/test_c.py")
    ]
    run_pre_pr_checks(files, root=tmp_path, typing_runner=spy)

    assert seen == ["src/a.py"]


def test_attribute_chains_are_checked_in_src_only(tmp_path: Path) -> None:
    """The CI LoD gate scans ``src`` without tests or examples."""
    files = [
        _write(tmp_path / name, _LEGACY_CHAIN)
        for name in ("scripts/a.py", "tests/b.py", "src/examples/c.py")
    ]

    assert "attribute-chain" not in _failed(_run(files, tmp_path))


def test_architecture_budget_violation_fails(tmp_path: Path) -> None:
    """A function over the CI architecture budget fails."""
    body = "    x = 1\n" * 300
    long = _write(
        tmp_path / "src/long.py",
        _CLEAN + '\n\ndef long() -> None:\n    """Doc."""\n' + body,
    )

    assert "architecture-budget" in _failed(_run([long], tmp_path))


def _marker_root(root: Path) -> None:
    """Copy the real suite-marker ratchet into a synthetic repository."""
    repo = Path(__file__).resolve().parents[2]
    for name in (
        "scripts/ci/check_suite_marker_ratchet.py",
        "tests/__init__.py",
        "tests/support/__init__.py",
        "tests/support/suite_markers.py",
    ):
        _write(root / name, (repo / name).read_text(encoding="utf-8"))


def test_unmarked_test_fails_the_marker_ratchet(tmp_path: Path) -> None:
    """A new test without a suite marker fails, as in CI."""
    _marker_root(tmp_path)
    bad = _write(
        tmp_path / "tests/test_new.py", "def test_x() -> None:\n    assert 1\n"
    )

    report = _run([bad], tmp_path)

    ratchet = report.by_id("suite-markers")
    assert ratchet is not None and not ratchet.ok
    assert "test_x" in ratchet.message


def test_missing_marker_ratchet_is_not_a_pass_for_tests(tmp_path: Path) -> None:
    """Changed tests cannot pass when the ratchet script is absent."""
    test = _write(tmp_path / "tests/test_new.py", _CLEAN)

    assert "suite-markers" in _failed(_run([test], tmp_path))


_STUB_RUNNER = """import pathlib, sys
with pathlib.Path("calls.log").open("a") as log:
    log.write(" ".join(sys.argv[1:]) + "\\n")
sys.exit(1 if "--changed-file" in sys.argv else 0)
"""


def _posix_separators(call: str) -> str:
    """Normalise a recorded command line, which holds native paths."""
    return call.replace("\\", "/")


def test_recorded_windows_paths_are_normalised() -> None:
    """A Windows command line still names the file it was given."""
    call = "--changed-file C:\\synthetic\\src\\dirty.py"

    assert _posix_separators(call).endswith("src/dirty.py")


def test_discovery_calls_the_ci_code_quality_command(tmp_path: Path) -> None:
    """Committed changes use CI's event form; uncommitted files are added."""
    _write(tmp_path / "scripts/ci/run_code_quality_check.py", _STUB_RUNNER)
    _commit_all(tmp_path)
    _write(tmp_path / "src/committed.py", _CLEAN)
    _commit_all(tmp_path, publish=False)

    assert main(["--root", str(tmp_path), "--no-mypy"]) == 0
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8").splitlines()
    assert calls == ["--event pull_request --base-ref main"]

    (tmp_path / "calls.log").unlink()
    _write(tmp_path / ".gitignore", "calls.log\n")
    _write(tmp_path / "src/dirty.py", _CLEAN)

    assert main(["--root", str(tmp_path), "--no-mypy"]) == 1
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8").splitlines()
    assert _posix_separators(calls[1]).endswith("src/dirty.py")
    assert "committed.py" not in calls[1]
