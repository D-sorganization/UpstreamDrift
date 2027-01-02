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
    PrePrReport,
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
        tmp_path / "typed.py",
        '"""Synthetic typed module."""\n\n\ndef f(x: int) -> int:\n'
        '    """Identity (synthetic)."""\n    return x\n',
    )

    report = run_pre_pr_checks([good], root=tmp_path, typing_runner=_bad_runner)

    assert report.exit_code == 1
    typing = report.by_id("typing")
    assert typing is not None and not typing.ok
    assert "synthetic" in typing.message


def test_unannotated_function_fails_typing_check(tmp_path: Path) -> None:
    """A public function without annotations fails typing even if mypy is lenient."""
    bad = _write(
        tmp_path / "untyped.py",
        '"""Synthetic untyped module."""\n\n\ndef f(x):\n'
        '    """Identity (synthetic)."""\n    return x\n',
    )

    report = run_pre_pr_checks([bad], root=tmp_path, typing_runner=_good_runner)

    assert report.exit_code == 1
    typing = report.by_id("typing")
    assert typing is not None and not typing.ok
    assert "untyped.py" in typing.message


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
        tmp_path / "chain.py",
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
_LEGACY = (
    "def legacy(root):\n    return root.alpha.beta.gamma\n"  # four violation kinds
)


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
    bad = _write(tmp_path / "broken.py", _CLEAN + "def f(:\n")

    report = _run([bad], tmp_path)

    assert {"docstrings", "typing", "attribute-chain"} <= _failed(report)


def test_missing_mypy_fails_the_real_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interpreter without mypy fails the gate unless ``--no-mypy`` is given."""
    env_dir = tmp_path / "venv"
    venv.create(env_dir, with_pip=False)
    bindir, exe = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    monkeypatch.setattr(sys, "executable", str(env_dir / bindir / exe))
    bad = _write(
        tmp_path / "typed.py",
        _CLEAN + '\n\ndef f() -> int:\n    """Wrong type."""\n    return "x"\n',
    )

    assert main([str(bad), "--root", str(tmp_path)]) == 1
    assert main([str(bad), "--root", str(tmp_path), "--no-mypy"]) == 0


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


def test_untouched_legacy_violations_are_grandfathered(tmp_path: Path) -> None:
    """Only violations absent from the base revision fail."""
    legacy = _write(tmp_path / "legacy.py", _LEGACY)
    _commit_all(tmp_path)
    _write(legacy, "# shifted\n" + _LEGACY)

    assert _run([legacy], tmp_path).ok


def test_new_violations_in_legacy_file_fail(tmp_path: Path) -> None:
    """Added violations fail, and only they are reported."""
    legacy = _write(tmp_path / "legacy.py", _LEGACY)
    _commit_all(tmp_path)
    _write(legacy, _LEGACY + "\n\ndef added(node):\n    return node.a.b.c\n")

    report = _run([legacy], tmp_path)

    assert _failed(report) == {"docstrings", "typing", "attribute-chain"}
    for result in report.results:
        assert "legacy(" not in result.message
        assert "'legacy'" not in result.message
        assert "root.alpha" not in result.message


def test_renamed_legacy_file_stays_grandfathered(tmp_path: Path) -> None:
    """Moving a legacy file does not turn its old violations into new ones."""
    legacy = _write(tmp_path / "legacy.py", _LEGACY)
    _commit_all(tmp_path)
    _git(tmp_path, "mv", legacy.name, "moved.py")

    assert _run([tmp_path / "moved.py"], tmp_path).ok
