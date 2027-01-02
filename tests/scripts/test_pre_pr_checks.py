"""Tests for the one-command pre-PR repository checks (issue 18429)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.pre_pr_checks import (
    PRE_PR_CHECK_IDS,
    main,
    run_pre_pr_checks,
)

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
