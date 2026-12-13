"""Comprehensive tests for code_quality_check.py — full coverage including DbC and edge cases."""

from pathlib import Path

import pytest
from src.shared.python.contracts import PreconditionError
from src.tools.code_quality_check import (
    check_ast_issues,
    check_banned_patterns,
    check_file,
    check_magic_numbers,
    is_legitimate_pass_context,
)

# ─── is_legitimate_pass_context ────────────────────────────────


def test_is_legitimate_pass_context() -> None:
    lines = [
        "def foo():",
        "    try:",
        "        pass",
        "    except Exception as e:",
        "        pass",
        "class Bar:",
        "    pass",
    ]
    assert is_legitimate_pass_context(lines, 3) is True  # inside try
    assert is_legitimate_pass_context(lines, 5) is True  # inside except
    assert is_legitimate_pass_context(lines, 7) is True  # inside class


def test_legitimate_pass_in_with_block() -> None:
    lines = ["with open('f') as f:", "    pass"]
    assert is_legitimate_pass_context(lines, 2) is True


def test_legitimate_pass_line_too_large() -> None:
    lines = ["pass"]
    assert is_legitimate_pass_context(lines, 99) is False


def test_legitimate_pass_line_zero() -> None:
    lines = ["pass"]
    assert is_legitimate_pass_context(lines, 0) is False


def test_non_pass_line_returns_false() -> None:
    lines = ["x = 1", "y = 2"]
    assert is_legitimate_pass_context(lines, 1) is False


def test_pass_inside_function_is_not_legitimate() -> None:
    lines = ["def foo():", "    pass"]
    # Inside a function def → NOT legitimate (a stub function)
    assert is_legitimate_pass_context(lines, 2) is False


def test_is_legitimate_pass_dbc_non_list() -> None:
    with pytest.raises(PreconditionError):
        is_legitimate_pass_context("not a list", 1)  # type: ignore[arg-type]


def test_is_legitimate_pass_dbc_non_int() -> None:
    with pytest.raises(PreconditionError):
        is_legitimate_pass_context(["pass"], "1")  # type: ignore[arg-type]


# ─── check_banned_patterns ─────────────────────────────────────


def test_check_banned_patterns() -> None:
    lines = ["# TRACKED_TASK: fix this", "def test():", "    ...  ", "    pass"]
    issues = check_banned_patterns(lines, Path("test_file.py"))
    assert len(issues) >= 2
    types = [issue[1] for issue in issues]
    assert any("TRACKED_TASK placeholder" in t for t in types)
    assert any("Ellipsis placeholder" in t for t in types)


def test_check_banned_patterns_fixme() -> None:
    lines = ["# TRACKED_DEFECT: broken logic"]
    issues = check_banned_patterns(lines, Path("test.py"))
    assert any("TRACKED_DEFECT" in i[1] for i in issues)


def test_check_banned_patterns_not_implemented_error() -> None:
    lines = ["    raise NotImplementedError"]
    issues = check_banned_patterns(lines, Path("test.py"))
    assert any("NotImplementedError" in i[1] for i in issues)


def test_check_banned_patterns_template_placeholder() -> None:
    lines = ["    # Insert your code here"]
    issues = check_banned_patterns(lines, Path("test.py"))
    assert any("placeholder" in i[1].lower() for i in issues)


def test_check_banned_patterns_skips_quality_scripts() -> None:
    """Self-referential quality check scripts must be excluded."""
    lines = ["# TRACKED_TASK: internal marker"]
    issues = check_banned_patterns(lines, Path("code_quality_check.py"))
    assert issues == []


def test_check_banned_patterns_clean() -> None:
    lines = ["def add(x, y):", '    """Add two numbers."""', "    return x + y"]
    issues = check_banned_patterns(lines, Path("math_utils.py"))
    assert issues == []


def _write_pinned_child_copy(tmp_path: Path, relative: str) -> Path:
    """Create a shared path plus its matching counterpart in pinned Tools."""
    target = tmp_path / "src" / "shared" / "python" / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("", encoding="utf-8")
    vendor = tmp_path / "vendor" / "ud-tools" / "src" / "shared" / "python" / relative
    vendor.parent.mkdir(parents=True, exist_ok=True)
    vendor.write_text("", encoding="utf-8")
    return target


@pytest.mark.unit
def test_check_banned_patterns_skips_pinned_tools_child_copy(tmp_path: Path) -> None:
    """A byte-locked child copy cannot remove a placeholder; that is Tools' debt."""
    target = _write_pinned_child_copy(
        tmp_path, "sidekick/process_calculators/syngas_water_calculator.py"
    )
    lines = ["# TRACKED_TASK: see Tools#123"]
    assert check_banned_patterns(lines, target) == []


@pytest.mark.unit
def test_check_banned_patterns_flags_path_without_tools_counterpart(
    tmp_path: Path,
) -> None:
    """Without a pinned counterpart the placeholder gate stays fail-closed."""
    target = tmp_path / "src" / "shared" / "python" / "chat" / "local_only.py"
    target.parent.mkdir(parents=True)
    target.write_text("", encoding="utf-8")
    lines = ["# TRACKED_TASK: fix this"]
    issues = check_banned_patterns(lines, target)
    assert any("TRACKED_TASK" in issue[1] for issue in issues)


def test_check_banned_patterns_dbc_non_list() -> None:
    with pytest.raises(PreconditionError):
        check_banned_patterns("not a list", Path("test.py"))  # type: ignore[arg-type]


def test_check_banned_patterns_dbc_non_path() -> None:
    with pytest.raises(PreconditionError):
        check_banned_patterns([], "/not/a/path")  # type: ignore[arg-type]


# ─── check_magic_numbers ───────────────────────────────────────


def test_check_magic_numbers() -> None:
    lines = ["x = 3.141 * r", "y = 9.80665 * m", "z = 6.67 * x"]
    issues = check_magic_numbers(lines, Path("test_file.py"))
    assert len(issues) == 3


def test_check_magic_numbers_in_comment_ignored() -> None:
    """Magic numbers only inside comments should not be flagged."""
    lines = ["# constant is 3.141 for pi"]
    issues = check_magic_numbers(lines, Path("test.py"))
    # The number is entirely in the comment, should not be flagged
    assert issues == []


def test_check_magic_numbers_skips_quality_scripts() -> None:
    lines = ["x = 3.141 * r"]
    issues = check_magic_numbers(lines, Path("code_quality_check.py"))
    assert issues == []


def test_check_magic_numbers_gravity() -> None:
    lines = ["g = 9.80665"]
    issues = check_magic_numbers(lines, Path("physics.py"))
    assert any("GRAVITY" in i[1] for i in issues)


@pytest.mark.unit
def test_check_magic_numbers_skips_pinned_tools_child_copy(tmp_path: Path) -> None:
    """A byte-locked child copy cannot rename a literal; that is Tools' debt."""
    target = _write_pinned_child_copy(
        tmp_path, "sidekick/process_calculators/water_vapor_pressure.py"
    )
    lines = ["x = 9.80665 * m"]
    assert check_magic_numbers(lines, target) == []


@pytest.mark.unit
def test_check_magic_numbers_flags_path_without_tools_counterpart(
    tmp_path: Path,
) -> None:
    """Without a pinned counterpart the magic-number gate stays fail-closed."""
    target = tmp_path / "src" / "shared" / "python" / "chat" / "local_only.py"
    target.parent.mkdir(parents=True)
    target.write_text("", encoding="utf-8")
    lines = ["x = 9.80665 * m"]
    assert check_magic_numbers(lines, target)


def test_check_magic_numbers_dbc_non_list() -> None:
    with pytest.raises(PreconditionError):
        check_magic_numbers("not a list", Path("test.py"))  # type: ignore[arg-type]


def test_check_magic_numbers_dbc_non_path() -> None:
    with pytest.raises(PreconditionError):
        check_magic_numbers([], "/not/a/path")  # type: ignore[arg-type]


# ─── check_ast_issues ──────────────────────────────────────────


def test_check_ast_issues() -> None:
    content = "def missing_docstring():\n    return 1"
    issues = check_ast_issues(content, Path("test_file.py"))
    assert len(issues) == 1
    assert "missing docstring" in issues[0][1]


def test_check_ast_issues_with_docstring() -> None:
    content = 'def good():\n    """Has docstring."""\n    return 1'
    issues = check_ast_issues(content, Path("test.py"))
    assert not any("missing docstring" in i[1] for i in issues)


@pytest.mark.unit
def test_docstring_rule_matches_public_api_only() -> None:
    """Private helpers, nested functions, and tests are not docstring failures.

    CI and the local checker share this rule. Public sync and async functions,
    and public methods, still fail closed when the docstring is missing.
    """
    content = (
        "def public_api():\n"
        "    def nested():\n"
        "        return 1\n"
        "    return nested()\n"
        "\n"
        "def _helper():\n"
        "    return 1\n"
        "\n"
        "def test_example():\n"
        "    return 1\n"
        "\n"
        "async def public_async():\n"
        "    return 1\n"
        "\n"
        "class Box:\n"
        "    def open(self):\n"
        "        return 1\n"
        "\n"
        "    def _latch(self):\n"
        "        return 0\n"
    )
    messages = [issue[1] for issue in check_ast_issues(content, Path("sample.py"))]
    assert any("public_api" in message for message in messages)
    assert any("public_async" in message for message in messages)
    assert any("'open'" in message for message in messages)
    assert not any("nested" in message for message in messages)
    assert not any("_helper" in message for message in messages)
    assert not any("_latch" in message for message in messages)
    assert not any("test_example" in message for message in messages)


@pytest.mark.unit
def test_check_ast_issues_skips_pinned_tools_child_copy_docstrings(
    tmp_path,
) -> None:
    """A child copy mirroring pinned Tools must not gain UD-only docstrings."""
    shared = tmp_path / "src" / "shared" / "python" / "chat" / "_qt"
    shared.mkdir(parents=True)
    target = shared / "messaging.py"
    target.write_text("def undocumented():\n    return 1\n")
    vendor = (
        tmp_path / "vendor" / "ud-tools" / "src" / "shared" / "python" / "chat" / "_qt"
    )
    vendor.mkdir(parents=True)
    (vendor / "messaging.py").write_text("def undocumented():\n    return 1\n")

    issues = check_ast_issues(target.read_text(encoding="utf-8"), target)

    assert not any("missing docstring" in issue[1] for issue in issues)


@pytest.mark.unit
def test_check_ast_issues_flags_shared_path_without_tools_counterpart(
    tmp_path,
) -> None:
    """Without a pinned counterpart the docstring gate stays fail-closed."""
    shared = tmp_path / "src" / "shared" / "python" / "chat"
    shared.mkdir(parents=True)
    target = shared / "local_only.py"
    target.write_text("def undocumented():\n    return 1\n")

    issues = check_ast_issues(target.read_text(encoding="utf-8"), target)

    assert any("missing docstring" in issue[1] for issue in issues)


def test_check_ast_issues_syntax_error() -> None:
    content = "def :"
    issues = check_ast_issues(content, Path("bad.py"))
    assert any("Syntax error" in i[1] for i in issues)


def test_check_ast_issues_skips_quality_scripts() -> None:
    content = "def no_docstring():\n    pass"
    issues = check_ast_issues(content, Path("code_quality_check.py"))
    assert issues == []


def test_check_ast_issues_dbc_non_string() -> None:
    with pytest.raises(PreconditionError):
        check_ast_issues(123, Path("test.py"))  # type: ignore[arg-type]


def test_check_ast_issues_dbc_non_path() -> None:
    with pytest.raises(PreconditionError):
        check_ast_issues("x = 1", "/not/a/path")  # type: ignore[arg-type]


# ─── check_file ────────────────────────────────────────────────


def test_check_file_clean(tmp_path) -> None:
    f = tmp_path / "clean.py"
    f.write_text('def add(x, y):\n    """Add two numbers."""\n    return x + y\n')
    issues = check_file(f)
    assert issues == []


def test_check_file_with_todo(tmp_path) -> None:
    f = tmp_path / "TRACKED_TASK.py"
    f.write_text("# TRACKED_TASK: fix this\n")
    issues = check_file(f)
    assert any("TRACKED_TASK" in i[1] for i in issues)


def test_check_file_dbc_non_path() -> None:
    with pytest.raises(PreconditionError):
        check_file("/not/a/path/object")  # type: ignore[arg-type]


def test_check_file_dbc_missing() -> None:
    with pytest.raises(PreconditionError):
        check_file(Path("/nonexistent/file.py"))


def test_check_file_dbc_directory(tmp_path) -> None:
    with pytest.raises(PreconditionError):
        check_file(tmp_path)  # directory, not a file


@pytest.mark.unit
@pytest.mark.parametrize("literal", ["9.8", "9.81", "9.80665", "9.810000"])
def test_gravity_literal_detection_retains_all_decimal_digits(literal: str) -> None:
    issues = check_magic_numbers([f"g = {literal}"], Path("physics.py"))
    assert any("GRAVITY_M_S2" in message for _, message, _ in issues)


@pytest.mark.unit
@pytest.mark.parametrize("literal", ["19.80665", "99.81"])
def test_gravity_literal_detection_rejects_larger_number_suffixes(literal: str) -> None:
    issues = check_magic_numbers([f"g = {literal}"], Path("physics.py"))
    assert not any("GRAVITY_M_S2" in message for _, message, _ in issues)
