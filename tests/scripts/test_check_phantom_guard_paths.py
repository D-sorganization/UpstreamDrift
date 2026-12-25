"""Tests for scripts/ci/check_phantom_guard_paths.py (UD #9091)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts.ci import check_phantom_guard_paths as mod

pytestmark = pytest.mark.unit


PR_BODY = "Fixes #9091 and Resolves #700, closes #800."


def _stub_loader(
    bodies: dict[str, str | None],
) -> mod.IssueBodyLoader:
    def loader(number: str) -> str | None:
        return bodies.get(number)

    return loader


def _init_repo(tmp_path: Path) -> tuple[str, str, Path]:
    """Create a real two-commit git repo; return (base_sha, head_sha, root)."""
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> None:
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.email=t@example.com",
                "-c",
                "user.name=t",
                *args,
            ],
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    git("checkout", "-q", "-b", "main")
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("a\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    base = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    git("checkout", "-q", "-b", "feature")
    (repo / "src" / "b.py").write_text("b\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "feat: b")
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return base, head, repo


# ----- pure helpers -----


def test_referenced_issue_numbers_extracts_unique_sorted() -> None:
    assert mod._referenced_issue_numbers(PR_BODY) == ["700", "800", "9091"]


def test_referenced_issue_numbers_ignores_plain_mentions() -> None:
    assert mod._referenced_issue_numbers("see #123 and fixes #456") == ["456"]


def test_issue_referenced_paths_extracts_unique_sorted() -> None:
    body = "touch api/x.py, src/x.py and api/x.py again"
    assert mod._issue_referenced_paths(body) == ["api/x.py", "src/x.py"]


def test_issue_referenced_paths_extracts_scripts_and_workflows() -> None:
    body = (
        "Check scripts/check_coverage_gates.py, scripts/config/mypy_exclusion_budget.json, "
        "and .github/workflows/ci-standard.yml"
    )
    assert mod._issue_referenced_paths(body) == [
        ".github/workflows/ci-standard.yml",
        "scripts/check_coverage_gates.py",
        "scripts/config/mypy_exclusion_budget.json",
    ]


def test_issue_referenced_paths_drops_parenthetical_prose_fragments() -> None:
    body = (
        "- scripts/check_coverage_gates.py has its own separate hard-coded gates "
        "(engines/api/core/shared/robotics)."
    )
    assert mod._issue_referenced_paths(body) == ["scripts/check_coverage_gates.py"]


def test_issue_referenced_paths_drops_parenthetical_slash_alternatives() -> None:
    body = "Gates list (api/core/shared/robotics) is hardcoded."
    assert mod._issue_referenced_paths(body) == []


def test_issue_referenced_paths_keeps_parenthetical_valid_paths() -> None:
    body = "See fixes in (scripts/check_lod.py, tests/scripts/test_check_phantom_guard_paths.py)"
    assert mod._issue_referenced_paths(body) == [
        "scripts/check_lod.py",
        "tests/scripts/test_check_phantom_guard_paths.py",
    ]


def test_issue_referenced_paths_extracts_ui_paths() -> None:
    body = "Edit ui/src/App.tsx (see ui/src/Chart.tsx, not docs/ui/guide.md)"
    assert mod._issue_referenced_paths(body) == ["ui/src/App.tsx", "ui/src/Chart.tsx"]


def test_issue_referenced_paths_ignores_unprefixed_paths() -> None:
    assert mod._issue_referenced_paths("docs/other.py and random.txt") == []


def test_issue_referenced_paths_ignores_prose_ui_ux_pair() -> None:
    """`ui/ux` is prose, not a referenced path: ui/ must not become a requirement."""
    body = "Polish the ui/ux of the viewer before the v3 cut."
    assert mod._issue_referenced_paths(body, path_exists=lambda p: False) == []


def test_issue_referenced_paths_keeps_existing_directory_reference() -> None:
    body = "Add a strategy under src/shared/python/motion_matching and wire it up."
    assert mod._issue_referenced_paths(
        body, path_exists=lambda p: p == "src/shared/python/motion_matching"
    ) == ["src/shared/python/motion_matching"]


def test_issue_referenced_paths_drops_absent_extensionless_reference() -> None:
    body = "Add a strategy under src/shared/python/motion_matching and wire it up."
    assert mod._issue_referenced_paths(body, path_exists=lambda p: False) == []


def test_repo_path_exists_confines_to_repo_root(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    assert mod._repo_path_exists("src", tmp_path) is True
    assert mod._repo_path_exists("src/missing.py", tmp_path) is False
    assert mod._repo_path_exists("../outside", tmp_path) is False
    assert mod._repo_path_exists("/etc", tmp_path) is False


def test_first_path_match_directory_prefix() -> None:
    changed = ["src/dashboard/deep/nested/main.py"]
    assert mod._first_path_match(changed, ["src/dashboard/deep"]) == (
        "src/dashboard/deep"
    )


def test_first_path_match_none() -> None:
    assert mod._first_path_match(["docs/readme.md"], ["src/dashboard/main.py"]) is None


def test_env_changed_files_parses_lines() -> None:
    value = "src/a.py\n\nsrc/b.py\r\n"
    assert mod._env_changed_files(value) == ["src/a.py", "src/b.py"]
    assert mod._env_changed_files("") == []
    assert mod._env_changed_files(None) == []


# ----- git changed-file source -----


def test_git_changed_files_merge_base_success(tmp_path: Path) -> None:
    base, head, repo = _init_repo(tmp_path)
    assert mod._git_changed_files(base, head, repo) == ["src/b.py"]


def test_git_changed_files_returns_none_when_merge_base_fails(
    tmp_path: Path,
) -> None:
    _init_repo(tmp_path)
    repo = tmp_path / "repo"
    # A bogus pair of SHAs cannot be merged-base against in a healthy repo.
    assert mod._git_changed_files("0" * 40, "1" * 40, repo) is None


def test_git_changed_files_survives_empty_diff(tmp_path: Path) -> None:
    base, _head, repo = _init_repo(tmp_path)
    # base vs base is a valid, successful empty diff.
    assert mod._git_changed_files(base, base, repo) == []


# ----- changed-file source resolution (UD #9091 fallback chain) -----


def test_resolve_prefers_git_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, head, _repo = _init_repo(tmp_path)

    def api_loader() -> list[str] | None:
        raise AssertionError("API must not be consulted when git succeeds")

    monkeypatch.setattr(mod, "_git_changed_files", lambda b, h, r: ["src/b.py"])
    files, source = mod._resolve_changed_files(base, head, "", "", api_loader)
    assert files == ["src/b.py"]
    assert source == "git"


def test_resolve_falls_back_to_env_list_when_merge_base_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def api_loader() -> list[str] | None:
        raise AssertionError("API must not run when the env list is present")

    monkeypatch.setattr(mod, "_git_changed_files", lambda b, h, r: None)
    files, source = mod._resolve_changed_files(
        "base", "head", "src/dashboard/main.py\n", "", api_loader
    )
    assert files == ["src/dashboard/main.py"]
    assert source == "env"


def test_resolve_falls_back_to_api_list(monkeypatch: pytest.MonkeyPatch) -> None:
    def api_loader() -> list[str] | None:
        return ["src/dashboard/main.py"]

    monkeypatch.setattr(mod, "_git_changed_files", lambda b, h, r: None)
    files, source = mod._resolve_changed_files(None, None, "", "", api_loader)
    assert files == ["src/dashboard/main.py"]
    assert source == "api"


def test_resolve_fails_closed_with_diagnostic_when_both_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def api_loader() -> list[str] | None:
        return None

    monkeypatch.setattr(mod, "_git_changed_files", lambda b, h, r: None)
    with pytest.raises(mod.ChangedFilesUnavailableError, match="shallow"):
        mod._resolve_changed_files(None, None, "", "", api_loader)


# ----- rule-3 evaluation -----


def test_evaluate_passes_when_list_contains_referenced_paths() -> None:
    changed = ["src/dashboard/main.py", "docs/x.md"]
    failures = mod._evaluate_rule3(
        PR_BODY,
        changed,
        _stub_loader({"9091": "see src/dashboard/main.py please"}),
    )
    assert failures == []


def test_evaluate_fails_when_list_lacks_referenced_paths() -> None:
    failures = mod._evaluate_rule3(
        PR_BODY,
        ["docs/x.md"],
        _stub_loader({"9091": "src/dashboard/main.py is the target"}),
    )
    assert len(failures) == 1
    assert "#9091" in failures[0]
    assert "none of the paths" in failures[0]


def test_evaluate_rule3_issue_10965_regression() -> None:
    """Regression test for UD #11124: issue #10965 with scripts/ and parenthetical."""
    issue_body = (
        "`scripts/config/mypy_exclusion_budget.json` declares six `coverage_gates`.\n"
        "`scripts/check_mypy_exclusion_budget.py` checks only the metadata.\n"
        "- `scripts/check_coverage_gates.py` has its own separate hard-coded gates "
        "(engines/api/core/shared/robotics).\n"
    )
    pr_body = "Closes #10965"
    changed = [
        "scripts/check_coverage_gates.py",
        "scripts/check_mypy_exclusion_budget.py",
        ".github/workflows/ci-standard.yml",
    ]
    failures = mod._evaluate_rule3(
        pr_body, changed, _stub_loader({"10965": issue_body})
    )
    assert failures == []

    # If the diff only touches unrelated files, failures must only list the real scripts/ files,
    # not the parenthetical 'api/core/shared/robotics'.
    unrelated_failures = mod._evaluate_rule3(
        pr_body, ["docs/readme.md"], _stub_loader({"10965": issue_body})
    )
    assert len(unrelated_failures) == 1
    assert "api/core/shared/robotics" not in unrelated_failures[0]
    assert "scripts/check_coverage_gates.py" in unrelated_failures[0]


def test_evaluate_skips_issue_without_path_references() -> None:
    failures = mod._evaluate_rule3("Fixes #1", [], _stub_loader({"1": "no paths"}))
    assert failures == []


def test_evaluate_prose_ui_ux_is_not_a_path_requirement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prose-only `ui/ux` must not refuse a closing PR that touches no ui/ path."""
    monkeypatch.setattr(mod, "_repo_path_exists", lambda candidate: False)
    failures = mod._evaluate_rule3(
        "Closes #17295",
        ["src/dashboard/main.py"],
        _stub_loader({"17295": "Polish the ui/ux of the viewer."}),
    )
    assert failures == []


def test_evaluate_does_not_credit_ui_docs_for_ui_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ui/src/ reference must not be satisfied by ui/README.md."""
    monkeypatch.setattr(mod, "_repo_path_exists", lambda candidate: False)
    failures = mod._evaluate_rule3(
        "Closes #17295",
        ["ui/README.md"],
        _stub_loader({"17295": "Polish the ui/ux; the work lives in ui/src/App.tsx."}),
    )
    assert len(failures) == 1
    assert "#17295" in failures[0]


def test_evaluate_skips_inaccessible_issue() -> None:
    failures = mod._evaluate_rule3("Fixes #1", [], _stub_loader({"1": None}))
    assert failures == []


# ----- main() wiring (API layer mocked; no network) -----


def test_main_shallow_fetch_failure_uses_api_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mod, "_merge_base", lambda b, h, r: None)
    monkeypatch.setattr(
        mod,
        "_api_changed_files",
        lambda n, r: ["src/dashboard/main.py"],
    )
    monkeypatch.setattr(
        mod,
        "_load_issue_body",
        lambda n, r: "target src/dashboard/main.py",
    )
    argv = [
        "--base-sha",
        "1111111111111111111111111111111111111111",
        "--head-sha",
        "2222222222222222222222222222222222222222",
        "--pr-number",
        "9091",
        "--repo",
        "D-sorganization/UpstreamDrift",
        "--pr-body",
        "Fixes #9091",
    ]
    assert mod.main(argv) == 0


def test_main_api_list_without_referenced_paths_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(mod, "_merge_base", lambda b, h, r: None)
    monkeypatch.setattr(mod, "_api_changed_files", lambda n, r: ["docs/x.md"])
    monkeypatch.setattr(
        mod,
        "_load_issue_body",
        lambda n, r: "target src/dashboard/main.py",
    )
    argv = [
        "--base-sha",
        "1" * 40,
        "--head-sha",
        "2" * 40,
        "--pr-number",
        "9091",
        "--repo",
        "D-sorganization/UpstreamDrift",
        "--pr-body",
        "Fixes #9091",
    ]
    assert mod.main(argv) == 1
    assert "none of the paths" in capsys.readouterr().out


def test_main_missing_both_sources_fails_with_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(mod, "_merge_base", lambda b, h, r: None)
    monkeypatch.setattr(mod, "_api_changed_files", lambda n, r: None)
    argv = [
        "--base-sha",
        "1" * 40,
        "--head-sha",
        "2" * 40,
        "--pr-number",
        "9091",
        "--repo",
        "D-sorganization/UpstreamDrift",
        "--pr-body",
        "Fixes #9091",
    ]
    assert mod.main(argv) == 1
    out = capsys.readouterr().out
    assert "unable to determine changed files" in out


def test_main_merge_base_success_uses_local_diff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mod, "_git_changed_files", lambda b, h, r: ["src/dashboard/main.py"]
    )
    monkeypatch.setattr(
        mod,
        "_load_issue_body",
        lambda n, r: "target src/dashboard/main.py",
    )
    argv = [
        "--base-sha",
        "1" * 40,
        "--head-sha",
        "2" * 40,
        "--pr-number",
        "9091",
        "--repo",
        "D-sorganization/UpstreamDrift",
        "--pr-body",
        "Fixes #9091",
    ]
    assert mod.main(argv) == 0
