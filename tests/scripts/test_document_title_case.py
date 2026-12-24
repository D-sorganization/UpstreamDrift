"""Tests for the repository document title-capitalization gate."""

from pathlib import Path

import pytest

from scripts.check_document_title_case import (
    _added_lines_from_diff,
    changed_paths,
    changed_lines_for_path,
    expected_title,
    findings_for_text,
    main,
)

pytestmark = pytest.mark.unit


def test_public_functions_carry_docstrings() -> None:
    # The code-quality gate requires a docstring on every public function in
    # this script; PR #17199's title-case fix turned it red by omission.
    import inspect

    import scripts.check_document_title_case as gate

    missing = [
        name
        for name, func in inspect.getmembers(gate, inspect.isfunction)
        if func.__module__ == gate.__name__
        and not name.startswith("_")
        and not (func.__doc__ or "").strip()
    ]
    assert missing == []


def test_expected_title_preserves_minor_words_and_technical_tokens() -> None:
    assert (
        expected_title("agreement with the literature")
        == "Agreement With the Literature"
    )
    assert (
        expected_title("state-of-the-art control in SO(3)")
        == "State-of-the-Art Control in SO(3)"
    )
    assert (
        expected_title("Optimize `np.linalg.norm` for Distance Metrics")
        == "Optimize `np.linalg.norm` for Distance Metrics"
    )


def test_quarto_and_latex_structural_titles_are_checked() -> None:
    quarto = '---\ntitle: "a guide to drift"\n---\n\n## why timing matters\n'
    latex = r"\title{a guide to drift}" + "\n" + r"\section{why timing matters}"

    assert [item.expected for item in findings_for_text(Path("paper.qmd"), quarto)] == [
        "A Guide to Drift",
        "Why Timing Matters",
    ]
    assert [item.expected for item in findings_for_text(Path("paper.tex"), latex)] == [
        "A Guide to Drift",
        "Why Timing Matters",
    ]


def test_main_names_each_offending_title_before_exiting_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # PR #17199 was ejected from the merge queue by this gate while the
    # sub-check showed no output: plain stdout lines never surface there.
    # Each violation must therefore also be emitted as a GitHub workflow
    # ``::error`` annotation naming the file, line and offending title,
    # before ``main`` returns its nonzero exit code.
    (tmp_path / "bad.md").write_text("# a guide to drift\n", encoding="utf-8")

    result = main(["--root", str(tmp_path), "bad.md"])

    out = capsys.readouterr().out
    assert result == 1
    assert "bad.md:1" in out
    assert "a guide to drift" in out
    assert "A Guide to Drift" in out
    assert "::error file=bad.md,line=1::" in out


def test_zero_context_diff_parser_returns_only_added_line_numbers() -> None:
    diff = "@@ -3,2 +3,3 @@\n-old\n+new\n+added\n context\n@@ -10 +11 @@\n-x\n+y\n"

    assert _added_lines_from_diff(diff) == {3, 4, 5, 11}


def test_git_diff_is_decoded_as_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: dict[str, object] = {}

    def fake_run(*args: object, **kwargs: object) -> object:
        observed.update(kwargs)
        return type("Result", (), {"stdout": "@@ -0,0 +1 @@\n+# Force → Power\n"})()

    monkeypatch.setattr("scripts.check_document_title_case.subprocess.run", fake_run)

    changed = changed_lines_for_path(Path("."), Path("paper.qmd"), staged=True)

    assert changed == {1}
    assert observed["encoding"] == "utf-8"
    assert observed["errors"] == "replace"


def test_staged_path_selection_does_not_scan_untouched_documents(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    staged_pdf = tmp_path / "paper.pdf"
    staged_pdf.write_bytes(b"%PDF-")
    (tmp_path / "notes.txt").write_text("not a governed document", encoding="utf-8")
    observed: dict[str, object] = {}

    def fake_run(*args: object, **kwargs: object) -> object:
        observed["command"] = args[0]
        return type("Result", (), {"stdout": "paper.pdf\nnotes.txt\n"})()

    monkeypatch.setattr("scripts.check_document_title_case.subprocess.run", fake_run)

    assert changed_paths(tmp_path, staged=True) == [staged_pdf]
    assert "--cached" in observed["command"]


def test_yaml_and_other_filenames_are_protected_literals() -> None:
    title = "Register latex-references.yml in the Workflow Inventory"
    assert expected_title(title) == title
    for name in ("ci.yaml", "index.html", "theme.css", "refs.bib"):
        assert expected_title(f"Update {name} Settings") == f"Update {name} Settings"


def test_dotfiles_and_dot_paths_are_protected_literals() -> None:
    for title in (
        "Track .gitattributes for Line Endings",
        "Audit .github/workflows for Drift",
    ):
        assert expected_title(title) == title


def test_angle_bracket_spans_are_protected_literals() -> None:
    title = "Replace <issue-number> in the Template"
    assert expected_title(title) == title


def test_ud_specific_extensions_stay_protected() -> None:
    for name in ("setup.exe", "tool.app", "build.appimage"):
        assert expected_title(f"Run {name} Locally") == f"Run {name} Locally"


def test_minor_words_next_to_edge_literals_stay_lowercase() -> None:
    for title in (
        "latex-references.yml and Related Files",
        "Settings for refs.yml",
        "`code` and Related Files",
    ):
        assert expected_title(title) == title
    # A literal in the middle does not change which word is the title edge.
    assert expected_title("and the ci.yml for") == "And the ci.yml For"


def test_version_tokens_stay_lowercase_literals() -> None:
    assert expected_title("Lane Rules v2") == "Lane Rules v2"
    assert expected_title("API v1.7.7 Release Notes") == "API v1.7.7 Release Notes"
    assert expected_title("Migrate to v10") == "Migrate to v10"


def test_middle_dot_starts_a_new_title_segment() -> None:
    # Collated development-log headings are ``DL-#N · <summary>`` (#14407).
    heading = "DL-#14235 · The Web App Has a Putting Analytics Page"
    assert expected_title(heading) == heading
    assert (
        expected_title("DL-#1 · an Example of a Fix") == "DL-#1 · An Example of a Fix"
    )
    # The word after the dot still follows the usual rules inside the segment.
    assert expected_title("Grip · Wrist and the Club") == "Grip · Wrist and the Club"
