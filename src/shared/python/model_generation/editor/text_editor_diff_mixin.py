"""Diff computation mixin for URDFTextEditor.

Extracts diff generation and side-by-side comparison logic
from the main editor class to improve single-responsibility adherence.
"""

from __future__ import annotations  # noqa: E402, F404

import difflib  # noqa: E402
import re  # noqa: E402
from typing import TYPE_CHECKING  # noqa: E402

if TYPE_CHECKING:
    from .text_editor import DiffResult, EditorVersion


class TextEditorDiffMixin:
    """Mixin providing diff computation for URDFTextEditor.

    Expects the host class to provide:
    - self._content: str -- the buffer as currently edited
    - self._original_content: str -- the buffer as first loaded
    - self._history: list[EditorVersion] -- previous versions, oldest first
    """

    # Declared for the type checker: a mixin never defines these itself, and
    # without the declarations every access is an attr-defined error the moment
    # this file enters the changed-file mypy set. The sibling mixins in this
    # package (ModificationMixin, ClipboardMixin) already declare theirs the
    # same way.
    _content: str
    _original_content: str
    _history: list[EditorVersion]

    def get_diff_from_original(self) -> DiffResult:
        """Get diff between current content and original.

        Returns:
            DiffResult with changes
        """
        return self._compute_diff(self._original_content, self._content)

    def get_diff_between_versions(
        self,
        version_a: int,
        version_b: int,
    ) -> DiffResult:
        """Get diff between two versions in history.

        Args:
            version_a: First version index
            version_b: Second version index

        Returns:
            DiffResult with changes
        """
        if version_a < 0 or version_a >= len(self._history):
            raise IndexError(f"Invalid version index: {version_a}")
        if version_b < 0 or version_b >= len(self._history):
            raise IndexError(f"Invalid version index: {version_b}")

        content_a = self._history[version_a].content
        content_b = self._history[version_b].content
        return self._compute_diff(content_a, content_b)

    def get_diff_with_string(self, other_content: str) -> DiffResult:
        """Get diff between current content and provided string.

        Args:
            other_content: Content to compare with

        Returns:
            DiffResult with changes
        """
        return self._compute_diff(self._content, other_content)

    def _compute_diff(self, original: str, modified: str) -> DiffResult:
        """Compute diff between two strings."""
        if original is None:
            raise ValueError("original must be provided")
        from .text_editor import DiffHunk, DiffResult

        original_lines = original.splitlines(keepends=True)
        modified_lines = modified.splitlines(keepends=True)

        raw_diff_lines = list(
            difflib.unified_diff(
                original_lines,
                modified_lines,
                fromfile="original",
                tofile="modified",
                lineterm="\n",
            )
        )
        # A final line without a trailing newline would otherwise glue onto
        # the next diff line (and a purely trailing-newline change would
        # vanish entirely once lines are terminated). Terminate each diff
        # line and emit the standard marker, so the difference stays visible.
        diff_lines: list[str] = []
        for line in raw_diff_lines:
            if line.endswith("\n"):
                diff_lines.append(line)
            else:
                diff_lines.append(line + "\n")
                diff_lines.append("\\ No newline at end of file\n")
        unified_diff = "".join(diff_lines)

        hunks = []
        current_hunk_lines: list[str] = []
        old_start, old_count, new_start, new_count = 0, 0, 0, 0
        additions = 0
        deletions = 0

        for line in diff_lines:
            if line.startswith("@@"):
                if current_hunk_lines:
                    hunks.append(
                        DiffHunk(
                            old_start=old_start,
                            old_count=old_count,
                            new_start=new_start,
                            new_count=new_count,
                            lines=current_hunk_lines,
                        )
                    )
                    current_hunk_lines = []

                match = re.match(
                    r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@",
                    line,
                )
                if match:
                    old_start = int(match.group(1))
                    old_count = int(match.group(2) or 1)
                    new_start = int(match.group(3))
                    new_count = int(match.group(4) or 1)
            elif line.startswith(("---", "+++")):
                continue
            elif line.startswith("+"):
                current_hunk_lines.append(line)
                additions += 1
            elif line.startswith("-"):
                current_hunk_lines.append(line)
                deletions += 1
            elif line.startswith((" ", "\\")) or line == "\n":
                current_hunk_lines.append(line)

        if current_hunk_lines:
            hunks.append(
                DiffHunk(
                    old_start=old_start,
                    old_count=old_count,
                    new_start=new_start,
                    new_count=new_count,
                    lines=current_hunk_lines,
                )
            )

        return DiffResult(
            original_content=original,
            modified_content=modified,
            hunks=hunks,
            unified_diff=unified_diff,
            additions=additions,
            deletions=deletions,
            has_changes=original != modified,
        )

    def get_side_by_side_diff(
        self,
        original: str | None = None,
        modified: str | None = None,
        context_lines: int = 3,
    ) -> list[tuple[str | None, str | None, str]]:
        """Get side-by-side diff representation.

        Args:
            original: Original content (default: original file content)
            modified: Modified content (default: current content)
            context_lines: Number of context lines

        Returns:
            List of (left_line, right_line, change_type) tuples. Unchanged
            rows are trimmed to at most ``context_lines`` rows adjacent to
            each change (0 keeps only changed rows); when nothing changed,
            all rows are returned unchanged.
        """
        if context_lines is None:
            raise ValueError("context_lines must be provided")
        if (
            isinstance(context_lines, bool)
            or not isinstance(context_lines, int)
            or context_lines < 0
        ):
            raise ValueError("context_lines must be a non-negative integer")
        if original is None:
            original = self._original_content
        if modified is None:
            modified = self._content

        original_lines = original.splitlines()
        modified_lines = modified.splitlines()

        differ = difflib.SequenceMatcher(None, original_lines, modified_lines)

        result: list[tuple[str | None, str | None, str]] = []
        for opcode, i1, i2, j1, j2 in differ.get_opcodes():
            if opcode == "equal":
                result.extend(
                    [
                        (original_lines[i], modified_lines[j], "equal")
                        for (i, j) in zip(range(i1, i2), range(j1, j2), strict=False)
                    ]
                )
            elif opcode == "insert":
                result.extend(
                    [(None, modified_lines[j], "insert") for j in range(j1, j2)]
                )
            elif opcode == "delete":
                result.extend(
                    [(original_lines[i], None, "delete") for i in range(i1, i2)]
                )
            elif opcode == "replace":
                max_len = max(i2 - i1, j2 - j1)
                for k in range(max_len):
                    left = original_lines[i1 + k] if i1 + k < i2 else None
                    right = modified_lines[j1 + k] if j1 + k < j2 else None
                    result.append((left, right, "replace"))

        change_idx = [i for i, row in enumerate(result) if row[2] != "equal"]
        if not change_idx:
            return result
        keep: set[int] = set()
        for idx in change_idx:
            keep.update(range(max(0, idx - context_lines), idx))
            keep.add(idx)
            keep.update(range(idx + 1, min(len(result), idx + context_lines + 1)))
        return [row for i, row in enumerate(result) if i in keep]
