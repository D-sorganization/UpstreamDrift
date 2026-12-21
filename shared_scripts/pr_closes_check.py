"""Closes-link check for feat/fix PRs (issue 3281).

Single parser reused by product repos via reusable-pr-body-lint.yml.
Contract: title/body/labels/author/is_merge_group in, verdict out.
Non-string title/body/author, non-sequence labels, non-string label
items, and non-bool is_merge_group raise TypeError (Design by Contract).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass

from shared_scripts.pr_closing_ref import CLOSING_KEYWORD

EXEMPT_PREFIXES = (
    "chore",
    "docs",
    "ci",
    "meta",
    "test",
    "refactor",
    "build",
    "style",
    "perf",
    "revert",
    "release",
)
WAIVER_LABEL = "closes-waiver"
#: Explicit allowlist (exact, case-insensitive), like ``BOT_AUTHORS`` in
#: pr_closing_ref.py. Fleet App bots (``d-sorg*agent[bot]``) are NOT exempt:
#: they author most of the feat/fix PRs this check exists to enforce.
EXEMPT_BOT_AUTHORS = frozenset(
    {"dependabot[bot]", "renovate[bot]", "dependabot", "renovate"}
)

_TITLE_PREFIX = re.compile(r"^\s*([A-Za-z]+)(?:\([^)]*\))?!?:")
_ISSUE_REF = r"((?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#\d+)"
# Reuse the shared keyword set (close[sd]?, fix(es|ed)?, resolve[sd]?) and
# accept GitHub's optional colon form ("Closes: #12").
_CLOSING = re.compile(rf"{CLOSING_KEYWORD.pattern}:?\s+{_ISSUE_REF}", re.I)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_REFS = re.compile(
    r"\b(?:refs?|references)\s+((?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#\d+)",
    re.I,
)


@dataclass(frozen=True)
class ClosesVerdict:
    """Verdict for one PR title/body/labels combination."""

    passed: bool
    applicable: bool = False
    exempt: bool = False
    reason: str = ""
    closing_refs: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, got {type(value).__name__}")
    return value


def _require_labels(value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("labels must be a sequence of str")
    labels = tuple(value)
    if not all(isinstance(label, str) for label in labels):
        raise TypeError("labels must be a sequence of str")
    return labels


def _is_bot(author: str) -> bool:
    return author.strip().lower() in EXEMPT_BOT_AUTHORS


def evaluate_closes_link(
    title: str,
    body: str,
    labels: Sequence[str],
    *,
    author: str = "",
    is_merge_group: bool = False,
) -> ClosesVerdict:
    """Return the closes-link verdict for one PR.

    Preconditions: title/body/author are str; labels is a sequence of
    str (not a bare string); is_merge_group is bool. Violations raise
    TypeError. Postcondition: merge_group and bot/exempt/non-feat-fix
    PRs pass without requiring a link; feat/fix PRs pass with a closing
    reference, or with Refs/neither only under the closes-waiver label.
    """
    title_text = _require_str("title", title)
    body_text = _require_str("body", body)
    author_text = _require_str("author", author)
    label_tuple = _require_labels(labels)
    if type(is_merge_group) is not bool:
        raise TypeError("is_merge_group must be bool")

    if is_merge_group:
        return ClosesVerdict(True, reason="merge_group: no-op success.")

    match = _TITLE_PREFIX.match(title_text)
    prefix = match.group(1).lower() if match else ""
    if prefix in EXEMPT_PREFIXES or _is_bot(author_text):
        return ClosesVerdict(
            True, exempt=True, reason=f"Exempt PR ({prefix or 'bot'})."
        )
    if prefix not in {"feat", "fix"}:
        return ClosesVerdict(True, reason="Not a feat/fix PR; check not applicable.")

    normalized = _HTML_COMMENT.sub(
        "", body_text.replace("\r\n", "\n").replace("\r", "\n")
    )
    closing_refs = tuple(m.group(1) for m in _CLOSING.finditer(normalized))
    refs = tuple(m.group(1) for m in _REFS.finditer(normalized))
    waiver = WAIVER_LABEL in label_tuple
    if closing_refs:
        return ClosesVerdict(
            True,
            applicable=True,
            reason=f"Closing reference {closing_refs[0]} present.",
            closing_refs=closing_refs,
            refs=refs,
        )
    if waiver:
        reason = (
            "Refs-only PR accepted under closes-waiver label."
            if refs
            else "No issue link accepted under closes-waiver label."
        )
        return ClosesVerdict(
            True,
            applicable=True,
            reason=reason,
            closing_refs=closing_refs,
            refs=refs,
        )
    reason = (
        "PR body has Refs but no closing reference; add Closes #N or the "
        "closes-waiver label."
        if refs
        else "feat/fix PR body must contain Closes #N (or Refs #N with the "
        "closes-waiver label)."
    )
    return ClosesVerdict(
        False,
        applicable=True,
        reason=reason,
        closing_refs=closing_refs,
        refs=refs,
    )


def _parse_enforce(raw: str) -> bool:
    """Parse ENFORCE_CLOSES env value; only true/1 enable enforcement."""
    return raw.strip().lower() in {"true", "1", "yes"}


def main() -> int:
    """CLI: env in (PR_TITLE, PR_BODY_JSON, PR_LABELS_JSON, PR_AUTHOR,
    IS_MERGE_GROUP, ENFORCE_CLOSES), exit code out. Report-only unless
    ENFORCE_CLOSES is true (default false)."""
    if os.environ.get("IS_MERGE_GROUP", "").strip().lower() in {"true", "1"}:
        print("PASS: merge_group no-op success.")
        return 0
    body_raw = os.environ.get("PR_BODY_JSON", "")
    labels_raw = os.environ.get("PR_LABELS_JSON", "[]")
    try:
        body = json.loads(body_raw) if body_raw else ""
        labels = json.loads(labels_raw)
    except json.JSONDecodeError as exc:
        raise ValueError("pull request metadata is malformed") from exc
    verdict = evaluate_closes_link(
        os.environ.get("PR_TITLE", ""),
        body,
        labels,
        author=os.environ.get("PR_AUTHOR", ""),
    )
    enforce = _parse_enforce(os.environ.get("ENFORCE_CLOSES", "false"))
    if verdict.passed:
        print(f"PASS: {verdict.reason}")
        return 0
    if enforce:
        print(f"FAIL: {verdict.reason}")
        return 1
    print(f"::warning::{verdict.reason}")
    print(f"REPORT: {verdict.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
