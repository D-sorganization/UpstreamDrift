"""Closes-link check for feat/fix PRs (issue 3281, #17125).

Single parser reused by product repos via reusable-pr-body-lint.yml.
Contract: title/body/labels/author/is_merge_group in, verdict out.
Non-string title/body/author, non-sequence labels, non-string label
items, and non-bool is_merge_group raise TypeError (Design by Contract).

The verdict reports three measures separately (#17125) instead of folding
them into one boolean: the closing *verb* (``keyword_present``), the *linkage*
GitHub honours (``closing_refs`` and ``linked_issue``), and the *closure* of
that target (``closure_verified``, always ``None`` here because only
``shared_scripts.pr_closing_ref`` can reach GitHub). ``reason_code`` names which
of the three disagreed. Linkage uses the shared anchored ``CLOSING_REF``, so a
prose verb or the colon form ``Closes: #N`` is a keyword, never a link.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from shared_scripts.pr_closing_ref import CLOSING_KEYWORD, CLOSING_REF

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

#: Every code a :class:`ClosesVerdict` may report, so a disagreement between
#: the verb, the linkage and the closure is a token in one closed vocabulary
#: (#17125) rather than prose an operator has to interpret.
REASON_CODES: Final = frozenset(
    {
        "merge_group_noop",
        "exempt_bot_author",
        "exempt_prefix",
        "not_applicable",
        "closing_reference_linked",
        "multiple_closing_references",
        "waiver_refs_only",
        "waiver_no_link",
        "keyword_without_linkage",
        "no_keyword_no_linkage",
    }
)

_TITLE_PREFIX = re.compile(r"^\s*([A-Za-z]+)(?:\([^)]*\))?!?:")
_ISSUE_REF = r"((?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#\d+)"
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_REFS = re.compile(
    r"\b(?:refs?|references)\s+((?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#\d+)",
    re.I,
)


@dataclass(frozen=True)
class ClosesVerdict:
    """Verdict for one PR title/body/labels combination.

    ``keyword_present``, ``linked_issue``/``closing_refs`` and
    ``closure_verified`` are the three independent measures (#17125);
    ``reason_code`` is the member of :data:`REASON_CODES` that fired.
    """

    passed: bool
    applicable: bool = False
    exempt: bool = False
    reason: str = ""
    closing_refs: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()
    keyword_present: bool = False
    linked_issue: str | None = None
    closure_verified: bool | None = None
    reason_code: str = ""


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


def _ref_text(found: re.Match[str]) -> str:
    """Render one anchored ``CLOSING_REF`` match as ``#N`` or ``owner/repo#N``."""
    owner, repo, number = (
        found.group("owner"),
        found.group("repo"),
        found.group("number"),
    )
    return f"{owner}/{repo}#{number}" if owner else f"#{number}"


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
    PRs pass without requiring a link; feat/fix PRs pass with exactly one
    closing reference, or with Refs/neither only under the closes-waiver
    label. ``passed`` therefore reports *linkage* only: it never asserts that
    the target issue is open, which this parser cannot reach.
    """
    title_text = _require_str("title", title)
    body_text = _require_str("body", body)
    author_text = _require_str("author", author)
    label_tuple = _require_labels(labels)
    if type(is_merge_group) is not bool:
        raise TypeError("is_merge_group must be bool")

    if is_merge_group:
        return ClosesVerdict(
            True,
            reason="merge_group: no-op success.",
            reason_code="merge_group_noop",
        )

    match = _TITLE_PREFIX.match(title_text)
    prefix = match.group(1).lower() if match else ""
    if prefix in EXEMPT_PREFIXES or _is_bot(author_text):
        bot_exempt = _is_bot(author_text)
        return ClosesVerdict(
            True,
            exempt=True,
            reason=f"Exempt PR ({'bot' if bot_exempt else prefix}).",
            reason_code="exempt_bot_author" if bot_exempt else "exempt_prefix",
        )
    if prefix not in {"feat", "fix"}:
        return ClosesVerdict(
            True,
            reason="Not a feat/fix PR; check not applicable.",
            reason_code="not_applicable",
        )

    return _linkage_verdict(body_text, WAIVER_LABEL in label_tuple)


def _linkage_verdict(body_text: str, waiver: bool) -> ClosesVerdict:
    """Judge the closing linkage of an applicable (feat/fix) PR body."""
    normalized = _HTML_COMMENT.sub(
        "", body_text.replace("\r\n", "\n").replace("\r", "\n")
    )
    keyword_present = bool(CLOSING_KEYWORD.search(normalized))
    closing_refs = tuple(_ref_text(found) for found in CLOSING_REF.finditer(normalized))
    refs = tuple(found.group(1) for found in _REFS.finditer(normalized))
    linked_issue = closing_refs[0] if len(closing_refs) == 1 else None
    if linked_issue is not None:
        return ClosesVerdict(
            True,
            applicable=True,
            # Linkage only: whether the target is open is measured by
            # shared_scripts.pr_closing_ref, which can reach GitHub.
            reason=f"Closing reference {linked_issue} linked; closure is not "
            "verified by this parser.",
            closing_refs=closing_refs,
            refs=refs,
            keyword_present=keyword_present,
            linked_issue=linked_issue,
            reason_code="closing_reference_linked",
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
            keyword_present=keyword_present,
            reason_code="waiver_refs_only" if refs else "waiver_no_link",
        )
    return _unlinked_verdict(closing_refs, refs, keyword_present)


def _unlinked_verdict(
    closing_refs: tuple[str, ...], refs: tuple[str, ...], keyword_present: bool
) -> ClosesVerdict:
    """Explain why a feat/fix body without exactly one link is refused."""
    if closing_refs:
        return ClosesVerdict(
            False,
            applicable=True,
            reason=(
                f"{len(closing_refs)} closing references present "
                f"({', '.join(closing_refs)}); exactly one is required so the "
                "linked issue is unambiguous."
            ),
            closing_refs=closing_refs,
            refs=refs,
            keyword_present=keyword_present,
            reason_code="multiple_closing_references",
        )
    if keyword_present:
        hint = (
            "the Refs line does not close it; add Closes #N or the closes-waiver label."
            if refs
            else "add Closes #N on its own line, or the closes-waiver label."
        )
        return ClosesVerdict(
            False,
            applicable=True,
            reason=(
                "A closing verb is present, but no closing reference GitHub "
                "honours (the colon form 'Closes: #N' is not one); " + hint
            ),
            closing_refs=closing_refs,
            refs=refs,
            keyword_present=keyword_present,
            reason_code="keyword_without_linkage",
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
        keyword_present=keyword_present,
        reason_code="no_keyword_no_linkage",
    )


def _parse_enforce(raw: str) -> bool:
    """Parse ENFORCE_CLOSES env value; only true/1 enable enforcement."""
    return raw.strip().lower() in {"true", "1", "yes"}


def main() -> int:
    """CLI: env in (PR_TITLE, PR_BODY_JSON, PR_LABELS_JSON, PR_AUTHOR,
    IS_MERGE_GROUP, ENFORCE_CLOSES), exit code out. Report-only unless
    ENFORCE_CLOSES is true (default false)."""
    if os.environ.get("IS_MERGE_GROUP", "").strip().lower() in {"true", "1"}:
        print("PASS: merge_group no-op success. [reason_code=merge_group_noop]")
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
    code = f" [reason_code={verdict.reason_code}]"
    if verdict.passed:
        print(f"PASS: {verdict.reason}{code}")
        return 0
    if enforce:
        print(f"FAIL: {verdict.reason}{code}")
        return 1
    print(f"::warning::{verdict.reason}{code}")
    print(f"REPORT: {verdict.reason}{code}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
