#!/usr/bin/env python3
"""Fail documentation claims that contradict the JSON receipts they cite.

A receipt's verdict is read from any ``status``, ``release_status``,
``release_claim`` or ``is_physically_accepted`` field in its JSON tree. ``blocked``/``rejected``
statuses, a ``code_verified_only`` release claim, or
``is_physically_accepted: false`` disqualify a deployment claim; ``claimed``
and other unverified statuses must be disclosed next to the link instead of
being presented as verified. Repository-path references written as code spans
must point at files that still exist.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "scripts" / "config" / "doc_truth_gate.json"

JSON_LINK = re.compile(r"\]\(\s*<?([^)\s>]+\.json)(?:#[^)]*)?\s*>?\s*\)", re.IGNORECASE)
PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
CODE_SPAN = re.compile(r"`([^`\n]+)`")
NON_LITERAL_PATH = re.compile(r"[\s*?\[\]{}<>|]")

REQUIRED_CONFIG_KEYS = (
    "documents",
    "disqualifying_statuses",
    "disqualifying_release_claims",
    "unverified_statuses",
    "path_reference_prefixes",
    "deployment_claim_patterns",
    "qualifier_patterns",
    "disclosure_tokens",
)


@dataclass(frozen=True)
class ReceiptVerdict:
    """Disqualifying and unverified findings for one receipt."""

    disqualifiers: tuple[str, ...]
    unverified: tuple[str, ...]
    tokens: tuple[str, ...]

    @property
    def is_disqualifying(self) -> bool:
        """Return whether any receipt verdict disqualifies a deployment claim."""
        return bool(self.disqualifiers)


def _values_for_key(node: Any, key: str) -> Iterator[Any]:
    if isinstance(node, dict):
        for child_key, value in node.items():
            if child_key == key:
                yield value
            yield from _values_for_key(value, key)
    elif isinstance(node, list):
        for item in node:
            yield from _values_for_key(item, key)


def _string_values(node: Any, key: str) -> set[str]:
    return {
        value.strip().lower()
        for value in _values_for_key(node, key)
        if isinstance(value, str) and value.strip()
    }


def receipt_verdict(data: Any, config: dict[str, Any]) -> ReceiptVerdict:
    """Classify a receipt against the disqualifying and unverified vocabularies."""
    disqualifying_statuses = {
        str(item).lower() for item in config["disqualifying_statuses"]
    }
    disqualifying_claims = {
        str(item).lower() for item in config["disqualifying_release_claims"]
    }
    unverified_statuses = {str(item).lower() for item in config["unverified_statuses"]}

    statuses = _string_values(data, "status") | _string_values(data, "release_status")
    release_claims = _string_values(data, "release_claim")
    physical_flags = [
        value
        for value in _values_for_key(data, "is_physically_accepted")
        if isinstance(value, bool)
    ]

    disqualifiers: list[str] = []
    disqualifiers.extend(
        f"status:{status}" for status in sorted(statuses & disqualifying_statuses)
    )
    disqualifiers.extend(
        f"release_claim:{claim}"
        for claim in sorted(release_claims & disqualifying_claims)
    )
    if any(flag is False for flag in physical_flags):
        disqualifiers.append("is_physically_accepted:false")

    unverified = sorted(statuses & unverified_statuses) if not disqualifiers else []

    tokens = sorted(
        statuses
        | release_claims
        | {item.lower() for item in config["disclosure_tokens"]}
    )
    return ReceiptVerdict(tuple(disqualifiers), tuple(unverified), tuple(tokens))


def _load_config(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: config must be a JSON object")
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in data]
    if missing:
        raise ValueError(f"{path}: missing config keys: {', '.join(missing)}")
    documents = data["documents"]
    if not isinstance(documents, list) or not documents:
        raise ValueError(f"{path}: 'documents' must be a non-empty list")
    for entry in documents:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError(f"{path}: every document entry needs a 'path' string")
    return data


def _linked_receipts(text: str) -> list[str]:
    return [match.group(1) for match in JSON_LINK.finditer(text)]


def _resolve_receipt(root: Path, document: Path, target: str) -> Path | None:
    resolved = (document.parent / target).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        return None
    return resolved


def _paragraph_context(text: str, target: str) -> str:
    """Return the link's paragraph plus the one before it, lowered."""
    paragraphs = PARAGRAPH_SPLIT.split(text)
    for index, paragraph in enumerate(paragraphs):
        if target in paragraph:
            start = max(index - 1, 0)
            return "\n".join(paragraphs[start : index + 1]).lower()
    return ""


def _path_references(text: str, prefixes: tuple[str, ...]) -> Iterator[tuple[int, str]]:
    """Yield (line number, path) for literal repo-path code spans in ``text``."""
    for line_number, line in enumerate(text.splitlines(), start=1):
        for match in CODE_SPAN.finditer(line):
            token = match.group(1).strip().split("#", 1)[0].rstrip(".,;:")
            if not token.startswith(prefixes) or NON_LITERAL_PATH.search(token):
                continue
            yield line_number, token


def _deployment_violations(
    text: str,
    document_label: str,
    claim_patterns: list[re.Pattern[str]],
    qualifier_patterns: list[re.Pattern[str]],
) -> list[str]:
    violations: list[str] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for claim in claim_patterns:
            if not claim.search(line):
                continue
            if any(qualifier.search(line) for qualifier in qualifier_patterns):
                continue
            violations.append(
                f"{document_label}:{line_number}: deployment claim contradicts a "
                f"disqualifying receipt: {line.strip()!r}"
            )
            break
    return violations


def check_document(
    root: Path, entry: dict[str, Any], config: dict[str, Any]
) -> list[str]:
    """Return every truth-gate violation for one registered document."""
    document = (root / str(entry["path"])).resolve()
    label = str(entry["path"])
    try:
        document.relative_to(root)
    except ValueError:
        return [f"{label}: document path escapes the repository root"]
    if not document.is_file():
        return [f"{label}: registered document does not exist"]
    text = document.read_text(encoding="utf-8")
    violations: list[str] = []

    prefixes = tuple(str(item) for item in config["path_reference_prefixes"])
    for line_number, reference in _path_references(text, prefixes):
        reference_path = (root / reference).resolve()
        if not reference_path.is_relative_to(root):
            violations.append(
                f"{label}:{line_number}: referenced path escapes the repository "
                f"root: {reference}"
            )
        elif not reference_path.exists():
            violations.append(
                f"{label}:{line_number}: referenced path does not exist: {reference}"
            )

    linked = _linked_receipts(text)
    registry = [str(item) for item in entry.get("receipts", [])]
    registry_paths = [(root / item).resolve() for item in registry]
    for path in registry_paths:
        try:
            path.relative_to(root)
        except ValueError:
            violations.append(f"{label}: registered receipt escapes the root: {path}")
    registry_paths = [path for path in registry_paths if path.is_relative_to(root)]

    any_disqualifying = False
    for target in linked:
        resolved = _resolve_receipt(root, document, target)
        if resolved is None:
            violations.append(
                f"{label}: receipt link escapes the repository root: {target}"
            )
            continue
        if not resolved.is_file():
            violations.append(f"{label}: linked receipt does not exist: {target}")
            continue
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            violations.append(
                f"{label}: linked receipt is not valid JSON: {target} ({exc})"
            )
            continue
        verdict = receipt_verdict(data, config)
        any_disqualifying = any_disqualifying or verdict.is_disqualifying
        if not verdict.is_disqualifying and not verdict.unverified:
            continue
        paragraph = _paragraph_context(text, target)
        if not any(token in paragraph for token in verdict.tokens):
            expected = ", ".join(verdict.disqualifiers or verdict.unverified)
            violations.append(
                f"{label}: receipt verdict is not disclosed beside the link: "
                f"{target} ({expected})"
            )

    for path in registry_paths:
        if not path.is_file():
            violations.append(
                f"{label}: registered receipt does not exist: {path.name}"
            )
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            violations.append(
                f"{label}: registered receipt is not valid JSON: {path.name} ({exc})"
            )
            continue
        any_disqualifying = (
            any_disqualifying or receipt_verdict(data, config).is_disqualifying
        )

    if any_disqualifying:
        claim_patterns = [
            re.compile(str(pattern), re.IGNORECASE)
            for pattern in config["deployment_claim_patterns"]
        ]
        qualifier_patterns = [
            re.compile(str(pattern), re.IGNORECASE)
            for pattern in config["qualifier_patterns"]
        ]
        violations.extend(
            _deployment_violations(text, label, claim_patterns, qualifier_patterns)
        )
    return violations


def main(argv: list[str] | None = None) -> int:
    """Run the doc truth gate over configured documents and report violations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        config = _load_config(args.config)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"doc truth gate: invalid config: {exc}\n")
        return 1

    violations: list[str] = []
    for entry in config["documents"]:
        violations.extend(check_document(root, entry, config))
    if violations:
        sys.stderr.write(
            "Documentation claims contradict their JSON receipts:\n- "
            + "\n- ".join(violations)
            + "\n"
        )
        return 1
    sys.stdout.write("doc truth gate passed\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
