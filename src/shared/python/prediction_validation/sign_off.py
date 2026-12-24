"""Sign-off block shared by the pre-registration and the study plan (#17175).

A signed document pins the digest of everything but its sign-off block, so an
edit after signing is detected. Only the repository owner signs. A signer that
is one of the fleet's agent identities is refused, but a signature is a name in
a file: nothing here can prove who typed it.
"""

from __future__ import annotations

import copy
import json
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Final

from src.shared.python.prediction_validation.errors import PreRegistrationError
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    record_digest,
    require_enum,
    require_sha256,
    require_text,
)

__all__ = [
    "AGENT_IDENTITIES",
    "SignOff",
    "SignOffStatus",
    "SignedRecord",
    "agent_signer_problem",
    "read_signed_document",
    "with_signature",
]

#: Agents of the fleet roster (``shared_scripts/agent_identity.py`` in
#: Repository_Management, not importable here) and the products behind them.
AGENT_IDENTITIES: Final[frozenset[str]] = frozenset(
    {
        "antigravity",
        "bean-counter",
        "cartographer",
        "chatgpt",
        "claude",
        "codex",
        "conductor",
        "copilot",
        "cursor",
        "deepseek",
        "gaai",
        "gemini",
        "github-actions",
        "grok",
        "issue-remediator",
        "jules",
        "local",
        "maxwell-daemon",
        "night-watch",
        "openai",
        "openbot",
        "orchestrator",
        "pr-remediator",
        "qwen",
        "sanitation",
        "test-hygiene",
        "tooling-scout",
    }
)
_BOT_SUFFIX: Final = "[bot]"
_SEPARATORS: Final = re.compile(r"[^a-z0-9]+")


class SignOffStatus(StrEnum):
    """Whether the owner has accepted the document."""

    DRAFT = "draft"
    SIGNED = "signed"


@dataclass(frozen=True)
class SignOff(ContractRecord):
    """The owner's acceptance.

    Only field types are checked here. Whether the block is consistent with the
    body is decided by :meth:`SignedRecord.verify_pin`.
    """

    status: SignOffStatus
    signed_by: str | None
    signed_on: str | None
    pinned_digest: str | None

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        self._normalise(status=require_enum(SignOffStatus, self.status, "status"))
        for name in ("signed_by", "signed_on"):
            if getattr(self, name) is not None:
                require_text(getattr(self, name), name)
        if self.pinned_digest is not None:
            require_sha256(self.pinned_digest, "pinned_digest")


def _is_iso_date(text: str) -> bool:
    try:
        return date.fromisoformat(text).isoformat() == text
    except ValueError:
        return False


def agent_signer_problem(signed_by: str) -> str | None:
    """Return why ``signed_by`` is not a person who may sign, or ``None``.

    An agent name counts wherever it stands as a whole word, so ``Claude Opus``
    and ``codex-bot`` are refused. A person who shares such a name has to sign
    with a login or full name that does not contain it as a word.
    """
    name = unicodedata.normalize("NFKC", signed_by).casefold().strip()
    if name.endswith(_BOT_SUFFIX):
        return f"signed_by {signed_by!r} is a bot; only the repository owner signs"
    words = f"-{_SEPARATORS.sub('-', name).strip('-')}-"
    if any(f"-{agent}-" in words for agent in AGENT_IDENTITIES):
        return f"signed_by {signed_by!r} is an agent; only the repository owner signs"
    return None


@dataclass(frozen=True)
class SignedRecord(ContractRecord):
    """A document whose ``sign_off`` block pins the digest of all the rest."""

    #: What the document is called in a refusal.
    document_kind: ClassVar[str] = "document"
    #: Field that identifies the document in a refusal.
    name_field: ClassVar[str] = "schema"

    sign_off: SignOff

    @property
    def document_name(self) -> str:
        """Identifier of the document in a refusal."""
        return str(getattr(self, self.name_field))

    def body_digest(self) -> str:
        """Return the digest of everything except ``sign_off``.

        Numbers are hashed as parsed, so ``2`` and ``2.0`` are the same rule.
        """
        body = self.to_dict()
        del body["sign_off"]
        return record_digest(body)

    @property
    def is_signed(self) -> bool:
        """True only for a signed document whose pin is valid."""
        return (
            self.sign_off.status is SignOffStatus.SIGNED
            and self._sign_off_problem() is None
        )

    def verify_pin(self) -> None:
        """Refuse a sign-off block that contradicts itself or the body.

        Raises:
            PreRegistrationError: If a signed document lacks its signer, date or
                pin, was signed by an agent, or its body changed after signing;
                or if a draft carries any sign-off value.
        """
        problem = self._sign_off_problem()
        if problem is not None:
            raise PreRegistrationError(
                f"{self.document_kind} {self.document_name}: {problem}"
            )

    def require_signed(self) -> None:
        """Refuse a draft as well as an invalid sign-off.

        Raises:
            PreRegistrationError: If the document is not signed and pinned.
        """
        self.verify_pin()
        if not self.is_signed:
            raise PreRegistrationError(
                f"{self.document_kind} {self.document_name} is not signed and pinned"
            )

    def _sign_off_problem(self) -> str | None:
        block = self.sign_off
        values = {
            "signed_by": block.signed_by,
            "signed_on": block.signed_on,
            "pinned_digest": block.pinned_digest,
        }
        if block.status is SignOffStatus.DRAFT:
            stray = [name for name, value in values.items() if value is not None]
            return f"a draft must not carry {stray}" if stray else None
        missing = [name for name, value in values.items() if value is None]
        if missing:
            return f"signed without {missing}"
        if not _is_iso_date(str(block.signed_on)):
            return f"signed_on must be YYYY-MM-DD, got {block.signed_on!r}"
        if block.pinned_digest != self.body_digest():
            return "the body changed after signing; the pin no longer matches"
        return agent_signer_problem(str(block.signed_by))


def _refuse_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Refuse a repeated key, of which ``json`` would silently keep the last."""
    document = dict(pairs)
    if len(document) != len(pairs):
        raise ValueError(f"repeated key among {[key for key, _ in pairs]}")
    return document


def read_signed_document(path: Path, kind: str) -> Any:
    """Read a JSON file, refusing repeated keys.

    Raises:
        PreRegistrationError: If the file cannot be read or is not JSON.
    """
    try:
        return json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_refuse_repeated_keys
        )
    except (OSError, ValueError) as exc:
        raise PreRegistrationError(f"cannot read {kind} {path}: {exc}") from exc


def with_signature(
    document: Mapping[str, Any], body_digest: str, *, signed_by: str, signed_on: str
) -> dict[str, Any]:
    """Return a copy of ``document`` with a signed block; nothing is verified."""
    signed = copy.deepcopy(dict(document))
    signed["sign_off"] = {
        "status": SignOffStatus.SIGNED.value,
        "signed_by": signed_by,
        "signed_on": signed_on,
        "pinned_digest": body_digest,
    }
    return signed
