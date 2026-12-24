"""An agent's name is not a signature (epic #17175)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import PreRegistrationError
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    signed_document,
)
from src.shared.python.prediction_validation.sign_off import (
    AGENT_IDENTITIES,
    agent_signer_problem,
    latest_signature_date,
)
from src.shared.python.prediction_validation.study_plan import signed_study_plan
from tests.unit.prediction_validation.scoring_fixtures import (
    registration,
    registration_document,
    study_plan,
)

pytestmark = pytest.mark.unit

SPELLINGS = (
    "Claude",
    "Claude Opus",
    "CODEX",
    "codex-bot",
    "maxwell_daemon",
    "Maxwell Daemon",
    "ｃｌａｕｄｅ",
    "d-sorgclaudeagent[bot]",
    "anything[BOT] ",
    "local",
)


#: The signers that review R3 (finding 14) got accepted, and near relatives.
SLIPPED_THROUGH = (
    "ClaudeOpus",
    "claude2",
    "claudebot",
    "Cl\u0430ude",  # Cyrillic a
    "Cla\u200bude",  # zero-width space
    "Cl\u00e1ude",
    "C l a u d e",
    "C.l.a.u.d.e",
    "anthropic",
    "Anthropic PBC",
    "opus",
    "sonnet",
    "Haiku 4.5",
    "gpt-5",
    "gpt4o",
    "GPT 4",
    "llama3",
    "DeepSeek-R1",
    "Mistral",
    "assistant",
    "AI Assistant",
    "ai agent",
    "AI",
    "bot",
    "root",
    "LLM",
)

#: Latin names that hide a Cyrillic or Greek letter, and one plainly mixed.
MIXED_SCRIPTS = (
    "Ad\u0430 Example",  # Cyrillic a
    "Ada Ex\u03b1mple",  # Greek alpha
    "\u0410da Example",  # Cyrillic capital A
    "Ada \u041f\u0435\u0442\u0440\u043e\u0432",
)


@pytest.mark.parametrize(
    "name", [*sorted(AGENT_IDENTITIES), *SPELLINGS, *SLIPPED_THROUGH]
)
def test_agent_signers_are_refused_for_both_documents(name: str) -> None:
    assert agent_signer_problem(name) is not None
    with pytest.raises(PreRegistrationError, match="repository owner"):
        signed_document(registration_document(), signed_by=name, signed_on="2026-12-24")
    plan = study_plan(registration()).to_dict()
    with pytest.raises(PreRegistrationError, match="repository owner"):
        signed_study_plan(plan, signed_by=name, signed_on="2026-12-24")


@pytest.mark.parametrize("name", MIXED_SCRIPTS)
def test_a_name_that_mixes_alphabets_is_refused(name: str) -> None:
    problem = agent_signer_problem(name)
    assert problem is not None and "alphabets" in problem


#: Ordinary names that must still be accepted. They are invented or generic.
ORDINARY_NAMES = (
    "Test Fixture",
    "Ada Example",
    "Claudette Locale",
    "Claudia Gupta",
    "J. Grokowski",
    "J. R. R. Example",
    "C. Dubois",  # how a person called Claude can sign
    "Zo\u00eb M\u00fcller-L\u00fcdenscheidt",
    "Jos\u00e9 Garc\u00eda Root",
    "Ai Wong",  # "Ai" is a name; only a bare "ai" is refused
    "Jan de Bot",  # likewise "Bot"
    "Gabriela Mistral Example",  # likewise "Mistral"
    "Siobh\u00e1n O'Brien",
    "S\u00f8ren \u00c5ngstr\u00f6m",
    "Nguy\u1ec5n Th\u1ecb Minh",
    "Fran\u00e7ois Lef\u00e8vre",
    "Sonnenberg Opuszynski",
    "\u0418\u0432\u0430\u043d \u041f\u0435\u0442\u0440\u043e\u0432",  # all Cyrillic
    "\u0393\u03b5\u03ce\u03c1\u03b3\u03b9\u03bf\u03c2",  # all Greek
    "\u5c71\u7530 \u592a\u90ce",  # Japanese
    "\u0905\u0928\u093f\u0932 \u0915\u0941\u092e\u093e\u0930",  # Hindi
    "\u0645\u062d\u0645\u062f \u0639\u0644\u064a",  # Arabic
)


@pytest.mark.parametrize("name", ORDINARY_NAMES)
def test_ordinary_names_may_sign(name: str) -> None:
    assert agent_signer_problem(name) is None


@pytest.mark.parametrize("name", ["Claude Dubois", "Jean-Claude Example", "Jules Ex"])
def test_a_given_name_shared_with_an_agent_is_refused_with_a_way_out(
    name: str,
) -> None:
    # Deliberate: a whole-word agent name is refused even inside a plausible
    # human name. A wrong refusal costs one re-signature with initials or a
    # login; a wrong acceptance lets an agent's signature count.
    problem = agent_signer_problem(name)
    assert problem is not None and "initial" in problem


def _signed_on(day: date) -> PreRegistration:
    document = signed_document(
        registration_document(), signed_by="Test Fixture", signed_on="2026-01-02"
    )
    document["sign_off"]["signed_on"] = day.isoformat()
    return PreRegistration.from_dict(document)


def test_the_latest_accepted_date_is_today_in_the_easternmost_zone() -> None:
    today = date.today()
    # UTC+14 is at most one calendar day ahead of any local date but one.
    assert today - timedelta(days=1) <= latest_signature_date()
    assert latest_signature_date() <= today + timedelta(days=2)


def test_a_signature_dated_after_today_does_not_count() -> None:
    assert _signed_on(latest_signature_date()).is_signed
    for day in (latest_signature_date() + timedelta(days=1), date(2999, 1, 1)):
        record = _signed_on(day)
        assert not record.is_signed
        with pytest.raises(PreRegistrationError, match="in the future"):
            record.verify_pin()


def test_a_future_date_is_refused_at_signing() -> None:
    with pytest.raises(PreRegistrationError, match="in the future"):
        signed_document(
            registration_document(), signed_by="Test Fixture", signed_on="2999-01-01"
        )


def test_a_hand_written_agent_signature_does_not_count() -> None:
    document: dict[str, Any] = signed_document(
        registration_document(), signed_by="Test Fixture", signed_on="2026-12-24"
    )
    document["sign_off"]["signed_by"] = "claude"
    record = PreRegistration.from_dict(document)
    assert not record.is_signed
    with pytest.raises(PreRegistrationError, match="is an agent"):
        record.verify_pin()
    with pytest.raises(PreRegistrationError, match="not signed and pinned"):
        registration(signed=False).require_signed()
