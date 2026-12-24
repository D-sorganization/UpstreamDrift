"""An agent's name is not a signature (epic #17175)."""

from __future__ import annotations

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


@pytest.mark.parametrize("name", [*sorted(AGENT_IDENTITIES), *SPELLINGS])
def test_agent_signers_are_refused_for_both_documents(name: str) -> None:
    assert agent_signer_problem(name) is not None
    with pytest.raises(PreRegistrationError, match="repository owner"):
        signed_document(registration_document(), signed_by=name, signed_on="2026-12-24")
    plan = study_plan(registration()).to_dict()
    with pytest.raises(PreRegistrationError, match="repository owner"):
        signed_study_plan(plan, signed_by=name, signed_on="2026-12-24")


@pytest.mark.parametrize("name", ["Test Fixture", "Claudette Locale", "J. Grokowski"])
def test_names_that_only_contain_an_agent_name_may_sign(name: str) -> None:
    assert agent_signer_problem(name) is None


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
