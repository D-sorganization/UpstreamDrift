"""What a signature must be, rule by rule (epic #17175)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import PreRegistrationError
from src.shared.python.prediction_validation.preregistration import (
    load_preregistration,
    signed_document,
)
from src.shared.python.prediction_validation.sign_off import (
    agent_signer_problem,
    with_signature,
)
from src.shared.python.prediction_validation.study_plan import (
    load_study_plan,
    signed_study_plan,
)
from tests.unit.prediction_validation.scoring_fixtures import (
    registration,
    registration_document,
    study_plan,
)

pytestmark = pytest.mark.unit

#: Names an independent review got accepted as the owner's signature.
ONCE_ACCEPTED = (
    "Mistral AI",
    "Devin",
    "Gemma 3",
    "dependabot",
    "Meta AI",
    "Le Chat",
    "Aider",
    "Cody",
    "Cline",
    "Replit",
    "Tabnine",
    "Phi-4",
    "Kimi K2",
    "Moonshot AI",
    "Nova Pro",
    "Command R+",
    "Ernie Bot",
    "o3",
    "o1",
    "GLM-4.6",
    "PaLM 2",
    "Bing Chat",
    "Amazon Q",
    "renovate-bot",
    "ci-bot",
    "Review Bot",
    "automation",
    "Claudes",
    "myclaude",
    "C1aude",
    "Klaude",
    "\u13df\u13de\u13aa\u13cc\u13a0\u13ac",  # CLAUDE in Cherokee look-alikes
    "unknown",
    "TBD",
    ".",
)
#: Already refused before the rules below, and to stay refused.
ALWAYS_REFUSED = (
    "Claude",
    "claude-opus-5",
    "codex",
    "AI",
    "xAI",
    "GPT4All",
    "\u0441l\u0430ud\u0435",  # Latin and Cyrillic
    " ",
    "",
)
#: Full names that hide a product or a role among their words.
DRESSED_UP = (
    "Devin Rowan",
    "Cody Achterberg",
    "Gemma Achterberg",
    "Nova Achterberg",
    "Ernie Achterberg",
    "Mistral Large",
    "Gemma Three",
    "Kimi Achterberg",
    "Le Chat",
    "Command R",
    "Amazon Q",
    "Stable LM",
    "Chat GPT",
    "Co Pilot",
    "Open A.I.",
    "Deep Seek",
    "Google DeepMind",
    "Microsoft Sydney",
    "IBM Watson",
    "Claudes Achterberg",
    "myclaude Achterberg",
    "theclaude Achterberg",
    "claudeopus Achterberg",
    "BingChat Achterberg",
    "devinai Achterberg",
    "C l a u d e Achterberg",
    "Jan de Bot",  # a whole word "bot" is still refused
    "Rowan Ab-Bot",
    "Review Bot",
    "Rowan Dependabot",
    "Rowan Renovatebot",
    "Rowan Chatbot",
    "Rowan Reviewbot",
    "Rowan Mybot",
    "Rowan Robot",
    "Cl\u00e1ude Smith",
    "CIaude Smith",  # capital I for the l
    "Jean-CIaude Achterberg",
    "C I a u d e Smith",
    "Rowan CIine",
    "Rowan Dev\u0131n",  # dotless i
    "Rowan C\u0142aude Gem\u0111a",
    "Release Pipeline",
    "Nightly Workflow",
    "Signing Service",
    "Build System",
    "Sign Script",
    "Fleet Runner",
    "Maxwell Daemon",
    "Automated Signing",
    "Language Model",
    "Rowan LLM",
)
PLACEHOLDERS = (
    "Test Fixture",
    "Ada Example",
    "Sample Person",
    "Placeholder Person",
    "Dummy Person",
    "Unknown Person",
    "Anonymous Person",
    "Rowan TBD",
    "Rowan Todo",
    "None None",
    "Null Null",
    "Repository Owner",
    "Admin Person",
    "User Name",
    "The Signer",
    "Somebody Else",
    "Nobody Atall",
    "John Doe",
    "Jane Doe",
    "Jane Q. Doe",
    "John Doe Jr.",
)
#: Accepted until review R5: jobs, places, things and stock phrases.
NO_PERSON = (
    "Your Name",
    "First Last",
    "Not Applicable",
    "Lab Computer",
    "Study Operator",
    "Continuous Integration",
    "Quality Gate",
    "Pull Request",
    "Merge Queue",
    "Foo Bar",
    "Lorem Ipsum",
    "Mickey  Mouse",
    "To Be Determined",
    "Large Language",
    "Virtual Helper",
    "Git Hub Actions",
    "Repository Management",
    "Root Account",
    "Signed Off",
    "Synthetic Person",
    "Machine Learner",
    "The Computer",
    "Abc Def",
    "A\u00e1 Bb",
    "Staff Hub",
    "Lastname Firstname",
    "Not Signed",
    "No One",
    "Clawde Smith",
    "Rowan Codingbot",
)
PEOPLE = (
    "Rowan Achterberg",
    "Anne-Marie O'Neill",
    "Anne-Marie O\u2019Neill",
    "Jos\u00e9 N\u00fa\u00f1ez",
    "Jose\u0301 Nun\u0303ez",  # the same, decomposed
    "J. R. Achterberg",
    "J.R. Achterberg",
    "J.-P. Achterberg",
    "Ingrid van der Berg",
    "Se\u00e1n \u00d3 Briain",
    "Rowan Elias Achterberg",
    "Mar\u00eda de los \u00c1ngeles Ruiz",
    "S\u00f8ren \u00c5ngstr\u00f6m",
    "Nguy\u1ec5n Th\u1ecb Minh",
    "C. Dubois",
    "Claudette Locale",
    "Claudia Gupta",
    "Theodore Devine",
    "Myles Novak",
    "Haider Palmer",
    "Kimiko Bingham",
    "Jane Achterberg",
    "Rowan Doe",
    "David Talbot",
    "Sarah Abbot",
    "John Cabot",
    "Marie Chabot",
    "S\u00f8ren Kierkeg\u00e5rd",
    "\u0141ukasz \u017bak",
    "Bj\u00f8rn \u00c6r\u00f8",
    "J\u00fcrgen Gro\u00df",
    "\u00de\u00f3r \u00d0\u00f3rsson",
    "\u0110or\u0111e \u0126abib",
    "Ay\u015fe Y\u0131ld\u0131z",
    "Fran\u00e7ois L\u0153uf",
    "Sammy Davis Jr.",
    "Rowan Achterberg Sr.",
    "Martin St. John",
    "Ian McIvor",
    # Single words of the refused phrases are names too.
    "Rowan Gate",
    "Mickey Achterberg",
    "Abc Achterberg",
    "Rowan Last",
)


@pytest.mark.parametrize(
    "name", [*ONCE_ACCEPTED, *ALWAYS_REFUSED, *DRESSED_UP, *PLACEHOLDERS, *NO_PERSON]
)
def test_a_name_that_is_not_the_owners_signature_is_refused(name: str) -> None:
    problem = agent_signer_problem(name)
    assert problem is not None and "\n" not in problem
    assert "repository owner" in problem


@pytest.mark.parametrize("name", PEOPLE)
def test_a_full_human_name_may_sign(name: str) -> None:
    assert agent_signer_problem(name) is None


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("Rowan", "full name"),
        ("J. R.", "full name"),
        ("A I", "full name"),
        ("Rowan Achterberg 2", "full name"),
        ("rowan_achterberg x", "full name"),
        ("Rowan Achterberg, PhD", "full name"),
        ("Rowan Achterberg.", "full name"),
        ("Rowan\nAchterberg", "full name"),
        ("\u0418\u0432\u0430\u043d \u041f\u0435\u0442\u0440\u043e\u0432", "Latin"),
        ("\u5c71\u7530 \u592a\u90ce", "Latin transliteration"),
        ("\u0905\u0928\u093f\u0932 \u0915\u0941\u092e\u093e\u0930", "Latin"),
        ("Rowan Codex", "names software or a role"),
        ("Rowan Dependabot", "names software or a role"),
        ("Rowan Devin", "also the name of an AI product"),
        ("Rowan Claude", "reviewed pull request"),
        ("Rowan Fixture", "placeholder"),
        ("John Doe", "placeholder"),
        ("Dr. Rowan Achterberg", "drop it"),
        ("Dr Rowan Achterberg", "drop it"),
        ("Prof. Rowan Achterberg", "drop it"),
        ("Rowan Achterberg PhD", "drop it"),
        ("Rowan Jr.", "full name"),
        ("Rowan Sr", "full name"),
        ("Cl\u0251ude Smith", "plain Latin letters"),  # IPA alpha
        ("CIaude Smith", "name of an AI product"),
    ],
)
def test_each_rule_says_what_to_change(name: str, reason: str) -> None:
    problem = agent_signer_problem(name)
    assert problem is not None and reason in problem


@pytest.mark.parametrize("digit", ["0", "7", "\u00b2", "\u0663", "\uff15"])
@pytest.mark.parametrize("place", ["{0} Rowan Achterberg", "Rowan Achter{0}berg"])
def test_any_name_with_a_digit_is_refused(place: str, digit: str) -> None:
    assert agent_signer_problem(place.format(digit)) is not None


@pytest.mark.parametrize(
    "letter",
    [
        "\u0430",
        "\u03b1",
        "\u13aa",
        "\u0561",
        "\u05d0",
        "\u0627",
        "\u4e00",
        "\uac00",
        "\u0251",  # IPA alpha
        "\u0261",  # IPA script g
        "\u0269",  # IPA iota
        "\u01c0",  # click letter that looks like l
        "\u1d00",  # small capital a
    ],
)
def test_any_letter_outside_latin_is_refused(letter: str) -> None:
    problem = agent_signer_problem(f"Row{letter}n Achterberg")
    assert problem is not None and "Latin" in problem


@pytest.mark.parametrize(
    "name", [n for p in PEOPLE for n in p.split() if n not in ("Jr.", "Sr.", "St.")]
)
def test_any_single_word_is_refused(name: str) -> None:
    problem = agent_signer_problem(name)
    assert problem is not None and "full name" in problem


def test_signing_refuses_the_name_before_it_writes_a_block() -> None:
    with pytest.raises(PreRegistrationError, match="repository owner"):
        with_signature({}, "0" * 64, signed_by="Devin", signed_on="2026-12-24")


LOADERS: dict[str, tuple[Callable[..., Any], ...]] = {
    "preregistration": (registration_document, signed_document, load_preregistration),
    "study plan": (
        lambda: study_plan(registration()).to_dict(),
        signed_study_plan,
        lambda path: load_study_plan(path, registration()),
    ),
}


@pytest.mark.parametrize("kind", sorted(LOADERS))
@pytest.mark.parametrize("name", ["Mistral AI", "Devin", "Gemma 3", "dependabot"])
def test_a_hand_edited_signed_file_does_not_load(
    tmp_path: Path, kind: str, name: str
) -> None:
    make, sign, load = LOADERS[kind]
    document = sign(make(), signed_by="Rowan Achterberg", signed_on="2026-12-24")
    path = tmp_path / "signed.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert load(path).is_signed
    document["sign_off"]["signed_by"] = name
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(PreRegistrationError, match="repository owner"):
        load(path)
