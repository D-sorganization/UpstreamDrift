"""What a name in a sign-off block must look like (#17175).

:func:`agent_signer_problem` accepts a name only when all of this holds:

1. it is a full name and no title: at least two words of letters besides "Jr",
   "Sr" and "St", with a hyphen or apostrophe inside a word and a full stop
   only after an initial or one of those three;
2. every letter is a plain Latin one: a to z, accented or not, or one of
   :data:`UNDECOMPOSED_LETTERS`. A name in another script is signed in its
   Latin transliteration (a rule of the signature);
3. no word names software, a role, or an AI vendor, product or model, also
   when read without accents or with a capital I inside a word as an l;
4. no word is a placeholder, and the name is not "John Doe" or "Jane Doe";
5. it is not, as a whole, one of :data:`NOT_A_PERSON`: names of jobs, places and
   things that pass rules 1 to 4, whose single words people also have.

This stops a program that signs under its own or a careless name. It cannot
tell a person from a program that types a person's name, it does not catch a
product missing from the lists, and it does not catch every plain letter or
misspelling that passes for another. A job or a made-up name that is not in
the lists passes. The control that matters is that the owner
reviews the signed file in a pull request. The lists change only that way; there
is no override, because a program could pass one too.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from typing import Final

__all__ = [
    "AGENT_IDENTITIES",
    "NOT_A_PERSON",
    "PRODUCT_NAMES_PEOPLE_ALSO_HAVE",
    "UNDECOMPOSED_LETTERS",
    "agent_signer_problem",
]


def _listed(words: str) -> frozenset[str]:
    """Return the words of a space-separated list."""
    return frozenset(words.split())


def _phrases(text: str) -> frozenset[str]:
    """Return the phrases of a comma-separated list."""
    return frozenset(" ".join(phrase.split()) for phrase in text.split(","))


#: The cost of rule 3, kept in one place: AI products and model families whose
#: names people also have, as a given name or a family name.
PRODUCT_NAMES_PEOPLE_ALSO_HAVE: Final[frozenset[str]] = _listed(
    """
    alexa bard bing claude cline cody devin ernie falcon gemma hermes jules junie
    kimi manus meta mistral nova palm phi siri
    """
)
#: Agents of the fleet roster (``shared_scripts/agent_identity.py`` in
#: Repository_Management, not importable here), and vendor, product, model
#: family and bot names. Each is refused wherever it stands as a whole word; a
#: hyphen joins the words of one name.
AGENT_IDENTITIES: Final[frozenset[str]] = PRODUCT_NAMES_PEOPLE_ALSO_HAVE | _listed(
    """
    agent ai21 aibot aider alibaba amazon amazon-q anthropic antigravity assistant
    autobot autopilot baichuan baidu bean-counter bytedance cartographer chatbot
    chatglm chatgpt cibot clawde codebot codeium codewhisperer codex codingbot cohere
    command-r conductor copilot cursor databricks dbrx deepmind deepseek dependabot doubao
    exaone fable gaai gemini github-actions githubbot glm google gpt granite grok
    haiku huggingface hunyuan ibm imgbot internlm issue-remediator jamba klaude llama
    llm local maxwell-daemon mergebot microsoft minimax mistralai mixtral moonshot
    mybot mythos nemotron night-watch nvidia olmo openai openbot openhands opus
    orchestrator perplexity pr-remediator qwen reka renovate renovatebot replit
    reviewbot rovo sanitation snykbot sonnet stable-lm stablelm stalebot swe-agent
    tabnine tencent test-hygiene tooling-scout vicuna windsurf xai zhipu
    """
)
#: Words for software and roles. "bot" counts only as a whole word or a
#: hyphenated part, so that surnames such as Talbot may sign.
_SOFTWARE_WORDS: Final = _listed(
    """
    ai app approver automated automation bot chat daemon fleet llm model pipeline
    reviewer robot runner script service software system workflow
    """
)
_PLACEHOLDERS: Final = _listed(
    """
    admin anonymous dummy example fixture name nobody none null owner placeholder
    sample signer somebody tbd test todo unknown user
    """
)
#: Whole names that are no person's, by their words without accents.
NOT_A_PERSON: Final[frozenset[str]] = _phrases(
    """
    aa bb, abc def, branch protection, build server, change control, code owner,
    code owners, continuous delivery, continuous deployment, continuous integration,
    first last, firstname lastname, foo bar, git hub, git hub actions, git lab,
    lab computer, lab manager, lab operator, large language, last first,
    lastname firstname, lorem ipsum, machine learner, machine learning, merge queue,
    mickey mouse, no one, not applicable, not available, not signed, pull request,
    quality gate, release manager, repository management, root account, signed off,
    staff hub, study operator, synthetic person, the computer, the lab, the operator,
    the team, to be decided, to be determined, to be signed, virtual helper
    """
)
_STOCK_GIVEN_NAMES: Final = frozenset({"john", "jane"})
_STOCK_FAMILY_NAME: Final = "doe"
#: Latin letters that are not an ASCII letter with accents, each with the ASCII
#: spelling it is compared as.
UNDECOMPOSED_LETTERS: Final[dict[str, str]] = {
    "\u00e6": "ae",  # ae
    "\u00c6": "Ae",
    "\u0153": "oe",  # oe
    "\u0152": "Oe",
    "\u00f8": "o",  # o with stroke
    "\u00d8": "O",
    "\u00df": "ss",  # sharp s
    "\u1e9e": "ss",
    "\u0142": "l",  # l with stroke
    "\u0141": "L",
    "\u0111": "d",  # d with stroke
    "\u0110": "D",
    "\u00f0": "d",  # eth
    "\u00d0": "D",
    "\u00fe": "th",  # thorn
    "\u00de": "Th",
    "\u0127": "h",  # h with stroke
    "\u0126": "H",
    "\u014b": "n",  # eng
    "\u014a": "N",
    "\u0167": "t",  # t with stroke
    "\u0166": "T",
    "\u0131": "i",  # dotless i
}
_TO_ASCII: Final = str.maketrans(UNDECOMPOSED_LETTERS)
#: Suffixes and "Saint", which may carry a full stop and are not names.
_SUFFIXES: Final = frozenset({"jr", "sr", "st"})
_TITLES: Final = _listed("dr mr mrs ms mx phd prof professor rev")
#: Also refused when run together with an identity ("claudeaibot").
_JOINERS: Final = ("ai", "bot", "chat", "code")
_PREFIXES: Final = ("my", "the")
_PARTS: Final = tuple(sorted(a for a in AGENT_IDENTITIES if "-" not in a)) + _JOINERS
#: Spaced-out letters shorter than this are read as initials, such as "A. I.".
_SHORTEST_SPELLED_WORD: Final = 3
#: Curly and modifier apostrophes, and the Unicode hyphen.
_PUNCTUATION: Final = str.maketrans("\u2019\u02bc\u02bb\u2010", "'''-")
#: The shape of one word, with each letter written as ``a``.
_WORD: Final = re.compile(r"a+(?:['-]a+)*")
_INITIALS: Final = re.compile(r"a\.(?:-?a\.)*")
_ONLY_OWNER: Final = "only the repository owner signs"


def _visible(name: str) -> str:
    """Normalise ``name`` and drop characters that do not show."""
    return "".join(
        character
        for character in unicodedata.normalize("NFKC", name)
        if unicodedata.category(character) != "Cf"
    ).translate(_PUNCTUATION)


def _shape(word: str) -> str:
    """Write each letter of ``word`` as ``a``; a mark belongs to its letter."""
    shape = ""
    for character in word:
        kind = unicodedata.category(character)[0]
        if kind == "L":
            shape += "a"
        elif kind == "M" and shape.endswith("a"):
            continue
        else:
            shape += character if character in "'-." else "?"
    return shape


def _bare(token: str) -> str:
    """Fold a token such as "Jr." to "jr"."""
    return token.casefold().rstrip(".,")


def _is_full_name(tokens: list[str]) -> bool:
    names: list[str] = []
    for token in tokens:
        if _bare(token) not in _SUFFIXES:
            names.append(_shape(token))
        elif not _WORD.fullmatch(_shape(token.removesuffix("."))):
            return False
    if not all(_WORD.fullmatch(s) or _INITIALS.fullmatch(s) for s in names):
        return False
    # Initials alone, or single letters alone, are not a full name.
    return len(names) > 1 and any(
        _WORD.fullmatch(s) and s.count("a") > 1 for s in names
    )


def _without_accents(text: str) -> str:
    return "".join(
        character
        for character in unicodedata.normalize("NFKD", text)
        if unicodedata.category(character)[0] != "M"
    )


def _is_plain_latin(name: str) -> bool:
    return all(
        character in UNDECOMPOSED_LETTERS or _without_accents(character).isascii()
        for character in name
        if character.isalpha()
    )


def _fold_capital_i(word: str) -> str:
    """Fold case, reading a capital I after the first letter as the l it mimics."""
    return (word[:1] + word[1:].replace("I", "l")).casefold()


def _words_of(
    tokens: list[str], read: Callable[[str], str] = str.casefold
) -> list[str]:
    """Split into words as ``read`` folds them, adding what punctuation hides.

    A hyphenated or apostrophised token is also read without its punctuation,
    and a run of single letters as the word it spells.
    """
    plain = [_without_accents(token).translate(_TO_ASCII) for token in tokens]
    words: list[str] = []
    for token in plain:
        parts = re.findall(r"[^\W\d_]+", token)
        words += parts
        if len(parts) > 1:
            words.append("".join(parts))
    spelled = ""
    for part in [*(w for t in plain for w in re.findall(r"\w+", t)), ""]:
        if len(part) == 1:
            spelled += part
            continue
        if len(spelled) >= _SHORTEST_SPELLED_WORD:
            words.append(spelled)
        spelled = ""
    return [read(word) for word in words]


def _is_run_together(word: str) -> bool:
    """Whether ``word`` is identities run together, such as "claudeopus"."""
    # For each end position: can the prefix be split, and with an identity?
    reached: dict[int, bool] = {0: False}
    for start in range(len(word)):
        if start not in reached:
            continue
        for part in _PARTS:
            if word.startswith(part, start):
                end = start + len(part)
                named = reached[start] or part in AGENT_IDENTITIES
                reached[end] = reached.get(end, False) or named
    return reached.get(len(word), False)


def _hides_an_identity(word: str) -> bool:
    """Whether ``word`` is an identity, a plural of one, or "my" or "the" one."""
    stems = [word, *(word.removeprefix(p) for p in _PREFIXES)]
    stems += [stem.removesuffix("s") for stem in stems]
    return any(stem in AGENT_IDENTITIES or _is_run_together(stem) for stem in stems)


def _software_problem(name: str, words: list[str]) -> str | None:
    """Return the refusal of rule 3, or ``None``."""
    phrase = f"-{'-'.join(words)}-"
    found = [a for a in AGENT_IDENTITIES if "-" in a and f"-{a}-" in phrase]
    found += [w for w in words if w in _SOFTWARE_WORDS]
    found += [w for w in words if _hides_an_identity(w)]
    if "".join(words) in AGENT_IDENTITIES:
        found.append("".join(words))
    if not found:
        return None
    shared = [
        w for w in words if {w, w.removesuffix("s")} & PRODUCT_NAMES_PEOPLE_ALSO_HAVE
    ]
    if shared and set(found) <= set(shared):
        return (
            f"signed_by {name!r}: {shared[0]!r} is also the name of an AI product; "
            f"{_ONLY_OWNER}. If it is your name, write an initial in its place; the "
            "list is in signer_names.py and changes by reviewed pull request"
        )
    return (
        f"signed_by {name!r}: {found[0]!r} names software or a role; {_ONLY_OWNER}, "
        "under their own name; the list is in signer_names.py and changes by "
        "reviewed pull request"
    )


def _is_placeholder(words: list[str]) -> bool:
    family = next((w for w in reversed(words) if w not in _SUFFIXES), "")
    stock = family == _STOCK_FAMILY_NAME and bool(
        _STOCK_GIVEN_NAMES.intersection(words)
    )
    whole = " ".join(words) in NOT_A_PERSON
    return stock or whole or bool(_PLACEHOLDERS.intersection(words))


def _form_problem(signed_by: str, name: str, tokens: list[str]) -> str | None:
    """Return the refusal of rule 1 or 2, or ``None``."""
    title = next((token for token in tokens if _bare(token) in _TITLES), None)
    if title is not None:
        return (
            f"signed_by {signed_by!r} holds the title {title!r}; a signature is a "
            f"full name, so drop it; {_ONLY_OWNER}"
        )
    if not _is_full_name(tokens):
        return (
            f"signed_by {signed_by!r} is not a full name; {_ONLY_OWNER}, with at "
            "least two words of letters (hyphen or apostrophe inside a word; full "
            "stop only after an initial, Jr, Sr or St; no digits or other symbols)"
        )
    if not _is_plain_latin(name):
        return (
            f"signed_by {signed_by!r} has letters that are not plain Latin; "
            f"{_ONLY_OWNER}, so write the name in plain Latin letters (for another "
            "script, its Latin transliteration)"
        )
    return None


def agent_signer_problem(signed_by: str) -> str | None:
    """Return why ``signed_by`` is not a person's signature, or ``None``.

    The rules, and what they cannot do, are in the module docstring. The
    refusal is one line that says what to change.
    """
    name = _visible(signed_by)
    tokens = [token for token in name.split(" ") if token]
    problem = _form_problem(signed_by, name, tokens)
    if problem is not None:
        return problem
    words = _words_of(tokens)
    problem = _software_problem(signed_by, words) or _software_problem(
        signed_by, _words_of(tokens, _fold_capital_i)
    )
    if problem is None and _is_placeholder(words):
        return (
            f"signed_by {signed_by!r} is a placeholder or no person; {_ONLY_OWNER}, so "
            "write your own full name"
        )
    return problem
