"""Positive locator grammar for SPN-0b provenance locators (#17242).

Spec band2-upstreamdrift-20261224-6722, following PR #16874, refs #12737.
Replaces the separator-blocklist regex shape (refused ordinary locators,
97 s on ``"table" + "/" * 2000``) with a linear scanner: each character is
consumed by exactly one token rule, plus a length cap before scanning.

Grammar: ``RegionList [Qualifier] [":" Descriptor] [PageRef] [SentenceRef]``
Regions are comma-separated word tokens before any colon; qualifier is a
parenthetical after the regions; descriptor is free text (commas only in
the page introducer); PageRef is ``p. N`` / ``pp. A-B`` last; SentenceRef
is ``sentence N`` in the qualifier or trailing. Slash anchors (``a/b/c``)
are not locators under this grammar and are refused.

Contracts: input must be a ``str`` (bool/None/non-str refused naming the
type), within ``MAX_LOCATOR_LENGTH``, single-line, no control/format
characters, line/paragraph separators or non-ASCII spaces. Output is a ``LocatorParse`` AST or a
typed ``LocatorError`` reason token. ``parse(render(x)) == x``; a forged
AST disagreeing with the grammar is refused at construction.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

__all__ = [
    "MAX_LOCATOR_LENGTH",
    "LocatorError",
    "LocatorParse",
    "is_valid_locator",
    "parse_locator",
]

MAX_LOCATOR_LENGTH = 1024
_PAGE_INTRODUCERS = ("pp.", "p.")


class LocatorError(ValueError):
    """Typed locator refusal; ``reason`` is the machine-readable token."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _is_number(text: str) -> bool:
    # str.isdigit() alone accepts superscripts, which int() rejects.
    return text.isascii() and text.isdigit()


def _refuse_foreign_number(text: str) -> None:
    if text.isnumeric() and not text.isascii():
        raise LocatorError("malformed sentence ref")


def _validate_word(text: str, what: str) -> str:
    if type(text) is not str:
        raise LocatorError(f"invalid record: {what} must be str")
    normalised = " ".join(text.split())
    if not normalised or not all(c.isalnum() or c in " -" for c in normalised):
        raise LocatorError(f"malformed {what}")
    if not (normalised[0].isalnum() and normalised[-1].isalnum()):
        raise LocatorError(f"malformed {what}")
    return normalised


def _check_int(value: object, what: str) -> int:
    if type(value) is not int:  # reject bool too
        raise LocatorError(f"invalid record: {what} must be int")
    return value


def _sentence_ref_of(qualifier: str) -> int | None:
    head, sep, tail = qualifier.partition(" ")
    if sep and head.lower() == "sentence":
        _refuse_foreign_number(tail)
        if _is_number(tail):
            return int(tail)
    return None


@dataclass(frozen=True)
class LocatorParse:
    """Parsed locator AST; construction enforces the grammar."""

    regions: tuple[str, ...]
    qualifier: str | None = None
    descriptor: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    sentence_ref: int | None = None

    def __post_init__(self) -> None:
        if type(self.regions) is not tuple or not self.regions:
            raise LocatorError("invalid record: regions must be non-empty tuple")
        object.__setattr__(
            self,
            "regions",
            tuple(_validate_word(r, "region") for r in self.regions),
        )
        for field in ("qualifier", "descriptor"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _validate_word(value, field))
        if self.regions[0].lower().startswith("sentence "):
            raise LocatorError("missing region")
        for word in (*self.regions, self.descriptor or ""):
            if (
                _sentence_ref_of(word) is not None
                or _split_trailing_sentence(word)[1] is not None
            ):
                raise LocatorError("invalid record: sentence ref inside words")
        if self.page_start is not None:
            _check_int(self.page_start, "page_start")
            if self.page_start < 1:
                raise LocatorError("invalid record: page_start must be >= 1")
        if self.page_end is not None:
            _check_int(self.page_end, "page_end")
            if self.page_start is None or self.page_end < self.page_start:
                raise LocatorError("invalid record: page_end before page_start")
            if self.page_end == self.page_start:
                object.__setattr__(self, "page_end", None)
        in_qualifier = _sentence_ref_of(self.qualifier or "")
        if in_qualifier is not None and in_qualifier != self.sentence_ref:
            raise LocatorError("invalid record: sentence_ref vs qualifier")
        if self.sentence_ref is not None:
            _check_int(self.sentence_ref, "sentence_ref")
            if self.sentence_ref < 1:
                raise LocatorError("invalid record: sentence_ref must be >= 1")
        if len(self.render()) > MAX_LOCATOR_LENGTH:
            raise LocatorError("length cap")

    def render(self) -> str:
        """Return the normalised locator text for this AST."""
        text = ", ".join(self.regions)
        if self.qualifier is not None:
            text += f" ({self.qualifier})"
        if self.descriptor is not None:
            text += f": {self.descriptor}"
        if self.page_start is not None:
            if self.page_end is None:
                text += f", p. {self.page_start}"
            else:
                text += f", pp. {self.page_start}-{self.page_end}"
        in_qualifier = (
            self.qualifier is not None and _sentence_ref_of(self.qualifier) is not None
        )
        if self.sentence_ref is not None and not in_qualifier:
            text += f" sentence {self.sentence_ref}"
        return text


def _split_trailing_sentence(text: str) -> tuple[str, int | None]:
    head, sep, tail = text.rpartition(" sentence ")
    if sep and head.strip():
        _refuse_foreign_number(tail)
        if _is_number(tail):
            return head.rstrip(), int(tail)
    return text, None


def _parse_page_segment(segment: str) -> tuple[int, int | None, int | None]:
    body, sentence_ref = _split_trailing_sentence(segment.strip())
    for introducer in _PAGE_INTRODUCERS:
        if body.startswith(introducer):
            body = body[len(introducer) :].strip()
            break
    else:
        raise LocatorError("malformed page ref")
    parts = body.split("-")
    if not body or len(parts) > 2 or any(not _is_number(part) for part in parts):
        raise LocatorError("malformed page ref")
    start = int(parts[0])
    end = int(parts[1]) if len(parts) == 2 else None
    if start < 1 or (end is not None and end < start):
        raise LocatorError("malformed page ref")
    return start, end, sentence_ref


def _is_page_segment(segment: str) -> bool:
    return segment.strip().startswith(_PAGE_INTRODUCERS)


def _merge_sentence(current: int | None, found: int | None) -> int | None:
    if current is not None and found is not None:
        raise LocatorError("malformed locator")
    return current if found is None else found


def parse_locator(value: object) -> LocatorParse:
    """Parse ``value`` per the grammar; raise ``LocatorError`` on refusal."""
    if type(value) is bool or not isinstance(value, str):
        raise LocatorError(f"wrong type: {type(value).__name__}")
    if len(value) > MAX_LOCATOR_LENGTH:
        raise LocatorError("length cap")
    for ch in value:
        category = unicodedata.category(ch)
        if category in ("Cc", "Cf", "Zl", "Zp") or (category == "Zs" and ch != " "):
            raise LocatorError("control character")
    text = " ".join(value.split())
    if not text:
        raise LocatorError("empty")
    if text.lower().startswith(("p.", "pp.", "sentence ")):
        raise LocatorError("missing region")
    if text.count(":") > 1 or text.count("(") != text.count(")") or text.count("(") > 1:
        raise LocatorError("malformed locator")

    qualifier: str | None = None
    sentence_ref: int | None = None
    region_text, rest = text, ""
    if "(" in text:
        open_at, close_at = text.index("("), text.index(")")
        if close_at < open_at:
            raise LocatorError("malformed locator")
        region_text = text[:open_at].rstrip()
        qualifier = _validate_word(text[open_at + 1 : close_at], "qualifier")
        sentence_ref = _sentence_ref_of(qualifier)
        rest = text[close_at + 1 :]
    elif ":" in text:
        region_text, _, after_colon = text.partition(":")
        rest = ":" + after_colon
    else:
        head, comma, last = text.rpartition(",")
        if comma and _is_page_segment(last):
            region_text, rest = head, comma + last
        else:
            region_text, sentence_ref = _split_trailing_sentence(text)
    if not region_text.strip():
        raise LocatorError("missing region")
    regions = tuple(_validate_word(part, "region") for part in region_text.split(","))

    descriptor: str | None = None
    page_start = page_end = None
    tail = rest.strip()
    if tail.startswith(":"):
        raw = tail[1:]
        if "," in raw:
            head, _, last = raw.rpartition(",")
            if not _is_page_segment(last):
                raise LocatorError(
                    "malformed page ref"
                    if any(_is_page_segment(s) for s in raw.split(","))
                    else "malformed locator"
                )
            page_start, page_end, found = _parse_page_segment(last)
            sentence_ref = _merge_sentence(sentence_ref, found)
            raw = head
        # SentenceRef follows PageRef, so none may precede a page segment.
        if page_start is None:
            raw, trailing = _split_trailing_sentence(raw.strip())
            sentence_ref = _merge_sentence(sentence_ref, trailing)
        descriptor = _validate_word(raw, "descriptor")
    elif tail.startswith(","):
        page_start, page_end, found = _parse_page_segment(tail[1:])
        sentence_ref = _merge_sentence(sentence_ref, found)
    elif tail:
        keyword, _, number = tail.partition(" ")
        if keyword != "sentence" or not _is_number(number):
            raise LocatorError("malformed locator")
        sentence_ref = _merge_sentence(sentence_ref, int(number))
    return LocatorParse(
        regions=regions,
        qualifier=qualifier,
        descriptor=descriptor,
        page_start=page_start,
        page_end=page_end,
        sentence_ref=sentence_ref,
    )


def is_valid_locator(value: object) -> bool:
    """True when ``value`` parses; never raises."""
    try:
        parse_locator(value)
    except LocatorError:
        return False
    return True
