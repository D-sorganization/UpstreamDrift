#!/usr/bin/env python3
"""Evaluate a GitHub Actions ``runs-on`` expression to a concrete runner label.

The repo routes CI jobs either to an approved local label or through a
``vars.CI_RUNNER_MODE`` expression. Asserting on the expression text proves
nothing about which runner a job actually gets, so tests resolve the
expression instead. This module is a small recursive-descent evaluator for
the Actions expression subset the routing labels use: ``!``, ``&&``, ``||``,
``==``, ``!=``, string literals and the ``github.event.repository.private`` /
``vars.CI_RUNNER_MODE`` contexts. Anything else raises, so a test can never
pass on an expression whose outcome it did not actually compute.

GitHub operator semantics reproduced here:

* ``&&`` returns its right operand when the left is truthy, else the left;
  ``||`` returns its left operand when truthy, else the right (so
  ``cond && 'ubuntu-latest' || 'd-sorg-fleet-docker'`` yields a label).
* Falsy values are ``false``, ``0``, ``''`` and ``null``.

Usage: ``resolve_runner("d-sorg-fleet-docker")`` and
``resolve_runner(EXPR, private=True, ci_runner_mode="hosted")``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

__all__ = ["ExpressionError", "resolve_runner", "runs_on_labels"]

_FALSY = frozenset({False, "", None})  # 0 collides with False and is falsy too

_TOKEN_SPEC = re.compile(
    r"""\s*(?:
        (?P<op>&&|\|\||==|!=)
      | (?P<bang>!)
      | (?P<paren>[()])
      | (?P<string>'(?:[^']|'')*')
      | (?P<number>-?\d+(?:\.\d+)?)
      | (?P<ident>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)
    )""",
    re.VERBOSE,
)


class ExpressionError(ValueError):
    """Raised when an expression is outside the supported subset."""


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    length = len(expression)
    while position < length:
        match = _TOKEN_SPEC.match(expression, position)
        if match is None:
            if expression[position:].strip() == "":
                break
            raise ExpressionError(
                f"unsupported syntax at {expression[position:][:24]!r}"
            )
        position = match.end()
        if match.group("op"):
            tokens.append(_Token("op", match.group("op")))
        elif match.group("bang"):
            tokens.append(_Token("op", "!"))
        elif match.group("paren"):
            tokens.append(_Token("paren", match.group("paren")))
        elif match.group("string"):
            tokens.append(_Token("string", match.group("string")))
        elif match.group("number"):
            tokens.append(_Token("number", match.group("number")))
        else:
            tokens.append(_Token("ident", match.group("ident")))
    return tokens


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return value not in _FALSY


def _to_number(value: Any) -> float:
    """Cast one operand the way GitHub loose equality casts it to a number."""
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        if value == "":
            return 0.0
        if value.strip().casefold() in {"inf", "infinity", "nan", "+inf", "-inf"}:
            return float("nan")
        try:
            return float(value)
        except ValueError:
            return float("nan")
    return float("nan")


def _same_type(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return True
    return type(left) is type(right)


def _equal(left: Any, right: Any, *, negate: bool) -> bool:
    if isinstance(left, str) and isinstance(right, str):
        # GitHub ignores case when comparing strings.
        result = left.casefold() == right.casefold()
    elif _same_type(left, right):
        result = left == right
    else:
        # GitHub performs loose equality: mismatched types are coerced to
        # numbers (null -> 0, true -> 1, false -> 0, string -> parsed JSON
        # number or NaN, empty string -> 0). NaN never equals anything.
        result = _to_number(left) == _to_number(right)
    return result != negate


class _Parser:
    def __init__(self, tokens: list[_Token], contexts: dict[str, Any]) -> None:
        self._tokens = tokens
        self._index = 0
        self._contexts = contexts

    def parse(self) -> Any:
        """Return the value of the whole token stream.

        Preconditions: the tokens were produced by ``_tokenize``.
        Postcondition: every token is consumed; trailing tokens raise
        ``ExpressionError`` rather than being ignored.
        """
        value = self._or()
        if self._index != len(self._tokens):
            raise ExpressionError("trailing tokens after complete expression")
        return value

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _or(self) -> Any:
        value = self._and()
        while (token := self._peek()) and token.kind == "op" and token.text == "||":
            self._index += 1
            right = self._and()
            value = right if not _truthy(value) else value
        return value

    def _and(self) -> Any:
        value = self._equality()
        while (token := self._peek()) and token.kind == "op" and token.text == "&&":
            self._index += 1
            right = self._equality()
            value = right if _truthy(value) else value
        return value

    def _equality(self) -> Any:
        value = self._unary()
        while (
            (token := self._peek())
            and token.kind == "op"
            and token.text in {"==", "!="}
        ):
            self._index += 1
            right = self._unary()
            value = _equal(value, right, negate=token.text == "!=")
        return value

    def _unary(self) -> Any:
        token = self._peek()
        if token and token.kind == "op" and token.text == "!":
            self._index += 1
            return not _truthy(self._unary())
        return self._primary()

    def _primary(self) -> Any:
        token = self._peek()
        if token is None:
            raise ExpressionError("unexpected end of expression")
        if token.kind == "paren" and token.text == "(":
            self._index += 1
            value = self._or()
            closing = self._peek()
            if closing is None or closing.kind != "paren" or closing.text != ")":
                raise ExpressionError("unclosed parenthesis")
            self._index += 1
            return value
        self._index += 1
        if token.kind == "string":
            return token.text[1:-1].replace("''", "'")
        if token.kind == "number":
            number = float(token.text)
            return int(number) if number.is_integer() else number
        if token.kind == "ident":
            lowered = token.text.lower()
            if lowered in {"true", "false"}:
                return lowered == "true"
            if lowered == "null":
                return None
            if token.text in self._contexts:
                return self._contexts[token.text]
            raise ExpressionError(f"unsupported context reference {token.text!r}")
        raise ExpressionError(f"unsupported token {token.text!r}")


def resolve_runner(
    runs_on: Any,
    *,
    private: bool = False,
    ci_runner_mode: str | None = None,
) -> str:
    """Return the concrete runner label a ``runs-on`` value resolves to.

    Preconditions: ``runs_on`` is a scalar or list of ``runs-on`` entries;
    when it is an expression, every reference inside it is one of the two
    documented contexts. Postcondition: a single non-empty label string.
    Raises: ``ExpressionError`` for anything outside the supported subset,
    including list-valued ``runs-on`` (which needs the job context to rank).
    Raises: ``TypeError`` when a context argument has the wrong type; bool,
    numbers (including NaN/inf) and strings are never silently coerced into
    one another at this boundary.
    """
    if not isinstance(private, bool):
        raise TypeError(f"private must be a bool, got {type(private).__name__}")
    if ci_runner_mode is not None and not isinstance(ci_runner_mode, str):
        raise TypeError(
            "ci_runner_mode must be a string or None, "
            f"got {type(ci_runner_mode).__name__}"
        )
    if isinstance(runs_on, list):
        raise ExpressionError("list-valued runs-on cannot be reduced to one label")
    if not isinstance(runs_on, str) or not runs_on.strip():
        raise ExpressionError(f"runs-on must be a non-empty string, got {runs_on!r}")
    text = runs_on.strip()
    if not text.startswith("${{"):
        return text
    expression = text[3:-2].strip() if text.endswith("}}") else text[3:].strip()
    if not text.endswith("}}"):
        raise ExpressionError("expression is missing its closing delimiter")
    contexts = {
        "github.event.repository.private": bool(private),
        "vars.CI_RUNNER_MODE": ci_runner_mode if ci_runner_mode is not None else "",
    }
    value = _Parser(_tokenize(expression), contexts).parse()
    if not isinstance(value, str) or not value.strip():
        raise ExpressionError(f"expression resolved to {value!r}, not a runner label")
    return value.strip()


def runs_on_labels(job: dict[str, Any]) -> list[Any]:
    """Return the ``runs-on`` entries of one parsed job."""
    runs_on = job.get("runs-on")
    if runs_on is None:
        return []
    return list(runs_on) if isinstance(runs_on, list) else [runs_on]
