"""The package-root *string* references that issue #16383 must rewrite.

#16383 renames the import root ``src`` to ``upstream_drift`` after the v3.0-rc
freeze, so nothing here renames anything -- this is the prep asset that makes the
eventual pass verifiable.

A text pass over ``from src`` / ``import src`` is not sufficient: module identity
is also resolved from *strings* at run time. Leaving them pointing at the retired
root fails lazily (an engine loader, a GUI import path, a test that silently
patches a module object nobody calls) -- the second-identity class
``test_no_permanent_src_module_shadow.py`` guards at run time. Static import
statements and comments stay with that text pass; only string forms are
classified here, into the auto-rewritable ``DYNAMIC_IMPORT_STR``,
``SYS_MODULES_STR`` and ``PATCH_TARGET_STR``, plus ``DOTTED_OTHER_STR`` for
everything else (alias tables, ``__module__`` writes, prose), which needs
per-site judgement and is therefore never rewritten automatically. Nothing here
imports ``src``, so the tool keeps working mid-rename over a half-migrated tree.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

CURRENT_ROOT = "src"
TARGET_ROOT = "upstream_drift"

DYNAMIC_IMPORT_STR = "dynamic_import_str"
SYS_MODULES_STR = "sys_modules_str"
PATCH_TARGET_STR = "patch_target_str"
DOTTED_OTHER_STR = "dotted_other_str"

AUTO_REWRITABLE_FORMS = frozenset(
    {DYNAMIC_IMPORT_STR, SYS_MODULES_STR, PATCH_TARGET_STR}
)

_IMPORT_FUNCS = frozenset({"import_module", "__import__", "find_spec", "find_loader"})
_MODULES_FUNCS = frozenset({"get", "pop", "setdefault"})
_PATCH_FUNCS = frozenset({"patch", "setattr", "delattr"})

# Literal prefix then quote run; longest quotes first so ``"""`` is not read as ``"``.
_QUOTE_OPEN = re.compile("[RrBbUuFf]{0,2}(?P<quote>\"\"\"|'''|'|\")")


@dataclass(frozen=True)
class RootRef:
    """One package-root string reference found in a source file."""

    path: str
    lineno: int
    form: str
    value: str


@dataclass(frozen=True)
class _Site:
    node: ast.Constant | ast.JoinedStr
    form: str
    value: str


def _rooted(value: str) -> bool:
    """Report whether *value* names the root package (``src`` or ``src.a.b``)."""
    return value == CURRENT_ROOT or value.startswith(f"{CURRENT_ROOT}.")


def _callee_name(func: ast.expr) -> str:
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def _is_sys_modules(node: ast.expr | None) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "modules"
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    )


def _classify(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> str:
    """Return the form for a root-prefixed string node, from its AST position."""
    parent = parents.get(node)
    if isinstance(parent, ast.Subscript) and _is_sys_modules(parent.value):
        return SYS_MODULES_STR
    if isinstance(parent, ast.Call) and parent.args and parent.args[0] is node:
        callee = _callee_name(parent.func)
        receiver = parent.func.value if isinstance(parent.func, ast.Attribute) else None
        if _is_sys_modules(receiver) and callee in _MODULES_FUNCS:
            return SYS_MODULES_STR
        if callee in _IMPORT_FUNCS:
            return DYNAMIC_IMPORT_STR
        if callee in _PATCH_FUNCS:
            return PATCH_TARGET_STR
    return DOTTED_OTHER_STR


def _literal_text(node: ast.AST) -> str | None:
    """Return the leading literal text of a string node, for prefix matching."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        head = node.values[0] if node.values else None
        if isinstance(head, ast.Constant) and isinstance(head.value, str):
            return head.value
    return None


def _sites(tree: ast.AST) -> tuple[_Site, ...]:
    parents: dict[ast.AST, ast.AST] = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    sites: list[_Site] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant | ast.JoinedStr):
            continue
        if isinstance(node, ast.Constant) and isinstance(
            parents.get(node), ast.JoinedStr
        ):
            continue  # the enclosing f-string already carries this literal
        text = _literal_text(node)
        if text is not None and _rooted(text):
            sites.append(_Site(node, _classify(node, parents), text))
    return tuple(sites)


def scan_python_source(path: str, source: str) -> tuple[RootRef, ...]:
    """Return every root string reference in *source*, in file order.

    Raises:
        SyntaxError: from :func:`ast.parse`. Callers must catch it rather than
            skip silently -- a skipped file understates the rename.
    """
    return tuple(
        RootRef(path, site.node.lineno, site.form, site.value)
        for site in _sites(ast.parse(source))
    )


def _swap_root(segment: str) -> str | None:
    """Rewrite the root prefix of a string literal *segment*, or refuse.

    Refusal (``None``) is fail-safe: the literal stays as it was, so a form this
    tool does not understand surfaces in the readiness gate instead of as
    corrupted source.
    """
    match = _QUOTE_OPEN.match(segment)
    if match is None:
        return None
    quote = match.group("quote")
    body = segment[match.end() :]
    if len(body) < len(quote) or not body.endswith(quote):
        return None
    body = body[: -len(quote)]
    if body == CURRENT_ROOT:
        replaced = TARGET_ROOT
    elif body.startswith(f"{CURRENT_ROOT}."):
        replaced = f"{TARGET_ROOT}.{body[len(CURRENT_ROOT) + 1 :]}"
    else:
        return None
    return segment[: match.start("quote")] + quote + replaced + quote


def rewrite_and_report(path: str, source: str) -> tuple[str, tuple[RootRef, ...]]:
    """Return ``(rewritten_source, residual)`` for *source*, from a single parse.

    ``residual`` lists auto-form sites whose literal ``_swap_root`` refused to
    rewrite -- the tree gate's proof that no runtime-resolved site slipped
    through the classifier unhandled. Manual forms stay untouched.
    """
    encoded = source.encode("utf-8")
    # ast columns are UTF-8 byte offsets from the start of the line, so every
    # slice is taken on bytes and re-decoded, never on characters.
    starts = [0, *[i + 1 for i, byte in enumerate(encoded) if byte == 0x0A]]
    edits: list[tuple[int, int, str]] = []
    residual: list[RootRef] = []
    for site in _sites(ast.parse(source)):
        if site.form not in AUTO_REWRITABLE_FORMS:
            continue
        node = site.node
        unmatched = RootRef(path, node.lineno, site.form, site.value)
        if node.end_lineno is None or node.end_col_offset is None:
            residual.append(unmatched)
            continue
        begin = starts[node.lineno - 1] + node.col_offset
        end = starts[node.end_lineno - 1] + node.end_col_offset
        replaced = _swap_root(encoded[begin:end].decode("utf-8"))
        if replaced is None:
            residual.append(unmatched)
            continue
        edits.append((begin, end, replaced))
    for begin, end, replaced in sorted(edits, key=lambda edit: edit[0], reverse=True):
        encoded = encoded[:begin] + replaced.encode("utf-8") + encoded[end:]
    return encoded.decode("utf-8"), tuple(residual)
