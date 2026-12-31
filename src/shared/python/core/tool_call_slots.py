"""Shared slot resolution for streamed tool-call delta fragments (#17529).

Providers differ: OpenAI-style fragments carry an ``index`` per call, while
others omit it (or send ``None``/invalid values). Both consumers — the panel
stream worker and the API chat service — must fold index-less fragments of
one call into a single slot and open a new slot only when a fragment carries
a new id or name. Reading ``entry.get("index")`` with no default is the
contract: a missing key is *not* slot 0, and a missing key on a later
fragment is *not* a fresh slot.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def resolve_tool_call_slot(
    entry: Mapping[str, Any],
    slots: Mapping[int, Mapping[str, Any]],
    *,
    call_id: Any,
    name: Any,
) -> int:
    """Return the accumulator slot index for one tool-call delta entry.

    A valid explicit ``index`` (non-bool ``int``, ``>= 0``) wins. Otherwise
    the fragment joins the most recent slot, unless it carries a new
    non-empty id or name that differs from that slot's, which opens the
    next slot.
    """
    raw_index = entry.get("index")
    if (
        isinstance(raw_index, int)
        and not isinstance(raw_index, bool)
        and raw_index >= 0
    ):
        return raw_index
    if not slots:
        return 0
    keys: list[int] = list(slots)
    last_index = keys[-1]
    last = slots[last_index]
    new_identity = (
        isinstance(call_id, str)
        and bool(call_id)
        and bool(last.get("id"))
        and call_id != last.get("id")
    ) or (
        isinstance(name, str)
        and bool(name)
        and bool(last.get("name"))
        and name != last.get("name")
    )
    return max(keys) + 1 if new_identity else last_index
