"""Plain-language texts of the swing report, kept in ``explanations.json`` (#18234)."""

from __future__ import annotations

from importlib.resources import files
import json
from typing import Any


def load_explanations() -> dict[str, Any]:
    """``sections`` with a title and intro, and ``items`` with title and texts.

    An item is a showcase video or an entry of the package catalogue. ``shows`` says
    what it is, ``read`` how to read it and ``caution`` what to keep in mind.
    """
    text = files(__package__).joinpath("explanations.json").read_text("utf-8")
    loaded: dict[str, Any] = json.loads(text)
    return loaded
