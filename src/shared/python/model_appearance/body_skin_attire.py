"""Attire of the skinned CC0 golfer: plain garment colours (#17211).

A MuJoCo skin has no texture coordinates, so the garment skins wear plain
colours, never the library's noise-textured garment materials. The colour of
a garment layer is the attire's (``attire_settings.json``), the appearance
document's when the attire leaves it ``null`` or the spec asks for no attire
(``subject.body_attire: "none"``), and always the document's when the
document sets that garment's colour itself. Appearance only: no mass, no
inertia, no contact. Headless.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.shared.python.model_appearance.body_skin_fit import ASSET_DIR

NO_ATTIRE = "none"  # ``subject.body_attire`` keeping the document's colours
LAYERS = ("shirt", "trousers")  # the garment layers an attire colours
RGBA = tuple[float, float, float, float]


def _rgba(value: Any, label: str) -> RGBA | None:
    """``value`` as an opaque RGBA in [0, 1], ``None`` kept; raises ``ValueError``."""
    if value is None:
        return None
    if not isinstance(value, Sequence) or len(value) != 4:
        raise ValueError(f"{label} must be 4 values or null, got {value!r}")
    rgba = tuple(float(v) for v in value)
    if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in rgba):
        raise ValueError(f"{label} values must be finite and in [0, 1]: {rgba}")
    if rgba[3] != 1.0:
        raise ValueError(f"{label} must be opaque (alpha 1), got {rgba[3]}")
    return (rgba[0], rgba[1], rgba[2], rgba[3])


@dataclass(frozen=True)
class Attire:
    """Plain colour per garment layer; ``None`` keeps the document's."""

    shirt_rgba: RGBA | None
    trousers_rgba: RGBA | None

    def rgba(self, layer: str) -> RGBA | None:
        """The attire's colour of ``layer`` (one of ``LAYERS``)."""
        return self.shirt_rgba if layer == "shirt" else self.trousers_rgba


@dataclass(frozen=True)
class AttireSettings:
    """The named attires and the one worn when the spec names none."""

    default: str
    attires: Mapping[str, Attire]

    def __post_init__(self) -> None:
        if NO_ATTIRE in self.attires:
            raise ValueError(f"{NO_ATTIRE!r} is reserved and cannot name an attire")
        self.attire(self.default)

    def attire(self, name: str) -> Attire:
        """Attire ``name``; raises ``ValueError`` when there is none."""
        if name not in self.attires:
            raise ValueError(f"unknown attire {name!r}; known: {sorted(self.attires)}")
        return self.attires[name]


def load_attire_settings(path: Path | None = None) -> AttireSettings:
    """Read ``attire_settings.json``; raises ``ValueError`` for invalid values."""
    raw = json.loads((path or ASSET_DIR / "attire_settings.json").read_text())
    try:
        attires = {
            name: Attire(
                *(_rgba(entry[f"{k}_rgba"], f"{name}.{k}_rgba") for k in LAYERS)
            )
            for name, entry in raw["attires"].items()
        }
        return AttireSettings(str(raw["default"]), attires)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"malformed attire settings: {error!r}") from error


def garment_rgba(
    settings: AttireSettings,
    attire: str | None,
    layer: str,
    document_rgba: Sequence[float],
    stock_rgba: Sequence[float] | None,
) -> tuple[float, ...]:
    """Plain colour of garment ``layer``.

    ``attire`` is ``subject.body_attire`` (``None``: the default attire);
    ``document_rgba`` is the document's garment material colour and
    ``stock_rgba`` the library's stock colour of that material (``None`` when
    the library has none). A document colour that differs from the stock one
    is the document's own choice and is kept. Raises ``ValueError`` for an
    unknown attire or layer.
    """
    if layer not in LAYERS or len(document_rgba) != 4:
        raise ValueError(f"no garment layer {layer!r} of rgba {document_rgba}")
    document = tuple(float(v) for v in document_rgba)
    if attire == NO_ATTIRE:
        return document
    chosen = settings.attire(attire or settings.default).rgba(layer)
    custom = stock_rgba is None or tuple(stock_rgba) != document
    return document if chosen is None or custom else chosen
