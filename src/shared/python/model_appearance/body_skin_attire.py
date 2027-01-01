"""Attire of the skinned CC0 golfer: plain garment colours (#17211).

A MuJoCo skin has no texture coordinates, so the garment skins wear plain
colours, never the library's noise-textured garment materials. The colour of
a garment layer is the attire's (``attire_settings.json``), the appearance
document's when the attire leaves it ``null`` or the spec asks for no attire
(``subject.body_attire: "none"``), and always the document's when the
document sets that garment's colour itself. An attire may also carry the
sizes and colours of a collar and sleeve cuffs (``trim``) and of a belt with a
buckle (``belt``), both built by ``body_skin_trim``, of a buttoned placket
(``placket``, ``body_skin_placket``) and of a chest crest (``crest``,
``body_skin_crest``); no attire has none. A period attire may add a tie and
knee-high socks (``tie``, ``socks``, ``body_skin_period``) and its own sleeve
and trouser lengths; a missing key is the same as ``null`` for these.
Appearance only: no mass, no inertia, no contact. Headless.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from src.shared.python.model_appearance.body_skin_crest import CrestSettings
from src.shared.python.model_appearance.body_skin_fit import ASSET_DIR
from src.shared.python.model_appearance.body_skin_period import (
    SockSettings,
    TieSettings,
)
from src.shared.python.model_appearance.body_skin_placket import PlacketSettings
from src.shared.python.model_appearance.body_skin_trim import BeltSettings, TrimSettings

NO_ATTIRE = "none"  # ``subject.body_attire`` keeping the document's colours
LAYERS = ("shirt", "trousers")  # the garment layers an attire colours
RGBA = tuple[float, float, float, float]
Made = TypeVar(
    "Made",
    TrimSettings,
    BeltSettings,
    PlacketSettings,
    CrestSettings,
    TieSettings,
    SockSettings,
)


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
    """Plain colour per garment layer (``None``: the document's) and the pieces."""

    shirt_rgba: RGBA | None
    trousers_rgba: RGBA | None
    trim: TrimSettings | None = None
    belt: BeltSettings | None = None
    placket: PlacketSettings | None = None
    crest: CrestSettings | None = None
    tie: TieSettings | None = None
    socks: SockSettings | None = None
    sleeve_fraction: float | None = None
    trouser_end_fraction: float | None = None

    def __post_init__(self) -> None:
        """Raises ``ValueError`` for a crest that would lie over the placket."""
        if self.crest is not None and self.placket is not None:
            if self.crest.inner_edge_m <= 0.5 * self.placket.width_m:
                raise ValueError("the crest needs left_m clear of the placket")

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

    def worn_trim(self, name: str | None) -> TrimSettings | None:
        """Trim worn with ``subject.body_attire`` ``name`` (``None``: the default)."""
        return None if name == NO_ATTIRE else self.attire(name or self.default).trim

    def worn_belt(self, name: str | None) -> BeltSettings | None:
        """Belt worn with ``subject.body_attire`` ``name`` (``None``: the default)."""
        return None if name == NO_ATTIRE else self.attire(name or self.default).belt

    def worn_placket(self, name: str | None) -> PlacketSettings | None:
        """Placket worn with ``subject.body_attire`` ``name`` (``None``: default)."""
        return None if name == NO_ATTIRE else self.attire(name or self.default).placket

    def worn_crest(self, name: str | None) -> CrestSettings | None:
        """Crest worn with ``subject.body_attire`` ``name`` (``None``: the default)."""
        return None if name == NO_ATTIRE else self.attire(name or self.default).crest

    def worn_tie(self, name: str | None) -> TieSettings | None:
        """Tie worn with ``subject.body_attire`` ``name`` (``None``: default)."""
        return None if name == NO_ATTIRE else self.attire(name or self.default).tie

    def worn_socks(self, name: str | None) -> SockSettings | None:
        """Socks worn with ``subject.body_attire`` ``name`` (``None``: default)."""
        return None if name == NO_ATTIRE else self.attire(name or self.default).socks

    def worn_dress_overrides(self, name: str | None) -> dict[str, float]:
        """Optional ``DressSettings`` overrides for ``subject.body_attire`` ``name``."""
        if name == NO_ATTIRE:
            return {}
        chosen = self.attire(name or self.default)
        pairs = (
            ("sleeve_fraction", chosen.sleeve_fraction),
            ("trouser_end_fraction", chosen.trouser_end_fraction),
        )
        return {k: float(v) for k, v in pairs if v is not None}


def _made(kind: type[Made], raw: Mapping[str, Any] | None, label: str) -> Made | None:
    """``kind`` settings from JSON; ``ValueError`` or ``TypeError`` when invalid."""
    if raw is None:
        return None
    values: dict[str, Any] = {
        key: _rgba(value, f"{label}.{key}") if key.endswith("_rgba") else value
        for key, value in raw.items()
    }
    return kind(**values)


def load_attire_settings(path: Path | None = None) -> AttireSettings:
    """Read ``attire_settings.json``; raises ``ValueError`` for invalid values."""
    raw = json.loads((path or ASSET_DIR / "attire_settings.json").read_text())
    try:
        attires = {
            name: Attire(
                _rgba(entry["shirt_rgba"], f"{name}.shirt_rgba"),
                _rgba(entry["trousers_rgba"], f"{name}.trousers_rgba"),
                _made(TrimSettings, entry["trim"], f"{name}.trim"),
                _made(BeltSettings, entry["belt"], f"{name}.belt"),
                _made(PlacketSettings, entry["placket"], f"{name}.placket"),
                _made(CrestSettings, entry["crest"], f"{name}.crest"),
                _made(TieSettings, entry.get("tie"), f"{name}.tie"),
                _made(SockSettings, entry.get("socks"), f"{name}.socks"),
                entry.get("sleeve_fraction"),
                entry.get("trouser_end_fraction"),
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
