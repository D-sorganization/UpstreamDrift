"""MJCF include-tree asset-hold and shaft guards (#16466); canonical hand is skinned (#16162)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Final

# nosemgrep: python.lang.security.use-defused-xml.use-defused-xml
from xml.etree.ElementTree import Element  # type-only; all parsing is defused

import defusedxml.ElementTree as ET
from defusedxml.common import DefusedXmlException

HELD_DRIVER_HEAD: Final[str] = "assets/club_heads/driver-head-460cc.xml"
CANONICAL_DRIVER_HEAD_RELPATH: Final[str] = HELD_DRIVER_HEAD
HELD_ASSET_SHA256_REGISTRY: Final[dict[str, str]] = {
    HELD_DRIVER_HEAD: (
        "44b91e15e229681d2adc569471d27098e9f426b7617aec17f8be14445aeb8f34"
    ),
}
_HAND_TOKENS: Final[tuple[str, ...]] = ("hand", "finger", "thumb", "palm")
_MIN_SHAFT_SEGMENTS: Final[int] = 2


class HeldAssetError(RuntimeError):
    """Include tree hits a held asset, a cycle, or a missing include."""


class HeldAssetMutationError(HeldAssetError):
    """A held canonical asset is missing or its SHA-256 digest drifted."""


class ProceduralHandError(HeldAssetError):
    """Procedural capsule geometry where the skinned hand belongs."""


def assert_canonical_driver_head_untouched(path: Path) -> str:
    """Fail closed unless ``driver-head-460cc.xml`` matches its pinned SHA-256.

    Precondition: ``path`` is a :class:`~pathlib.Path` pointing to the canonical
    ``assets/club_heads/driver-head-460cc.xml`` file.
    Postcondition: returns the verified lowercase SHA-256 hex digest over
    LF-normalized bytes; raises :class:`HeldAssetMutationError` if the file is
    missing, unreadable, or differs from :data:`HELD_ASSET_SHA256_REGISTRY`.
    """
    target = Path(path)
    if not target.is_file():
        raise HeldAssetMutationError(
            f"HELD_DRIVER_HEAD: canonical driver asset missing at {target}"
        )
    raw = target.read_bytes().replace(b"\r\n", b"\n")
    actual = hashlib.sha256(raw).hexdigest()
    expected = HELD_ASSET_SHA256_REGISTRY[HELD_DRIVER_HEAD]
    if actual != expected:
        raise HeldAssetMutationError(
            f"HELD_DRIVER_HEAD: canonical {HELD_DRIVER_HEAD} digest mismatch "
            f"(expected {expected}, got {actual})"
        )
    return actual


class ShaftError(RuntimeError):
    """Shaft is not jointed segments with logged tip deflection."""


def _parse(path: Path) -> Element:
    try:
        return ET.parse(path).getroot()
    except (ET.ParseError, DefusedXmlException) as exc:
        raise HeldAssetError(f"unparseable MJCF {path}: {exc}") from exc


def _capsule_hands(root_el: Element, source: Path) -> list[str]:
    found: list[str] = []
    stack: list[tuple[Element, str | None]] = [(root_el, None)]
    while stack:
        el, body = stack.pop()
        name = (el.get("name") or "").lower()
        if el.tag == "body" and any(t in name for t in _HAND_TOKENS):
            body = el.get("name") or "<unnamed hand body>"
        if el.tag == "geom" and body is not None and el.get("type") == "capsule":
            found.append(f"{body} in {source.name}")
        stack.extend((child, body) for child in el)
    return found


def resolve_include_tree(root_file: Path) -> tuple[Path, ...]:
    """Resolve ``<include>`` depth-first; hard-fail on held/capsule/missing."""
    if not root_file.is_file():
        raise HeldAssetError(f"missing include root: {root_file}")
    ordered: list[Path] = []
    seen: set[Path] = set()
    capsule_hands: list[str] = []

    def visit(path: Path, stack: tuple[Path, ...]) -> None:
        resolved = path.resolve()
        if resolved in stack:
            raise HeldAssetError(f"include cycle detected at {resolved.name}")
        if resolved in seen:
            return
        seen.add(resolved)
        ordered.append(resolved)
        element = _parse(resolved)
        capsule_hands.extend(_capsule_hands(element, resolved))
        for include in element.iter("include"):
            ref = include.get("file")
            if not ref:
                raise HeldAssetError(f"include without file attribute in {resolved}")
            target = (resolved.parent / ref).resolve()
            held = HELD_DRIVER_HEAD
            if target.as_posix().endswith(held) or Path(ref).as_posix().endswith(held):
                raise HeldAssetError(f"held asset in include tree: {ref} (UD#16429)")
            if not target.is_file():
                raise HeldAssetError(f"missing include {ref} referenced by {resolved}")
            visit(target, (*stack, resolved))

    visit(root_file, ())
    if capsule_hands:
        raise ProceduralHandError(
            f"procedural capsule hand (PR #16162): {capsule_hands}"
        )
    return tuple(ordered)


def verify_shaft(root_file: Path, *, tip_deflection_m: tuple[float, ...]) -> None:
    """Require >=2 jointed ``shaft_segment_*`` bodies and logged tip deflection."""
    segments: list[str] = []
    unjointed: list[str] = []
    for path in resolve_include_tree(root_file):
        for body in _parse(path).iter("body"):
            name = body.get("name") or ""
            if name.startswith("shaft_segment"):
                segments.append(name)
                if not any(child.tag == "joint" for child in body):
                    unjointed.append(name)
    if len(segments) < _MIN_SHAFT_SEGMENTS:
        raise ShaftError(f"shaft needs jointed segments, found {segments}")
    if unjointed:
        raise ShaftError(f"shaft segments without a joint: {unjointed}")
    if not tip_deflection_m or not all(math.isfinite(v) for v in tip_deflection_m):
        raise ShaftError("tip deflection must be logged (non-empty finite values)")


def check_shaft_visual_scaling(visual_scale: float, *, label: str) -> None:
    """Any visual exaggeration of shaft deflection must be labelled on screen."""
    if not math.isfinite(visual_scale) or visual_scale <= 0:
        raise ShaftError(f"visual_scale must be positive and finite: {visual_scale}")
    if visual_scale != 1.0 and not label.strip():
        raise ShaftError("shaft visual scaling must be labelled on screen")
