#!/usr/bin/env python3
"""Enforce visual-only geom separation in MJCF models.

Visual-only geoms (``group="2"``) are drawn by the viewer but must never take
part in collision detection or contribute mass/inertia to their body.  The
guard resolves MJCF default classes, ``childclass`` inheritance and explicit
``<inertial>`` overrides before judging each visual geom.

Usage::

    python scripts/ci/check_visual_geom_separation.py [PATH ...]

With no PATH the guard audits every ``*.xml`` under ``assets/``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from xml.etree.ElementTree import Element  # nosec B405 # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml - construction and typing only; parsing is defused

from defusedxml.ElementTree import parse as safe_parse

VISUAL_GROUP = "2"


@dataclass(frozen=True, eq=False)
class VisualGeom:
    """A visual-only geom resolved against MJCF defaults."""

    parent: Element
    element: Element
    name: str
    attributes: dict[str, str]
    mass_is_overridden: bool

    @property
    def violates_collision(self) -> bool:
        """Return whether the geom can still collide."""
        return (
            self.attributes.get("contype", "1") != "0"
            or self.attributes.get("conaffinity", "1") != "0"
        )

    @property
    def violates_mass(self) -> bool:
        """Return whether the geom contributes mass or inertia."""
        if self.mass_is_overridden:
            return False
        mass = self.attributes.get("mass")
        density = self.attributes.get("density")
        if mass is not None:
            return float(mass) != 0.0
        if density is not None:
            return float(density) != 0.0
        return True


@dataclass(frozen=True)
class Violation:
    """One separation rule broken by one visual geom."""

    path: Path
    geom: str
    rule: str
    detail: str

    def render(self) -> str:
        """Format the violation for CLI output."""
        return f"{self.path}: geom {self.geom!r}: {self.rule}: {self.detail}"


def _defaults(root: Element) -> dict[str, dict[str, str]]:
    """Return each MJCF default class merged with its ancestors' geom attrs."""
    resolved: dict[str, dict[str, str]] = {"main": {}}

    def collect(element: Element, inherited: dict[str, str]) -> None:
        """Record one ``<default>`` element and recurse into nested classes."""
        attributes = dict(inherited)
        for child in element:
            if child.tag == "geom":
                attributes.update(child.attrib)
        resolved[element.get("class", "main")] = attributes
        for child in element:
            if child.tag == "default":
                collect(child, attributes)

    for element in root.findall("default"):
        collect(element, {})
    return resolved


def iter_visual_geoms(root: Element) -> Iterator[VisualGeom]:
    """Yield every visual-only geom in the model."""
    defaults = _defaults(root)

    def walk(
        body: Element, inherited: str, mass_is_overridden: bool
    ) -> Iterator[VisualGeom]:
        """Walk one body subtree, tracking its default class and inertia."""
        childclass = body.get("childclass", inherited)
        has_inertial = mass_is_overridden or body.find("inertial") is not None
        for child in body:
            if child.tag == "geom":
                class_name = child.get("class", childclass)
                attributes = dict(defaults.get("main", {}))
                attributes.update(defaults.get(class_name, {}))
                attributes.update(child.attrib)
                if attributes.get("group", "0") == VISUAL_GROUP:
                    yield VisualGeom(
                        body,
                        child,
                        child.get("name", "<unnamed>"),
                        attributes,
                        has_inertial,
                    )
            elif child.tag == "body":
                yield from walk(child, childclass, False)

    for worldbody in root.findall("worldbody"):
        # The world body is static, so its geoms cannot add body inertia.
        yield from walk(worldbody, "main", True)


def check_root(root: Element, path: Path) -> list[Violation]:
    """Return every separation violation found in a parsed MJCF document."""
    violations: list[Violation] = []
    for geom in iter_visual_geoms(root):
        if geom.violates_collision:
            violations.append(
                Violation(
                    path,
                    geom.name,
                    "collision",
                    'visual geom must set contype="0" and conaffinity="0"',
                )
            )
        if geom.violates_mass:
            violations.append(
                Violation(
                    path,
                    geom.name,
                    "mass",
                    'visual geom contributes mass; set mass="0" or density="0" '
                    "or give the body an explicit <inertial>",
                )
            )
    return violations


def check_document(path: Path) -> list[Violation]:
    """Return every separation violation found in one MJCF file."""
    root = safe_parse(str(path)).getroot()
    if root is None:
        raise ValueError(f"empty XML document: {path}")
    return check_root(root, path)


def write_variant(source: Path, destination: Path) -> Path:
    """Write a copy of ``source`` without visual-only geoms to ``destination``."""
    tree = safe_parse(str(source))
    root = tree.getroot()
    if root is None:
        raise ValueError(f"empty XML document: {source}")
    for geom in list(iter_visual_geoms(root)):
        geom.parent.remove(geom.element)
    compiler = root.find("compiler")
    if compiler is None:
        compiler = Element("compiler")
        root.insert(0, compiler)
    meshdir = compiler.get("meshdir")
    compiler.set(
        "meshdir",
        str((source.parent / meshdir if meshdir else source.parent).resolve()),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(destination), encoding="utf-8")
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    """Run the lint and return 0 when clean, 1 when violations were found."""
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="*", type=Path, help="MJCF files or directories to audit"
    )
    args = parser.parse_args(argv)
    targets = (
        [
            file
            for path in args.paths
            for file in (sorted(path.rglob("*.xml")) if path.is_dir() else [path])
        ]
        if args.paths
        else sorted((repo_root / "assets").rglob("*.xml"))
    )
    for target in targets:
        if not target.is_file():
            parser.error(f"not a file: {target}")
    violations = [
        violation for target in targets for violation in check_document(target)
    ]
    for violation in violations:
        print(violation.render(), file=sys.stderr)
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
