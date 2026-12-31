"""Swing report package catalog and planner (#15723, SRP-4).

The catalog (``package_catalog.json``) lists every item a package can hold:
native-export videos with their options, case grids and phase sheets built
from them, and the chart set and summary of the report itself. A
:class:`PackageRequest` (flags or a request file) starts from the default
package or from nothing, includes, excludes and overrides; the planner turns
it into ordered :class:`Job` s, renders before the composites that need
them. Selection names, override options, views and speeds are validated
against the catalog and the exporter's own options, with the valid choices
in every refusal. Planning renders nothing, so a dry run is free.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
import json
from pathlib import Path
from typing import Any

__all__ = [
    "CATALOG_PATH",
    "COMPOSITE_KINDS",
    "KINDS",
    "Catalog",
    "Job",
    "PackageRequest",
    "load_catalog",
    "package_request",
    "plan_package",
]

CATALOG_PATH = Path(__file__).with_name("package_catalog.json")
KINDS = ("video", "grid", "phase_sheet", "chart_set", "summary")
#: items composed from rendered clips (the planner schedules those last)
COMPOSITE_KINDS = ("grid", "phase_sheet")
#: exporter options the runner sets itself; overrides may not claim them
_RESERVED_OPTIONS = ("bundle", "out", "swing", "club", "views", "speeds", "impact_time")


@dataclass(frozen=True)
class Catalog:
    """The checked catalog: shared render options, items and defaults."""

    render_defaults: Mapping[str, Any]
    items: Mapping[str, Mapping[str, Any]]
    default_package: tuple[str, ...]
    views: tuple[str, ...]
    speeds: tuple[float, ...]
    #: named packages besides ``default``: item lists a user picks by name
    packages: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    showcase: Mapping[str, Any] = field(default_factory=dict)


def load_catalog(path: Path | None = None) -> Catalog:
    """The package catalog, checked.

    Raises:
        ValueError: an unknown kind, a composite needing an unknown or
            non-video item, or a default or named package naming an unknown
            item.
    """
    doc = json.loads((path or CATALOG_PATH).read_text(encoding="utf-8"))
    items = doc["items"]
    for name, item in items.items():
        if item.get("kind") not in KINDS or not item.get("title"):
            raise ValueError(
                f"catalog item {name!r} needs a title and a kind in {KINDS}"
            )
        for need in item.get("needs", ()):
            if items.get(need, {}).get("kind") != "video":
                raise ValueError(
                    f"catalog item {name!r} needs {need!r}, not a video item"
                )
    packages = {"default": doc["default_package"], **doc.get("packages", {})}
    for pname, names in packages.items():
        unknown = [n for n in names if n not in items]
        if unknown:
            raise ValueError(f"{pname} package names unknown items {unknown}")
    return Catalog(
        doc["render_defaults"],
        items,
        tuple(doc["default_package"]),
        tuple(doc["views"]),
        tuple(float(s) for s in doc["speeds"]),
        {k: tuple(v) for k, v in packages.items() if k != "default"},
        doc.get("showcase", {}),
    )


@dataclass(frozen=True)
class PackageRequest:
    """What the user asks for; every field is optional."""

    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    #: start from the catalog's default package (else from nothing)
    default: bool = True
    views: tuple[str, ...] | None = None
    speeds: tuple[float, ...] | None = None
    render_overrides: Mapping[str, Any] = field(default_factory=dict)
    item_overrides: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: Path) -> PackageRequest:
        """A request from a JSON file with this class's field names.

        Raises:
            ValueError: an unknown key (a typo would silently do nothing)
                or a value of the wrong shape (a bare string for a list
                would silently split into single characters).
        """
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(doc) - known)
        if unknown:
            raise ValueError(
                f"unknown package request key(s) {unknown}; use {sorted(known)}"
            )
        for key in ("include", "exclude", "views"):
            if key in doc:
                doc[key] = _names(key, doc[key])
        if "speeds" in doc:
            doc["speeds"] = _numbers(doc["speeds"])
        for key in ("render_overrides", "item_overrides"):
            value = doc.get(key)
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"{key} must be an object, got {value!r}")
        item_overrides = doc.get("item_overrides")
        if isinstance(item_overrides, dict):
            for name, opts in item_overrides.items():
                if not isinstance(opts, dict):
                    raise ValueError(
                        f"item_overrides[{name!r}] must be an object, got {opts!r}"
                    )
        return cls(**doc)


@dataclass(frozen=True)
class Job:
    """One unit of package work: an item at a view and a speed."""

    item: str
    kind: str
    title: str
    view: str
    speed: float
    args: Mapping[str, Any] = field(default_factory=dict)
    needs: tuple[str, ...] = ()
    #: input files of a video job (its bundle), stamped by the caller (#15724)
    inputs: tuple[Path, ...] = ()

    @property
    def key(self) -> str:
        """Manifest identity of this job: ``item@view@speed``."""
        return f"{self.item}@{self.view}@{self.speed:g}x"

    def exporter_argv(self) -> list[str]:
        """``native_viewer_export`` options of a video job (true flags bare)."""
        argv = ["--views", self.view, "--speeds", f"{self.speed:g}"]
        for name, value in self.args.items():
            flag = "--" + name.replace("_", "-")
            if value is True:
                argv.append(flag)
            elif value is not False and value is not None:
                argv.extend([flag, str(value)])
        return argv


def package_request(catalog: Catalog, name: str) -> PackageRequest:
    """The request starting from package ``name``; ``ValueError`` if unknown."""
    if name == "default":
        return PackageRequest()
    if name not in catalog.packages:
        known = ["default", *catalog.packages]
        raise ValueError(f"unknown package {name!r}; use one of {known}")
    return PackageRequest(include=catalog.packages[name], default=False)


def _selected(catalog: Catalog, request: PackageRequest) -> list[str]:
    asked = [*(catalog.default_package if request.default else ()), *request.include]
    unknown = sorted({n for n in (*asked, *request.exclude) if n not in catalog.items})
    if unknown:
        raise ValueError(
            f"unknown package items {unknown}; valid items: {list(catalog.items)}"
        )
    bad = sorted(set(request.item_overrides) - set(catalog.items))
    if bad:
        raise ValueError(
            f"item override for unknown items {bad}; valid items: {list(catalog.items)}"
        )
    chosen = [n for n in asked if n not in request.exclude]
    for name in list(chosen):  # a composite pulls in what it is built from
        chosen.extend(catalog.items[name].get("needs", ()))
    return [n for n in catalog.items if n in chosen]  # catalog order, once each


def _names(key: str, value: Any) -> tuple[str, ...]:
    """``value`` as a tuple of strings; ``ValueError`` if it is not one."""
    ok = isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value)
    if not ok:
        raise ValueError(f"{key} must be a list of names, got {value!r}")
    return tuple(value)


def _numbers(value: Any) -> tuple[float, ...]:
    """``value`` as a tuple of floats; ``ValueError`` naming the bad value."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"speeds must be a list of numbers, got {value!r}")
    try:
        return tuple(float(s) for s in value)
    except (TypeError, ValueError):
        raise ValueError(f"speeds must be numbers, got {value!r}") from None


def _exporter_option_names() -> set[str]:
    """The option names ``native_viewer_export`` accepts (its own parser).

    Imported lazily: a request without overrides never touches the exporter.
    """
    from src.tools.native_viewer_export.cli import build_parser

    return {a.dest for a in build_parser()._actions if a.dest and a.dest != "help"}


def _check_overrides(request: PackageRequest) -> None:
    """Refuse override names that are reserved or no exporter option.

    Raises:
        ValueError: naming the offending option and the valid choices.
    """
    if not (request.render_overrides or request.item_overrides):
        return
    options = _exporter_option_names() - set(_RESERVED_OPTIONS)
    asked = [("", k) for k in sorted(request.render_overrides)]
    asked += [
        (item, k)
        for item, opts in sorted(request.item_overrides.items())
        for k in sorted(opts)
    ]
    for item, name in asked:
        where = f"{item} override" if item else "render override"
        if name in _RESERVED_OPTIONS:
            raise ValueError(
                f"reserved {where} {name!r}: the runner sets {list(_RESERVED_OPTIONS)}"
            )
        if name not in options:
            raise ValueError(
                f"unknown {where} {name!r}; valid exporter options: {sorted(options)}"
            )


def _views_and_speeds(
    catalog: Catalog, request: PackageRequest
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """The request's views and speeds, checked against the catalog.

    Raises:
        ValueError: a view outside the catalog's views (valid choices in
            the message) or a speed that is not a positive number.
    """
    views = tuple(request.views) if request.views else catalog.views
    bad = [v for v in views if v not in catalog.views]
    if bad:
        raise ValueError(f"unknown views {bad}; valid views: {list(catalog.views)}")
    speeds = tuple(request.speeds) if request.speeds else catalog.speeds
    for s in speeds:
        try:
            positive = float(s) > 0
        except (TypeError, ValueError):
            positive = False
        if not positive:
            raise ValueError(f"speed {s!r} is not a positive number")
    return views, tuple(float(s) for s in speeds)


def plan_package(catalog: Catalog, request: PackageRequest) -> list[Job]:
    """The ordered jobs of ``request``: renders first, then composites.

    Postconditions: every job's ``needs`` are keys of earlier jobs.

    Raises:
        ValueError: an unknown item, override option or view, or a bad
            speed; refusals list the valid choices.
    """
    names = _selected(catalog, request)
    _check_overrides(request)
    views, speeds = _views_and_speeds(catalog, request)
    items = catalog.items
    jobs: list[Job] = []
    for name in sorted(names, key=lambda n: items[n]["kind"] in COMPOSITE_KINDS):
        item = catalog.items[name]
        args = {
            **catalog.render_defaults,
            **request.render_overrides,
            **item.get("args", {}),
            **request.item_overrides.get(name, {}),
        }
        for view in views:
            for speed in speeds:
                needs = tuple(f"{n}@{view}@{speed:g}x" for n in item.get("needs", ()))
                job = Job(name, item["kind"], item["title"], view, speed, args, needs)
                jobs.append(job)
    return jobs
