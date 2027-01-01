"""Public feature registry for the report library WP1 (#18326).

Read interface is deliberately small and stable so clients (#18328) and the
render-request schema lane (#18327) can list features without importing
 internals: :func:`list_features`, :func:`get_feature`. Options come from
here, never from a client.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Any

_FEATURE_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


class UnknownFeatureError(LookupError):
    """Raised when a feature_id is not in the registry."""


@dataclass(frozen=True, slots=True)
class Tolerance:
    absolute: float
    relative: float = 0.0

    def to_dict(self) -> dict[str, float]:
        """Serialize as JSON-ready floats."""
        return {"absolute": self.absolute, "relative": self.relative}


@dataclass(frozen=True, slots=True)
class ValidatorSpec:
    name: str
    tolerance: Tolerance

    @property
    def tolerance_absolute(self) -> float:
        """Absolute tolerance without reaching through ``tolerance``."""
        return self.tolerance.absolute

    def to_dict(self) -> dict[str, Any]:
        """Serialize as a JSON-ready dict."""
        return {"name": self.name, "tolerance": self.tolerance.to_dict()}


@dataclass(frozen=True, slots=True)
class OptionSpec:
    name: str
    allowed: tuple[str, ...]
    default: str

    def __post_init__(self) -> None:
        if self.default not in self.allowed:
            raise ValueError(f"option {self.name!r} default not in allowed values")


@dataclass(frozen=True)
class FeatureEntry:
    """One registry entry: id, version, inputs, data products, renderer,
    validator with tolerance, and declared source files."""

    feature_id: str
    version: str
    inputs: tuple[str, ...]
    data_products: tuple[str, ...]
    renderer: str
    validator: ValidatorSpec
    declared_source_files: tuple[str, ...]
    options: tuple[OptionSpec, ...] = ()

    def __post_init__(self) -> None:
        if not _FEATURE_ID.match(self.feature_id):
            raise ValueError(f"invalid feature_id {self.feature_id!r}")
        if not _VERSION.match(self.version):
            raise ValueError(f"invalid feature version {self.version!r}")
        for field in ("inputs", "data_products", "declared_source_files"):
            if not getattr(self, field):
                raise ValueError(f"{field} must be non-empty")
        _options_map(self.options)  # validate uniqueness at construction

    def to_dict(self) -> dict[str, Any]:
        """Serialize the registry entry as client-neutral JSON data."""
        return {
            "feature_id": self.feature_id,
            "version": self.version,
            "inputs": self.inputs,
            "data_products": self.data_products,
            "renderer": self.renderer,
            "validator": self.validator.to_dict(),
            "declared_source_files": self.declared_source_files,
            "options": [
                {
                    "name": o.name,
                    "allowed": list(o.allowed),
                    "default": o.default,
                }
                for o in self.options
            ],
        }

    def options_map(self) -> Mapping[str, OptionSpec]:
        """Options by name, as a read-only mapping."""
        return _options_map(self.options)


def _options_map(options: tuple[OptionSpec, ...]) -> Mapping[str, OptionSpec]:
    out: dict[str, OptionSpec] = {}
    for opt in options:
        if opt.name in out:
            raise ValueError(f"duplicate option {opt.name!r}")
        out[opt.name] = opt
    return MappingProxyType(out)


FEATURES: Mapping[str, FeatureEntry] = MappingProxyType(
    {
        entry.feature_id: entry
        for entry in (
            FeatureEntry(
                feature_id="clubhead_speed_chart",
                version="1.0.0",
                inputs=("clubhead_speed",),
                data_products=("chart_svg", "chart_csv", "chart_data"),
                renderer="clubhead_speed_chart_svg_v1",
                validator=ValidatorSpec(
                    name="run_twice_max_abs_diff",
                    tolerance=Tolerance(absolute=1e-9, relative=0.0),
                ),
                declared_source_files=(
                    "src/shared/python/reporting/report_library/registry.py",
                    "src/shared/python/reporting/report_library/core.py",
                    "src/shared/python/reporting/report_library/renderers.py",
                    "src/shared/python/reporting/swing_report/plots.py",
                ),
                options=(OptionSpec("size", ("standard", "large"), "standard"),),
            ),
        )
    }
)


def list_features() -> tuple[FeatureEntry, ...]:
    """All registered features, in registration order."""
    return tuple(FEATURES.values())


def get_feature(feature_id: str) -> FeatureEntry:
    """One feature by id. Raises UnknownFeatureError if absent."""
    if type(feature_id) is not str or feature_id not in FEATURES:
        raise UnknownFeatureError(f"unknown feature_id {feature_id!r}")
    return FEATURES[feature_id]
