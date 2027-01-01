"""Pure comparison of persisted WP5 rows. No simulation or rendering."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

from src.shared.python.club_fitting.club_build import FaceSetup
from src.shared.python.club_fitting.replay_sweep import ShaftFitRecord


def _conditions(record: ShaftFitRecord) -> tuple[object, ...]:
    """Everything but the design point that would confound a flex difference."""
    return (
        record.delivery_model,
        record.setup,
        record.strike,
        record.torque_limit_nm,
        record.rom_limit_deg,
    )


@dataclass(frozen=True, slots=True)
class FlexComparison:
    """Snapshot of a single fixture in input order, keyed by flex or sweep label."""

    rows: tuple[Mapping[str, Any], ...]
    delivery_model: Literal["replay", "adaptive"]
    setup: FaceSetup

    @classmethod
    def from_records(cls, records: Sequence[ShaftFitRecord]) -> FlexComparison:
        """Project scalar evidence only. Missing metrics stay missing."""
        if not records:
            raise ValueError("Expected at least one shaft fit record")
        rows = []
        keys: set[str] = set()
        first = records[0]
        for source in records:
            if not isinstance(source, ShaftFitRecord):
                raise ValueError("Expected ShaftFitRecord v2")
            # The source model is frozen but the metrics mapping is mutable.
            record = ShaftFitRecord.from_dict(source.model_dump())
            if _conditions(record) != _conditions(first):
                raise ValueError(
                    "Comparisons require a common delivery, face setup, strike "
                    "and torque/ROM limits"
                )
            row: dict[str, Any] = dict(record.metrics)
            flex = row.get("flex")
            key = row.get("label") or flex
            if (
                not isinstance(flex, str)
                or not flex.strip()
                or not isinstance(key, str)
                or not key.strip()
                or key in keys
            ):
                raise ValueError("Expected named flexes and unique comparison labels")
            keys.add(key)
            tags = {
                "delivery_model": record.delivery_model,
                "address_convention": record.setup.address_convention,
                "adjustment_mode": record.setup.adjustment_mode,
                "setup_version": record.setup.setup_version,
                "input_hash": record.input_hash,
            }
            for name, value in tags.items():
                if name in row and row[name] != value:
                    raise ValueError(f"Conflicting record field {name}")
            if "flex_cpm" in record.parameters:
                cpm = record.parameters["flex_cpm"]
                if row.get("flex_cpm", cpm) != cpm:
                    raise ValueError("Conflicting CPM evidence")
                row["flex_cpm"] = cpm
            rows.append(MappingProxyType({**row, **tags}))
        return cls(tuple(rows), first.delivery_model, first.setup)

    @property
    def caption(self) -> str:
        """Comparison provenance for a renderer or table."""
        return " · ".join(
            (
                self.delivery_model,
                self.setup.address_convention,
                self.setup.adjustment_mode,
            )
        )

    def indices(self, names: Sequence[str]) -> tuple[int, ...]:
        """Resolve each requested rating once, rejecting missing or extra curves."""
        lookup = {r["flex"]: i for i, r in enumerate(self.rows)}
        if (
            len(lookup) != len(self.rows)
            or len(names) != len(lookup)
            or set(names) != set(lookup)
        ):
            raise ValueError("Expected one record per requested flex")
        return tuple(lookup[key] for key in names)
