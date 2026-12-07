"""Renderer-neutral oriented panel glyph (the FSP quad, #16057)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from src.shared.python.force_overlay.ellipsoid_validation import (
    validate_oriented_ellipsoid_fields,
)

__all__ = ["PanelGlyph"]


@dataclass(frozen=True)
class PanelGlyph:
    """Renderer-neutral thin oriented rectangle panel (the FSP quad, #16057).

    ``axes`` columns are the panel's in-plane x, in-plane y and normal as the
    world-frame unit vectors; ``half_extent_m`` is the half side length along
    the two in-plane axes. Validation is the ellipsoid rule applied with a
    placeholder unit thickness (the renderer supplies the real one).

    Preconditions (``ValueError``): finite 3-vector ``centre``; ``axes`` 3x3
    orthonormal within 1e-6 (left-handed repaired as for ``EllipsoidGlyph``);
    two finite positive ``half_extent_m``; ``rgba`` in [0, 1].
    """

    centre: tuple[float, float, float]
    axes: tuple[tuple[float, float, float], ...]
    half_extent_m: tuple[float, float]
    rgba: tuple[float, float, float, float]
    label: str = ""

    def __post_init__(self) -> None:
        try:
            hx, hy = (float(v) for v in self.half_extent_m)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "half_extent_m must be two finite positive values"
            ) from exc
        if (
            len(tuple(self.half_extent_m)) != 2
            or not math.isfinite(hx)
            or not math.isfinite(hy)
            or hx <= 0.0
            or hy <= 0.0
        ):
            raise ValueError(
                f"half_extent_m must be finite and positive, got {self.half_extent_m!r}"
            )
        centre_t, axes_mat, _, rgba_t = validate_oriented_ellipsoid_fields(
            self.centre, self.axes, (hx, hy, 1.0), self.rgba
        )
        object.__setattr__(self, "centre", centre_t)
        object.__setattr__(
            self, "axes", tuple(tuple(float(v) for v in row) for row in axes_mat)
        )
        object.__setattr__(self, "half_extent_m", (hx, hy))
        object.__setattr__(self, "rgba", rgba_t)

    def to_dict(self) -> dict[str, Any]:
        """Convert the panel to a JSON dictionary."""
        return {
            "centre": list(self.centre),
            "axes": [list(row) for row in self.axes],
            "half_extent_m": list(self.half_extent_m),
            "rgba": list(self.rgba),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PanelGlyph:
        """Reconstruct a panel from its JSON dictionary."""
        return cls(
            centre=tuple(d["centre"]),
            axes=tuple(tuple(row) for row in d["axes"]),
            half_extent_m=tuple(d["half_extent_m"]),
            rgba=tuple(d["rgba"]),
            label=str(d.get("label", "")),
        )
