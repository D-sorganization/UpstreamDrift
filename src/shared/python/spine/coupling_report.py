"""Regional-fraction comparison reports for spinal coupling laws (SPN-8c, #12755).

Pure, engine-independent comparison between an extracted :class:`CouplingLaw`
and a reference :class:`CouplingLaw` (for example ``bruno2015_regional``).
Computes per-axis lumbar and thoracic regional shares exclusively via
:func:`~src.shared.python.spine.coupling.regional_fraction` so no coupling
maths are duplicated.

Outputs are redacted by design: reports carry only law identifiers, ISB axis
names and dimensionless regional fractions/differences—never file paths,
inertias, muscle parameters or stiffness values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.contracts import ensure, require
from src.shared.python.spine.coupling import CouplingLaw, regional_fraction
from src.shared.python.spine.levels import SpinalLevel, SpinalRegion

__all__ = [
    "AXIS_NAMES",
    "AxisRegionalFractionReport",
    "RegionalFractionReport",
    "compare_regional_fractions",
]

AXIS_NAMES: tuple[str, str, str] = (
    "flexion_extension",
    "lateral_bending",
    "axial_rotation",
)
_REGION_SUM_TOL = 1e-9
_DEFAULT_PROBE_ANGLE_RAD = 0.1

PhiSpec = np.ndarray | Mapping[int, np.ndarray] | None


@dataclass(frozen=True)
class AxisRegionalFractionReport:
    """Per-axis lumbar and thoracic share comparison (dimensionless fractions)."""

    axis: int
    axis_name: str
    extracted_lumbar: float
    extracted_thoracic: float
    reference_lumbar: float
    reference_thoracic: float
    lumbar_diff: float
    thoracic_diff: float

    def to_redacted_dict(self) -> dict[str, Any]:
        """Serialize only safe axis identifiers and dimensionless fractions."""
        return {
            "axis": self.axis,
            "axis_name": self.axis_name,
            "extracted_lumbar": self.extracted_lumbar,
            "extracted_thoracic": self.extracted_thoracic,
            "reference_lumbar": self.reference_lumbar,
            "reference_thoracic": self.reference_thoracic,
            "lumbar_diff": self.lumbar_diff,
            "thoracic_diff": self.thoracic_diff,
        }


@dataclass(frozen=True)
class RegionalFractionReport:
    """Redacted regional-fraction comparison across all three ISB axes."""

    extracted_law_id: str
    reference_law_id: str
    axes: tuple[AxisRegionalFractionReport, ...]
    max_abs_diff: float

    def axis_report(self, axis: int) -> AxisRegionalFractionReport:
        """Return the report row for ISB ``axis`` (0=FE, 1=LB, 2=AR)."""
        if axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0 (FE), 1 (LB) or 2 (AR), got {axis!r}")
        return self.axes[axis]

    def to_redacted_dict(self) -> dict[str, Any]:
        """Return a redacted JSON-safe dict (names, axes and fractions only)."""
        return {
            "extracted_law_id": self.extracted_law_id,
            "reference_law_id": self.reference_law_id,
            "max_abs_diff": self.max_abs_diff,
            "axes": [row.to_redacted_dict() for row in self.axes],
        }

    def format_redacted(self) -> str:
        """Format a redacted plain-text table suitable for logs or TeX notes."""
        lines = [
            f"Regional Fraction Comparison: {self.extracted_law_id} vs "
            f"{self.reference_law_id}",
            "axis | ext_lumbar | ref_lumbar | diff_lumbar | "
            "ext_thoracic | ref_thoracic | diff_thoracic",
        ]
        for row in self.axes:
            lines.append(
                f"{row.axis_name} | "
                f"{row.extracted_lumbar:.6f} | {row.reference_lumbar:.6f} | "
                f"{row.lumbar_diff:+.6f} | "
                f"{row.extracted_thoracic:.6f} | {row.reference_thoracic:.6f} | "
                f"{row.thoracic_diff:+.6f}"
            )
        lines.append(f"max_abs_diff={self.max_abs_diff:.6e}")
        return "\n".join(lines)


def _resolve_phi(
    law: CouplingLaw, axis: int, phi_spec: PhiSpec, probe_angle_rad: float
) -> np.ndarray:
    """Resolve the independent-coordinate probe vector ``phi`` for ``axis``."""
    names = law.independent_names()
    if phi_spec is None:
        if names == AXIS_NAMES:
            vec = np.zeros(3, dtype=float)
            vec[axis] = probe_angle_rad
            return vec
        return np.full(len(names), probe_angle_rad, dtype=float)
    if isinstance(phi_spec, Mapping):
        if axis not in phi_spec:
            raise ValueError(f"phi mapping is missing axis {axis}")
        return np.asarray(phi_spec[axis], dtype=float)
    return np.asarray(phi_spec, dtype=float)


def _partition_regions(
    law: CouplingLaw, phi: np.ndarray, role: str
) -> tuple[tuple[SpinalLevel, ...], tuple[SpinalLevel, ...]]:
    """Split ``law``'s covered levels into non-empty lumbar and thoracic tuples."""
    levels = tuple(law.expand(phi))
    lumbar = tuple(lv for lv in levels if lv.region is SpinalRegion.LUMBAR)
    thoracic = tuple(lv for lv in levels if lv.region is SpinalRegion.THORACIC)
    require(
        bool(lumbar),
        f"{role} law {law.law_id!r} covers no lumbar levels",
        levels,
    )
    require(
        bool(thoracic),
        f"{role} law {law.law_id!r} covers no thoracic levels",
        levels,
    )
    return lumbar, thoracic


def _compare_single_axis(
    extracted: CouplingLaw,
    reference: CouplingLaw,
    axis: int,
    ext_phi: np.ndarray,
    ref_phi: np.ndarray,
) -> AxisRegionalFractionReport:
    """Evaluate lumbar/thoracic shares and diffs on one ISB ``axis``."""
    ext_l_lv, ext_t_lv = _partition_regions(extracted, ext_phi, "extracted")
    ref_l_lv, ref_t_lv = _partition_regions(reference, ref_phi, "reference")
    ext_l = regional_fraction(extracted, ext_l_lv, axis, ext_phi)
    ext_t = regional_fraction(extracted, ext_t_lv, axis, ext_phi)
    ref_l = regional_fraction(reference, ref_l_lv, axis, ref_phi)
    ref_t = regional_fraction(reference, ref_t_lv, axis, ref_phi)
    ensure(
        abs((ext_l + ext_t) - 1.0) <= _REGION_SUM_TOL,
        "extracted lumbar + thoracic fraction must sum to 1",
        (ext_l, ext_t),
    )
    ensure(
        abs((ref_l + ref_t) - 1.0) <= _REGION_SUM_TOL,
        "reference lumbar + thoracic fraction must sum to 1",
        (ref_l, ref_t),
    )
    return AxisRegionalFractionReport(
        axis=axis,
        axis_name=AXIS_NAMES[axis],
        extracted_lumbar=ext_l,
        extracted_thoracic=ext_t,
        reference_lumbar=ref_l,
        reference_thoracic=ref_t,
        lumbar_diff=ext_l - ref_l,
        thoracic_diff=ext_t - ref_t,
    )


def compare_regional_fractions(
    extracted: CouplingLaw,
    reference: CouplingLaw,
    *,
    extracted_phi: PhiSpec = None,
    reference_phi: PhiSpec = None,
    probe_angle_rad: float = _DEFAULT_PROBE_ANGLE_RAD,
) -> RegionalFractionReport:
    """Compare per-axis lumbar/thoracic regional fractions of two coupling laws.

    Preconditions: ``extracted`` and ``reference`` implement
    :class:`CouplingLaw`; both cover at least one lumbar and one thoracic
    :class:`SpinalLevel`; ``probe_angle_rad`` is finite and nonzero; each
    axis has a nonzero total denominator under :func:`regional_fraction`.

    Postconditions: the returned :class:`RegionalFractionReport` covers all
    three ISB axes ``(0, 1, 2)`` in order, lumbar and thoracic fractions sum
    to ``1`` within ``1e-9``, and ``max_abs_diff`` is finite and non-negative.

    Raises:
        TypeError: if ``extracted`` or ``reference`` is not a
            :class:`CouplingLaw`.
        ValueError: if ``probe_angle_rad`` is non-finite or zero, either law
            lacks lumbar or thoracic levels, or any axis denominator is ~0.
    """
    if not isinstance(extracted, CouplingLaw):
        raise TypeError(
            f"extracted must be a CouplingLaw, got {type(extracted).__name__}"
        )
    if not isinstance(reference, CouplingLaw):
        raise TypeError(
            f"reference must be a CouplingLaw, got {type(reference).__name__}"
        )
    require(
        isinstance(probe_angle_rad, int | float)
        and not isinstance(probe_angle_rad, bool)
        and math.isfinite(float(probe_angle_rad))
        and float(probe_angle_rad) != 0.0,
        "probe_angle_rad must be finite and nonzero",
        probe_angle_rad,
    )
    angle = float(probe_angle_rad)
    rows = tuple(
        _compare_single_axis(
            extracted,
            reference,
            axis,
            _resolve_phi(extracted, axis, extracted_phi, angle),
            _resolve_phi(reference, axis, reference_phi, angle),
        )
        for axis in range(3)
    )
    max_abs = max(max(abs(row.lumbar_diff), abs(row.thoracic_diff)) for row in rows)
    ensure(
        len(rows) == 3 and math.isfinite(max_abs) and max_abs >= 0.0,
        "report must contain 3 axes with finite non-negative max_abs_diff",
        max_abs,
    )
    return RegionalFractionReport(
        extracted_law_id=extracted.law_id,
        reference_law_id=reference.law_id,
        axes=rows,
        max_abs_diff=max_abs,
    )
