"""52-DOF V2 trajectory qualification gate (Refs #16153 slice 3).

Fail-closed physics preconditions for ``full_body_skinned_flex_v2`` bundles
(float64, SI, right-handed Z-up, g = (0, 0, -standard gravity)). Owner Decision 3A: the
report never marks a render qualified; passing only lifts the
``unqualified_appearance_only`` label.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Final

from src.shared.python.core.physics_constants import (
    GRAVITY_M_S2 as _STANDARD_GRAVITY,
)

V2_NQ: Final = 52
REQUIRED_FRAME: Final = "thigh_l"
FORBIDDEN_BODY_FALLBACK: Final = "loft_body"
SHAFT_FLEX_DOF: Final = 5
GRAVITY_M_S2: Final = (0.0, 0.0, -float(_STANDARD_GRAVITY))
TEE_HEIGHT_MAX_M: Final = 0.1016
HEEL_TOE_MISS_MAX_M: Final = 0.025
SOLE_CROWN_MISS_MAX_M: Final = 0.020
PHYSICAL_BALL_MODE: Final = "physical"
LABEL_UNQUALIFIED: Final = "unqualified_appearance_only"
LABEL_PHYSICS_PASSED: Final = "physics_gates_passed_render_unqualified"
Pt = tuple[float, ...]


class V2QualificationError(ValueError):
    """Raised when a bundle is structurally not a 52-DOF V2 trajectory."""


@dataclass(frozen=True)
class V2QualificationReport:
    """Outcome of the V2 qualification gate; renders are never marked qualified."""

    passed: bool
    label: str
    failures: tuple[str, ...]
    checks: Mapping[str, bool] = field(default_factory=dict)
    render_qualified: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        data = asdict(self)
        data.update(failures=list(self.failures), checks=dict(self.checks))
        return data


def _unless(ok: bool, message: str) -> str | None:
    """Return None for a passing check, else its failure message."""
    return None if ok else message


def _require(bundle: Mapping[str, Any], key: str) -> Any:
    if key not in bundle:
        raise ValueError(f"V2 bundle is missing required key {key!r}")
    return bundle[key]


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out!r}")
    return out


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _vector(values: Any, length: int, name: str) -> tuple[float, ...]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of {length} numbers")
    if len(values) != length:
        raise ValueError(f"{name} must have {length} components, got {len(values)}")
    return tuple(_finite(v, f"{name}[{i}]") for i, v in enumerate(values))


def _strings(values: Any, name: str) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of strings")
    if not all(isinstance(item, str) for item in values):
        raise TypeError(f"{name} entries must be strings")
    return tuple(values)


def _check_gravity(bundle: Mapping[str, Any]) -> None:
    gravity = _vector(_require(bundle, "gravity_m_s2"), 3, "gravity_m_s2")
    if gravity != GRAVITY_M_S2:
        raise ValueError(f"gravity_m_s2 must be {GRAVITY_M_S2} (Z-up), got {gravity}")


def _structural_checks(bundle: Mapping[str, Any]) -> dict[str, str | None]:
    """Return check name -> failure message (None when the check passes)."""
    nq = _integer(_require(bundle, "nq"), "nq")
    frames = _strings(_require(bundle, "frames"), "frames")
    backend = _require(bundle, "body_visual_backend")
    if not isinstance(backend, str):
        raise TypeError("body_visual_backend must be a string")
    fallbacks = _strings(bundle.get("fallbacks", ()), "fallbacks")
    flex = _require(bundle, "shaft_flex_q")
    if isinstance(flex, str) or not isinstance(flex, Sequence) or not flex:
        raise ValueError("shaft_flex_q must be a non-empty sequence of samples")
    samples = [
        _vector(row, SHAFT_FLEX_DOF, f"shaft_flex_q[{i}]") for i, row in enumerate(flex)
    ]
    loft = backend == FORBIDDEN_BODY_FALLBACK or FORBIDDEN_BODY_FALLBACK in fallbacks
    rigid = all(v == 0.0 for row in samples for v in row)
    return {
        "nq_is_52": _unless(nq == V2_NQ, f"nq must be {V2_NQ}, got {nq}"),
        "thigh_l_frame": _unless(REQUIRED_FRAME in frames, "thigh_l frame missing"),
        "no_loft_body_fallback": _unless(not loft, "loft_body fallback not allowed"),
        "shaft_flex_active": _unless(not rigid, "rigid shaft: flex DOFs all 0.0"),
    }


def _convex_hull(points: Sequence[Pt]) -> list[Pt]:
    """Counter-clockwise convex hull (Andrew monotone chain)."""

    def chain(seq: Sequence[Pt]) -> list[Pt]:
        out: list[Pt] = []
        for p in seq:
            while len(out) >= 2 and _cross(out[-2], out[-1], p) <= 0.0:
                out.pop()
            out.append(p)
        return out[:-1]

    pts = sorted(set(points))
    hull = chain(pts) + chain(pts[::-1])
    if len(hull) < 3:
        raise ValueError("support_hull_xy_m must span a polygon of at least 3 points")
    return hull


def _cross(o: Pt, a: Pt, b: Pt) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _strictly_inside(point: Pt, hull: list[Pt]) -> bool:
    edges = zip(hull, hull[1:] + hull[:1], strict=True)
    return all(_cross(a, b, point) > 0.0 for a, b in edges)


def _impact_checks(impact: Any) -> dict[str, str | None]:
    if not isinstance(impact, Mapping):
        raise TypeError("impact must be a mapping")
    lead = _finite(_require(impact, "lead_vertical_force_n"), "lead_vertical_force_n")
    trail = _finite(
        _require(impact, "trail_vertical_force_n"), "trail_vertical_force_n"
    )
    cop = _vector(_require(impact, "cop_xy_m"), 2, "cop_xy_m")
    raw_hull = _require(impact, "support_hull_xy_m")
    if isinstance(raw_hull, str) or not isinstance(raw_hull, Sequence):
        raise TypeError("support_hull_xy_m must be a sequence of [x, y] points")
    hull = _convex_hull([_vector(p, 2, "support_hull_xy_m point") for p in raw_hull])
    return {
        "lead_loaded": _unless(
            lead > trail, f"lead vertical {lead} N <= trail {trail} N"
        ),
        "cop_in_hull": _unless(
            _strictly_inside(cop, hull), f"CoP {cop} outside support hull"
        ),
    }


def _contact_and_ball_checks(bundle: Mapping[str, Any]) -> dict[str, str | None]:
    pairs = _integer(_require(bundle, "native_contact_pair_count"), "contact pairs")
    tee = _finite(_require(bundle, "tee_height_m"), "tee_height_m")
    miss = _require(bundle, "clubface_miss_m")
    if not isinstance(miss, Mapping):
        raise TypeError("clubface_miss_m must be a mapping")
    ht = _finite(_require(miss, "heel_toe_m"), "heel_toe_m")
    sc = _finite(_require(miss, "sole_crown_m"), "sole_crown_m")
    mode = _require(bundle, "ball_visibility_mode")
    tee_ok = 0.0 <= tee <= TEE_HEIGHT_MAX_M
    return {
        "contact_pairs": _unless(pairs > 0, f"native_contact_pair_count {pairs}"),
        "tee_height": _unless(tee_ok, f"tee_height_m {tee} out of bounds"),
        "heel_toe": _unless(abs(ht) <= HEEL_TOE_MISS_MAX_M, f"heel/toe miss {ht} m"),
        "sole_crown": _unless(abs(sc) <= SOLE_CROWN_MISS_MAX_M, f"sole/crown {sc} m"),
        "ball_physical": _unless(
            mode == PHYSICAL_BALL_MODE, f"ball_visibility_mode {mode!r}"
        ),
    }


def _as_mapping(bundle: Any) -> Mapping[str, Any]:
    if not isinstance(bundle, Mapping):
        raise TypeError(f"bundle must be a mapping, got {type(bundle).__name__}")
    return bundle


def validate_52dof_v2_bundle(bundle: Mapping[str, Any]) -> None:
    """Raise :class:`V2QualificationError` unless the bundle is a real 52-DOF V2 bundle.

    Rejects ``nq != 52``, a missing ``thigh_l`` frame, a ``loft_body`` fallback and a
    rigid shaft whose five flex DOFs all stay at 0.0. Malformed input raises
    ``TypeError``/``ValueError`` before any check runs.
    """
    data = _as_mapping(bundle)
    _check_gravity(data)
    failures = [msg for msg in _structural_checks(data).values() if msg is not None]
    if failures:
        raise V2QualificationError("; ".join(failures))


def evaluate_v2_qualification_gate(bundle: Mapping[str, Any]) -> V2QualificationReport:
    """Evaluate every V2 physics gate and return a fail-closed report.

    Postconditions: ``passed`` is True only when every check passes; ``label`` is
    ``unqualified_appearance_only`` otherwise; ``render_qualified`` is always False.
    """
    data = _as_mapping(bundle)
    _check_gravity(data)
    results = _structural_checks(data)
    results.update(_impact_checks(_require(data, "impact")))
    results.update(_contact_and_ball_checks(data))
    failures = tuple(msg for msg in results.values() if msg is not None)
    passed = not failures
    return V2QualificationReport(
        passed=passed,
        label=LABEL_PHYSICS_PASSED if passed else LABEL_UNQUALIFIED,
        failures=failures,
        checks={name: msg is None for name, msg in results.items()},
    )
