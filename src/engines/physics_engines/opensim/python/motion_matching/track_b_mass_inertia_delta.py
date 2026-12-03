"""Track B vs. canonical-v2 segment mass/inertia delta report (#15793 A5).

Track B (the scaled Rajagopal model) must *publish* -- not hide -- how its
segment inertials differ from the MuJoCo ``canonical-v2`` reference.

* :func:`track_b_inertials_from_osim` reads every body's mass, local CoM and
  inertia from a ``.osim`` exactly, as :class:`SegmentInertials`.
* :func:`build_mass_inertia_delta_report` publishes exact per-segment mass,
  centre-of-mass and inertia-tensor differences over an explicit one-to-one
  body map, and lists every unmapped body on both sides.
* :func:`inertia_physicality_findings` reports, without repairing, any body
  the A3 inertia contract rejects.  The published Rajagopal2016 ``toes_r`` and
  ``toes_l`` inertia ``(1e-4, 1.1e-3, 1e-3)`` sits exactly on the thin-lamina
  boundary ``Ixx + Izz == Iyy`` and is listed, so a report on the published
  model is never ``complete``.

Design by Contract:
    Preconditions: body maps are non-empty, injective, and name bodies that
        exist on both sides; inertials are :class:`SegmentInertials`.
    Postconditions: reports are frozen; ``complete`` is ``True`` only when no
        body is unmapped and no physicality finding exists.  Deltas are plain
        IEEE-754 differences ``track_b - canonical`` in the axes given; no frame
        rotation or parallel-axis shift is applied.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.engines.physics_engines.opensim.python.motion_matching.exact_mass_id_parity import (
    BodyInertialSpec,
    Inertia6,
    Vec3,
)
from src.engines.physics_engines.opensim.python.motion_matching.skeleton_dimension_audit import (
    audit_osim_skeleton_dimensions,
)


@dataclass(frozen=True)
class SegmentInertialDelta:
    """Exact ``track_b - canonical`` inertial differences for one mapped segment."""

    track_b_body: str
    canonical_body: str
    mass_track_b_kg: float
    mass_canonical_kg: float
    mass_delta_kg: float
    mass_relative_delta: float
    com_delta_m: Vec3
    com_delta_norm_m: float
    inertia_delta_kg_m2: Inertia6
    inertia_delta_frobenius_kg_m2: float
    #: ``None`` when the canonical tensor is all zero: the ratio is undefined,
    #: and that body is already listed as a physicality finding.
    inertia_relative_frobenius: float | None


@dataclass(frozen=True)
class MassInertiaDeltaReport:
    """Published Track B vs. canonical-v2 segment mass and inertia differences."""

    segments: tuple[SegmentInertialDelta, ...]
    total_mass_track_b_kg: float
    total_mass_canonical_kg: float
    total_mass_delta_kg: float
    unmapped_track_b: tuple[str, ...]
    unmapped_canonical: tuple[str, ...]
    complete: bool
    track_b_physicality_findings: tuple[str, ...] = ()
    canonical_physicality_findings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SegmentInertials:
    """One body's mass, local CoM, and ``(Ixx, Iyy, Izz, Ixy, Ixz, Iyz)`` as given.

    Only finiteness and positive mass are enforced so a published model can be
    *read* exactly; physical admissibility is reported separately by
    :func:`inertia_physicality_findings`, never silently repaired.
    """

    name: str
    mass_kg: float
    mass_center_m: Vec3
    inertia_kg_m2: Inertia6

    def __post_init__(self) -> None:
        """Validate name, positive finite mass, and finite vector shapes."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        vals = (self.mass_kg, *self.mass_center_m, *self.inertia_kg_m2)
        if len(self.mass_center_m) != 3 or len(self.inertia_kg_m2) != 6:
            raise ValueError(f"{self.name}: need a 3-vector CoM and 6 inertia terms")
        if not all(math.isfinite(float(v)) for v in vals):
            raise ValueError(f"{self.name}: inertials must be finite")
        if float(self.mass_kg) <= 0.0:
            raise ValueError(f"{self.name}: mass_kg must be positive")


def segment_inertials_from_specs(
    specs: Sequence[BodyInertialSpec],
) -> tuple[SegmentInertials, ...]:
    """Convert validated A3 :class:`BodyInertialSpec` bodies to segment records."""
    out = []
    for s in specs:
        if not isinstance(s, BodyInertialSpec):
            raise ValueError("specs must contain only BodyInertialSpec")
        inert: Inertia6 = s.inertia_kg_m2  # type: ignore[assignment]
        out.append(SegmentInertials(s.name, s.mass_kg, s.mass_center_m, inert))
    return tuple(out)


def track_b_inertials_from_osim(osim_path: Path | str) -> tuple[SegmentInertials, ...]:
    """Read every body's mass, local CoM, and inertia from a ``.osim`` exactly."""
    report = audit_osim_skeleton_dimensions(osim_path)
    if report.diagnostic is not None or not report.bodies:
        raise ValueError(f"cannot read Track B inertials: {report.violations}")
    out = []
    for b in report.bodies:
        if len(b.inertia_kg_m2) != 6:
            raise ValueError(f"{b.name}: expected 6 inertia terms")
        i = b.inertia_kg_m2
        out.append(
            SegmentInertials(
                b.name, b.mass_kg, b.mass_center_m, (i[0], i[1], i[2], i[3], i[4], i[5])
            )
        )
    return tuple(out)


def inertia_physicality_findings(
    segments: Sequence[SegmentInertials],
) -> tuple[str, ...]:
    """Return ``body:reason`` for every segment the A3 inertia contract rejects.

    The contract is :class:`BodyInertialSpec` (#15793 A3): symmetric,
    positive-definite, and *strict* triangle inequalities.  A published body
    on the thin-lamina boundary (e.g. ``Ixx + Izz == Iyy``) is reported here.
    """
    findings = []
    for s in segments:
        try:
            BodyInertialSpec(s.name, s.mass_kg, s.mass_center_m, s.inertia_kg_m2)
        except ValueError as exc:
            findings.append(f"{s.name}:{exc}")
    return tuple(findings)


def _index(
    specs: Sequence[SegmentInertials], label: str
) -> dict[str, SegmentInertials]:
    """Index segment inertials by unique body name."""
    items = tuple(specs)
    if not items or not all(isinstance(s, SegmentInertials) for s in items):
        raise ValueError(f"{label} must be a non-empty sequence of SegmentInertials")
    index = {s.name: s for s in items}
    if len(index) != len(items):
        raise ValueError(f"{label} body names must be unique")
    return index


def _tensor(inertia: Inertia6) -> np.ndarray:
    """Expand ``(Ixx, Iyy, Izz, Ixy, Ixz, Iyz)`` to the symmetric 3x3 tensor."""
    xx, yy, zz, xy, xz, yz = inertia
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=np.float64)


def _segment_delta(tb: SegmentInertials, cv: SegmentInertials) -> SegmentInertialDelta:
    """Compute the exact inertial differences of one mapped segment pair."""
    tb_i, cv_i = tb.inertia_kg_m2, cv.inertia_kg_m2
    dm = tb.mass_kg - cv.mass_kg
    dc = tuple(a - b for a, b in zip(tb.mass_center_m, cv.mass_center_m, strict=True))
    di = tuple(a - b for a, b in zip(tb_i, cv_i, strict=True))
    frob = float(np.linalg.norm(_tensor(tb_i) - _tensor(cv_i)))
    cv_norm = float(np.linalg.norm(_tensor(cv_i)))
    return SegmentInertialDelta(
        tb.name,
        cv.name,
        tb.mass_kg,
        cv.mass_kg,
        dm,
        dm / cv.mass_kg,
        (dc[0], dc[1], dc[2]),
        math.sqrt(sum(v * v for v in dc)),
        (di[0], di[1], di[2], di[3], di[4], di[5]),
        frob,
        frob / cv_norm if cv_norm > 0.0 else None,
    )


def build_mass_inertia_delta_report(
    track_b: Sequence[SegmentInertials],
    canonical: Sequence[SegmentInertials],
    body_map: Mapping[str, str],
) -> MassInertiaDeltaReport:
    """Publish Track B minus canonical-v2 inertials over a one-to-one body map."""
    tb, cv = _index(track_b, "track_b"), _index(canonical, "canonical")
    if not body_map:
        raise ValueError("body_map must map at least one Track B body")
    if len(set(body_map.values())) != len(body_map):
        raise ValueError("body_map must be one-to-one (canonical bodies repeat)")
    for src, dst in body_map.items():
        if src not in tb:
            raise ValueError(f"body_map names unknown Track B body {src!r}")
        if dst not in cv:
            raise ValueError(f"body_map names unknown canonical body {dst!r}")
    segs = tuple(_segment_delta(tb[s], cv[d]) for s, d in body_map.items())
    mapped_cv = set(body_map.values())
    un_tb = tuple(n for n in tb if n not in body_map)
    un_cv = tuple(n for n in cv if n not in mapped_cv)
    tot_tb = sum(s.mass_kg for s in tb.values())
    tot_cv = sum(s.mass_kg for s in cv.values())
    f_tb = inertia_physicality_findings(tuple(tb.values()))
    f_cv = inertia_physicality_findings(tuple(cv.values()))
    return MassInertiaDeltaReport(
        segs,
        tot_tb,
        tot_cv,
        tot_tb - tot_cv,
        un_tb,
        un_cv,
        not (un_tb or un_cv or f_tb or f_cv),
        f_tb,
        f_cv,
    )
