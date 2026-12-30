"""Preset 10 frozen-state force-on-club manifest for one frame or still (#18012)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal

from src.shared.python.biomechanics.grip_wrench import (
    HandWrench,
    Vec3,
    about_axis,
    analyze_grip,
)
from src.shared.python.motion_matching.force_torque import (
    DEFAULT_FORCE_UNITS,
    SpatialWrench,
    transform_wrench,
    validate_vec3,
)


@dataclass(frozen=True)
class AllocatedWrench:
    """Independent net load and the two hand loads proposed to reproduce it."""

    net: SpatialWrench
    left: HandWrench
    right: HandWrench
    solver: str

    def __post_init__(self) -> None:
        if not isinstance(self.net, SpatialWrench) or not all(
            isinstance(hand, HandWrench) for hand in (self.left, self.right)
        ):
            raise ValueError("allocation requires a net load and both hands")

    def at_grip(self, origin: Vec3) -> SpatialWrench:
        """Transport the supplied net to the labeled world-space grip point."""
        if not isinstance(self.solver, str) or not self.solver.strip():
            raise ValueError("allocation solver or measurement method is required")
        if (
            self.net.application_frame != "world"
            or self.net.direction_convention != "applied_to_body"
            or self.net.sign_convention != "standard_cartesian"
            or self.net.units != DEFAULT_FORCE_UNITS
        ):
            raise ValueError(
                "expected world-frame Cartesian SI loads applied to the club"
            )
        return transform_wrench(self.net, "world", origin)


@dataclass(frozen=True)
class _Limits:
    force_n: float
    moment_nm: float

    def __post_init__(self) -> None:
        for limit in (self.force_n, self.moment_nm):
            if type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0:
                raise ValueError(
                    "each absolute tolerance must be finite and nonnegative"
                )

    def check(
        self, label: str, net: SpatialWrench, force: Vec3, moment: Vec3
    ) -> dict[str, float]:
        force_error = math.dist(net.force_n, force)
        moment_error = math.dist(net.torque_nm, moment)
        if not force_error <= self.force_n:
            raise ValueError(
                f"{label} force residual {force_error} N exceeds tolerance"
            )
        if not moment_error <= self.moment_nm:
            raise ValueError(
                f"{label} moment residual {moment_error} N m exceeds tolerance"
            )
        return {"force_n": force_error, "moment_nm": moment_error}


def _allocation_record(
    name: str,
    load: AllocatedWrench,
    net: SpatialWrench,
    provenance: str,
    limits: _Limits,
    axis: Vec3,
) -> dict[str, Any]:
    grip = analyze_grip(
        load.left,
        load.right,
        split_method="logged" if provenance == "measured actual" else "allocation",
    )
    free = grip.applied_free_torque_nm
    if (
        free is None
        or grip.midpoint_m is None
        or grip.net_force_n is None
        or grip.contact_force_moment_nm is None
    ):
        raise ValueError(f"{name} requires both hand forces and free torques")
    # Transport the contact term directly so a large couple cannot erase it by subtraction.
    contact = SpatialWrench(
        "world", grip.midpoint_m, grip.net_force_n, grip.contact_force_moment_nm
    )
    force_moment = transform_wrench(contact, "world", net.point_m).torque_nm
    residual = limits.check(
        name, net, contact.force_n, _sum_vectors(force_moment, free)
    )
    release = about_axis(net.torque_nm, axis)
    if not math.isfinite(release):
        raise ValueError("release moment is not finite")
    return {
        "provenance": provenance,
        "solver": load.solver.strip(),
        "left": asdict(load.left),
        "right": asdict(load.right),
        "force_n": net.force_n,
        "moment_nm": net.torque_nm,
        "force_moment_nm": force_moment,
        "free_couple_nm": free,
        "release_moment_nm": release,
        "allocation_residual": residual,
    }


def _sum_vectors(*parts: Vec3) -> Vec3:
    return validate_vec3([math.fsum(v) for v in zip(*parts, strict=True)], "sum")


def grip_wrench_manifest(
    *,
    kind: Literal["frame", "still"],
    frame_index: int,
    grip_origin_m: Vec3,
    release_axis: Vec3,
    full: AllocatedWrench,
    full_source: Literal["measured", "modeled"],
    ztcf_without_gravity: AllocatedWrench,
    zvcf: AllocatedWrench,
    gravity: AllocatedWrench,
    force_tolerance_n: float,
    moment_tolerance_nm: float,
) -> dict[str, Any]:
    """Validate four allocations and return a JSON-ready record at one fixed state.

    Supply the gravity-exclusive remainder of drift. Canonical ZTCF includes
    gravity, so passing it unchanged alongside gravity would count gravity twice.
    All allocations must refer to the same left and right contact points.
    """
    if (
        kind not in ("frame", "still")
        or type(frame_index) is not int
        or frame_index < 0
    ):
        raise ValueError("expected a frame or still with a nonnegative frame index")
    if full_source not in ("measured", "modeled"):
        raise ValueError("actual load source must be measured or modeled")
    limits = _Limits(force_tolerance_n, moment_tolerance_nm)
    origin = validate_vec3(grip_origin_m, "grip origin")
    direction = validate_vec3(release_axis, "release axis")
    length = math.hypot(*direction)
    if not length or not math.isfinite(length):
        raise ValueError("release axis requires a finite nonzero length")
    axis = validate_vec3([x / length for x in direction], "release axis")
    loads = {
        "full": full,
        "ztcf_without_gravity": ztcf_without_gravity,
        "zvcf": zvcf,
        "gravity": gravity,
    }
    records = {}
    nets = {}
    for name, load in loads.items():
        if (
            load.left.point_m != full.left.point_m
            or load.right.point_m != full.right.point_m
        ):
            raise ValueError(f"{name} hand points differ from the frozen state")
        net = nets[name] = load.at_grip(origin)
        source = f"{full_source} actual" if name == "full" else "modeled counterfactual"
        records[name] = _allocation_record(name, load, net, source, limits, axis)

    parts = [net for name, net in nets.items() if name != "full"]
    residual = limits.check(
        "decomposition",
        nets["full"],
        _sum_vectors(*(part.force_n for part in parts)),
        _sum_vectors(*(part.torque_nm for part in parts)),
    )
    return {
        "kind": kind,
        "frame_index": frame_index,
        "frame": "world",
        "direction": "hand on club",
        "grip_origin_m": origin,
        "release_axis": axis,
        "loads": records,
        "tolerance": asdict(limits),
        "decomposition_residual": residual,
    }
