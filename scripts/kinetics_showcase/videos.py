"""The showcase videos: the arrays, checks and charts of each (#18177)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from scripts.kinetics_showcase import CASES

if TYPE_CHECKING:
    from scripts.kinetics_showcase import closure
    from scripts.kinetics_showcase.inputs import Arrays

#: Below this speed [m/s] a path direction is not shown.
MIN_PATH_SPEED_M_S = 0.5


@dataclass(frozen=True)
class Panel:
    """One chart: named series sampled at the input times (NaN is a gap)."""

    title: str
    ylabel: str
    series: dict[str, closure.Array]


@dataclass(frozen=True)
class Video:
    """One generator; ``fields`` lists every array its functions read."""

    title: str
    fields: tuple[str, ...]
    panels: Callable[[Arrays], list[Panel]]
    checks: Callable[[Arrays], list[closure.ClosureCheck]]


def _xyz(values: closure.Array) -> dict[str, closure.Array]:
    return dict(zip("xyz", values.T, strict=True))


def _along_path(d: Arrays, case: str) -> closure.Array:
    """Grip force along the hand path, NaN where the path has no direction."""
    import numpy as np

    velocity = d["hands_vel"]
    speed = np.linalg.norm(velocity, axis=1)
    moving = speed >= MIN_PATH_SPEED_M_S  # the tangent exists on straights too
    power = np.sum(d[f"grip_F{case}"] * velocity, axis=1)
    return np.divide(power, speed, out=np.full_like(speed, np.nan), where=moving)


def _grip_impulse(d: Arrays) -> list[Panel]:
    from scripts.kinetics_showcase import closure

    impulse = closure.running_integral(d["grip_F"], d["t"])
    return [
        Panel("Net Force of Both Hands on the Club", "N", _xyz(d["grip_F"])),
        Panel("Linear Impulse at the Grip", "N s", _xyz(impulse)),
    ]


def _ztcf_zvcf(d: Arrays) -> list[Panel]:
    along = {label: _along_path(d, case) for case, label in CASES.items()}
    return [Panel("Grip Force Along the Hand Path", "N", along)]


def _joint_forces(d: Arrays) -> list[Panel]:
    import numpy as np

    panels = []
    for case, label in CASES.items():
        size = np.linalg.norm(d[f"joint_F{case}"], axis=2)
        names = zip(d["joint_names"], size.T, d["body_parent"], strict=True)
        series = {str(name): values for name, values, parent in names if parent >= 0}
        title = f"Net Joint Force, Proximal on Distal: {label}"
        panels.append(Panel(title, "N", series))
    return panels


def _check_grip(d: Arrays) -> list[closure.ClosureCheck]:
    from scripts.kinetics_showcase import closure

    return [closure.impulse_momentum(d)]


def _check_path(d: Arrays) -> list[closure.ClosureCheck]:
    from scripts.kinetics_showcase import closure

    return [closure.additivity(d, "grip_F")]


def _check_joints(d: Arrays) -> list[closure.ClosureCheck]:
    from scripts.kinetics_showcase import closure

    return [closure.additivity(d, "joint_F"), closure.action_reaction(d)]


_TREE = ("body_mass", "body_parent", "body_acom", "external_F", "external_body")

VIDEOS: dict[str, Video] = {
    "grip-impulse": Video(
        "Impulse Transfer at the Grip",
        ("t", "grip_F", "club_mass", "club_p"),
        _grip_impulse,
        _check_grip,
    ),
    "ztcf-zvcf": Video(
        "ZTCF and ZVCF Parts of the Hand-Path Force",
        ("t", "hands_vel", *(f"grip_F{case}" for case in CASES)),
        _ztcf_zvcf,
        _check_path,
    ),
    "intersegment-forces": Video(
        "Net Forces Between Segments",
        ("t", "joint_names", *(f"joint_F{case}" for case in CASES), *_TREE),
        _joint_forces,
        _check_joints,
    ),
}
