"""The showcase videos: the arrays, checks and charts of each (#18177)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from scripts.kinetics_showcase import closure
from scripts.kinetics_showcase.inputs import CASES, Arrays
from src.shared.python.biomechanics.frames import build_isp_frame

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
    velocity = d["hands_vel"]
    frame = build_isp_frame(velocity, np.gradient(velocity, d["t"], axis=0))
    along = np.array(frame.express(d[f"grip_F{case}"])[:, 0])
    along[np.linalg.norm(velocity, axis=1) < MIN_PATH_SPEED_M_S] = np.nan
    return along


def _grip_impulse(d: Arrays) -> list[Panel]:
    impulse = closure.running_integral(d["grip_F"], d["t"])
    return [
        Panel("Net Force of Both Hands on the Club", "N", _xyz(d["grip_F"])),
        Panel("Linear Impulse on the Club", "N s", _xyz(impulse)),
    ]


def _ztcf_zvcf(d: Arrays) -> list[Panel]:
    along = {label: _along_path(d, case) for case, label in CASES.items()}
    return [Panel("Grip Force Along the Hand Path", "N", along)]


def _joint_forces(d: Arrays) -> list[Panel]:
    panels = []
    for case, label in CASES.items():
        size = np.linalg.norm(d[f"joint_F{case}"], axis=2)
        names = zip(d["joint_names"], size.T, d["body_parent"], strict=True)
        series = {str(name): values for name, values, parent in names if parent >= 0}
        title = f"Net Joint Force, Proximal on Distal: {label}"
        panels.append(Panel(title, "N", series))
    return panels


_TREE = ("body_mass", "body_parent", "body_acom", "external_F", "external_body")

VIDEOS: dict[str, Video] = {
    "grip-impulse": Video(
        "Impulse Transfer at the Grip",
        ("t", "grip_F", "club_mass", "club_p"),
        _grip_impulse,
        lambda d: [closure.impulse_momentum(d)],
    ),
    "ztcf-zvcf": Video(
        "ZTCF and ZVCF Parts of the Hand-Path Force",
        ("t", "hands_vel", *(f"grip_F{case}" for case in CASES)),
        _ztcf_zvcf,
        lambda d: [closure.additivity(d, "grip_F")],
    ),
    "intersegment-forces": Video(
        "Net Forces Between Segments",
        ("t", "joint_names", *(f"joint_F{case}" for case in CASES), *_TREE),
        _joint_forces,
        lambda d: [closure.additivity(d, "joint_F"), closure.action_reaction(d)],
    ),
}
