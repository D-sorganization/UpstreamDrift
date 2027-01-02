"""What each comparison video plots. Loads are net, proximal on distal.

"Upper" is everything above the thoracic joint; "lower" is the rest.
"""
# fmt: off

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np

from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.swing_comparison.kinetics_pair import Swing, sample

Series = Callable[[Swing], np.ndarray]
LOWER_PARTS = ("pelvis", "lumbar", "thigh", "shank", "talus", "heel", "toes")
# kind -> (unit, body-size divisor, normalised unit)
KINDS: dict[str, tuple[str, Callable[[Swing], float], str]] = {
    "force": ("N", lambda s: s.mass * GRAVITY_M_S2, "BW"),
    "moment": ("N·m", lambda s: s.mass * GRAVITY_M_S2 * s.height, "BW·height"),
    "momentum": ("kg·m²/s", lambda s: s.mass * s.height**2, "1/s"),
    "impulse": ("N·s", lambda s: s.mass, "N·s/kg"),
    "angimpulse": ("N·m·s", lambda s: s.mass * s.height**2, "1/s"),
    "energy": ("J", lambda s: s.mass * GRAVITY_M_S2 * s.height, "J/(m·g·height)"),
    "power": ("W", lambda s: s.mass * GRAVITY_M_S2, "W/N"),
    "length": ("m", lambda s: s.height, "height"),
    "speed": ("m/s", lambda s: s.height, "height/s"),
    "angle": ("deg", lambda s: 1.0, "deg"),
    "rate": ("deg/s", lambda s: 1.0, "deg/s"),
    "ratio": ("0-1", lambda s: 1.0, "0-1"),
}


@dataclass(frozen=True)
class Channel:
    """One plotted quantity.

    ``series`` is signed, per frame. With ``size`` set it is a (T, 3) vector and
    the channel reports its norm, taken after any interpolation.
    """

    label: str
    kind: str
    series: Series
    size: bool = False

    def _reduce(self, x: np.ndarray) -> np.ndarray:
        return _norm(x) if self.size else x

    def values(self, swing: Swing) -> np.ndarray:
        """Per-frame channel values."""
        return self._reduce(self.series(swing))

    def normalised(self, swing: Swing) -> np.ndarray:
        """Per-frame values divided by the swing's body-size scale."""
        return np.asarray(self.values(swing) / KINDS[self.kind][1](swing))

    def sampled(self, swing: Swing, frames: np.ndarray, normalised: bool) -> np.ndarray:
        """Values at fractional frames, as plotted and tabulated.

        The signed series is interpolated first, so a size is zero wherever the
        interpolated vector is zero.
        """
        values = self._reduce(sample(self.series(swing), frames))
        scale = KINDS[self.kind][1](swing) if normalised else 1.0
        return np.asarray(values / scale)


@dataclass(frozen=True)
class Package:
    key: str
    title: str
    channels: tuple[Channel, ...]
    arrow: tuple[str, str] | None = None  # (origin field:joint, vector field:joint)


def _norm(x: np.ndarray) -> np.ndarray:
    return np.asarray(np.linalg.norm(x, axis=-1))


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray((a * b).sum(-1))


def _unit(x: np.ndarray) -> np.ndarray:
    return np.asarray(x / np.maximum(_norm(x), 1e-9)[..., None])


def _integral(x: np.ndarray, swing: Swing) -> np.ndarray:
    """Cumulative trapezoid, zero at the top of the backswing."""
    dt = np.diff(swing.data["t"]).reshape((-1,) + (1,) * (x.ndim - 1))
    total = np.concatenate([np.zeros_like(x[:1]), np.cumsum((x[1:] + x[:-1]) / 2 * dt, 0)])
    return np.asarray(total - sample(total, np.array([swing.event("top")])))


def _lower(swing: Swing) -> np.ndarray:
    return np.array([any(p in str(n) for p in LOWER_PARTS) for n in swing.data["body_names"]])


def upper_lower_momentum(swing: Swing) -> tuple[np.ndarray, np.ndarray]:
    """Angular momentum of each half about the whole-body COM (sums to whole)."""
    d = swing.data
    offset = d["body_com"] - d["sys_com"][:, None]
    velocity = d["body_vcom"] - d["sys_vcom"][:, None]
    each = np.einsum("tbij,tbj->tbi", d["body_inertia"], d["body_omega"])
    each = each + np.cross(offset, d["body_mass"][None, :, None] * velocity)
    low = _lower(swing)
    return each[:, ~low].sum(1), each[:, low].sum(1)


def _energy(swing: Swing, lower: bool) -> np.ndarray:
    d, pick = swing.data, _lower(swing) == lower
    spin, speed = d["body_omega"][:, pick], d["body_vcom"][:, pick]
    turning = np.einsum("tbi,tbij,tbj->t", spin, d["body_inertia"][:, pick], spin)
    return np.asarray((turning + _dot(speed, speed) @ d["body_mass"][pick]) / 2)


def _x_factor(swing: Swing) -> np.ndarray:
    """Shoulder-line minus hip-line heading, positive at the top."""
    def heading(part: str) -> np.ndarray:
        line = swing.joint("joint_pos", f"l_{part}") - swing.joint("joint_pos", f"r_{part}")
        return np.asarray(np.unwrap(np.arctan2(line[:, 0], -line[:, 1])))

    turn = np.degrees(heading("shoulder") - heading("hip"))
    turn = turn - 360 * np.round(turn[int(swing.event("address"))] / 360)
    return np.asarray(turn * (np.sign(turn[int(swing.event("top"))]) or 1.0))


def _shift(swing: Swing, joint: str) -> np.ndarray:
    """Movement toward the target since address."""
    y = swing.joint("joint_pos", joint)[:, 1]
    return np.asarray(y[int(swing.event("address"))] - y)


def _radius(swing: Swing) -> np.ndarray:
    """Face speed across the club's turn axis over turn rate (floor 1 rad/s)."""
    d = swing.data
    axis = _unit(d["grip_omega"])
    across = d["face_vel"] - _dot(d["face_vel"], axis)[:, None] * axis
    return np.asarray(_norm(across) / np.maximum(_norm(d["grip_omega"]), 1.0))


def _off_plane(s: Swing) -> np.ndarray:
    return np.asarray(s.data["grip_F"] @ s.data["fsp_normal"])


def _path(case: str) -> Series:
    return lambda s: _dot(s.data[f"grip_F{case}"], _unit(s.data["hands_vel"]))


def _gpower(case: str) -> Series:
    return lambda s: (_dot(s.data[f"grip_F{case}"], s.data["hands_vel"])
                      + _dot(s.data[f"grip_M{case}"], s.data["grip_omega"]))


def _joint(field: str, joint: str) -> Series:
    return lambda s: s.joint(field, joint)


def _jpower(*joints: str) -> Series:
    return lambda s: np.asarray(sum(s.joint("joint_power", j) for j in joints))


def _drift(s: Swing) -> np.ndarray:
    drift, control = _norm(s.data["grip_F_ztcf"]), _norm(s.data["grip_F_zvcf"])
    return np.asarray(drift / np.maximum(drift + control, 1e-9))


C, P = Channel, Package
V = partial(Channel, size=True)  # size of a vector
PACKAGES: tuple[Package, ...] = (
    P("K00", "Upper and Lower Body Angular Momentum", (
        V("Upper, size", "momentum", lambda s: upper_lower_momentum(s)[0]),
        V("Lower, size", "momentum", lambda s: upper_lower_momentum(s)[1]),
        C("Upper, vertical", "momentum", lambda s: upper_lower_momentum(s)[0][:, 2]),
        C("Lower, vertical", "momentum", lambda s: upper_lower_momentum(s)[1][:, 2]))),
    P("K01", "Force and Torque, Lower on Upper Body", (
        V("Force, size", "force", _joint("joint_F", "thoracic")),
        V("Torque, size", "moment", _joint("joint_M", "thoracic")),
        C("Vertical force", "force", lambda s: s.joint("joint_F", "thoracic")[:, 2]),
        C("Vertical torque", "moment", lambda s: s.joint("joint_M", "thoracic")[:, 2])),
        ("joint_pos:thoracic", "joint_F:thoracic")),
    P("K02", "Kinetic Energy by Body Half", (
        C("Upper", "energy", lambda s: _energy(s, False)),
        C("Lower", "energy", lambda s: _energy(s, True)))),
    P("K03", "Net Joint Power", (
        C("Both hips", "power", _jpower("l_hip", "r_hip")),
        C("Trunk", "power", _jpower("lumbar", "thoracic")),
        C("Shoulders", "power", _jpower("l_shoulder", "r_shoulder")),
        C("Lead elbow and wrist", "power", _jpower("l_elbow", "l_wrist")))),
    P("K04", "Force and Impulse at the Grip", (
        V("Net force on club", "force", lambda s: s.data["grip_F"]),
        V("Net torque on club", "moment", lambda s: s.data["grip_M"]),
        V("Impulse from top", "impulse", lambda s: _integral(s.data["grip_F"], s))),
        ("hands_pos", "grip_F")),
    P("K05", "Hand-Path Force and Work", (
        C("Force along hand path", "force", _path("")),
        C("Linear work from top", "energy",
          lambda s: _integral(_dot(s.data["grip_F"], s.data["hands_vel"]), s)),
        C("Angular work from top", "energy",
          lambda s: _integral(_dot(s.data["grip_M"], s.data["grip_omega"]), s)))),
    P("K06", "Grip Force and the Swing Plane", (
        C("Normal to plane", "force", _off_plane),
        V("In plane, size", "force", lambda s:
            s.data["grip_F"] - np.outer(_off_plane(s), s.data["fsp_normal"]))),
        ("hands_pos", "grip_F")),
    P("K07", "Ground Reaction, Model Total", (
        C("Vertical force", "force", lambda s: s.data["grf_F"][:, 2]),
        C("Force toward target", "force", lambda s: -s.data["grf_F"][:, 1]),
        C("Vertical moment about COM", "moment", lambda s: s.data["grf_M_com"][:, 2]),
        C("Angular impulse from top", "angimpulse",
          lambda s: _integral(s.data["grf_M_com"], s)[:, 2])),
        ("sys_com", "grf_F")),
    P("K08", "Hand-Path Force, Drift and Control", (
        C("Total", "force", _path("")),
        C("Zero torque (drift)", "force", _path("_ztcf")),
        C("Control", "force", _path("_zvcf")))),
    P("K09", "Net Forces Between Segments", (
        V("Lead shoulder", "force", _joint("joint_F", "l_shoulder")),
        V("Lead elbow", "force", _joint("joint_F", "l_elbow")),
        V("Lead wrist", "force", _joint("joint_F", "l_wrist"))),
        ("joint_pos:l_shoulder", "joint_F:l_shoulder")),
    P("K10", "Club Rotation, Radius and Handle Twist", (
        C("Face radius about turn axis", "length", _radius),
        C("Handle twist rate", "rate", lambda s: np.degrees(_dot(
            s.data["grip_omega"], _unit(s.data["face_pos"] - s.data["hands_pos"])))),
        V("Clubhead speed", "speed", lambda s: s.data["face_vel"]))),
    P("K11", "Pelvis and Trunk Movement Toward Target", (
        C("Pelvis (lumbar joint)", "length", lambda s: _shift(s, "lumbar")),
        C("Upper trunk (thoracic joint)", "length", lambda s: _shift(s, "thoracic")),
        C("Gap, trunk minus pelvis", "length",
          lambda s: _shift(s, "thoracic") - _shift(s, "lumbar")))),
    P("K12", "Shoulder and Hip Separation", (C("Separation", "angle", _x_factor),)),
    P("K13", "Club Power, Drift and Control", (
        C("Total", "power", _gpower("")),
        C("Zero torque (drift)", "power", _gpower("_ztcf")),
        C("Control", "power", _gpower("_zvcf")),
        C("Drift share of force size", "ratio", _drift))),
)
