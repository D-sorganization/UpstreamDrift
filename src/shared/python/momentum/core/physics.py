"""Grouped momentum from uniform pose samples. See README for conventions."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Required, TypedDict, Unpack

import numpy as np
from scipy.signal import savgol_filter

from ...body_part_viz.mujoco_segment_group_catalog import infer_segment_group_catalog
from ...core.constants import GRAVITY_M_S2
from . import Angular, Frame, Group, Interface, MomentumVisuals, Vec, trend

Partition = Mapping[str, tuple[str, ...]]
Cuts = Mapping[str, tuple[tuple[str, ...], np.ndarray, bool]]
Momenta = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
DEFAULT_GRAVITY: Vec = (0.0, 0.0, -float(GRAVITY_M_S2))


class ComputeOptions(TypedDict, total=False):
    """Keyword options of :func:`compute`."""

    synthetic: Required[bool]
    fixed_point: Vec | None
    cuts: Cuts | None
    gravity: Vec
    trusted: tuple[int, int] | None
    external_moment: np.ndarray | None


@dataclass(frozen=True)
class _Samples:
    """Validated body samples and their per-body momenta."""

    t: np.ndarray
    names: tuple[str, ...]
    mass: np.ndarray
    r: np.ndarray
    p: np.ndarray
    spin: np.ndarray
    window: int

    def diff(self, x: np.ndarray) -> np.ndarray:
        """First time derivative along the sample axis."""
        dt = float(self.t[1] - self.t[0])
        return np.asarray(savgol_filter(x, self.window, 5, deriv=1, delta=dt, axis=0))

    def members(self, parts: tuple[str, ...]) -> tuple[list[int], np.ndarray]:
        """Body indices and their mass-weighted COM series."""
        idx = [self.names.index(v) for v in parts]
        return idx, np.average(self.r[:, idx], axis=1, weights=self.mass[idx])

    def angular_about(self, idx: list[int], origin: np.ndarray) -> np.ndarray:
        """Summed angular momentum of bodies ``idx`` about ``origin``."""
        arm = self.r[:, idx] - origin[:, None]
        return np.asarray(
            (self.spin[:, idx] + np.cross(arm, self.p[:, idx])).sum(axis=1)
        )


def _region_override(name: str, key: str) -> str:
    """Region of a non-club body from its lower-case name, else ``key``."""
    if key == "pelvis" or any(s in name for s in ("lumbar", "lower_abdomen")):
        return "hips"
    if any(s in name for s in ("scapula", "clavicle", "shoulder")):
        return "torso"
    return "legs" if "heel" in name else key


def preset(names: tuple[str, ...], choice: str = "A") -> Partition:
    """Refine the shared catalog at the shoulder and lumbar boundaries."""
    catalog = infer_segment_group_catalog(names).as_mapping()
    groups: dict[str, list[str]] = {
        k: [] for k in ("legs", "hips", "torso", "arms", "club")
    }
    for name in names:
        key = next((k for k, v in catalog.items() if name in v), "")
        # Name overrides refine body regions; they never reclassify a club body.
        if key != "club":
            key = _region_override(name.lower(), key)
        if key not in groups:
            raise ValueError(f"unmapped body {name}")
        groups[key].append(name)
    if choice == "B":
        return {
            "lower": tuple(groups["legs"] + groups["hips"]),
            "upper": tuple(groups["torso"] + groups["arms"] + groups["club"]),
        }
    if choice != "A":
        raise ValueError("expected preset A or B")
    return {k: tuple(v) for k, v in groups.items()}


def vec(x: np.ndarray) -> Vec:
    """Three-vector as a plain float tuple."""
    return float(x[0]), float(x[1]), float(x[2])


def wrench(
    offset: np.ndarray, force: np.ndarray, moment: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Shift COM wrench to a point, offset = COM minus point."""
    return force, moment + np.cross(offset, force)


def _check_inputs(
    t: np.ndarray,
    names: tuple[str, ...],
    mass: np.ndarray,
    r: np.ndarray,
    rotation: np.ndarray,
    inertia: np.ndarray,
    gravity: Vec,
) -> None:
    n, b = len(t), len(names)
    if any(np.asarray(x).dtype == bool for x in (t, mass, r, rotation, inertia)):
        raise TypeError("numeric SI inputs required, not bool")
    if (
        n < 7
        or not b
        or t.shape != (n,)
        or np.shape(gravity) != (3,)
        or mass.shape != (b,)
        or r.shape != (n, b, 3)
        or rotation.shape != (n, b, 3, 3)
        or inertia.shape != rotation.shape
    ):
        raise ValueError("invalid sample shapes")
    dt = float(t[1] - t[0])
    if dt <= 0 or not np.allclose(np.diff(t), dt, atol=1e-10, rtol=1e-6):
        raise ValueError("uniform increasing seconds required")
    if not all(
        np.isfinite(x).all() for x in (t, mass, r, rotation, inertia, gravity)
    ) or np.any(mass <= 0):
        raise ValueError("finite SI inputs and positive masses required")
    if not np.allclose(
        rotation @ rotation.swapaxes(-1, -2), np.eye(3), atol=1e-7
    ) or np.any(np.linalg.det(rotation) <= 0):
        raise ValueError("expected proper rotations")
    if not np.allclose(inertia, inertia.swapaxes(-1, -2)) or np.any(
        np.linalg.eigvalsh(inertia) < -1e-12
    ):
        raise ValueError("invalid COM inertia")


def _window(t: np.ndarray, names: tuple[str, ...], groups: Partition) -> int:
    """Validate the partition and return the odd derivative window."""
    if (
        len(set(names)) != len(names)
        or sorted(v for members in groups.values() for v in members) != sorted(names)
        or "whole" in groups
        or not all(groups.values())
    ):
        raise ValueError("groups must partition unique bodies")
    dt = float(t[1] - t[0])
    window = max(7, 2 * round((1.92 / (30 * dt) - 1) / 2) + 1)
    if window > len(t):
        raise ValueError("series shorter than derivative window")
    return window


def _samples(
    t: np.ndarray,
    names: tuple[str, ...],
    mass: np.ndarray,
    r: np.ndarray,
    rotation: np.ndarray,
    inertia: np.ndarray,
    window: int,
) -> _Samples:
    empty = np.empty(0)
    s = _Samples(t, names, mass, r, empty, empty, window)
    velocity = s.diff(r)
    skew = s.diff(rotation) @ rotation.swapaxes(-1, -2)
    skew = (skew - skew.swapaxes(-1, -2)) / 2
    omega = skew[..., [2, 0, 1], [1, 2, 0]]
    spin = np.einsum("...ij,...j->...i", inertia, omega)
    return replace(s, p=velocity * mass[:, None], spin=spin)


def _group_series(
    s: _Samples, groups: Partition, fixed_point: Vec | None
) -> tuple[dict[str, float], dict[str, list[Group]], dict[str, dict[str, Momenta]]]:
    """Linear series per group plus angular momenta and their reference peaks."""
    system = np.average(s.r, axis=1, weights=s.mass)
    refs: dict[str, float] = {}
    series: dict[str, list[Group]] = {}
    data: dict[str, dict[str, Momenta]] = {}
    for key, members in {**groups, "whole": s.names}.items():
        idx, com = s.members(members)
        linear = s.p[:, idx].sum(axis=1)
        origins = {"group_com": com, "system_com": system}
        if fixed_point is not None:
            if np.shape(fixed_point) != (3,) or not np.isfinite(fixed_point).all():
                raise ValueError("finite fixed point required")
            origins["fixed"] = np.broadcast_to(fixed_point, com.shape)
        angular = {}
        for mode, o in origins.items():
            h = s.angular_about(idx, o)
            size = np.linalg.norm(h, axis=1)
            refs[mode] = max(refs.get(mode, 0.0), float(size.max()))
            angular[mode] = (h, s.diff(h), size, s.diff(size))
        data[key] = angular
        series[key] = [
            Group(members, vec(x), vec(y), vec(z), float(u), {}, True)
            for x, y, z, u in zip(
                com,
                linear,
                s.diff(linear),
                s.diff(np.linalg.norm(linear, axis=1)),
                strict=True,
            )
        ]
    return refs, series, data


def _attach_angular(
    refs: Mapping[str, float],
    series: Mapping[str, list[Group]],
    data: Mapping[str, Mapping[str, Momenta]],
) -> None:
    for key, modes in data.items():
        for mode, (h, rate, size, gain) in modes.items():
            axis: Vec = (0.0, 0.0, 1.0)
            for i, g in enumerate(series[key]):
                held = bool(size[i] == 0 or size[i] < 0.03 * refs[mode])
                if not held:
                    axis = vec(h[i] / size[i])
                g.angular[mode] = Angular(
                    mode,
                    vec(h[i]),
                    vec(rate[i]),
                    float(gain[i]),
                    axis,
                    held,
                    trend(gain[i], refs[mode]),
                )


def _interfaces(
    s: _Samples, cuts: Cuts, gravity: Vec, valid: tuple[int, int]
) -> list[dict[str, Interface]]:
    """Per-frame cut wrenches inside the trusted interval."""
    n = len(s.t)
    loads: list[dict[str, Interface]] = [{} for _ in range(n)]
    for label, (parts, point, determinate) in cuts.items():
        if (
            not parts
            or len(set(parts)) != len(parts)
            or point.shape != (n, 3)
            or not np.isfinite(point).all()
        ):
            raise ValueError("invalid free subtree")
        idx, center = s.members(parts)
        weight = s.mass[idx].sum() * np.asarray(gravity)
        force = s.diff(s.p[:, idx].sum(axis=1)) - weight
        torque = s.diff(s.angular_about(idx, center))
        _, moment = wrench(center - point, force, torque)
        for i in range(valid[0], valid[1] + 1):
            loads[i][label] = Interface(
                vec(point[i]), vec(force[i]), vec(moment[i]), bool(determinate), True
            )
    return loads


def _valid_range(
    n: int, trusted: tuple[int, int] | None, external_moment: np.ndarray | None
) -> tuple[int, int]:
    valid = trusted if trusted is not None else (0, n - 1)
    if any(isinstance(v, (bool, np.bool_)) for v in valid):
        raise TypeError("trusted bounds must be integers, not bool")
    if not 0 <= valid[0] <= valid[1] < n:
        raise ValueError("invalid trusted interval")
    if external_moment is not None and (
        external_moment.shape != (n, 3)
        or not np.isfinite(external_moment[valid[0] : valid[1] + 1]).all()
    ):
        raise ValueError("invalid external moment series")
    return valid


def compute(
    t: np.ndarray,
    names: tuple[str, ...],
    mass: np.ndarray,
    r: np.ndarray,
    rotation: np.ndarray,
    inertia: np.ndarray,
    groups: Partition,
    **options: Unpack[ComputeOptions],
) -> MomentumVisuals:
    """World COM positions, local-to-world rotations and world COM inertias.

    Keyword options: ``synthetic`` (required), ``fixed_point``, ``cuts``,
    ``gravity``, ``trusted`` and ``external_moment``. Each cut gives the free
    subtree, interface point series and whether individually determinable. Only
    gravity and the cut may load that subtree.
    """
    unknown = set(options) - set(ComputeOptions.__annotations__)
    if unknown or "synthetic" not in options:
        raise TypeError(f"synthetic is required; unknown options: {sorted(unknown)}")
    fixed_point = options.get("fixed_point")
    gravity = options.get("gravity", DEFAULT_GRAVITY)
    external_moment = options.get("external_moment")
    _check_inputs(t, names, mass, r, rotation, inertia, gravity)
    window = _window(t, names, groups)
    s = _samples(t, names, mass, r, rotation, inertia, window)
    refs, series, data = _group_series(s, groups, fixed_point)
    _attach_angular(refs, series, data)
    valid = _valid_range(len(t), options.get("trusted"), external_moment)
    loads = _interfaces(s, options.get("cuts") or {}, gravity, valid)
    whole = series.pop("whole")
    frames = []
    for i, time in enumerate(t):
        residual = None
        if external_moment is not None and valid[0] <= i <= valid[1]:
            residual = vec(data["whole"]["system_com"][1][i] - external_moment[i])
        frames.append(
            Frame(
                i,
                float(time),
                {k: v[i] for k, v in series.items()},
                whole[i],
                loads[i],
                residual,
            )
        )
    return MomentumVisuals(
        tuple(frames),
        refs,
        window,
        bool(options["synthetic"]),
        True,
        fixed_point=None if fixed_point is None else vec(np.asarray(fixed_point)),
    )
