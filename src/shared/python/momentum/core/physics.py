"""Grouped momentum from uniform pose samples. See README for conventions."""

from collections.abc import Mapping
import numpy as np
from scipy.signal import savgol_filter

from ...body_part_viz.mujoco_segment_group_catalog import infer_segment_group_catalog
from . import Angular, Frame, Group, Interface, MomentumVisuals, Vec, trend

Partition = Mapping[str, tuple[str, ...]]


def preset(names: tuple[str, ...], choice: str = "A") -> Partition:
    """Refine the shared catalog at the shoulder and lumbar boundaries."""
    catalog = infer_segment_group_catalog(names).as_mapping()
    groups: dict[str, list[str]] = {
        k: [] for k in ("legs", "hips", "torso", "arms", "club")
    }
    for name in names:
        key = next((k for k, v in catalog.items() if name in v), "")
        if key == "pelvis" or any(
            s in name.lower() for s in ("lumbar", "lower_abdomen")
        ):
            key = "hips"
        elif any(s in name.lower() for s in ("scapula", "clavicle", "shoulder")):
            key = "torso"
        elif "heel" in name.lower():
            key = "legs"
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
    return float(x[0]), float(x[1]), float(x[2])


def wrench(
    offset: np.ndarray, force: np.ndarray, moment: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Shift COM wrench to a point, offset = COM minus point."""
    return force, moment + np.cross(offset, force)


def compute(
    t: np.ndarray,
    names: tuple[str, ...],
    mass: np.ndarray,
    r: np.ndarray,
    rotation: np.ndarray,
    inertia: np.ndarray,
    groups: Partition,
    *,
    synthetic: bool,
    fixed_point: Vec | None = None,
    cuts: Mapping[str, tuple[tuple[str, ...], np.ndarray, bool]] | None = None,
    gravity: Vec = (0.0, 0.0, -9.80665),
    trusted: tuple[int, int] | None = None,
    external_moment: np.ndarray | None = None,
) -> MomentumVisuals:
    """World COM positions, local-to-world rotations and world COM inertias.

    Each cut gives the free subtree, interface point series and whether
    individually determinable. Only gravity and the cut may load that subtree.
    """
    n, b = len(t), len(names)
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
    if (
        len(set(names)) != b
        or sorted(v for members in groups.values() for v in members) != sorted(names)
        or "whole" in groups
        or not all(groups.values())
    ):
        raise ValueError("groups must partition unique bodies")
    window = max(7, 2 * round((1.92 / (30 * dt) - 1) / 2) + 1)
    if window > n:
        raise ValueError("series shorter than derivative window")

    def diff(x: np.ndarray) -> np.ndarray:
        return np.asarray(savgol_filter(x, window, 5, deriv=1, delta=dt, axis=0))

    velocity = diff(r)
    skew = diff(rotation) @ rotation.swapaxes(-1, -2)
    skew = (skew - skew.swapaxes(-1, -2)) / 2
    omega = skew[..., [2, 0, 1], [1, 2, 0]]
    spin = np.einsum("...ij,...j->...i", inertia, omega)
    p = velocity * mass[:, None]
    system = np.average(r, axis=1, weights=mass)
    refs: dict[str, float] = {}
    series: dict[str, list[Group]] = {}
    data: dict[
        str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    ] = {}
    for key, members in {**groups, "whole": names}.items():
        idx = [names.index(v) for v in members]
        com = np.average(r[:, idx], axis=1, weights=mass[idx])
        linear = p[:, idx].sum(axis=1)
        origins = {"group_com": com, "system_com": system}
        if fixed_point is not None:
            if np.shape(fixed_point) != (3,) or not np.isfinite(fixed_point).all():
                raise ValueError("finite fixed point required")
            origins["fixed"] = np.broadcast_to(fixed_point, com.shape)
        angular = {}
        for mode, o in origins.items():
            h = (spin[:, idx] + np.cross(r[:, idx] - o[:, None], p[:, idx])).sum(axis=1)
            size = np.linalg.norm(h, axis=1)
            refs[mode] = max(refs.get(mode, 0.0), float(size.max()))
            angular[mode] = (h, diff(h), size, diff(size))
        data[key] = angular
        series[key] = [
            Group(members, vec(x), vec(y), vec(z), float(u), {}, True)
            for x, y, z, u in zip(
                com,
                linear,
                diff(linear),
                diff(np.linalg.norm(linear, axis=1)),
                strict=True,
            )
        ]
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
    loads: list[dict[str, Interface]] = [{} for _ in t]
    valid = trusted if trusted is not None else (0, n - 1)
    if not 0 <= valid[0] <= valid[1] < n:
        raise ValueError("invalid trusted interval")
    if external_moment is not None and (
        external_moment.shape != (n, 3)
        or not np.isfinite(external_moment[valid[0] : valid[1] + 1]).all()
    ):
        raise ValueError("invalid external moment series")
    for label, (parts, point, determinate) in (cuts or {}).items():
        if (
            not parts
            or len(set(parts)) != len(parts)
            or point.shape != (n, 3)
            or not np.isfinite(point).all()
        ):
            raise ValueError("invalid free subtree")
        idx = [names.index(v) for v in parts]
        center = np.average(r[:, idx], axis=1, weights=mass[idx])
        force = diff(p[:, idx].sum(axis=1)) - mass[idx].sum() * np.asarray(gravity)
        torque = diff(
            (spin[:, idx] + np.cross(r[:, idx] - center[:, None], p[:, idx])).sum(
                axis=1
            )
        )
        _, moment = wrench(center - point, force, torque)
        for i in range(valid[0], valid[1] + 1):
            loads[i][label] = Interface(
                vec(point[i]), vec(force[i]), vec(moment[i]), determinate, True
            )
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
        tuple(frames), refs, window, synthetic, True, fixed_point=fixed_point
    )
